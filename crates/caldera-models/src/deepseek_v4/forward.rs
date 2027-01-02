use crate::backend::{EncodedMediaSpan, ForwardStepOutput, compute_argmax_and_pmax};
use crate::common::arena_host::HostTokenEmbd;
use crate::common::graph::ModelGraphCache;
use crate::common::{TENSOR_ALIGN, align_up};
use crate::deepseek_v4::dspark::Ds41DSparkDrafter;
use crate::deepseek_v4::kv::{DS41_SWA_SLACK, Ds41PagedKvManager};
use crate::deepseek_v4::loader::{
    Ds41DecodeScratchSlice, Ds41GpuLoraSet, Ds41GpuMatrix, Ds41HybridExperts, Ds41LayerDenseGpu,
    Ds41MatrixDType, Ds41TrunkDenseGpu, apply_lora_if_present, decode_ds41_token_embd_rows,
    launch_dense_linear_f32, launch_dense_linear_with_q8_1, launch_grouped_wo_a_decode,
    quantize_decode_x_q8_1, write_f32_le,
};
use crate::deepseek_v4::moe::{
    Ds41MoeRuntimeScratch, enqueue_decode_moe_readback_dtoh, enqueue_decode_shared_and_hit_moe_gpu,
    execute_layer_shared_and_hybrid_moe, finish_decode_moe_after_readback,
};
use crate::{CapturedLayerOutput, ModelError};
use caldera_cuda::{
    BrokeredVmmArena, CuDevicePtr, CuStream, CudaError, CudaRuntime, DS41_CUR_KV_POS0_FROM_QPOS,
    DeepSeekV4Kernels, Ds41CandBlockSelectParams, Ds41CsaFlashAttnD512MixedParams,
    Ds41EngramGateAddParams, Ds41FakeQuantFp4Params, Ds41HcMixSinkhornParams, Ds41HcPostParams,
    Ds41HcPreParams, Ds41IndexerTopkSortedParams, Ds41KvCompressPool2Params,
    Ds41KvCompressPool2WithHistParams, Ds41KvPackScatterParams, Ds41LightningIndexerScoresParams,
    Ds41RmsNormParams, Ds41RopeTail64Params, Ds41RouterTopkParams, Ds41SwaRingWriteBf16Params,
    Ds41YarnConfig, EagerDebugTap, GpuBuffer, NvrtcGemmBackend, OwnedCuEvent, OwnedCuStream,
    PinnedHostMmap, SegmentedCudaGraph, Sm89Kernels, TapRequest, TwoSidedSuperblockArena,
    ds41_csa_splitk_scratch_bytes, ds41_dense_splitk_scratch_bytes, ds41_q8_1_scratch_offsets,
};
use caldera_formats::{
    DeepSeek41EngramBatch, DeepSeek41EngramReader, DeepSeek41GgufMeta, DenseLoraTarget,
};
use caldera_hal::DType;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

pub const DS41_MAX_PREFILL_CHUNK: usize = 512;
pub const DS41_LOGITS_CHUNK_ROWS: usize = 8;
pub const DS41_INDEXER_SCORE_SCRATCH_FLOATS: usize = 16 * 1024 * 1024;
pub const DS41_DECODE_MAX_SPLITS: usize = 16;
pub const DS41_STAMPS_PER_LAYER: usize = 10;

pub const fn ds41_decode_stamp_count(num_layers: usize) -> usize {
    num_layers * DS41_STAMPS_PER_LAYER + 8
}

#[derive(Debug, Clone, Default)]
pub struct Ds41DecodeStepMetrics {
    pub hit_exl3_bytes: u64,
    pub kv_read_bytes: u64,
    pub timestamps: Option<Vec<u64>>,
}

fn estimate_layer_kv_read_bytes(
    meta: &DeepSeek41GgufMeta,
    kv_mgr: &Ds41PagedKvManager,
    l: usize,
    pos0: usize,
    len: usize,
) -> u64 {
    let swa_tokens = (pos0 + len).min(kv_mgr.sliding_window);
    let swa_bytes = (swa_tokens * meta.head_dim * 2) as u64;
    let ratio = meta.compress_ratios[l];
    let gcap = (pos0 + len).checked_div(ratio).unwrap_or(0);
    if ratio == 0 || gcap == 0 {
        return swa_bytes;
    }
    let Some(src_idx) = kv_mgr.layer_to_source_idx[l] else {
        return swa_bytes;
    };
    let src_spec = kv_mgr.sources[src_idx];
    let comp_topk = gcap.min(meta.indexer_topk);
    let comp_bytes = (comp_topk * src_spec.comp_row_bytes) as u64;
    let idx_bytes = if meta.is_index_source(l) {
        let cb = meta.candidate_topk_blocks;
        let cbs = meta.candidate_block_size;
        let uses_cand = meta.candidate_source_layer.is_some_and(|cl| {
            l > cl
                && cb > 0
                && cbs > 0
                && meta.compress_ratios.get(cl).copied().unwrap_or(0) == ratio
        });
        let idx_rows = if uses_cand { gcap.min(cb * cbs) } else { gcap };
        (idx_rows * src_spec.idxk_row_bytes) as u64
    } else {
        0
    };
    swa_bytes
        .saturating_add(comp_bytes)
        .saturating_add(idx_bytes)
}

fn read_stamps_u64(host: &PinnedHostMmap, count: usize) -> Vec<u64> {
    let bytes = &host.as_bytes()[..count * 8];
    let mut out = Vec::with_capacity(count);
    for &chunk in bytes.as_chunks::<8>().0 {
        out.push(u64::from_le_bytes(chunk));
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Ds41LayerGraphKey {
    pub layer: u16,
    pub seq_slot: u16,
    pub n: u8,
    pub flags: u8,
    pub n_pages: u32,
    pub bt_alloc_gen: u64,
    pub dense_base: u64,
    pub lora_gen: u64,
    pub expert_ptrs_base: u64,
    pub route_bias_base: u64,
}

fn choose_decode_csa_splits(n: usize, total_kv_est: usize) -> u32 {
    if n <= 8 && total_kv_est >= 32 {
        (total_kv_est / 24).clamp(2, 8) as u32
    } else {
        1u32
    }
}

#[derive(Clone, Copy)]
struct Ds41ForwardDevicePtrs {
    x_state: CuDevicePtr,
    h_state: CuDevicePtr,
    pre_state: CuDevicePtr,
    hc_mean_weights: CuDevicePtr,
    hc_pre: CuDevicePtr,
    hc_post: CuDevicePtr,
    hc_comb: CuDevicePtr,
    hc_flat_norm: CuDevicePtr,
    hc_mixes: CuDevicePtr,
    xin: CuDevicePtr,
    xn: CuDevicePtr,
    qa: CuDevicePtr,
    qr: CuDevicePtr,
    q: CuDevicePtr,
    kva: CuDevicePtr,
    kv_fq: CuDevicePtr,
    comp_cur_kv: CuDevicePtr,
    comp_cur_sc: CuDevicePtr,
    latent: CuDevicePtr,
    latent_rot: CuDevicePtr,
    idx_k: CuDevicePtr,
    idx_q: CuDevicePtr,
    idx_w: CuDevicePtr,
    idx_scores: CuDevicePtr,
    cand_blocks: CuDevicePtr,
    positions_gpu: CuDevicePtr,
    cpos_r1_gpu: CuDevicePtr,
    cpos_r2_gpu: CuDevicePtr,
    cslot_r1_gpu: CuDevicePtr,
    cslot_r2_gpu: CuDevicePtr,
    nvis_r1_gpu: CuDevicePtr,
    nvis_r2_gpu: CuDevicePtr,
    is_img_gpu: CuDevicePtr,
    engram_in_gpu: CuDevicePtr,
    engram_kv_gpu: CuDevicePtr,
    attn_o: CuDevicePtr,
    splitk_scratch: CuDevicePtr,
    splitk_scratch_len: usize,
    oa: CuDevicePtr,
    attn_out: CuDevicePtr,
    router_logits: CuDevicePtr,
    top_ids: CuDevicePtr,
    top_weights: CuDevicePtr,
    ffn_delta: CuDevicePtr,
    dspark_targets: CuDevicePtr,
    decode_stamps_gpu: CuDevicePtr,
    dscr_xn: Ds41DecodeScratchSlice,
    dscr_aux: Ds41DecodeScratchSlice,
}

#[derive(Debug, Clone, Copy)]
struct InputStageLayout {
    x_off: usize,
    pre_off: usize,
    pos_off: usize,
    cp1_off: usize,
    cp2_off: usize,
    cs1_off: usize,
    cs2_off: usize,
    nv1_off: usize,
    nv2_off: usize,
    is_img_off: usize,
    total_bytes: usize,
}

impl InputStageLayout {
    fn compute(max_tokens: usize, hc: usize, d: usize) -> Self {
        let x_off = 0usize;
        let pre_off = align_up(x_off + max_tokens * hc * d * 4, TENSOR_ALIGN);
        let pos_off = align_up(pre_off + max_tokens * hc * 4, TENSOR_ALIGN);
        let cp1_off = align_up(pos_off + max_tokens * 4, TENSOR_ALIGN);
        let cp2_off = align_up(cp1_off + max_tokens * 4, TENSOR_ALIGN);
        let cs1_off = align_up(cp2_off + max_tokens * 4, TENSOR_ALIGN);
        let cs2_off = align_up(cs1_off + max_tokens * 4, TENSOR_ALIGN);
        let nv1_off = align_up(cs2_off + max_tokens * 4, TENSOR_ALIGN);
        let nv2_off = align_up(nv1_off + max_tokens * 4, TENSOR_ALIGN);
        let is_img_off = align_up(nv2_off + max_tokens * 4, TENSOR_ALIGN);
        let total_bytes = align_up(is_img_off + max_tokens, 4096).max(4096);
        Self {
            x_off,
            pre_off,
            pos_off,
            cp1_off,
            cp2_off,
            cs1_off,
            cs2_off,
            nv1_off,
            nv2_off,
            is_img_off,
            total_bytes,
        }
    }
}

pub struct Ds41ForwardScratch {
    pub max_tokens: usize,
    input_stage_layout: InputStageLayout,
    pub input_stage_host: PinnedHostMmap,
    pub input_stage_ev: OwnedCuEvent,
    pub input_stage_in_flight: bool,
    pub engram_in_host: PinnedHostMmap,
    pub engram_upload_ev: OwnedCuEvent,
    pub engram_upload_in_flight: bool,
    pub x_state: GpuBuffer,
    pub h_state: GpuBuffer,
    pub pre_state: GpuBuffer,
    pub hc_mean_weights: GpuBuffer,
    pub hc_pre: GpuBuffer,
    pub hc_post: GpuBuffer,
    pub hc_comb: GpuBuffer,
    pub hc_flat_norm: GpuBuffer,
    pub hc_mixes: GpuBuffer,
    pub xin: GpuBuffer,
    pub xn: GpuBuffer,
    pub qa: GpuBuffer,
    pub qr: GpuBuffer,
    pub q: GpuBuffer,
    pub kva: GpuBuffer,
    pub kv_fq: GpuBuffer,
    pub comp_cur_kv: GpuBuffer,
    pub comp_cur_sc: GpuBuffer,
    pub latent: GpuBuffer,
    pub latent_rot: GpuBuffer,
    pub idx_k: GpuBuffer,
    pub idx_q: GpuBuffer,
    pub idx_w: GpuBuffer,
    pub idx_scores: GpuBuffer,
    pub cand_blocks: GpuBuffer,
    pub cached_sel: HashMap<usize, GpuBuffer>,
    pub cached_selm: HashMap<usize, GpuBuffer>,
    pub positions_gpu: GpuBuffer,
    pub cpos_r1_gpu: GpuBuffer,
    pub cpos_r2_gpu: GpuBuffer,
    pub cslot_r1_gpu: GpuBuffer,
    pub cslot_r2_gpu: GpuBuffer,
    pub nvis_r1_gpu: GpuBuffer,
    pub nvis_r2_gpu: GpuBuffer,
    pub is_img_gpu: GpuBuffer,
    pub engram_in_gpu: GpuBuffer,
    pub engram_kv_gpu: GpuBuffer,
    pub attn_o: GpuBuffer,
    pub splitk_scratch: GpuBuffer,
    pub oa: GpuBuffer,
    pub attn_out: GpuBuffer,
    pub router_logits: GpuBuffer,
    pub top_ids: GpuBuffer,
    pub top_weights: GpuBuffer,
    pub ffn_delta: GpuBuffer,
    pub dspark_targets: GpuBuffer,
    pub logits: GpuBuffer,
    pub decode_stamps_gpu: GpuBuffer,
    pub decode_stamps_host: PinnedHostMmap,
    pub q8_1_xn_scratch: GpuBuffer,
    pub q8_1_aux_scratch: GpuBuffer,
    pub dense_splitk_scratch: GpuBuffer,
    pub cap_stream: OwnedCuStream,
    pub layer_graphs: ModelGraphCache<Ds41LayerGraphKey>,
    host_emb_rows: Vec<f32>,
    host_lg_chunk: Vec<f32>,
    pub moe: Ds41MoeRuntimeScratch,
}

impl Ds41ForwardScratch {
    pub fn alloc(
        rt: &Arc<CudaRuntime>,
        meta: &DeepSeek41GgufMeta,
        max_tokens: usize,
        max_blob_bytes: usize,
    ) -> Result<Self, ModelError> {
        let n = max_tokens.max(8);
        let d = meta.hidden_size;
        let hc = meta.hc_count;
        let mix = meta.hc_mix_dim();
        let nh = meta.num_attention_heads;
        let dh = meta.head_dim;
        let rq = meta.q_lora_rank;
        let og = meta.o_groups;
        let ol = meta.o_lora_rank;
        let ih = meta.indexer_heads.max(1);
        let id = meta.indexer_head_dim.max(32);
        let itop = meta.indexer_topk.max(1);
        let cb = meta.candidate_topk_blocks.max(1);
        let ne = meta.num_experts;
        let nu = meta.num_experts_per_tok;
        let ec = meta.engram_cols().max(1);
        let ed = meta.engram_head_dim.max(32);
        let vocab = meta.vocab_size;

        let buf = |bytes: usize| -> Result<GpuBuffer, ModelError> {
            Ok(GpuBuffer::alloc(
                rt,
                align_up(bytes.max(256), TENSOR_ALIGN),
            )?)
        };

        let mut cached_sel = HashMap::new();
        let mut cached_selm = HashMap::new();
        for &src_l in &meta.index_sources {
            cached_sel.insert(src_l, buf(n * itop * 4)?);
            cached_selm.insert(src_l, buf(n * itop * 4)?);
        }

        let splitk_bytes = ds41_csa_splitk_scratch_bytes(8, nh, DS41_DECODE_MAX_SPLITS);
        let moe = Ds41MoeRuntimeScratch::alloc(rt, meta, n, max_blob_bytes)?;
        let input_stage_layout = InputStageLayout::compute(n, hc, d);
        let input_stage_host =
            PinnedHostMmap::alloc_and_register(rt, input_stage_layout.total_bytes, 0)?;
        let input_stage_ev = OwnedCuEvent::new_blocking(rt)?;
        let engram_in_host =
            PinnedHostMmap::alloc_and_register(rt, (n * ec * ed * 4).max(4096), 0)?;
        let engram_upload_ev = OwnedCuEvent::new_blocking(rt)?;
        let stamp_bytes = ds41_decode_stamp_count(meta.num_layers) * 8;
        let decode_stamps_gpu = buf(stamp_bytes)?;
        decode_stamps_gpu.copy_from_slice_sync(0, &vec![0u8; decode_stamps_gpu.len()])?;
        let decode_stamps_host = PinnedHostMmap::alloc_and_register(rt, stamp_bytes.max(4096), 0)?;
        let hc_mean_weights = buf(n * hc * 4)?;
        let hc_mean_vals = vec![1.0f32 / (hc as f32); n * hc];
        let mut hc_mean_raw = vec![0u8; n * hc * 4];
        write_f32_le(&hc_mean_vals, &mut hc_mean_raw);
        hc_mean_weights.copy_from_slice_sync(0, &hc_mean_raw)?;

        let og_max = og.max(1);
        let ogd = (nh * dh) / og_max;
        let q8_xn_bytes = ds41_q8_1_scratch_offsets(8, d.max(ec * ed)).1;
        let aux_max_k = ogd
            .max(rq)
            .max(og_max * ol)
            .max(ec * ed)
            .max(moe.shared_ff)
            .max(dh)
            .max(d);
        let q8_aux_bytes = ds41_q8_1_scratch_offsets(8 * og_max, aux_max_k).1;
        let dense_splitk_bytes = ds41_dense_splitk_scratch_bytes(8, 2048);
        let cap_stream = OwnedCuStream::new_non_blocking(rt)?;

        Ok(Self {
            max_tokens: n,
            input_stage_layout,
            input_stage_host,
            input_stage_ev,
            input_stage_in_flight: false,
            engram_in_host,
            engram_upload_ev,
            engram_upload_in_flight: false,
            x_state: buf(n * hc * d * 4)?,
            h_state: buf(n * hc * d * 4)?,
            pre_state: buf(n * hc * 4)?,
            hc_mean_weights,
            hc_pre: buf(n * hc * 4)?,
            hc_post: buf(n * hc * 4)?,
            hc_comb: buf(n * hc * hc * 4)?,
            hc_flat_norm: buf(n * hc * d * 4)?,
            hc_mixes: buf(n * mix * 4)?,
            xin: buf(n * d * 4)?,
            xn: buf(n * d * 4)?,
            qa: buf(n * rq * 4)?,
            qr: buf(n * rq * 4)?,
            q: buf(n * nh * dh * 4)?,
            kva: buf(n * dh * 4)?,
            kv_fq: buf(n * dh * 4)?,
            comp_cur_kv: buf(n * dh * 4)?,
            comp_cur_sc: buf(n * dh * 4)?,
            latent: buf(n * dh * 4)?,
            latent_rot: buf(n * dh * 4)?,
            idx_k: buf(n * id * 4)?,
            idx_q: buf(n * ih * id * 4)?,
            idx_w: buf(n * ih * 4)?,
            idx_scores: buf(DS41_INDEXER_SCORE_SCRATCH_FLOATS * 4)?,
            cand_blocks: buf(n * cb * 4)?,
            cached_sel,
            cached_selm,
            positions_gpu: buf(n * 4)?,
            cpos_r1_gpu: buf(n * 4)?,
            cpos_r2_gpu: buf(n * 4)?,
            cslot_r1_gpu: buf(n * 4)?,
            cslot_r2_gpu: buf(n * 4)?,
            nvis_r1_gpu: buf(n * 4)?,
            nvis_r2_gpu: buf(n * 4)?,
            is_img_gpu: buf(n)?,
            engram_in_gpu: buf(n * ec * ed * 4)?,
            engram_kv_gpu: buf(n * (hc + 1) * d * 4)?,
            attn_o: buf(n * nh * dh * 4)?,
            splitk_scratch: buf(splitk_bytes)?,
            oa: buf(n * og * ol * 4)?,
            attn_out: buf(n * d * 4)?,
            router_logits: buf(n * ne * 4)?,
            top_ids: buf(n * nu * 4)?,
            top_weights: buf(n * nu * 4)?,
            ffn_delta: buf(n * d * 4)?,
            dspark_targets: buf(n * 3 * d * 4)?,
            logits: buf(DS41_LOGITS_CHUNK_ROWS * vocab * 4)?,
            decode_stamps_gpu,
            decode_stamps_host,
            q8_1_xn_scratch: buf(q8_xn_bytes)?,
            q8_1_aux_scratch: buf(q8_aux_bytes)?,
            dense_splitk_scratch: buf(dense_splitk_bytes)?,
            cap_stream,
            layer_graphs: ModelGraphCache::with_capacity(256),
            host_emb_rows: vec![0.0f32; 8 * d],
            host_lg_chunk: vec![0.0f32; DS41_LOGITS_CHUNK_ROWS * vocab],
            moe,
        })
    }

    pub fn pinned_host_bytes(&self) -> usize {
        self.input_stage_host.len()
            + self.engram_in_host.len()
            + self.decode_stamps_host.len()
            + self.moe.pinned_host_bytes()
    }

    pub fn drain_all_async(&mut self) {
        self.moe.drain_staging();
        if self.input_stage_in_flight {
            let _ = self.input_stage_ev.synchronize();
            self.input_stage_in_flight = false;
        }
        if self.engram_upload_in_flight {
            let _ = self.engram_upload_ev.synchronize();
            self.engram_upload_in_flight = false;
        }
    }

    pub fn vram_bytes(&self) -> usize {
        let sel_b: usize = self.cached_sel.values().map(GpuBuffer::len).sum();
        let selm_b: usize = self.cached_selm.values().map(GpuBuffer::len).sum();
        self.x_state.len()
            + self.h_state.len()
            + self.pre_state.len()
            + self.hc_mean_weights.len()
            + self.hc_pre.len()
            + self.hc_post.len()
            + self.hc_comb.len()
            + self.hc_flat_norm.len()
            + self.hc_mixes.len()
            + self.xin.len()
            + self.xn.len()
            + self.qa.len()
            + self.qr.len()
            + self.q.len()
            + self.kva.len()
            + self.kv_fq.len()
            + self.comp_cur_kv.len()
            + self.comp_cur_sc.len()
            + self.latent.len()
            + self.latent_rot.len()
            + self.idx_k.len()
            + self.idx_q.len()
            + self.idx_w.len()
            + self.idx_scores.len()
            + self.cand_blocks.len()
            + sel_b
            + selm_b
            + self.positions_gpu.len()
            + self.cpos_r1_gpu.len()
            + self.cpos_r2_gpu.len()
            + self.cslot_r1_gpu.len()
            + self.cslot_r2_gpu.len()
            + self.nvis_r1_gpu.len()
            + self.nvis_r2_gpu.len()
            + self.is_img_gpu.len()
            + self.engram_in_gpu.len()
            + self.engram_kv_gpu.len()
            + self.attn_o.len()
            + self.splitk_scratch.len()
            + self.oa.len()
            + self.attn_out.len()
            + self.router_logits.len()
            + self.top_ids.len()
            + self.top_weights.len()
            + self.ffn_delta.len()
            + self.dspark_targets.len()
            + self.logits.len()
            + self.decode_stamps_gpu.len()
            + self.q8_1_xn_scratch.len()
            + self.q8_1_aux_scratch.len()
            + self.dense_splitk_scratch.len()
            + self.moe.vram_bytes()
    }

    pub fn decode_scr_xn(&self) -> Ds41DecodeScratchSlice {
        Ds41DecodeScratchSlice {
            q8_ptr: self.q8_1_xn_scratch.dev_ptr(),
            q8_bytes: self.q8_1_xn_scratch.len(),
            splitk_ptr: self.dense_splitk_scratch.dev_ptr(),
            splitk_bytes: self.dense_splitk_scratch.len(),
        }
    }

    pub fn decode_scr_aux(&self) -> Ds41DecodeScratchSlice {
        Ds41DecodeScratchSlice {
            q8_ptr: self.q8_1_aux_scratch.dev_ptr(),
            q8_bytes: self.q8_1_aux_scratch.len(),
            splitk_ptr: self.dense_splitk_scratch.dev_ptr(),
            splitk_bytes: self.dense_splitk_scratch.len(),
        }
    }

    fn device_ptrs(&self) -> Ds41ForwardDevicePtrs {
        Ds41ForwardDevicePtrs {
            x_state: self.x_state.dev_ptr(),
            h_state: self.h_state.dev_ptr(),
            pre_state: self.pre_state.dev_ptr(),
            hc_mean_weights: self.hc_mean_weights.dev_ptr(),
            hc_pre: self.hc_pre.dev_ptr(),
            hc_post: self.hc_post.dev_ptr(),
            hc_comb: self.hc_comb.dev_ptr(),
            hc_flat_norm: self.hc_flat_norm.dev_ptr(),
            hc_mixes: self.hc_mixes.dev_ptr(),
            xin: self.xin.dev_ptr(),
            xn: self.xn.dev_ptr(),
            qa: self.qa.dev_ptr(),
            qr: self.qr.dev_ptr(),
            q: self.q.dev_ptr(),
            kva: self.kva.dev_ptr(),
            kv_fq: self.kv_fq.dev_ptr(),
            comp_cur_kv: self.comp_cur_kv.dev_ptr(),
            comp_cur_sc: self.comp_cur_sc.dev_ptr(),
            latent: self.latent.dev_ptr(),
            latent_rot: self.latent_rot.dev_ptr(),
            idx_k: self.idx_k.dev_ptr(),
            idx_q: self.idx_q.dev_ptr(),
            idx_w: self.idx_w.dev_ptr(),
            idx_scores: self.idx_scores.dev_ptr(),
            cand_blocks: self.cand_blocks.dev_ptr(),
            positions_gpu: self.positions_gpu.dev_ptr(),
            cpos_r1_gpu: self.cpos_r1_gpu.dev_ptr(),
            cpos_r2_gpu: self.cpos_r2_gpu.dev_ptr(),
            cslot_r1_gpu: self.cslot_r1_gpu.dev_ptr(),
            cslot_r2_gpu: self.cslot_r2_gpu.dev_ptr(),
            nvis_r1_gpu: self.nvis_r1_gpu.dev_ptr(),
            nvis_r2_gpu: self.nvis_r2_gpu.dev_ptr(),
            is_img_gpu: self.is_img_gpu.dev_ptr(),
            engram_in_gpu: self.engram_in_gpu.dev_ptr(),
            engram_kv_gpu: self.engram_kv_gpu.dev_ptr(),
            attn_o: self.attn_o.dev_ptr(),
            splitk_scratch: self.splitk_scratch.dev_ptr(),
            splitk_scratch_len: self.splitk_scratch.len(),
            oa: self.oa.dev_ptr(),
            attn_out: self.attn_out.dev_ptr(),
            router_logits: self.router_logits.dev_ptr(),
            top_ids: self.top_ids.dev_ptr(),
            top_weights: self.top_weights.dev_ptr(),
            ffn_delta: self.ffn_delta.dev_ptr(),
            dspark_targets: self.dspark_targets.dev_ptr(),
            decode_stamps_gpu: self.decode_stamps_gpu.dev_ptr(),
            dscr_xn: self.decode_scr_xn(),
            dscr_aux: self.decode_scr_aux(),
        }
    }
}

impl Drop for Ds41ForwardScratch {
    fn drop(&mut self) {
        self.drain_all_async();
        self.layer_graphs.invalidate_all();
    }
}

pub fn yarn_config_from_meta(meta: &DeepSeek41GgufMeta) -> Ds41YarnConfig {
    Ds41YarnConfig {
        compress_rope_theta: meta.yarn.compress_rope_theta,
        factor: meta.yarn.factor,
        beta_fast: meta.yarn.beta_fast,
        beta_slow: meta.yarn.beta_slow,
        orig_ctx: meta.yarn.original_max_position_embeddings,
        mscale: 1.0,
    }
}

fn write_i32_le(src: &[i32], dst: &mut [u8]) {
    for (i, &v) in src.iter().enumerate() {
        dst[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
    }
}

pub struct PendingEngramLookahead {
    pub slot: usize,
    pub pos0: usize,
    pub count: usize,
    pub batch: DeepSeek41EngramBatch,
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn run_contiguous_forward(
    rt: &Arc<CudaRuntime>,
    ds41: &DeepSeekV4Kernels,
    sm89: &Sm89Kernels,
    gemm: &NvrtcGemmBackend,
    meta: &DeepSeek41GgufMeta,
    dense: &Ds41TrunkDenseGpu,
    token_embd: &HostTokenEmbd,
    token_embd_dtype: Ds41MatrixDType,
    lora: &Ds41GpuLoraSet,
    vram_vmm: &mut BrokeredVmmArena,
    arena: &mut TwoSidedSuperblockArena,
    experts: &mut Ds41HybridExperts,
    kv_mgr: &mut Ds41PagedKvManager,
    mut engram: Option<&mut DeepSeek41EngramReader>,
    mut dspark: Option<&mut Ds41DSparkDrafter>,
    scr: &mut Ds41ForwardScratch,
    seq_slot: usize,
    tokens: &[u32],
    media: &[EncodedMediaSpan],
    is_decode: bool,
    want_all_logits: bool,
    want_last_logits: bool,
    populate_drafter: bool,
    record_timestamps: bool,
    tap: &mut EagerDebugTap,
    cancel: Option<&AtomicBool>,
) -> Result<
    (
        ForwardStepOutput,
        Vec<f32>,
        Vec<CapturedLayerOutput>,
        Ds41DecodeStepMetrics,
    ),
    ModelError,
> {
    if tokens.is_empty() {
        return Err(ModelError::InvalidConfig(
            "run_contiguous_forward requires at least 1 token".into(),
        ));
    }
    kv_mgr.validate_slot(seq_slot)?;
    rt.bind_current_thread()?;

    let h0 = experts.total_hits;
    let m0 = experts.total_misses;
    let base_pos = kv_mgr.slots[seq_slot].seq_len;
    let total_tokens = tokens.len();
    let max_chunk = scr.max_tokens.min(DS41_MAX_PREFILL_CHUNK);

    let mut lookahead: Option<PendingEngramLookahead> = None;
    let mut all_logits = if want_all_logits {
        Vec::with_capacity(total_tokens * meta.vocab_size)
    } else {
        Vec::new()
    };
    let mut captured_layers: Vec<CapturedLayerOutput> = Vec::new();
    let mut last_row_logits = vec![0.0f32; meta.vocab_size];
    let mut step_metrics = Ds41DecodeStepMetrics::default();

    let res: Result<
        (
            ForwardStepOutput,
            Vec<f32>,
            Vec<CapturedLayerOutput>,
            Ds41DecodeStepMetrics,
        ),
        ModelError,
    > = (|| {
        let mut offset = 0usize;
        while offset < total_tokens {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err(ModelError::Cancelled);
            }
            let chunk_len = (total_tokens - offset).min(max_chunk);
            let chunk_tokens = &tokens[offset..offset + chunk_len];
            let pos0 = base_pos + offset;
            let is_last_chunk = offset + chunk_len == total_tokens;

            let next_chunk_spec = if !is_last_chunk {
                let next_off = offset + chunk_len;
                let next_len = (total_tokens - next_off).min(max_chunk);
                Some((
                    pos0 + chunk_len,
                    &tokens[next_off..next_off + next_len],
                    next_off,
                ))
            } else {
                None
            };

            let reclaimed = kv_mgr.ensure_pages_for_range(
                rt,
                vram_vmm,
                arena,
                &mut experts.expert_cache,
                seq_slot,
                pos0,
                chunk_len,
            )?;
            if reclaimed {
                experts.sync_expert_ptrs_to_gpu(rt)?;
            }

            let (chunk_layers, chunk_metrics) = execute_single_chunk(
                rt,
                ds41,
                sm89,
                gemm,
                meta,
                dense,
                token_embd,
                token_embd_dtype,
                lora,
                experts,
                kv_mgr,
                engram.as_deref_mut(),
                dspark.as_deref_mut(),
                scr,
                seq_slot,
                pos0,
                offset,
                chunk_tokens,
                media,
                next_chunk_spec,
                &mut lookahead,
                is_decode,
                want_all_logits,
                is_last_chunk,
                populate_drafter,
                record_timestamps,
                tap,
                cancel,
                &mut all_logits,
                &mut last_row_logits,
            )?;
            step_metrics.hit_exl3_bytes = step_metrics
                .hit_exl3_bytes
                .saturating_add(chunk_metrics.hit_exl3_bytes);
            step_metrics.kv_read_bytes = step_metrics
                .kv_read_bytes
                .saturating_add(chunk_metrics.kv_read_bytes);
            if chunk_metrics.timestamps.is_some() {
                step_metrics.timestamps = chunk_metrics.timestamps;
            }
            if is_last_chunk && total_tokens <= max_chunk {
                captured_layers = chunk_layers;
            }

            kv_mgr.slots[seq_slot].seq_len = pos0 + chunk_len;
            if kv_mgr.slots[seq_slot]
                .seq_len
                .is_multiple_of(crate::deepseek_v4::kv::DS41_PARK_PAGE_TOKENS)
            {
                let dsp_bytes = if let Some(ref d) = dspark {
                    d.export_slot_running_bytes(rt, seq_slot)?
                } else {
                    vec![
                        0u8;
                        crate::deepseek_v4::kv::DS41_DSPARK_STAGES
                            * (crate::deepseek_v4::kv::DS41_DSPARK_SWA_WIN
                                + crate::deepseek_v4::kv::DS41_SWA_SLACK)
                            * (meta.head_dim * 2 + 4)
                            + 3 * meta.hidden_size * 4
                    ]
                };
                kv_mgr.save_page_boundary_checkpoint(rt, seq_slot, engram.as_deref(), dsp_bytes)?;
            }

            offset += chunk_len;
        }

        if let Some(la) = lookahead.take() {
            let _ = la.batch.wait()?;
        }

        let (argmax_token, p_max) = compute_argmax_and_pmax(&last_row_logits, &[]);
        let out = ForwardStepOutput {
            logits_f32: if want_last_logits {
                Some(last_row_logits)
            } else {
                None
            },
            argmax_token,
            p_max,
            expert_hits: experts.total_hits.saturating_sub(h0),
            expert_misses: experts.total_misses.saturating_sub(m0),
        };
        Ok((out, all_logits, captured_layers, step_metrics))
    })();
    if res.is_err() {
        let _ = rt.blocking_sync_copy();
        let _ = rt.blocking_sync_compute();
    }
    scr.drain_all_async();
    if let Some(la) = lookahead.take() {
        let _ = la.batch.wait();
    }
    res
}

#[allow(clippy::too_many_arguments)]
fn record_decode_layer_pre_moe(
    s: CuStream,
    rt: &CudaRuntime,
    ds41: &DeepSeekV4Kernels,
    sm89: &Sm89Kernels,
    gemm: &NvrtcGemmBackend,
    meta: &DeepSeek41GgufMeta,
    ly: &Ds41LayerDenseGpu,
    lora: &Ds41GpuLoraSet,
    experts: &Ds41HybridExperts,
    kv_mgr: &Ds41PagedKvManager,
    ptrs: Ds41ForwardDevicePtrs,
    cached_sel: &HashMap<usize, GpuBuffer>,
    cached_selm: &HashMap<usize, GpuBuffer>,
    l: usize,
    seq_slot: usize,
    n: usize,
    n_pages: usize,
    dspark_targets: Option<[usize; 3]>,
    has_engram: bool,
    ffn_need_q8: bool,
    ts_active: bool,
) -> Result<(), ModelError> {
    let d = meta.hidden_size;
    let hc = meta.hc_count;
    let nh = meta.num_attention_heads;
    let dh = meta.head_dim;
    let rq = meta.q_lora_rank;
    let og = meta.o_groups;
    let ol = meta.o_lora_rank;
    let ogd = (nh * dh) / og;
    let ih = meta.indexer_heads;
    let id = meta.indexer_head_dim;
    let itop = meta.indexer_topk;
    let cb = meta.candidate_topk_blocks;
    let cbs = meta.candidate_block_size;
    let ne = meta.num_experts;
    let nu = meta.num_experts_per_tok;
    let rms_eps = meta.rms_norm_eps as f32;
    let hc_eps = meta.hc_eps as f32;
    let hc_iters = meta.hc_iters as u32;
    let rope_theta = meta.yarn.rope_theta as f32;
    let yarn = yarn_config_from_meta(meta);
    let attn_scale = 1.0f32 / (dh as f32).sqrt();
    let ratio = meta.compress_ratios[l];
    let stamp_base = (l * DS41_STAMPS_PER_LAYER) as u32;

    if ts_active {
        ds41.launch_record_globaltimer_u64(s, ptrs.decode_stamps_gpu, stamp_base)?;
    }

    if let Some(tl) = dspark_targets
        && tl.contains(&l)
    {
        ds41.launch_hc_pre_f32(
            s,
            Ds41HcPreParams {
                x_state: ptrs.x_state,
                hc_pre: ptrs.hc_mean_weights,
                x_collapsed_out: ptrs.xin,
                num_tokens: n as u32,
                hidden_size: d as u32,
                hc_count: hc as u32,
            },
        )?;
        for (slot_i, &target_l) in tl.iter().enumerate() {
            if target_l == l {
                for tok_i in 0..n {
                    let src_row = ptrs.xin + (tok_i * d * 4) as u64;
                    let dst_row = ptrs.dspark_targets + ((tok_i * 3 + slot_i) * d * 4) as u64;
                    rt.copy_dtod_async(dst_row, src_row, d * 4, s)?;
                }
            }
        }
    }

    if has_engram && let (Some(ekv), Some(ewqk)) = (ly.engram_kv, ly.engram_wqk) {
        launch_dense_linear_with_q8_1(
            s,
            ds41,
            sm89,
            gemm,
            false,
            ptrs.engram_in_gpu,
            ekv,
            ptrs.engram_kv_gpu,
            n,
            Some(ptrs.dscr_aux),
            None,
        )?;
        ds41.launch_engram_gate_add_f32(
            s,
            Ds41EngramGateAddParams {
                x_state: ptrs.x_state,
                engram_kv: ptrs.engram_kv_gpu,
                wqk: ewqk.ptr,
                is_img: Some(ptrs.is_img_gpu),
                gates_out: None,
                num_tokens: n as u32,
                hidden_size: d as u32,
                hc_count: hc as u32,
                rms_eps,
            },
        )?;
    }

    ds41.launch_hc_pre_f32(
        s,
        Ds41HcPreParams {
            x_state: ptrs.x_state,
            hc_pre: ptrs.pre_state,
            x_collapsed_out: ptrs.xin,
            num_tokens: n as u32,
            hidden_size: d as u32,
            hc_count: hc as u32,
        },
    )?;
    ds41.launch_rms_norm_f32(
        s,
        Ds41RmsNormParams {
            x: ptrs.x_state,
            weight: None,
            out: ptrs.hc_flat_norm,
            rows: n as u32,
            hidden_size: (hc * d) as u32,
            w_dtype: DType::F32,
            eps: rms_eps,
        },
    )?;
    launch_dense_linear_with_q8_1(
        s,
        ds41,
        sm89,
        gemm,
        false,
        ptrs.hc_flat_norm,
        ly.hc_attn_fn,
        ptrs.hc_mixes,
        n,
        Some(ptrs.dscr_aux),
        None,
    )?;
    ds41.launch_hc_mix_sinkhorn_f32(
        s,
        Ds41HcMixSinkhornParams {
            mixes: ptrs.hc_mixes,
            hc_scale: ly.hc_attn_scale.ptr,
            hc_base: ly.hc_attn_base.ptr,
            x_state: None,
            pre_override: None,
            sublayer_out: None,
            hc_pre_out: Some(ptrs.hc_pre),
            hc_post_out: Some(ptrs.hc_post),
            hc_comb_out: Some(ptrs.hc_comb),
            x_collapsed_out: None,
            x_state_out: None,
            num_tokens: n as u32,
            hidden_size: d as u32,
            hc_iters,
            hc_eps,
        },
    )?;

    ds41.launch_rms_norm_f32(
        s,
        Ds41RmsNormParams {
            x: ptrs.xin,
            weight: Some(ly.attn_norm.ptr),
            out: ptrs.xn,
            rows: n as u32,
            hidden_size: d as u32,
            w_dtype: DType::F32,
            eps: rms_eps,
        },
    )?;
    if ts_active {
        ds41.launch_record_globaltimer_u64(s, ptrs.decode_stamps_gpu, stamp_base + 1)?;
    }

    let is_q_quant =
        |m: Ds41GpuMatrix| matches!(m.dtype, Ds41MatrixDType::Q6K | Ds41MatrixDType::Q8_0);
    let attn_xn_need_q8 = (is_q_quant(ly.attn_q_a)
        || is_q_quant(ly.attn_kv)
        || ly.comp_kv.is_some_and(is_q_quant)
        || ly.comp_gate.is_some_and(is_q_quant)
        || ly.idx_proj.is_some_and(is_q_quant))
        && d.is_multiple_of(32)
        && ds41_q8_1_scratch_offsets(n, d).1 <= ptrs.dscr_xn.q8_bytes;
    if attn_xn_need_q8 {
        quantize_decode_x_q8_1(s, ds41, ptrs.xn, n, d, false, ptrs.dscr_xn)?;
    }

    launch_dense_linear_with_q8_1(
        s,
        ds41,
        sm89,
        gemm,
        attn_xn_need_q8,
        ptrs.xn,
        ly.attn_q_a,
        ptrs.qa,
        n,
        Some(ptrs.dscr_xn),
        None,
    )?;
    apply_lora_if_present(
        s,
        ds41,
        lora,
        l,
        DenseLoraTarget::AttnQA,
        ptrs.xn,
        ptrs.qa,
        n,
    )?;
    ds41.launch_rms_norm_f32(
        s,
        Ds41RmsNormParams {
            x: ptrs.qa,
            weight: Some(ly.attn_q_a_norm.ptr),
            out: ptrs.qr,
            rows: n as u32,
            hidden_size: rq as u32,
            w_dtype: DType::F32,
            eps: rms_eps,
        },
    )?;
    launch_dense_linear_with_q8_1(
        s,
        ds41,
        sm89,
        gemm,
        false,
        ptrs.qr,
        ly.attn_q_b,
        ptrs.q,
        n,
        Some(ptrs.dscr_aux),
        None,
    )?;
    apply_lora_if_present(
        s,
        ds41,
        lora,
        l,
        DenseLoraTarget::AttnQB,
        ptrs.qr,
        ptrs.q,
        n,
    )?;
    ds41.launch_rope_tail64_normal_f32(
        s,
        Ds41RopeTail64Params {
            src: ptrs.q,
            dst: ptrs.q,
            positions: Some(ptrs.positions_gpu),
            num_tokens: n as u32,
            num_heads: nh as u32,
            head_dim: dh as u32,
            pos_offset: 0,
            ratio: ratio as u32,
            inverse: false,
            rope_theta,
            yarn,
        },
    )?;

    launch_dense_linear_with_q8_1(
        s,
        ds41,
        sm89,
        gemm,
        attn_xn_need_q8,
        ptrs.xn,
        ly.attn_kv,
        ptrs.kva,
        n,
        Some(ptrs.dscr_xn),
        None,
    )?;
    apply_lora_if_present(
        s,
        ds41,
        lora,
        l,
        DenseLoraTarget::AttnKv,
        ptrs.xn,
        ptrs.kva,
        n,
    )?;
    ds41.launch_rms_norm_f32(
        s,
        Ds41RmsNormParams {
            x: ptrs.kva,
            weight: Some(ly.attn_kv_a_norm.ptr),
            out: ptrs.kva,
            rows: n as u32,
            hidden_size: dh as u32,
            w_dtype: DType::F32,
            eps: rms_eps,
        },
    )?;
    ds41.launch_rope_tail64_normal_f32(
        s,
        Ds41RopeTail64Params {
            src: ptrs.kva,
            dst: ptrs.kva,
            positions: Some(ptrs.positions_gpu),
            num_tokens: n as u32,
            num_heads: 1,
            head_dim: dh as u32,
            pos_offset: 0,
            ratio: ratio as u32,
            inverse: false,
            rope_theta,
            yarn,
        },
    )?;

    let (swa_ring_ptr, swa_pos_ptr) = kv_mgr.layer_swa_ptrs(seq_slot, l);
    ds41.launch_swa_ring_write_bf16(
        s,
        Ds41SwaRingWriteBf16Params {
            kv_in: ptrs.kva,
            positions: Some(ptrs.positions_gpu),
            swa_ring: swa_ring_ptr,
            swa_ring_pos: Some(swa_pos_ptr),
            kv_fq_out: Some(ptrs.kv_fq),
            num_tokens: n as u32,
            d_head: dh as u32,
            raw_cap: kv_mgr.raw_cap as u32,
            pos_offset: 0,
            apply_fp8_fake_quant: true,
        },
    )?;

    if meta.is_kv_source(l) && ratio > 0 {
        let src_idx = kv_mgr.layer_to_source_idx[l].ok_or_else(|| {
            ModelError::InvalidConfig(format!("missing KV source spec for layer {l}"))
        })?;
        let src_spec = kv_mgr.sources[src_idx];
        let ckv_w = ly.comp_kv.ok_or_else(|| {
            ModelError::MissingTensor(format!("blk.{l}.attn_compressor_kv.weight"))
        })?;
        let cnorm_w = ly.comp_norm.ok_or_else(|| {
            ModelError::MissingTensor(format!("blk.{l}.attn_compressor_norm.weight"))
        })?;
        let ik_w = ly
            .idx_k
            .ok_or_else(|| ModelError::MissingTensor(format!("blk.{l}.indexer.attn_k.weight")))?;
        let ikn_w = ly
            .idx_k_norm
            .ok_or_else(|| ModelError::MissingTensor(format!("blk.{l}.indexer.k_norm.weight")))?;

        if ratio == 2 {
            let cgate_w = ly.comp_gate.ok_or_else(|| {
                ModelError::MissingTensor(format!("blk.{l}.attn_compressor_gate.weight"))
            })?;
            let r2_idx = src_spec.ratio2_idx.expect("ratio2_idx set for ratio==2");
            launch_dense_linear_with_q8_1(
                s,
                ds41,
                sm89,
                gemm,
                attn_xn_need_q8,
                ptrs.xn,
                ckv_w,
                ptrs.comp_cur_kv,
                n,
                Some(ptrs.dscr_xn),
                None,
            )?;
            launch_dense_linear_with_q8_1(
                s,
                ds41,
                sm89,
                gemm,
                attn_xn_need_q8,
                ptrs.xn,
                cgate_w,
                ptrs.comp_cur_sc,
                n,
                Some(ptrs.dscr_xn),
                None,
            )?;
            let (st_kv_ptr, st_sc_ptr) = kv_mgr.ratio2_state_ptrs(seq_slot, r2_idx);
            let (hist_kv_ptr, hist_sc_ptr) = kv_mgr.ratio2_hist_ptrs(seq_slot, r2_idx);
            ds41.launch_kv_compress_pool2_with_hist_f32(
                s,
                Ds41KvCompressPool2WithHistParams {
                    st_kv: st_kv_ptr,
                    st_sc: st_sc_ptr,
                    cur_kv: ptrs.comp_cur_kv,
                    cur_sc: ptrs.comp_cur_sc,
                    latent_out: ptrs.latent,
                    positions_ptr: Some(ptrs.positions_gpu),
                    hist_kv: Some(hist_kv_ptr),
                    hist_sc: Some(hist_sc_ptr),
                    num_tokens: n as u32,
                    d_head: dh as u32,
                    pos0: 0,
                    hist_cap: DS41_SWA_SLACK as u32,
                },
            )?;
        } else {
            launch_dense_linear_with_q8_1(
                s,
                ds41,
                sm89,
                gemm,
                attn_xn_need_q8,
                ptrs.xn,
                ckv_w,
                ptrs.latent,
                n,
                Some(ptrs.dscr_xn),
                None,
            )?;
        }

        ds41.launch_rms_norm_f32(
            s,
            Ds41RmsNormParams {
                x: ptrs.latent,
                weight: Some(cnorm_w.ptr),
                out: ptrs.latent,
                rows: n as u32,
                hidden_size: dh as u32,
                w_dtype: DType::F32,
                eps: rms_eps,
            },
        )?;

        let cpos_ptr = if ratio == 2 {
            ptrs.cpos_r2_gpu
        } else {
            ptrs.cpos_r1_gpu
        };
        let cslot_ptr = if ratio == 2 {
            ptrs.cslot_r2_gpu
        } else {
            ptrs.cslot_r1_gpu
        };
        let (comp_bt_ptr, idxk_bt_ptr) = kv_mgr.source_block_tables(seq_slot, src_idx);

        launch_dense_linear_with_q8_1(
            s,
            ds41,
            sm89,
            gemm,
            false,
            ptrs.latent,
            ik_w,
            ptrs.idx_k,
            n,
            Some(ptrs.dscr_aux),
            None,
        )?;
        ds41.launch_rms_norm_f32(
            s,
            Ds41RmsNormParams {
                x: ptrs.idx_k,
                weight: Some(ikn_w.ptr),
                out: ptrs.idx_k,
                rows: n as u32,
                hidden_size: id as u32,
                w_dtype: DType::F32,
                eps: rms_eps,
            },
        )?;
        ds41.launch_rope_tail64_normal_f32(
            s,
            Ds41RopeTail64Params {
                src: ptrs.idx_k,
                dst: ptrs.idx_k,
                positions: Some(cpos_ptr),
                num_tokens: n as u32,
                num_heads: 1,
                head_dim: id as u32,
                pos_offset: 0,
                ratio: ratio as u32,
                inverse: false,
                rope_theta,
                yarn,
            },
        )?;
        ds41.launch_idxk_pack_mxfp4_scatter(
            s,
            Ds41KvPackScatterParams {
                src: ptrs.idx_k,
                dst_cache: kv_mgr.arena_base_ptr,
                block_table: Some(idxk_bt_ptr),
                cslots: Some(cslot_ptr),
                num_tokens: n as u32,
                row_dim: id as u32,
                page_size: src_spec.rows_per_page as u32,
                slot_offset: 0,
            },
        )?;

        ds41.launch_rope_tail64_normal_f32(
            s,
            Ds41RopeTail64Params {
                src: ptrs.latent,
                dst: ptrs.latent_rot,
                positions: Some(cpos_ptr),
                num_tokens: n as u32,
                num_heads: 1,
                head_dim: dh as u32,
                pos_offset: 0,
                ratio: ratio as u32,
                inverse: false,
                rope_theta,
                yarn,
            },
        )?;
        ds41.launch_kv_pack_nvfp4_scatter(
            s,
            Ds41KvPackScatterParams {
                src: ptrs.latent_rot,
                dst_cache: kv_mgr.arena_base_ptr,
                block_table: Some(comp_bt_ptr),
                cslots: Some(cslot_ptr),
                num_tokens: n as u32,
                row_dim: dh as u32,
                page_size: src_spec.rows_per_page as u32,
                slot_offset: 0,
            },
        )?;
    }

    let gcap = if ratio > 0 && n_pages > 0 {
        let src_idx = kv_mgr.layer_to_source_idx[l]
            .ok_or_else(|| ModelError::InvalidConfig(format!("missing KV source for layer {l}")))?;
        n_pages * kv_mgr.sources[src_idx].rows_per_page
    } else {
        0
    };
    let nvis_ptr = if ratio == 2 {
        ptrs.nvis_r2_gpu
    } else {
        ptrs.nvis_r1_gpu
    };

    if ratio > 0 && gcap > 0 && meta.is_index_source(l) {
        let src_idx = kv_mgr.layer_to_source_idx[l].ok_or_else(|| {
            ModelError::InvalidConfig(format!("missing KV source for index layer {l}"))
        })?;
        let src_spec = kv_mgr.sources[src_idx];
        let (_, idxk_bt_ptr) = kv_mgr.source_block_tables(seq_slot, src_idx);
        let iqb_w = ly
            .idx_q_b
            .ok_or_else(|| ModelError::MissingTensor(format!("blk.{l}.indexer.attn_q_b.weight")))?;
        let ip_w = ly
            .idx_proj
            .ok_or_else(|| ModelError::MissingTensor(format!("blk.{l}.indexer.proj.weight")))?;

        launch_dense_linear_with_q8_1(
            s,
            ds41,
            sm89,
            gemm,
            false,
            ptrs.qr,
            iqb_w,
            ptrs.idx_q,
            n,
            Some(ptrs.dscr_aux),
            None,
        )?;
        apply_lora_if_present(
            s,
            ds41,
            lora,
            l,
            DenseLoraTarget::IdxQ,
            ptrs.qr,
            ptrs.idx_q,
            n,
        )?;
        ds41.launch_rope_tail64_normal_f32(
            s,
            Ds41RopeTail64Params {
                src: ptrs.idx_q,
                dst: ptrs.idx_q,
                positions: Some(ptrs.positions_gpu),
                num_tokens: n as u32,
                num_heads: ih as u32,
                head_dim: id as u32,
                pos_offset: 0,
                ratio: ratio as u32,
                inverse: false,
                rope_theta,
                yarn,
            },
        )?;
        ds41.launch_fake_quant_fp4_pow2_32_f32(
            s,
            Ds41FakeQuantFp4Params {
                src: ptrs.idx_q,
                dst: ptrs.idx_q,
                n: (n * ih * id) as u32,
            },
        )?;

        launch_dense_linear_with_q8_1(
            s,
            ds41,
            sm89,
            gemm,
            attn_xn_need_q8,
            ptrs.xn,
            ip_w,
            ptrs.idx_w,
            n,
            Some(ptrs.dscr_xn),
            None,
        )?;
        apply_lora_if_present(
            s,
            ds41,
            lora,
            l,
            DenseLoraTarget::IdxKw,
            ptrs.xn,
            ptrs.idx_w,
            n,
        )?;

        let weight_scale = 1.0f32 / ((id * ih) as f32).sqrt();
        let top_k_pick = gcap.min(itop);
        let is_cand_src = meta.candidate_source_layer == Some(l) && cb > 0 && cbs > 0;
        let uses_cand = meta.candidate_source_layer.is_some_and(|cl| {
            l > cl
                && cb > 0
                && cbs > 0
                && meta.compress_ratios.get(cl).copied().unwrap_or(0) == ratio
        });
        let ncb = if cb > 0 && cbs > 0 {
            cb.min(gcap.div_ceil(cbs))
        } else {
            0
        };

        let sel_ptr = cached_sel[&l].dev_ptr();
        let selm_ptr = cached_selm[&l].dev_ptr();
        let q_tile_cap = (DS41_INDEXER_SCORE_SCRATCH_FLOATS / gcap.max(1))
            .max(1)
            .min(n);

        let mut q0 = 0usize;
        while q0 < n {
            let qc = (n - q0).min(q_tile_cap);
            let cand_in = if uses_cand && ncb > 0 {
                Some(ptrs.cand_blocks + (q0 * ncb * 4) as u64)
            } else {
                None
            };
            ds41.launch_lightning_indexer_scores_mxfp4(
                s,
                Ds41LightningIndexerScoresParams {
                    iq: ptrs.idx_q + (q0 * ih * id * 4) as u64,
                    iw: ptrs.idx_w + (q0 * ih * 4) as u64,
                    idxk_cache: kv_mgr.arena_base_ptr,
                    block_table: Some(idxk_bt_ptr),
                    nvis: Some(nvis_ptr + (q0 * 4) as u64),
                    cand_blocks: cand_in,
                    scores_out: ptrs.idx_scores,
                    q_count: qc as u32,
                    gcap: gcap as u32,
                    n_heads: ih as u32,
                    id_dim: id as u32,
                    page_size: src_spec.rows_per_page as u32,
                    cand_k: if cand_in.is_some() { ncb as u32 } else { 0 },
                    cand_block_size: if cand_in.is_some() { cbs as u32 } else { 0 },
                    weight_scale,
                },
            )?;
            if is_cand_src && ncb > 0 {
                ds41.launch_cand_block_select(
                    s,
                    Ds41CandBlockSelectParams {
                        scores: ptrs.idx_scores,
                        nvis: Some(nvis_ptr + (q0 * 4) as u64),
                        cand_blocks_out: ptrs.cand_blocks + (q0 * ncb * 4) as u64,
                        q_count: qc as u32,
                        gcap: gcap as u32,
                        cbs: cbs as u32,
                        cb: cb as u32,
                        sort_ascending: true,
                    },
                )?;
            }
            ds41.launch_indexer_topk_sorted(
                s,
                Ds41IndexerTopkSortedParams {
                    scores: ptrs.idx_scores,
                    nvis: Some(nvis_ptr + (q0 * 4) as u64),
                    sel_out: sel_ptr + (q0 * top_k_pick * 4) as u64,
                    selm_out: Some(selm_ptr + (q0 * top_k_pick * 4) as u64),
                    q_count: qc as u32,
                    gcap: gcap as u32,
                    top_k: top_k_pick as u32,
                },
            )?;
            q0 += qc;
        }
    }

    let (
        comp_kv_ptr,
        comp_bt_opt,
        comp_idx_opt,
        comp_mask_opt,
        comp_nvis_opt,
        comp_page_sz,
        comp_topk,
    ) = if ratio > 0 && gcap > 0 {
        let src_idx = kv_mgr.layer_to_source_idx[l]
            .ok_or_else(|| ModelError::InvalidConfig(format!("missing KV source for layer {l}")))?;
        let src_spec = kv_mgr.sources[src_idx];
        let (comp_bt_ptr, _) = kv_mgr.source_block_tables(seq_slot, src_idx);
        let idx_src_l = meta.index_source_for_layer(l).ok_or_else(|| {
            ModelError::InvalidConfig(format!("missing index source for layer {l}"))
        })?;
        let top_k_pick = gcap.min(itop);
        (
            Some(kv_mgr.arena_base_ptr),
            Some(comp_bt_ptr),
            Some(cached_sel[&idx_src_l].dev_ptr()),
            Some(cached_selm[&idx_src_l].dev_ptr()),
            Some(nvis_ptr),
            src_spec.rows_per_page as u32,
            top_k_pick as u32,
        )
    } else {
        (None, None, None, None, None, 0u32, 0u32)
    };

    let total_kv_est = kv_mgr.sliding_window + comp_topk as usize;
    let num_splits = choose_decode_csa_splits(n, total_kv_est);

    ds41.launch_csa_flash_attn_d512_mixed(
        s,
        Ds41CsaFlashAttnD512MixedParams {
            q: ptrs.q,
            q_positions: Some(ptrs.positions_gpu),
            swa_ring_bf16: Some(swa_ring_ptr),
            swa_ring_pos: Some(swa_pos_ptr),
            cur_kv_f32: Some(ptrs.kv_fq),
            comp_kv_nvfp4: comp_kv_ptr,
            block_table: comp_bt_opt,
            comp_indices: comp_idx_opt,
            comp_mask: comp_mask_opt,
            comp_nvis: comp_nvis_opt,
            attn_sinks: ly.attn_sinks.map(|v| v.ptr),
            splitk_scratch: (num_splits > 1).then_some(ptrs.splitk_scratch),
            splitk_scratch_bytes: if num_splits > 1 {
                ptrs.splitk_scratch_len
            } else {
                0
            },
            out: ptrs.attn_o,
            q_len: n as u32,
            n_head: nh as u32,
            raw_cap: kv_mgr.raw_cap as u32,
            swa_window: kv_mgr.sliding_window as u32,
            page_size: comp_page_sz,
            comp_cap: gcap as u32,
            comp_topk,
            num_splits,
            pos_offset: 0,
            cur_kv_pos0: DS41_CUR_KV_POS0_FROM_QPOS,
            scale: attn_scale,
            apply_inv_rope: true,
            bidir_block: false,
            ratio: ratio as u32,
            rope_theta,
            yarn,
        },
    )?;

    launch_grouped_wo_a_decode(
        s,
        ds41,
        ptrs.attn_o,
        ly.attn_wo_a.ptr,
        ly.attn_wo_a_format,
        ptrs.oa,
        n,
        og,
        ogd,
        ol,
        meta.attn_o_fp8,
        Some(ptrs.dscr_aux),
    )?;
    launch_dense_linear_with_q8_1(
        s,
        ds41,
        sm89,
        gemm,
        false,
        ptrs.oa,
        ly.attn_output_b,
        ptrs.attn_out,
        n,
        Some(ptrs.dscr_aux),
        None,
    )?;
    apply_lora_if_present(
        s,
        ds41,
        lora,
        l,
        DenseLoraTarget::AttnOutB,
        ptrs.oa,
        ptrs.attn_out,
        n,
    )?;

    ds41.launch_hc_post_f32(
        s,
        Ds41HcPostParams {
            delta: ptrs.attn_out,
            x_state: ptrs.x_state,
            hc_post: ptrs.hc_post,
            hc_comb: ptrs.hc_comb,
            x_out: ptrs.h_state,
            num_tokens: n as u32,
            hidden_size: d as u32,
            hc_count: hc as u32,
        },
    )?;
    if ts_active {
        ds41.launch_record_globaltimer_u64(s, ptrs.decode_stamps_gpu, stamp_base + 2)?;
    }

    ds41.launch_hc_pre_f32(
        s,
        Ds41HcPreParams {
            x_state: ptrs.h_state,
            hc_pre: ptrs.hc_pre,
            x_collapsed_out: ptrs.xin,
            num_tokens: n as u32,
            hidden_size: d as u32,
            hc_count: hc as u32,
        },
    )?;
    ds41.launch_rms_norm_f32(
        s,
        Ds41RmsNormParams {
            x: ptrs.h_state,
            weight: None,
            out: ptrs.hc_flat_norm,
            rows: n as u32,
            hidden_size: (hc * d) as u32,
            w_dtype: DType::F32,
            eps: rms_eps,
        },
    )?;
    launch_dense_linear_with_q8_1(
        s,
        ds41,
        sm89,
        gemm,
        false,
        ptrs.hc_flat_norm,
        ly.hc_ffn_fn,
        ptrs.hc_mixes,
        n,
        Some(ptrs.dscr_aux),
        None,
    )?;
    ds41.launch_hc_mix_sinkhorn_f32(
        s,
        Ds41HcMixSinkhornParams {
            mixes: ptrs.hc_mixes,
            hc_scale: ly.hc_ffn_scale.ptr,
            hc_base: ly.hc_ffn_base.ptr,
            x_state: None,
            pre_override: None,
            sublayer_out: None,
            hc_pre_out: Some(ptrs.pre_state),
            hc_post_out: Some(ptrs.hc_post),
            hc_comb_out: Some(ptrs.hc_comb),
            x_collapsed_out: None,
            x_state_out: None,
            num_tokens: n as u32,
            hidden_size: d as u32,
            hc_iters,
            hc_eps,
        },
    )?;

    ds41.launch_rms_norm_f32(
        s,
        Ds41RmsNormParams {
            x: ptrs.xin,
            weight: Some(ly.ffn_norm.ptr),
            out: ptrs.xn,
            rows: n as u32,
            hidden_size: d as u32,
            w_dtype: DType::F32,
            eps: rms_eps,
        },
    )?;
    if ts_active {
        ds41.launch_record_globaltimer_u64(s, ptrs.decode_stamps_gpu, stamp_base + 3)?;
    }

    if ffn_need_q8 {
        quantize_decode_x_q8_1(s, ds41, ptrs.xn, n, d, false, ptrs.dscr_xn)?;
    }

    launch_dense_linear_with_q8_1(
        s,
        ds41,
        sm89,
        gemm,
        ffn_need_q8,
        ptrs.xn,
        ly.ffn_gate_inp,
        ptrs.router_logits,
        n,
        Some(ptrs.dscr_xn),
        None,
    )?;
    ds41.launch_router_sqrt_softplus_topk_f32(
        s,
        Ds41RouterTopkParams {
            logits: ptrs.router_logits,
            bias: ly.exp_probs_b.map(|v| v.ptr),
            vl_bias: ly.exp_probs_b_vl.map(|v| v.ptr),
            is_img: None,
            route_bias: experts
                .route_bias_gpu
                .as_ref()
                .map(|b| b.dev_ptr() + (l * ne * 4) as u64),
            top_ids: ptrs.top_ids,
            top_weights: Some(ptrs.top_weights),
            num_tokens: n as u32,
            num_experts: ne as u32,
            top_k: nu as u32,
            norm_topk: meta.norm_topk_prob,
            weights_scale: meta.weights_scale as f32,
        },
    )?;
    if ts_active {
        ds41.launch_record_globaltimer_u64(s, ptrs.decode_stamps_gpu, stamp_base + 4)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn execute_single_chunk(
    rt: &Arc<CudaRuntime>,
    ds41: &DeepSeekV4Kernels,
    sm89: &Sm89Kernels,
    gemm: &NvrtcGemmBackend,
    meta: &DeepSeek41GgufMeta,
    dense: &Ds41TrunkDenseGpu,
    token_embd: &HostTokenEmbd,
    token_embd_dtype: Ds41MatrixDType,
    lora: &Ds41GpuLoraSet,
    experts: &mut Ds41HybridExperts,
    kv_mgr: &mut Ds41PagedKvManager,
    mut engram: Option<&mut DeepSeek41EngramReader>,
    dspark: Option<&mut Ds41DSparkDrafter>,
    scr: &mut Ds41ForwardScratch,
    seq_slot: usize,
    pos0: usize,
    chunk_token_offset: usize,
    tokens: &[u32],
    media: &[EncodedMediaSpan],
    next_chunk_spec: Option<(usize, &[u32], usize)>,
    lookahead: &mut Option<PendingEngramLookahead>,
    is_decode: bool,
    want_all_logits: bool,
    is_last_chunk: bool,
    populate_drafter: bool,
    record_timestamps: bool,
    tap: &mut EagerDebugTap,
    cancel: Option<&AtomicBool>,
    all_logits: &mut Vec<f32>,
    last_row_logits: &mut [f32],
) -> Result<(Vec<CapturedLayerOutput>, Ds41DecodeStepMetrics), ModelError> {
    let n = tokens.len();
    let d = meta.hidden_size;
    let hc = meta.hc_count;
    let nh = meta.num_attention_heads;
    let dh = meta.head_dim;
    let rq = meta.q_lora_rank;
    let og = meta.o_groups;
    let ol = meta.o_lora_rank;
    let ogd = (nh * dh) / og;
    let ih = meta.indexer_heads;
    let id = meta.indexer_head_dim;
    let itop = meta.indexer_topk;
    let cb = meta.candidate_topk_blocks;
    let cbs = meta.candidate_block_size;
    let ne = meta.num_experts;
    let nu = meta.num_experts_per_tok;
    let rms_eps = meta.rms_norm_eps as f32;
    let hc_eps = meta.hc_eps as f32;
    let hc_iters = meta.hc_iters as u32;
    let rope_theta = meta.yarn.rope_theta as f32;
    let yarn = yarn_config_from_meta(meta);
    let attn_scale = 1.0f32 / (dh as f32).sqrt();

    let s = rt.compute_stream;
    let il = scr.input_stage_layout;
    let x_bytes = n * hc * d * 4;
    let pre_bytes = n * hc * 4;
    let i32_bytes = n * 4;

    if scr.input_stage_in_flight {
        if !scr.input_stage_ev.query_ready()? {
            scr.input_stage_ev.synchronize()?;
        }
        scr.input_stage_in_flight = false;
    }

    if scr.host_emb_rows.len() < n * d {
        scr.host_emb_rows.resize(n * d, 0.0);
    }
    decode_ds41_token_embd_rows(
        token_embd,
        token_embd_dtype,
        d,
        tokens,
        &mut scr.host_emb_rows[..n * d],
    )?;
    let mut is_img_local = [0u8; 8];
    let mut is_img_vec = Vec::new();
    let is_img: &mut [u8] = if n <= 8 {
        is_img_local[..n].fill(0);
        &mut is_img_local[..n]
    } else {
        is_img_vec.resize(n, 0);
        &mut is_img_vec[..n]
    };
    for span in media {
        if span.media.hidden_size != d {
            return Err(ModelError::ShapeMismatch(format!(
                "EncodedMedia hidden_size {} != model hidden_size {d}",
                span.media.hidden_size
            )));
        }
        let span_len = span.token_end.saturating_sub(span.token_start);
        if span_len != span.media.token_count {
            return Err(ModelError::ShapeMismatch(format!(
                "EncodedMediaSpan range {}..{} != media.token_count {}",
                span.token_start, span.token_end, span.media.token_count
            )));
        }
        for (t, img_flag) in is_img.iter_mut().enumerate().take(n) {
            let prompt_idx = chunk_token_offset + t;
            if prompt_idx >= span.token_start && prompt_idx < span.token_end {
                let m_row = prompt_idx - span.token_start;
                scr.host_emb_rows[t * d..(t + 1) * d]
                    .copy_from_slice(&span.media.embeddings_f32[m_row * d..(m_row + 1) * d]);
                *img_flag = 1;
            }
        }
    }
    let any_img = is_img.iter().any(|&v| v != 0);
    if any_img && dense.layers.iter().any(|ly| ly.exp_probs_b_vl.is_none()) {
        return Err(ModelError::MissingTensor(
            "vision input requires exp_probs_b_vl.bias in every layer".into(),
        ));
    }

    {
        let emb_rows = &scr.host_emb_rows[..n * d];
        let st = scr.input_stage_host.as_bytes_mut();
        for t in 0..n {
            let er = &emb_rows[t * d..(t + 1) * d];
            for s_idx in 0..hc {
                let dst_off = il.x_off + (t * hc + s_idx) * d * 4;
                write_f32_le(er, &mut st[dst_off..dst_off + d * 4]);
            }
            let pre_t_off = il.pre_off + t * hc * 4;
            st[pre_t_off..pre_t_off + hc * 4].fill(0);
            st[pre_t_off..pre_t_off + 4].copy_from_slice(&1.0f32.to_le_bytes());

            let p = pos0 + t;
            let p_i32 = p as i32;
            let cp2 = ((p / 2) * 2) as i32;
            let cs2 = if (p + 1).is_multiple_of(2) {
                (p / 2) as i32
            } else {
                -1
            };
            let nv1 = (p + 1) as i32;
            let nv2 = p.div_ceil(2) as i32;
            st[il.pos_off + t * 4..il.pos_off + (t + 1) * 4].copy_from_slice(&p_i32.to_le_bytes());
            st[il.cp1_off + t * 4..il.cp1_off + (t + 1) * 4].copy_from_slice(&p_i32.to_le_bytes());
            st[il.cp2_off + t * 4..il.cp2_off + (t + 1) * 4].copy_from_slice(&cp2.to_le_bytes());
            st[il.cs1_off + t * 4..il.cs1_off + (t + 1) * 4].copy_from_slice(&p_i32.to_le_bytes());
            st[il.cs2_off + t * 4..il.cs2_off + (t + 1) * 4].copy_from_slice(&cs2.to_le_bytes());
            st[il.nv1_off + t * 4..il.nv1_off + (t + 1) * 4].copy_from_slice(&nv1.to_le_bytes());
            st[il.nv2_off + t * 4..il.nv2_off + (t + 1) * 4].copy_from_slice(&nv2.to_le_bytes());
        }
        st[il.is_img_off..il.is_img_off + n].copy_from_slice(is_img);
    }

    rt.copy_htod_pinned_async(
        scr.x_state.dev_ptr(),
        &scr.input_stage_host,
        il.x_off,
        x_bytes,
        s,
    )?;
    rt.copy_htod_pinned_async(
        scr.pre_state.dev_ptr(),
        &scr.input_stage_host,
        il.pre_off,
        pre_bytes,
        s,
    )?;
    rt.copy_htod_pinned_async(
        scr.positions_gpu.dev_ptr(),
        &scr.input_stage_host,
        il.pos_off,
        i32_bytes,
        s,
    )?;
    rt.copy_htod_pinned_async(
        scr.cpos_r1_gpu.dev_ptr(),
        &scr.input_stage_host,
        il.cp1_off,
        i32_bytes,
        s,
    )?;
    rt.copy_htod_pinned_async(
        scr.cpos_r2_gpu.dev_ptr(),
        &scr.input_stage_host,
        il.cp2_off,
        i32_bytes,
        s,
    )?;
    rt.copy_htod_pinned_async(
        scr.cslot_r1_gpu.dev_ptr(),
        &scr.input_stage_host,
        il.cs1_off,
        i32_bytes,
        s,
    )?;
    rt.copy_htod_pinned_async(
        scr.cslot_r2_gpu.dev_ptr(),
        &scr.input_stage_host,
        il.cs2_off,
        i32_bytes,
        s,
    )?;
    rt.copy_htod_pinned_async(
        scr.nvis_r1_gpu.dev_ptr(),
        &scr.input_stage_host,
        il.nv1_off,
        i32_bytes,
        s,
    )?;
    rt.copy_htod_pinned_async(
        scr.nvis_r2_gpu.dev_ptr(),
        &scr.input_stage_host,
        il.nv2_off,
        i32_bytes,
        s,
    )?;
    rt.copy_htod_pinned_async(
        scr.is_img_gpu.dev_ptr(),
        &scr.input_stage_host,
        il.is_img_off,
        n,
        s,
    )?;
    scr.input_stage_ev.record(s)?;
    scr.input_stage_in_flight = true;

    let mut cur_engram_batch: Option<DeepSeek41EngramBatch> = None;
    let mut engram_rows_host: Option<Vec<Vec<f32>>> = None;
    if let Some(eng) = engram.as_deref_mut() {
        let mut adopted = false;
        if let Some(la) = lookahead.take() {
            if la.slot == seq_slot && la.pos0 == pos0 && la.count == n {
                cur_engram_batch = Some(la.batch);
                adopted = true;
            } else {
                let _ = la.batch.wait()?;
            }
        }
        eng.select_history(seq_slot);
        for (t, &tok) in tokens.iter().enumerate() {
            if is_img[t] != 0 {
                eng.set_dead_in(seq_slot, pos0 + t);
            } else {
                eng.set_token_in(seq_slot, pos0 + t, tok)?;
            }
        }
        if !adopted {
            cur_engram_batch = Some(eng.start_batch(pos0, n)?);
        }
    }

    let last_engram_layer = meta.engram_layers.iter().copied().max();
    let dspark_targets = dspark
        .as_ref()
        .filter(|d| populate_drafter && d.is_resident())
        .map(|d| d.target_layers);
    let mut captured_layers: Vec<CapturedLayerOutput> = Vec::new();

    if is_decode && experts.route_bias_needs_refresh() {
        experts.sync_route_bias_to_gpu_async(rt, s)?;
    }

    let ts_active = record_timestamps && is_decode && n <= 8 && (want_all_logits || is_last_chunk);
    let stamps_dev = scr.decode_stamps_gpu.dev_ptr();
    let mut step_metrics = Ds41DecodeStepMetrics::default();
    let decode_fast_path = is_decode && n <= 8 && !any_img;
    let slot_n_pages = kv_mgr.slots[seq_slot].page_handles.len();
    let slot_bt_gen = kv_mgr.slots[seq_slot].bt_alloc_gen;

    for l in 0..meta.num_layers {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            if let Some(batch) = cur_engram_batch.take() {
                let _ = batch.wait();
            }
            return Err(ModelError::Cancelled);
        }
        let ly = &dense.layers[l];
        let ratio = meta.compress_ratios[l];
        let stamp_base = (l * DS41_STAMPS_PER_LAYER) as u32;

        if decode_fast_path {
            step_metrics.kv_read_bytes = step_metrics
                .kv_read_bytes
                .saturating_add(estimate_layer_kv_read_bytes(meta, kv_mgr, l, pos0, n));

            let mut layer_has_engram = false;
            if let Some(eslot) = meta.engram_slot(l) {
                if engram_rows_host.is_none()
                    && let Some(batch) = cur_engram_batch.take()
                {
                    engram_rows_host = Some(batch.wait()?);
                }
                if let Some(ref rows_per_slot) = engram_rows_host
                    && ly.engram_kv.is_some()
                    && ly.engram_wqk.is_some()
                {
                    let slot_rows = &rows_per_slot[eslot];
                    let slot_bytes = slot_rows.len() * 4;
                    if scr.engram_upload_in_flight {
                        if !scr.engram_upload_ev.query_ready()? {
                            scr.engram_upload_ev.synchronize()?;
                        }
                        scr.engram_upload_in_flight = false;
                    }
                    write_f32_le(
                        slot_rows,
                        &mut scr.engram_in_host.as_bytes_mut()[..slot_bytes],
                    );
                    rt.copy_htod_pinned_async(
                        scr.engram_in_gpu.dev_ptr(),
                        &scr.engram_in_host,
                        0,
                        slot_bytes,
                        s,
                    )?;
                    scr.engram_upload_ev.record(s)?;
                    scr.engram_upload_in_flight = true;
                    layer_has_engram = true;
                }
            }

            kv_mgr.record_swa_positions(seq_slot, l, pos0, n);
            if meta.is_kv_source(l) && ratio == 2 {
                let src_idx = kv_mgr.layer_to_source_idx[l].ok_or_else(|| {
                    ModelError::InvalidConfig(format!("missing KV source spec for layer {l}"))
                })?;
                let r2_idx = kv_mgr.sources[src_idx]
                    .ratio2_idx
                    .expect("ratio2_idx set for ratio==2");
                kv_mgr.record_ratio2_history_positions(seq_slot, r2_idx, pos0, n);
            }

            let ptrs = scr.device_ptrs();
            let is_q_quant = |m: crate::deepseek_v4::loader::Ds41GpuMatrix| {
                matches!(m.dtype, Ds41MatrixDType::Q6K | Ds41MatrixDType::Q8_0)
            };
            let ffn_need_q8 = (is_q_quant(ly.ffn_gate_inp)
                || is_q_quant(ly.ffn_gate_shexp)
                || is_q_quant(ly.ffn_up_shexp))
                && d.is_multiple_of(32)
                && ds41_q8_1_scratch_offsets(n, d).1 <= ptrs.dscr_xn.q8_bytes;

            let use_graph = !tap.is_enabled() && scr.layer_graphs.is_enabled();
            let gpu_res: Result<(), ModelError> = if use_graph {
                let dspark_this_layer = dspark_targets.is_some_and(|tl| tl.contains(&l));
                let flags = (u8::from(ts_active))
                    | (u8::from(dspark_this_layer) << 1)
                    | (u8::from(layer_has_engram) << 2);
                let key = Ds41LayerGraphKey {
                    layer: l as u16,
                    seq_slot: seq_slot as u16,
                    n: n as u8,
                    flags,
                    n_pages: slot_n_pages as u32,
                    bt_alloc_gen: slot_bt_gen,
                    dense_base: dense.slab.dev_ptr(),
                    lora_gen: lora.gen_id,
                    expert_ptrs_base: experts.expert_ptrs_gpu.dev_ptr(),
                    route_bias_base: experts
                        .route_bias_gpu
                        .as_ref()
                        .map_or(0, GpuBuffer::dev_ptr),
                };
                if scr.layer_graphs.len() >= 512 && !scr.layer_graphs.contains(&key) {
                    scr.layer_graphs.invalidate_all();
                }
                let Ds41ForwardScratch {
                    ref mut layer_graphs,
                    ref cap_stream,
                    ref cached_sel,
                    ref cached_selm,
                    ref mut moe,
                    ..
                } = *scr;
                let graph_res = layer_graphs.get_or_capture(key, || {
                    let mut seg_graph = SegmentedCudaGraph::new();
                    let mut seg0_err: Option<ModelError> = None;
                    seg_graph
                        .capture_segment(rt, cap_stream.raw(), |cs| {
                            let r = record_decode_layer_pre_moe(
                                cs,
                                rt,
                                ds41,
                                sm89,
                                gemm,
                                meta,
                                ly,
                                lora,
                                experts,
                                kv_mgr,
                                ptrs,
                                cached_sel,
                                cached_selm,
                                l,
                                seq_slot,
                                n,
                                slot_n_pages,
                                dspark_targets,
                                layer_has_engram,
                                ffn_need_q8,
                                ts_active,
                            )
                            .and_then(|()| {
                                enqueue_decode_moe_readback_dtoh(
                                    rt,
                                    moe,
                                    cs,
                                    ptrs.xn,
                                    ptrs.top_ids,
                                    ptrs.top_weights,
                                    n,
                                    d,
                                    nu,
                                )
                            });
                            match r {
                                Ok(()) => Ok(()),
                                Err(ModelError::Cuda(ce)) => Err(ce),
                                Err(other) => {
                                    seg0_err = Some(other);
                                    Err(CudaError::InvalidArg(
                                        "DeepSeek-V4 layer graph seg0 capture failed".into(),
                                    ))
                                }
                            }
                        })
                        .map_err(|ce| seg0_err.take().unwrap_or(ModelError::Cuda(ce)))?;

                    let mut seg1_err: Option<ModelError> = None;
                    seg_graph
                        .capture_segment(rt, cap_stream.raw(), |cs| {
                            let r = enqueue_decode_shared_and_hit_moe_gpu(
                                ds41,
                                sm89,
                                gemm,
                                meta,
                                l,
                                ly,
                                lora,
                                experts,
                                moe,
                                cs,
                                ptrs.xn,
                                ptrs.top_ids,
                                ptrs.top_weights,
                                ptrs.ffn_delta,
                                n,
                                ffn_need_q8,
                                Some(ptrs.dscr_xn),
                                Some(ptrs.dscr_aux),
                                ts_active.then_some((ptrs.decode_stamps_gpu, stamp_base)),
                            );
                            match r {
                                Ok(()) => Ok(()),
                                Err(ModelError::Cuda(ce)) => Err(ce),
                                Err(other) => {
                                    seg1_err = Some(other);
                                    Err(CudaError::InvalidArg(
                                        "DeepSeek-V4 layer graph seg1 capture failed".into(),
                                    ))
                                }
                            }
                        })
                        .map_err(|ce| seg1_err.take().unwrap_or(ModelError::Cuda(ce)))?;
                    Ok(seg_graph)
                });
                match graph_res {
                    Ok(graph) => {
                        graph.launch_segment(0, s)?;
                        moe.readback_ev.record(s)?;
                        graph.launch_segment(1, s)?;
                        Ok(())
                    }
                    Err(e) => Err(e),
                }
            } else {
                record_decode_layer_pre_moe(
                    s,
                    rt,
                    ds41,
                    sm89,
                    gemm,
                    meta,
                    ly,
                    lora,
                    experts,
                    kv_mgr,
                    ptrs,
                    &scr.cached_sel,
                    &scr.cached_selm,
                    l,
                    seq_slot,
                    n,
                    slot_n_pages,
                    dspark_targets,
                    layer_has_engram,
                    ffn_need_q8,
                    ts_active,
                )?;
                enqueue_decode_moe_readback_dtoh(
                    rt,
                    &mut scr.moe,
                    s,
                    ptrs.xn,
                    ptrs.top_ids,
                    ptrs.top_weights,
                    n,
                    d,
                    nu,
                )?;
                scr.moe.readback_ev.record(s)?;
                enqueue_decode_shared_and_hit_moe_gpu(
                    ds41,
                    sm89,
                    gemm,
                    meta,
                    l,
                    ly,
                    lora,
                    experts,
                    &scr.moe,
                    s,
                    ptrs.xn,
                    ptrs.top_ids,
                    ptrs.top_weights,
                    ptrs.ffn_delta,
                    n,
                    ffn_need_q8,
                    Some(ptrs.dscr_xn),
                    Some(ptrs.dscr_aux),
                    ts_active.then_some((ptrs.decode_stamps_gpu, stamp_base)),
                )
            };

            if let Err(e) = gpu_res {
                if let Some(batch) = cur_engram_batch.take() {
                    let _ = batch.wait();
                }
                return Err(e);
            }

            let moe_res = finish_decode_moe_after_readback(
                rt,
                ds41,
                meta,
                l,
                experts,
                &mut scr.moe,
                ptrs.xn,
                ptrs.ffn_delta,
                n,
                ts_active.then_some((stamps_dev, stamp_base)),
                cancel,
            );
            match moe_res {
                Ok(hit_bytes) => {
                    step_metrics.hit_exl3_bytes =
                        step_metrics.hit_exl3_bytes.saturating_add(hit_bytes);
                }
                Err(e) => {
                    if let Some(batch) = cur_engram_batch.take() {
                        let _ = batch.wait();
                    }
                    return Err(e);
                }
            }

            ds41.launch_hc_post_f32(
                s,
                Ds41HcPostParams {
                    delta: scr.ffn_delta.dev_ptr(),
                    x_state: scr.h_state.dev_ptr(),
                    hc_post: scr.hc_post.dev_ptr(),
                    hc_comb: scr.hc_comb.dev_ptr(),
                    x_out: scr.x_state.dev_ptr(),
                    num_tokens: n as u32,
                    hidden_size: d as u32,
                    hc_count: hc as u32,
                },
            )?;
            if ts_active {
                ds41.launch_record_globaltimer_u64(s, stamps_dev, stamp_base + 9)?;
            }

            if tap.is_enabled() {
                ds41.launch_hc_pre_f32(
                    s,
                    Ds41HcPreParams {
                        x_state: scr.x_state.dev_ptr(),
                        hc_pre: scr.pre_state.dev_ptr(),
                        x_collapsed_out: scr.xin.dev_ptr(),
                        num_tokens: n as u32,
                        hidden_size: d as u32,
                        hc_count: hc as u32,
                    },
                )?;
                tap.tap_if_enabled(
                    rt,
                    s,
                    TapRequest {
                        layer: l,
                        label: "residual",
                        dtype: DType::F32,
                        shape: &[n, d],
                        ptr: scr.xin.dev_ptr(),
                        byte_len: n * d * 4,
                    },
                )?;
                let mut hidden_state = vec![0.0f32; n * d];
                let mut router_logits = vec![0.0f32; n * ne];
                let mut ids_i32 = vec![0i32; n * nu];
                rt.copy_dtoh_sync(&mut hidden_state, scr.xin.dev_ptr())?;
                rt.copy_dtoh_sync(&mut router_logits, scr.router_logits.dev_ptr())?;
                rt.copy_dtoh_sync(&mut ids_i32, scr.top_ids.dev_ptr())?;
                let topk_ids: Vec<u32> = ids_i32.into_iter().map(|v| v.max(0) as u32).collect();
                captured_layers.push(CapturedLayerOutput {
                    layer_idx: l as u32,
                    hidden_state,
                    router_logits: Some(router_logits),
                    topk_ids: Some(topk_ids),
                });
            }
            continue;
        }

        if ts_active {
            ds41.launch_record_globaltimer_u64(s, stamps_dev, stamp_base)?;
        }
        if is_decode && n <= 8 {
            step_metrics.kv_read_bytes = step_metrics
                .kv_read_bytes
                .saturating_add(estimate_layer_kv_read_bytes(meta, kv_mgr, l, pos0, n));
        }

        if let Some(tl) = dspark_targets
            && tl.contains(&l)
        {
            ds41.launch_hc_pre_f32(
                s,
                Ds41HcPreParams {
                    x_state: scr.x_state.dev_ptr(),
                    hc_pre: scr.hc_mean_weights.dev_ptr(),
                    x_collapsed_out: scr.xin.dev_ptr(),
                    num_tokens: n as u32,
                    hidden_size: d as u32,
                    hc_count: hc as u32,
                },
            )?;
            for (slot_i, &target_l) in tl.iter().enumerate() {
                if target_l == l {
                    for tok_i in 0..n {
                        let src_row = scr.xin.dev_ptr() + (tok_i * d * 4) as u64;
                        let dst_row =
                            scr.dspark_targets.dev_ptr() + ((tok_i * 3 + slot_i) * d * 4) as u64;
                        rt.copy_dtod_async(dst_row, src_row, d * 4, s)?;
                    }
                }
            }
        }

        if let Some(eslot) = meta.engram_slot(l) {
            if engram_rows_host.is_none()
                && let Some(batch) = cur_engram_batch.take()
            {
                engram_rows_host = Some(batch.wait()?);
            }
            if let Some(ref rows_per_slot) = engram_rows_host
                && let (Some(ekv), Some(ewqk)) = (ly.engram_kv, ly.engram_wqk)
            {
                let slot_rows = &rows_per_slot[eslot];
                let slot_bytes = slot_rows.len() * 4;
                if scr.engram_upload_in_flight {
                    if !scr.engram_upload_ev.query_ready()? {
                        scr.engram_upload_ev.synchronize()?;
                    }
                    scr.engram_upload_in_flight = false;
                }
                write_f32_le(
                    slot_rows,
                    &mut scr.engram_in_host.as_bytes_mut()[..slot_bytes],
                );
                rt.copy_htod_pinned_async(
                    scr.engram_in_gpu.dev_ptr(),
                    &scr.engram_in_host,
                    0,
                    slot_bytes,
                    s,
                )?;
                scr.engram_upload_ev.record(s)?;
                scr.engram_upload_in_flight = true;
                launch_dense_linear_f32(
                    s,
                    ds41,
                    sm89,
                    gemm,
                    scr.engram_in_gpu.dev_ptr(),
                    ekv,
                    scr.engram_kv_gpu.dev_ptr(),
                    n,
                    None,
                )?;
                ds41.launch_engram_gate_add_f32(
                    s,
                    Ds41EngramGateAddParams {
                        x_state: scr.x_state.dev_ptr(),
                        engram_kv: scr.engram_kv_gpu.dev_ptr(),
                        wqk: ewqk.ptr,
                        is_img: Some(scr.is_img_gpu.dev_ptr()),
                        gates_out: None,
                        num_tokens: n as u32,
                        hidden_size: d as u32,
                        hc_count: hc as u32,
                        rms_eps,
                    },
                )?;
            }
            if Some(l) == last_engram_layer
                && lookahead.is_none()
                && let (Some(eng), Some((next_pos0, next_toks, next_off))) =
                    (engram.as_deref_mut(), next_chunk_spec)
            {
                eng.select_history(seq_slot);
                for (nt_i, &ntok) in next_toks.iter().enumerate() {
                    let pidx = next_off + nt_i;
                    let img_hit = media
                        .iter()
                        .any(|sp| pidx >= sp.token_start && pidx < sp.token_end);
                    if img_hit {
                        eng.set_dead_in(seq_slot, next_pos0 + nt_i);
                    } else {
                        eng.set_token_in(seq_slot, next_pos0 + nt_i, ntok)?;
                    }
                }
                let next_batch = eng.start_batch(next_pos0, next_toks.len())?;
                *lookahead = Some(PendingEngramLookahead {
                    slot: seq_slot,
                    pos0: next_pos0,
                    count: next_toks.len(),
                    batch: next_batch,
                });
            }
        }

        ds41.launch_hc_pre_f32(
            s,
            Ds41HcPreParams {
                x_state: scr.x_state.dev_ptr(),
                hc_pre: scr.pre_state.dev_ptr(),
                x_collapsed_out: scr.xin.dev_ptr(),
                num_tokens: n as u32,
                hidden_size: d as u32,
                hc_count: hc as u32,
            },
        )?;
        ds41.launch_rms_norm_f32(
            s,
            Ds41RmsNormParams {
                x: scr.x_state.dev_ptr(),
                weight: None,
                out: scr.hc_flat_norm.dev_ptr(),
                rows: n as u32,
                hidden_size: (hc * d) as u32,
                w_dtype: DType::F32,
                eps: rms_eps,
            },
        )?;
        launch_dense_linear_f32(
            s,
            ds41,
            sm89,
            gemm,
            scr.hc_flat_norm.dev_ptr(),
            ly.hc_attn_fn,
            scr.hc_mixes.dev_ptr(),
            n,
            None,
        )?;
        ds41.launch_hc_mix_sinkhorn_f32(
            s,
            Ds41HcMixSinkhornParams {
                mixes: scr.hc_mixes.dev_ptr(),
                hc_scale: ly.hc_attn_scale.ptr,
                hc_base: ly.hc_attn_base.ptr,
                x_state: None,
                pre_override: None,
                sublayer_out: None,
                hc_pre_out: Some(scr.hc_pre.dev_ptr()),
                hc_post_out: Some(scr.hc_post.dev_ptr()),
                hc_comb_out: Some(scr.hc_comb.dev_ptr()),
                x_collapsed_out: None,
                x_state_out: None,
                num_tokens: n as u32,
                hidden_size: d as u32,
                hc_iters,
                hc_eps,
            },
        )?;

        ds41.launch_rms_norm_f32(
            s,
            Ds41RmsNormParams {
                x: scr.xin.dev_ptr(),
                weight: Some(ly.attn_norm.ptr),
                out: scr.xn.dev_ptr(),
                rows: n as u32,
                hidden_size: d as u32,
                w_dtype: DType::F32,
                eps: rms_eps,
            },
        )?;
        if ts_active {
            ds41.launch_record_globaltimer_u64(s, stamps_dev, stamp_base + 1)?;
        }

        launch_dense_linear_f32(
            s,
            ds41,
            sm89,
            gemm,
            scr.xn.dev_ptr(),
            ly.attn_q_a,
            scr.qa.dev_ptr(),
            n,
            None,
        )?;
        apply_lora_if_present(
            s,
            ds41,
            lora,
            l,
            DenseLoraTarget::AttnQA,
            scr.xn.dev_ptr(),
            scr.qa.dev_ptr(),
            n,
        )?;
        ds41.launch_rms_norm_f32(
            s,
            Ds41RmsNormParams {
                x: scr.qa.dev_ptr(),
                weight: Some(ly.attn_q_a_norm.ptr),
                out: scr.qr.dev_ptr(),
                rows: n as u32,
                hidden_size: rq as u32,
                w_dtype: DType::F32,
                eps: rms_eps,
            },
        )?;
        launch_dense_linear_f32(
            s,
            ds41,
            sm89,
            gemm,
            scr.qr.dev_ptr(),
            ly.attn_q_b,
            scr.q.dev_ptr(),
            n,
            None,
        )?;
        apply_lora_if_present(
            s,
            ds41,
            lora,
            l,
            DenseLoraTarget::AttnQB,
            scr.qr.dev_ptr(),
            scr.q.dev_ptr(),
            n,
        )?;
        ds41.launch_rope_tail64_normal_f32(
            s,
            Ds41RopeTail64Params {
                src: scr.q.dev_ptr(),
                dst: scr.q.dev_ptr(),
                positions: Some(scr.positions_gpu.dev_ptr()),
                num_tokens: n as u32,
                num_heads: nh as u32,
                head_dim: dh as u32,
                pos_offset: 0,
                ratio: ratio as u32,
                inverse: false,
                rope_theta,
                yarn,
            },
        )?;

        launch_dense_linear_f32(
            s,
            ds41,
            sm89,
            gemm,
            scr.xn.dev_ptr(),
            ly.attn_kv,
            scr.kva.dev_ptr(),
            n,
            None,
        )?;
        apply_lora_if_present(
            s,
            ds41,
            lora,
            l,
            DenseLoraTarget::AttnKv,
            scr.xn.dev_ptr(),
            scr.kva.dev_ptr(),
            n,
        )?;
        ds41.launch_rms_norm_f32(
            s,
            Ds41RmsNormParams {
                x: scr.kva.dev_ptr(),
                weight: Some(ly.attn_kv_a_norm.ptr),
                out: scr.kva.dev_ptr(),
                rows: n as u32,
                hidden_size: dh as u32,
                w_dtype: DType::F32,
                eps: rms_eps,
            },
        )?;
        ds41.launch_rope_tail64_normal_f32(
            s,
            Ds41RopeTail64Params {
                src: scr.kva.dev_ptr(),
                dst: scr.kva.dev_ptr(),
                positions: Some(scr.positions_gpu.dev_ptr()),
                num_tokens: n as u32,
                num_heads: 1,
                head_dim: dh as u32,
                pos_offset: 0,
                ratio: ratio as u32,
                inverse: false,
                rope_theta,
                yarn,
            },
        )?;

        let (swa_ring_ptr, swa_pos_ptr) = kv_mgr.layer_swa_ptrs(seq_slot, l);
        ds41.launch_swa_ring_write_bf16(
            s,
            Ds41SwaRingWriteBf16Params {
                kv_in: scr.kva.dev_ptr(),
                positions: Some(scr.positions_gpu.dev_ptr()),
                swa_ring: swa_ring_ptr,
                swa_ring_pos: Some(swa_pos_ptr),
                kv_fq_out: Some(scr.kv_fq.dev_ptr()),
                num_tokens: n as u32,
                d_head: dh as u32,
                raw_cap: kv_mgr.raw_cap as u32,
                pos_offset: 0,
                apply_fp8_fake_quant: true,
            },
        )?;
        kv_mgr.record_swa_positions(seq_slot, l, pos0, n);

        if meta.is_kv_source(l) && ratio > 0 {
            let src_idx = kv_mgr.layer_to_source_idx[l].ok_or_else(|| {
                ModelError::InvalidConfig(format!("missing KV source spec for layer {l}"))
            })?;
            let src_spec = kv_mgr.sources[src_idx];
            let ckv_w = ly.comp_kv.ok_or_else(|| {
                ModelError::MissingTensor(format!("blk.{l}.attn_compressor_kv.weight"))
            })?;
            let cnorm_w = ly.comp_norm.ok_or_else(|| {
                ModelError::MissingTensor(format!("blk.{l}.attn_compressor_norm.weight"))
            })?;
            let ik_w = ly.idx_k.ok_or_else(|| {
                ModelError::MissingTensor(format!("blk.{l}.indexer.attn_k.weight"))
            })?;
            let ikn_w = ly.idx_k_norm.ok_or_else(|| {
                ModelError::MissingTensor(format!("blk.{l}.indexer.k_norm.weight"))
            })?;

            if ratio == 2 {
                let cgate_w = ly.comp_gate.ok_or_else(|| {
                    ModelError::MissingTensor(format!("blk.{l}.attn_compressor_gate.weight"))
                })?;
                let r2_idx = src_spec.ratio2_idx.expect("ratio2_idx set for ratio==2");
                launch_dense_linear_f32(
                    s,
                    ds41,
                    sm89,
                    gemm,
                    scr.xn.dev_ptr(),
                    ckv_w,
                    scr.comp_cur_kv.dev_ptr(),
                    n,
                    None,
                )?;
                launch_dense_linear_f32(
                    s,
                    ds41,
                    sm89,
                    gemm,
                    scr.xn.dev_ptr(),
                    cgate_w,
                    scr.comp_cur_sc.dev_ptr(),
                    n,
                    None,
                )?;
                kv_mgr.record_ratio2_history_gpu_async(
                    rt,
                    s,
                    seq_slot,
                    r2_idx,
                    pos0,
                    n,
                    scr.comp_cur_kv.dev_ptr(),
                    scr.comp_cur_sc.dev_ptr(),
                )?;
                let (st_kv_ptr, st_sc_ptr) = kv_mgr.ratio2_state_ptrs(seq_slot, r2_idx);
                ds41.launch_kv_compress_pool2_f32(
                    s,
                    Ds41KvCompressPool2Params {
                        st_kv: st_kv_ptr,
                        st_sc: st_sc_ptr,
                        cur_kv: scr.comp_cur_kv.dev_ptr(),
                        cur_sc: scr.comp_cur_sc.dev_ptr(),
                        latent_out: scr.latent.dev_ptr(),
                        num_tokens: n as u32,
                        d_head: dh as u32,
                        pos0: pos0 as i32,
                    },
                )?;
            } else {
                launch_dense_linear_f32(
                    s,
                    ds41,
                    sm89,
                    gemm,
                    scr.xn.dev_ptr(),
                    ckv_w,
                    scr.latent.dev_ptr(),
                    n,
                    None,
                )?;
            }

            ds41.launch_rms_norm_f32(
                s,
                Ds41RmsNormParams {
                    x: scr.latent.dev_ptr(),
                    weight: Some(cnorm_w.ptr),
                    out: scr.latent.dev_ptr(),
                    rows: n as u32,
                    hidden_size: dh as u32,
                    w_dtype: DType::F32,
                    eps: rms_eps,
                },
            )?;

            let cpos_ptr = if ratio == 2 {
                scr.cpos_r2_gpu.dev_ptr()
            } else {
                scr.cpos_r1_gpu.dev_ptr()
            };
            let cslot_ptr = if ratio == 2 {
                scr.cslot_r2_gpu.dev_ptr()
            } else {
                scr.cslot_r1_gpu.dev_ptr()
            };
            let (comp_bt_ptr, idxk_bt_ptr) = kv_mgr.source_block_tables(seq_slot, src_idx);

            launch_dense_linear_f32(
                s,
                ds41,
                sm89,
                gemm,
                scr.latent.dev_ptr(),
                ik_w,
                scr.idx_k.dev_ptr(),
                n,
                None,
            )?;
            ds41.launch_rms_norm_f32(
                s,
                Ds41RmsNormParams {
                    x: scr.idx_k.dev_ptr(),
                    weight: Some(ikn_w.ptr),
                    out: scr.idx_k.dev_ptr(),
                    rows: n as u32,
                    hidden_size: id as u32,
                    w_dtype: DType::F32,
                    eps: rms_eps,
                },
            )?;
            ds41.launch_rope_tail64_normal_f32(
                s,
                Ds41RopeTail64Params {
                    src: scr.idx_k.dev_ptr(),
                    dst: scr.idx_k.dev_ptr(),
                    positions: Some(cpos_ptr),
                    num_tokens: n as u32,
                    num_heads: 1,
                    head_dim: id as u32,
                    pos_offset: 0,
                    ratio: ratio as u32,
                    inverse: false,
                    rope_theta,
                    yarn,
                },
            )?;
            ds41.launch_idxk_pack_mxfp4_scatter(
                s,
                Ds41KvPackScatterParams {
                    src: scr.idx_k.dev_ptr(),
                    dst_cache: kv_mgr.arena_base_ptr,
                    block_table: Some(idxk_bt_ptr),
                    cslots: Some(cslot_ptr),
                    num_tokens: n as u32,
                    row_dim: id as u32,
                    page_size: src_spec.rows_per_page as u32,
                    slot_offset: 0,
                },
            )?;

            ds41.launch_rope_tail64_normal_f32(
                s,
                Ds41RopeTail64Params {
                    src: scr.latent.dev_ptr(),
                    dst: scr.latent_rot.dev_ptr(),
                    positions: Some(cpos_ptr),
                    num_tokens: n as u32,
                    num_heads: 1,
                    head_dim: dh as u32,
                    pos_offset: 0,
                    ratio: ratio as u32,
                    inverse: false,
                    rope_theta,
                    yarn,
                },
            )?;
            ds41.launch_kv_pack_nvfp4_scatter(
                s,
                Ds41KvPackScatterParams {
                    src: scr.latent_rot.dev_ptr(),
                    dst_cache: kv_mgr.arena_base_ptr,
                    block_table: Some(comp_bt_ptr),
                    cslots: Some(cslot_ptr),
                    num_tokens: n as u32,
                    row_dim: dh as u32,
                    page_size: src_spec.rows_per_page as u32,
                    slot_offset: 0,
                },
            )?;
        }

        let gcap = (pos0 + n).checked_div(ratio).unwrap_or(0);
        let nvis_ptr = if ratio == 2 {
            scr.nvis_r2_gpu.dev_ptr()
        } else {
            scr.nvis_r1_gpu.dev_ptr()
        };

        if ratio > 0 && gcap > 0 && meta.is_index_source(l) {
            let src_idx = kv_mgr.layer_to_source_idx[l].ok_or_else(|| {
                ModelError::InvalidConfig(format!("missing KV source for index layer {l}"))
            })?;
            let src_spec = kv_mgr.sources[src_idx];
            let (_, idxk_bt_ptr) = kv_mgr.source_block_tables(seq_slot, src_idx);
            let iqb_w = ly.idx_q_b.ok_or_else(|| {
                ModelError::MissingTensor(format!("blk.{l}.indexer.attn_q_b.weight"))
            })?;
            let ip_w = ly
                .idx_proj
                .ok_or_else(|| ModelError::MissingTensor(format!("blk.{l}.indexer.proj.weight")))?;

            launch_dense_linear_f32(
                s,
                ds41,
                sm89,
                gemm,
                scr.qr.dev_ptr(),
                iqb_w,
                scr.idx_q.dev_ptr(),
                n,
                None,
            )?;
            apply_lora_if_present(
                s,
                ds41,
                lora,
                l,
                DenseLoraTarget::IdxQ,
                scr.qr.dev_ptr(),
                scr.idx_q.dev_ptr(),
                n,
            )?;
            ds41.launch_rope_tail64_normal_f32(
                s,
                Ds41RopeTail64Params {
                    src: scr.idx_q.dev_ptr(),
                    dst: scr.idx_q.dev_ptr(),
                    positions: Some(scr.positions_gpu.dev_ptr()),
                    num_tokens: n as u32,
                    num_heads: ih as u32,
                    head_dim: id as u32,
                    pos_offset: 0,
                    ratio: ratio as u32,
                    inverse: false,
                    rope_theta,
                    yarn,
                },
            )?;
            ds41.launch_fake_quant_fp4_pow2_32_f32(
                s,
                Ds41FakeQuantFp4Params {
                    src: scr.idx_q.dev_ptr(),
                    dst: scr.idx_q.dev_ptr(),
                    n: (n * ih * id) as u32,
                },
            )?;

            launch_dense_linear_f32(
                s,
                ds41,
                sm89,
                gemm,
                scr.xn.dev_ptr(),
                ip_w,
                scr.idx_w.dev_ptr(),
                n,
                None,
            )?;
            apply_lora_if_present(
                s,
                ds41,
                lora,
                l,
                DenseLoraTarget::IdxKw,
                scr.xn.dev_ptr(),
                scr.idx_w.dev_ptr(),
                n,
            )?;

            let weight_scale = 1.0f32 / ((id * ih) as f32).sqrt();
            let top_k_pick = gcap.min(itop);
            let is_cand_src = meta.candidate_source_layer == Some(l) && cb > 0 && cbs > 0;
            let uses_cand = meta.candidate_source_layer.is_some_and(|cl| {
                l > cl
                    && cb > 0
                    && cbs > 0
                    && meta.compress_ratios.get(cl).copied().unwrap_or(0) == ratio
            });
            let ncb = if cb > 0 && cbs > 0 {
                cb.min(gcap.div_ceil(cbs))
            } else {
                0
            };

            let sel_ptr = scr.cached_sel[&l].dev_ptr();
            let selm_ptr = scr.cached_selm[&l].dev_ptr();
            let q_tile_cap = (DS41_INDEXER_SCORE_SCRATCH_FLOATS / gcap.max(1))
                .max(1)
                .min(n);

            let mut q0 = 0usize;
            while q0 < n {
                let qc = (n - q0).min(q_tile_cap);
                let cand_in = if uses_cand && ncb > 0 {
                    Some(scr.cand_blocks.dev_ptr() + (q0 * ncb * 4) as u64)
                } else {
                    None
                };
                ds41.launch_lightning_indexer_scores_mxfp4(
                    s,
                    Ds41LightningIndexerScoresParams {
                        iq: scr.idx_q.dev_ptr() + (q0 * ih * id * 4) as u64,
                        iw: scr.idx_w.dev_ptr() + (q0 * ih * 4) as u64,
                        idxk_cache: kv_mgr.arena_base_ptr,
                        block_table: Some(idxk_bt_ptr),
                        nvis: Some(nvis_ptr + (q0 * 4) as u64),
                        cand_blocks: cand_in,
                        scores_out: scr.idx_scores.dev_ptr(),
                        q_count: qc as u32,
                        gcap: gcap as u32,
                        n_heads: ih as u32,
                        id_dim: id as u32,
                        page_size: src_spec.rows_per_page as u32,
                        cand_k: if cand_in.is_some() { ncb as u32 } else { 0 },
                        cand_block_size: if cand_in.is_some() { cbs as u32 } else { 0 },
                        weight_scale,
                    },
                )?;
                if is_cand_src && ncb > 0 {
                    ds41.launch_cand_block_select(
                        s,
                        Ds41CandBlockSelectParams {
                            scores: scr.idx_scores.dev_ptr(),
                            nvis: Some(nvis_ptr + (q0 * 4) as u64),
                            cand_blocks_out: scr.cand_blocks.dev_ptr() + (q0 * ncb * 4) as u64,
                            q_count: qc as u32,
                            gcap: gcap as u32,
                            cbs: cbs as u32,
                            cb: cb as u32,
                            sort_ascending: true,
                        },
                    )?;
                }
                ds41.launch_indexer_topk_sorted(
                    s,
                    Ds41IndexerTopkSortedParams {
                        scores: scr.idx_scores.dev_ptr(),
                        nvis: Some(nvis_ptr + (q0 * 4) as u64),
                        sel_out: sel_ptr + (q0 * top_k_pick * 4) as u64,
                        selm_out: Some(selm_ptr + (q0 * top_k_pick * 4) as u64),
                        q_count: qc as u32,
                        gcap: gcap as u32,
                        top_k: top_k_pick as u32,
                    },
                )?;
                q0 += qc;
            }
        }

        let (
            comp_kv_ptr,
            comp_bt_opt,
            comp_idx_opt,
            comp_mask_opt,
            comp_nvis_opt,
            comp_page_sz,
            comp_topk,
        ) = if ratio > 0 && gcap > 0 {
            let src_idx = kv_mgr.layer_to_source_idx[l].ok_or_else(|| {
                ModelError::InvalidConfig(format!("missing KV source for layer {l}"))
            })?;
            let src_spec = kv_mgr.sources[src_idx];
            let (comp_bt_ptr, _) = kv_mgr.source_block_tables(seq_slot, src_idx);
            let idx_src_l = meta.index_source_for_layer(l).ok_or_else(|| {
                ModelError::InvalidConfig(format!("missing index source for layer {l}"))
            })?;
            let top_k_pick = gcap.min(itop);
            (
                Some(kv_mgr.arena_base_ptr),
                Some(comp_bt_ptr),
                Some(scr.cached_sel[&idx_src_l].dev_ptr()),
                Some(scr.cached_selm[&idx_src_l].dev_ptr()),
                Some(nvis_ptr),
                src_spec.rows_per_page as u32,
                top_k_pick as u32,
            )
        } else {
            (None, None, None, None, None, 0u32, 0u32)
        };

        let total_kv_est = kv_mgr.sliding_window + comp_topk as usize;
        let num_splits = if n <= 8 && total_kv_est >= 256 {
            (total_kv_est / 128).clamp(2, DS41_DECODE_MAX_SPLITS) as u32
        } else {
            1u32
        };

        ds41.launch_csa_flash_attn_d512_mixed(
            s,
            Ds41CsaFlashAttnD512MixedParams {
                q: scr.q.dev_ptr(),
                q_positions: Some(scr.positions_gpu.dev_ptr()),
                swa_ring_bf16: Some(swa_ring_ptr),
                swa_ring_pos: Some(swa_pos_ptr),
                cur_kv_f32: Some(scr.kv_fq.dev_ptr()),
                comp_kv_nvfp4: comp_kv_ptr,
                block_table: comp_bt_opt,
                comp_indices: comp_idx_opt,
                comp_mask: comp_mask_opt,
                comp_nvis: comp_nvis_opt,
                attn_sinks: ly.attn_sinks.map(|v| v.ptr),
                splitk_scratch: if num_splits > 1 {
                    Some(scr.splitk_scratch.dev_ptr())
                } else {
                    None
                },
                splitk_scratch_bytes: if num_splits > 1 {
                    scr.splitk_scratch.len()
                } else {
                    0
                },
                out: scr.attn_o.dev_ptr(),
                q_len: n as u32,
                n_head: nh as u32,
                raw_cap: kv_mgr.raw_cap as u32,
                swa_window: kv_mgr.sliding_window as u32,
                page_size: comp_page_sz,
                comp_cap: gcap as u32,
                comp_topk,
                num_splits,
                pos_offset: 0,
                cur_kv_pos0: pos0 as i32,
                scale: attn_scale,
                apply_inv_rope: true,
                bidir_block: false,
                ratio: ratio as u32,
                rope_theta,
                yarn,
            },
        )?;

        ds41.launch_grouped_wo_a(
            s,
            caldera_cuda::Ds41GroupedWoAParams {
                o_in: scr.attn_o.dev_ptr(),
                wo_a: ly.attn_wo_a.ptr,
                oa_out: scr.oa.dev_ptr(),
                num_tokens: n as u32,
                o_groups: og as u32,
                ogd: ogd as u32,
                o_lora: ol as u32,
                attn_o_fp8: meta.attn_o_fp8,
                w_format: ly.attn_wo_a_format,
            },
        )?;
        launch_dense_linear_f32(
            s,
            ds41,
            sm89,
            gemm,
            scr.oa.dev_ptr(),
            ly.attn_output_b,
            scr.attn_out.dev_ptr(),
            n,
            None,
        )?;
        apply_lora_if_present(
            s,
            ds41,
            lora,
            l,
            DenseLoraTarget::AttnOutB,
            scr.oa.dev_ptr(),
            scr.attn_out.dev_ptr(),
            n,
        )?;

        ds41.launch_hc_post_f32(
            s,
            Ds41HcPostParams {
                delta: scr.attn_out.dev_ptr(),
                x_state: scr.x_state.dev_ptr(),
                hc_post: scr.hc_post.dev_ptr(),
                hc_comb: scr.hc_comb.dev_ptr(),
                x_out: scr.h_state.dev_ptr(),
                num_tokens: n as u32,
                hidden_size: d as u32,
                hc_count: hc as u32,
            },
        )?;
        if ts_active {
            ds41.launch_record_globaltimer_u64(s, stamps_dev, stamp_base + 2)?;
        }

        ds41.launch_hc_pre_f32(
            s,
            Ds41HcPreParams {
                x_state: scr.h_state.dev_ptr(),
                hc_pre: scr.hc_pre.dev_ptr(),
                x_collapsed_out: scr.xin.dev_ptr(),
                num_tokens: n as u32,
                hidden_size: d as u32,
                hc_count: hc as u32,
            },
        )?;
        ds41.launch_rms_norm_f32(
            s,
            Ds41RmsNormParams {
                x: scr.h_state.dev_ptr(),
                weight: None,
                out: scr.hc_flat_norm.dev_ptr(),
                rows: n as u32,
                hidden_size: (hc * d) as u32,
                w_dtype: DType::F32,
                eps: rms_eps,
            },
        )?;
        launch_dense_linear_f32(
            s,
            ds41,
            sm89,
            gemm,
            scr.hc_flat_norm.dev_ptr(),
            ly.hc_ffn_fn,
            scr.hc_mixes.dev_ptr(),
            n,
            None,
        )?;
        ds41.launch_hc_mix_sinkhorn_f32(
            s,
            Ds41HcMixSinkhornParams {
                mixes: scr.hc_mixes.dev_ptr(),
                hc_scale: ly.hc_ffn_scale.ptr,
                hc_base: ly.hc_ffn_base.ptr,
                x_state: None,
                pre_override: None,
                sublayer_out: None,
                hc_pre_out: Some(scr.pre_state.dev_ptr()),
                hc_post_out: Some(scr.hc_post.dev_ptr()),
                hc_comb_out: Some(scr.hc_comb.dev_ptr()),
                x_collapsed_out: None,
                x_state_out: None,
                num_tokens: n as u32,
                hidden_size: d as u32,
                hc_iters,
                hc_eps,
            },
        )?;

        ds41.launch_rms_norm_f32(
            s,
            Ds41RmsNormParams {
                x: scr.xin.dev_ptr(),
                weight: Some(ly.ffn_norm.ptr),
                out: scr.xn.dev_ptr(),
                rows: n as u32,
                hidden_size: d as u32,
                w_dtype: DType::F32,
                eps: rms_eps,
            },
        )?;
        if ts_active {
            ds41.launch_record_globaltimer_u64(s, stamps_dev, stamp_base + 3)?;
        }

        launch_dense_linear_f32(
            s,
            ds41,
            sm89,
            gemm,
            scr.xn.dev_ptr(),
            ly.ffn_gate_inp,
            scr.router_logits.dev_ptr(),
            n,
            None,
        )?;
        ds41.launch_router_sqrt_softplus_topk_f32(
            s,
            Ds41RouterTopkParams {
                logits: scr.router_logits.dev_ptr(),
                bias: ly.exp_probs_b.map(|v| v.ptr),
                vl_bias: ly.exp_probs_b_vl.map(|v| v.ptr),
                is_img: if any_img {
                    Some(scr.is_img_gpu.dev_ptr())
                } else {
                    None
                },
                route_bias: if is_decode {
                    experts
                        .route_bias_gpu
                        .as_ref()
                        .map(|b| b.dev_ptr() + (l * ne * 4) as u64)
                } else {
                    None
                },
                top_ids: scr.top_ids.dev_ptr(),
                top_weights: Some(scr.top_weights.dev_ptr()),
                num_tokens: n as u32,
                num_experts: ne as u32,
                top_k: nu as u32,
                norm_topk: meta.norm_topk_prob,
                weights_scale: meta.weights_scale as f32,
            },
        )?;
        if ts_active {
            ds41.launch_record_globaltimer_u64(s, stamps_dev, stamp_base + 4)?;
        }

        let dscr_xn_pf = scr.decode_scr_xn();
        let dscr_aux_pf = scr.decode_scr_aux();
        let moe_res = execute_layer_shared_and_hybrid_moe(
            rt,
            ds41,
            sm89,
            gemm,
            meta,
            l,
            ly,
            lora,
            experts,
            &mut scr.moe,
            scr.xn.dev_ptr(),
            scr.top_ids.dev_ptr(),
            scr.top_weights.dev_ptr(),
            scr.ffn_delta.dev_ptr(),
            n,
            is_decode,
            false,
            (n <= 8).then_some(dscr_xn_pf),
            (n <= 8).then_some(dscr_aux_pf),
            ts_active.then_some((stamps_dev, stamp_base)),
            cancel,
        );
        match moe_res {
            Ok(hit_bytes) => {
                step_metrics.hit_exl3_bytes = step_metrics.hit_exl3_bytes.saturating_add(hit_bytes);
            }
            Err(e) => {
                if let Some(batch) = cur_engram_batch.take() {
                    let _ = batch.wait();
                }
                return Err(e);
            }
        }

        ds41.launch_hc_post_f32(
            s,
            Ds41HcPostParams {
                delta: scr.ffn_delta.dev_ptr(),
                x_state: scr.h_state.dev_ptr(),
                hc_post: scr.hc_post.dev_ptr(),
                hc_comb: scr.hc_comb.dev_ptr(),
                x_out: scr.x_state.dev_ptr(),
                num_tokens: n as u32,
                hidden_size: d as u32,
                hc_count: hc as u32,
            },
        )?;
        if ts_active {
            ds41.launch_record_globaltimer_u64(s, stamps_dev, stamp_base + 9)?;
        }

        if tap.is_enabled() {
            ds41.launch_hc_pre_f32(
                s,
                Ds41HcPreParams {
                    x_state: scr.x_state.dev_ptr(),
                    hc_pre: scr.pre_state.dev_ptr(),
                    x_collapsed_out: scr.xin.dev_ptr(),
                    num_tokens: n as u32,
                    hidden_size: d as u32,
                    hc_count: hc as u32,
                },
            )?;
            tap.tap_if_enabled(
                rt,
                s,
                TapRequest {
                    layer: l,
                    label: "residual",
                    dtype: DType::F32,
                    shape: &[n, d],
                    ptr: scr.xin.dev_ptr(),
                    byte_len: n * d * 4,
                },
            )?;
            let mut hidden_state = vec![0.0f32; n * d];
            let mut router_logits = vec![0.0f32; n * ne];
            let mut ids_i32 = vec![0i32; n * nu];
            rt.copy_dtoh_sync(&mut hidden_state, scr.xin.dev_ptr())?;
            rt.copy_dtoh_sync(&mut router_logits, scr.router_logits.dev_ptr())?;
            rt.copy_dtoh_sync(&mut ids_i32, scr.top_ids.dev_ptr())?;
            let topk_ids: Vec<u32> = ids_i32.into_iter().map(|v| v.max(0) as u32).collect();
            captured_layers.push(CapturedLayerOutput {
                layer_idx: l as u32,
                hidden_state,
                router_logits: Some(router_logits),
                topk_ids: Some(topk_ids),
            });
        }
    }

    let tail_slot = (meta.num_layers * DS41_STAMPS_PER_LAYER) as u32;
    if ts_active {
        ds41.launch_record_globaltimer_u64(s, stamps_dev, tail_slot)?;
    }

    if populate_drafter
        && let Some(dsp) = dspark
        && dsp.is_resident()
    {
        dsp.feed_main_hidden(
            rt,
            ds41,
            sm89,
            gemm,
            meta,
            lora,
            seq_slot,
            scr.dspark_targets.dev_ptr(),
            pos0,
            n,
        )?;
    }

    if want_all_logits || is_last_chunk {
        if ts_active {
            ds41.launch_record_globaltimer_u64(s, stamps_dev, tail_slot + 1)?;
        }
        let head_rows = if want_all_logits { n } else { 1 };
        let head_src_x = if want_all_logits {
            scr.x_state.dev_ptr()
        } else {
            scr.x_state.dev_ptr() + ((n - 1) * hc * d * 4) as u64
        };
        let head_src_pre = if want_all_logits {
            scr.pre_state.dev_ptr()
        } else {
            scr.pre_state.dev_ptr() + ((n - 1) * hc * 4) as u64
        };
        ds41.launch_hc_pre_f32(
            s,
            Ds41HcPreParams {
                x_state: head_src_x,
                hc_pre: head_src_pre,
                x_collapsed_out: scr.xin.dev_ptr(),
                num_tokens: head_rows as u32,
                hidden_size: d as u32,
                hc_count: hc as u32,
            },
        )?;
        ds41.launch_rms_norm_f32(
            s,
            Ds41RmsNormParams {
                x: scr.xin.dev_ptr(),
                weight: Some(dense.output_norm.ptr),
                out: scr.xn.dev_ptr(),
                rows: head_rows as u32,
                hidden_size: d as u32,
                w_dtype: DType::F32,
                eps: rms_eps,
            },
        )?;
        let chunk_cap = head_rows.min(DS41_LOGITS_CHUNK_ROWS);
        if scr.host_lg_chunk.len() < chunk_cap * meta.vocab_size {
            scr.host_lg_chunk.resize(chunk_cap * meta.vocab_size, 0.0);
        }
        let head_dscr = scr.decode_scr_xn();
        let stamp_count = ds41_decode_stamp_count(meta.num_layers);
        let mut r0 = 0usize;
        while r0 < head_rows {
            let rc = (head_rows - r0).min(DS41_LOGITS_CHUNK_ROWS);
            launch_dense_linear_with_q8_1(
                s,
                ds41,
                sm89,
                gemm,
                false,
                scr.xn.dev_ptr() + (r0 * d * 4) as u64,
                dense.output_weight,
                scr.logits.dev_ptr(),
                rc,
                Some(head_dscr),
                None,
            )?;
            let is_final_head_chunk = r0 + rc == head_rows;
            if ts_active && is_final_head_chunk {
                ds41.launch_record_globaltimer_u64(s, stamps_dev, tail_slot + 2)?;
                rt.copy_dtoh_pinned_async(
                    &mut scr.decode_stamps_host,
                    0,
                    stamps_dev,
                    stamp_count * 8,
                    s,
                )?;
            }
            let out_floats = rc * meta.vocab_size;
            rt.copy_dtoh_sync(&mut scr.host_lg_chunk[..out_floats], scr.logits.dev_ptr())?;
            if ts_active && is_final_head_chunk {
                step_metrics.timestamps =
                    Some(read_stamps_u64(&scr.decode_stamps_host, stamp_count));
            }
            if want_all_logits {
                all_logits.extend_from_slice(&scr.host_lg_chunk[..out_floats]);
            }
            if is_last_chunk && is_final_head_chunk {
                let start = (rc - 1) * meta.vocab_size;
                last_row_logits.copy_from_slice(&scr.host_lg_chunk[start..start + meta.vocab_size]);
            }
            r0 += rc;
        }
    } else {
        rt.blocking_sync_compute()?;
    }

    Ok((captured_layers, step_metrics))
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn run_multi_slot_decode_forward(
    rt: &Arc<CudaRuntime>,
    ds41: &DeepSeekV4Kernels,
    sm89: &Sm89Kernels,
    gemm: &NvrtcGemmBackend,
    meta: &DeepSeek41GgufMeta,
    dense: &Ds41TrunkDenseGpu,
    token_embd: &HostTokenEmbd,
    token_embd_dtype: Ds41MatrixDType,
    lora: &Ds41GpuLoraSet,
    vram_vmm: &mut BrokeredVmmArena,
    arena: &mut TwoSidedSuperblockArena,
    experts: &mut Ds41HybridExperts,
    kv_mgr: &mut Ds41PagedKvManager,
    mut engram: Option<&mut DeepSeek41EngramReader>,
    mut dspark: Option<&mut Ds41DSparkDrafter>,
    scr: &mut Ds41ForwardScratch,
    spans: &[(usize, &[u32])],
    populate_drafter: bool,
    record_timestamps: bool,
    cancel: Option<&AtomicBool>,
) -> Result<(Vec<f32>, u64, u64, Ds41DecodeStepMetrics), ModelError> {
    if spans.is_empty() {
        return Err(ModelError::InvalidConfig(
            "run_multi_slot_decode_forward requires at least 1 span".into(),
        ));
    }
    let mut span_meta: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(spans.len());
    let mut total_n = 0usize;
    for (idx, &(slot, toks)) in spans.iter().enumerate() {
        kv_mgr.validate_slot(slot)?;
        if toks.is_empty() {
            return Err(ModelError::InvalidConfig(
                "run_multi_slot_decode_forward span must have at least 1 token".into(),
            ));
        }
        if spans[..idx].iter().any(|&(prev_s, _)| prev_s == slot) {
            return Err(ModelError::InvalidConfig(format!(
                "run_multi_slot_decode_forward duplicate seq_slot {slot}"
            )));
        }
        let pos0 = kv_mgr.slots[slot].seq_len;
        span_meta.push((slot, total_n, toks.len(), pos0));
        total_n += toks.len();
    }
    if total_n == 0 || total_n > 8 || total_n > scr.max_tokens {
        return Err(ModelError::InvalidConfig(format!(
            "run_multi_slot_decode_forward total tokens {total_n} must be in 1..={}",
            scr.max_tokens.min(8)
        )));
    }

    rt.bind_current_thread()?;
    let h0 = experts.total_hits;
    let m0 = experts.total_misses;
    let n = total_n;
    let d = meta.hidden_size;
    let hc = meta.hc_count;
    let nh = meta.num_attention_heads;
    let dh = meta.head_dim;
    let rq = meta.q_lora_rank;
    let og = meta.o_groups;
    let ol = meta.o_lora_rank;
    let ogd = (nh * dh) / og;
    let ih = meta.indexer_heads;
    let id = meta.indexer_head_dim;
    let itop = meta.indexer_topk;
    let cb = meta.candidate_topk_blocks;
    let cbs = meta.candidate_block_size;
    let ne = meta.num_experts;
    let nu = meta.num_experts_per_tok;
    let rms_eps = meta.rms_norm_eps as f32;
    let hc_eps = meta.hc_eps as f32;
    let hc_iters = meta.hc_iters as u32;
    let rope_theta = meta.yarn.rope_theta as f32;
    let yarn = yarn_config_from_meta(meta);
    let attn_scale = 1.0f32 / (dh as f32).sqrt();

    let mut cur_engram_batch: Option<DeepSeek41EngramBatch> = None;
    let mut step_metrics = Ds41DecodeStepMetrics::default();
    let res: Result<Vec<f32>, ModelError> = (|| {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(ModelError::Cancelled);
        }

        let mut any_reclaimed = false;
        for &(slot, _off, len, pos0) in &span_meta {
            let rec = kv_mgr.ensure_pages_for_range(
                rt,
                vram_vmm,
                arena,
                &mut experts.expert_cache,
                slot,
                pos0,
                len,
            )?;
            if rec {
                any_reclaimed = true;
            }
        }
        if any_reclaimed {
            experts.sync_expert_ptrs_to_gpu(rt)?;
        }

        let mut emb_rows = vec![0.0f32; n * d];
        let is_img = vec![0u8; n];
        let mut positions = Vec::with_capacity(n);
        let mut cpos_r1 = Vec::with_capacity(n);
        let mut cpos_r2 = Vec::with_capacity(n);
        let mut cslot_r1 = Vec::with_capacity(n);
        let mut cslot_r2 = Vec::with_capacity(n);
        let mut nvis_r1 = Vec::with_capacity(n);
        let mut nvis_r2 = Vec::with_capacity(n);
        let mut engram_slots_and_pos: Vec<(usize, usize)> = Vec::with_capacity(n);

        let mut flat_tokens = Vec::with_capacity(n);
        for &(slot, toks) in spans {
            let _ = slot;
            flat_tokens.extend_from_slice(toks);
        }
        decode_ds41_token_embd_rows(token_embd, token_embd_dtype, d, &flat_tokens, &mut emb_rows)?;

        for (&(slot, toks), &(_, _, _, pos0)) in spans.iter().zip(span_meta.iter()) {
            for (t, _) in toks.iter().enumerate() {
                let p = pos0 + t;
                positions.push(p as i32);
                cpos_r1.push(p as i32);
                cslot_r1.push(p as i32);
                nvis_r1.push((p + 1) as i32);
                cpos_r2.push(((p / 2) * 2) as i32);
                cslot_r2.push(if (p + 1).is_multiple_of(2) {
                    (p / 2) as i32
                } else {
                    -1
                });
                nvis_r2.push(p.div_ceil(2) as i32);
                engram_slots_and_pos.push((slot, p));
            }
        }

        let mut init_x = vec![0.0f32; n * hc * d];
        let mut init_pre = vec![0.0f32; n * hc];
        for t in 0..n {
            let er = &emb_rows[t * d..(t + 1) * d];
            for s_idx in 0..hc {
                init_x[(t * hc + s_idx) * d..(t * hc + s_idx + 1) * d].copy_from_slice(er);
            }
            init_pre[t * hc] = 1.0;
        }

        let s = rt.compute_stream;
        let il = scr.input_stage_layout;
        let x_bytes = n * hc * d * 4;
        let pre_bytes = n * hc * 4;
        let i32_bytes = n * 4;

        if scr.input_stage_in_flight {
            if !scr.input_stage_ev.query_ready()? {
                scr.input_stage_ev.synchronize()?;
            }
            scr.input_stage_in_flight = false;
        }
        {
            let st = scr.input_stage_host.as_bytes_mut();
            write_f32_le(&init_x, &mut st[il.x_off..il.x_off + x_bytes]);
            write_f32_le(&init_pre, &mut st[il.pre_off..il.pre_off + pre_bytes]);
            write_i32_le(&positions, &mut st[il.pos_off..il.pos_off + i32_bytes]);
            write_i32_le(&cpos_r1, &mut st[il.cp1_off..il.cp1_off + i32_bytes]);
            write_i32_le(&cpos_r2, &mut st[il.cp2_off..il.cp2_off + i32_bytes]);
            write_i32_le(&cslot_r1, &mut st[il.cs1_off..il.cs1_off + i32_bytes]);
            write_i32_le(&cslot_r2, &mut st[il.cs2_off..il.cs2_off + i32_bytes]);
            write_i32_le(&nvis_r1, &mut st[il.nv1_off..il.nv1_off + i32_bytes]);
            write_i32_le(&nvis_r2, &mut st[il.nv2_off..il.nv2_off + i32_bytes]);
            st[il.is_img_off..il.is_img_off + n].copy_from_slice(&is_img);
        }

        rt.copy_htod_pinned_async(
            scr.x_state.dev_ptr(),
            &scr.input_stage_host,
            il.x_off,
            x_bytes,
            s,
        )?;
        rt.copy_htod_pinned_async(
            scr.pre_state.dev_ptr(),
            &scr.input_stage_host,
            il.pre_off,
            pre_bytes,
            s,
        )?;
        rt.copy_htod_pinned_async(
            scr.positions_gpu.dev_ptr(),
            &scr.input_stage_host,
            il.pos_off,
            i32_bytes,
            s,
        )?;
        rt.copy_htod_pinned_async(
            scr.cpos_r1_gpu.dev_ptr(),
            &scr.input_stage_host,
            il.cp1_off,
            i32_bytes,
            s,
        )?;
        rt.copy_htod_pinned_async(
            scr.cpos_r2_gpu.dev_ptr(),
            &scr.input_stage_host,
            il.cp2_off,
            i32_bytes,
            s,
        )?;
        rt.copy_htod_pinned_async(
            scr.cslot_r1_gpu.dev_ptr(),
            &scr.input_stage_host,
            il.cs1_off,
            i32_bytes,
            s,
        )?;
        rt.copy_htod_pinned_async(
            scr.cslot_r2_gpu.dev_ptr(),
            &scr.input_stage_host,
            il.cs2_off,
            i32_bytes,
            s,
        )?;
        rt.copy_htod_pinned_async(
            scr.nvis_r1_gpu.dev_ptr(),
            &scr.input_stage_host,
            il.nv1_off,
            i32_bytes,
            s,
        )?;
        rt.copy_htod_pinned_async(
            scr.nvis_r2_gpu.dev_ptr(),
            &scr.input_stage_host,
            il.nv2_off,
            i32_bytes,
            s,
        )?;
        rt.copy_htod_pinned_async(
            scr.is_img_gpu.dev_ptr(),
            &scr.input_stage_host,
            il.is_img_off,
            n,
            s,
        )?;
        scr.input_stage_ev.record(s)?;
        scr.input_stage_in_flight = true;

        let mut engram_rows_host: Option<Vec<Vec<f32>>> = None;
        if let Some(eng) = engram.as_deref_mut() {
            for (&(slot, toks), &(_, _, _, pos0)) in spans.iter().zip(span_meta.iter()) {
                for (t, &tok) in toks.iter().enumerate() {
                    eng.set_token_in(slot, pos0 + t, tok)?;
                }
            }
            cur_engram_batch = Some(eng.start_batch_at_slots(&engram_slots_and_pos)?);
        }

        let dspark_targets = dspark
            .as_ref()
            .filter(|dsp| populate_drafter && dsp.is_resident())
            .map(|dsp| dsp.target_layers);

        if experts.route_bias_needs_refresh() {
            experts.sync_route_bias_to_gpu_async(rt, s)?;
        }

        let dscr_xn = scr.decode_scr_xn();
        let dscr_aux = scr.decode_scr_aux();
        let is_q_quant = |m: crate::deepseek_v4::loader::Ds41GpuMatrix| {
            matches!(m.dtype, Ds41MatrixDType::Q6K | Ds41MatrixDType::Q8_0)
        };
        let stamps_dev = scr.decode_stamps_gpu.dev_ptr();

        for l in 0..meta.num_layers {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err(ModelError::Cancelled);
            }
            let ly = &dense.layers[l];
            let ratio = meta.compress_ratios[l];
            let stamp_base = (l * DS41_STAMPS_PER_LAYER) as u32;
            if record_timestamps {
                ds41.launch_record_globaltimer_u64(s, stamps_dev, stamp_base)?;
            }
            for &(_slot, _off, len, pos0) in &span_meta {
                step_metrics.kv_read_bytes = step_metrics
                    .kv_read_bytes
                    .saturating_add(estimate_layer_kv_read_bytes(meta, kv_mgr, l, pos0, len));
            }

            if let Some(tl) = dspark_targets
                && tl.contains(&l)
            {
                ds41.launch_hc_pre_f32(
                    s,
                    Ds41HcPreParams {
                        x_state: scr.x_state.dev_ptr(),
                        hc_pre: scr.hc_mean_weights.dev_ptr(),
                        x_collapsed_out: scr.xin.dev_ptr(),
                        num_tokens: n as u32,
                        hidden_size: d as u32,
                        hc_count: hc as u32,
                    },
                )?;
                for (slot_i, &target_l) in tl.iter().enumerate() {
                    if target_l == l {
                        for tok_i in 0..n {
                            let src_row = scr.xin.dev_ptr() + (tok_i * d * 4) as u64;
                            let dst_row = scr.dspark_targets.dev_ptr()
                                + ((tok_i * 3 + slot_i) * d * 4) as u64;
                            rt.copy_dtod_async(dst_row, src_row, d * 4, s)?;
                        }
                    }
                }
            }

            if let Some(eslot) = meta.engram_slot(l) {
                if engram_rows_host.is_none()
                    && let Some(batch) = cur_engram_batch.take()
                {
                    engram_rows_host = Some(batch.wait()?);
                }
                if let Some(ref rows_per_slot) = engram_rows_host
                    && let (Some(ekv), Some(ewqk)) = (ly.engram_kv, ly.engram_wqk)
                {
                    let slot_rows = &rows_per_slot[eslot];
                    let slot_bytes = slot_rows.len() * 4;
                    if scr.engram_upload_in_flight {
                        if !scr.engram_upload_ev.query_ready()? {
                            scr.engram_upload_ev.synchronize()?;
                        }
                        scr.engram_upload_in_flight = false;
                    }
                    write_f32_le(
                        slot_rows,
                        &mut scr.engram_in_host.as_bytes_mut()[..slot_bytes],
                    );
                    rt.copy_htod_pinned_async(
                        scr.engram_in_gpu.dev_ptr(),
                        &scr.engram_in_host,
                        0,
                        slot_bytes,
                        s,
                    )?;
                    scr.engram_upload_ev.record(s)?;
                    scr.engram_upload_in_flight = true;
                    launch_dense_linear_with_q8_1(
                        s,
                        ds41,
                        sm89,
                        gemm,
                        false,
                        scr.engram_in_gpu.dev_ptr(),
                        ekv,
                        scr.engram_kv_gpu.dev_ptr(),
                        n,
                        Some(dscr_aux),
                        None,
                    )?;
                    ds41.launch_engram_gate_add_f32(
                        s,
                        Ds41EngramGateAddParams {
                            x_state: scr.x_state.dev_ptr(),
                            engram_kv: scr.engram_kv_gpu.dev_ptr(),
                            wqk: ewqk.ptr,
                            is_img: Some(scr.is_img_gpu.dev_ptr()),
                            gates_out: None,
                            num_tokens: n as u32,
                            hidden_size: d as u32,
                            hc_count: hc as u32,
                            rms_eps,
                        },
                    )?;
                }
            }

            ds41.launch_hc_pre_f32(
                s,
                Ds41HcPreParams {
                    x_state: scr.x_state.dev_ptr(),
                    hc_pre: scr.pre_state.dev_ptr(),
                    x_collapsed_out: scr.xin.dev_ptr(),
                    num_tokens: n as u32,
                    hidden_size: d as u32,
                    hc_count: hc as u32,
                },
            )?;
            ds41.launch_rms_norm_f32(
                s,
                Ds41RmsNormParams {
                    x: scr.x_state.dev_ptr(),
                    weight: None,
                    out: scr.hc_flat_norm.dev_ptr(),
                    rows: n as u32,
                    hidden_size: (hc * d) as u32,
                    w_dtype: DType::F32,
                    eps: rms_eps,
                },
            )?;
            launch_dense_linear_with_q8_1(
                s,
                ds41,
                sm89,
                gemm,
                false,
                scr.hc_flat_norm.dev_ptr(),
                ly.hc_attn_fn,
                scr.hc_mixes.dev_ptr(),
                n,
                Some(dscr_aux),
                None,
            )?;
            ds41.launch_hc_mix_sinkhorn_f32(
                s,
                Ds41HcMixSinkhornParams {
                    mixes: scr.hc_mixes.dev_ptr(),
                    hc_scale: ly.hc_attn_scale.ptr,
                    hc_base: ly.hc_attn_base.ptr,
                    x_state: None,
                    pre_override: None,
                    sublayer_out: None,
                    hc_pre_out: Some(scr.hc_pre.dev_ptr()),
                    hc_post_out: Some(scr.hc_post.dev_ptr()),
                    hc_comb_out: Some(scr.hc_comb.dev_ptr()),
                    x_collapsed_out: None,
                    x_state_out: None,
                    num_tokens: n as u32,
                    hidden_size: d as u32,
                    hc_iters,
                    hc_eps,
                },
            )?;

            ds41.launch_rms_norm_f32(
                s,
                Ds41RmsNormParams {
                    x: scr.xin.dev_ptr(),
                    weight: Some(ly.attn_norm.ptr),
                    out: scr.xn.dev_ptr(),
                    rows: n as u32,
                    hidden_size: d as u32,
                    w_dtype: DType::F32,
                    eps: rms_eps,
                },
            )?;
            if record_timestamps {
                ds41.launch_record_globaltimer_u64(s, stamps_dev, stamp_base + 1)?;
            }

            let attn_xn_need_q8 = (is_q_quant(ly.attn_q_a)
                || is_q_quant(ly.attn_kv)
                || ly.comp_kv.is_some_and(is_q_quant)
                || ly.comp_gate.is_some_and(is_q_quant)
                || ly.idx_proj.is_some_and(is_q_quant))
                && d.is_multiple_of(32)
                && ds41_q8_1_scratch_offsets(n, d).1 <= dscr_xn.q8_bytes;
            if attn_xn_need_q8 {
                quantize_decode_x_q8_1(s, ds41, scr.xn.dev_ptr(), n, d, false, dscr_xn)?;
            }

            launch_dense_linear_with_q8_1(
                s,
                ds41,
                sm89,
                gemm,
                attn_xn_need_q8,
                scr.xn.dev_ptr(),
                ly.attn_q_a,
                scr.qa.dev_ptr(),
                n,
                Some(dscr_xn),
                None,
            )?;
            apply_lora_if_present(
                s,
                ds41,
                lora,
                l,
                DenseLoraTarget::AttnQA,
                scr.xn.dev_ptr(),
                scr.qa.dev_ptr(),
                n,
            )?;
            ds41.launch_rms_norm_f32(
                s,
                Ds41RmsNormParams {
                    x: scr.qa.dev_ptr(),
                    weight: Some(ly.attn_q_a_norm.ptr),
                    out: scr.qr.dev_ptr(),
                    rows: n as u32,
                    hidden_size: rq as u32,
                    w_dtype: DType::F32,
                    eps: rms_eps,
                },
            )?;
            launch_dense_linear_with_q8_1(
                s,
                ds41,
                sm89,
                gemm,
                false,
                scr.qr.dev_ptr(),
                ly.attn_q_b,
                scr.q.dev_ptr(),
                n,
                Some(dscr_aux),
                None,
            )?;
            apply_lora_if_present(
                s,
                ds41,
                lora,
                l,
                DenseLoraTarget::AttnQB,
                scr.qr.dev_ptr(),
                scr.q.dev_ptr(),
                n,
            )?;
            ds41.launch_rope_tail64_normal_f32(
                s,
                Ds41RopeTail64Params {
                    src: scr.q.dev_ptr(),
                    dst: scr.q.dev_ptr(),
                    positions: Some(scr.positions_gpu.dev_ptr()),
                    num_tokens: n as u32,
                    num_heads: nh as u32,
                    head_dim: dh as u32,
                    pos_offset: 0,
                    ratio: ratio as u32,
                    inverse: false,
                    rope_theta,
                    yarn,
                },
            )?;

            launch_dense_linear_with_q8_1(
                s,
                ds41,
                sm89,
                gemm,
                attn_xn_need_q8,
                scr.xn.dev_ptr(),
                ly.attn_kv,
                scr.kva.dev_ptr(),
                n,
                Some(dscr_xn),
                None,
            )?;
            apply_lora_if_present(
                s,
                ds41,
                lora,
                l,
                DenseLoraTarget::AttnKv,
                scr.xn.dev_ptr(),
                scr.kva.dev_ptr(),
                n,
            )?;
            ds41.launch_rms_norm_f32(
                s,
                Ds41RmsNormParams {
                    x: scr.kva.dev_ptr(),
                    weight: Some(ly.attn_kv_a_norm.ptr),
                    out: scr.kva.dev_ptr(),
                    rows: n as u32,
                    hidden_size: dh as u32,
                    w_dtype: DType::F32,
                    eps: rms_eps,
                },
            )?;
            ds41.launch_rope_tail64_normal_f32(
                s,
                Ds41RopeTail64Params {
                    src: scr.kva.dev_ptr(),
                    dst: scr.kva.dev_ptr(),
                    positions: Some(scr.positions_gpu.dev_ptr()),
                    num_tokens: n as u32,
                    num_heads: 1,
                    head_dim: dh as u32,
                    pos_offset: 0,
                    ratio: ratio as u32,
                    inverse: false,
                    rope_theta,
                    yarn,
                },
            )?;

            for &(slot, off, len, pos0) in &span_meta {
                let (swa_ring_ptr, swa_pos_ptr) = kv_mgr.layer_swa_ptrs(slot, l);
                ds41.launch_swa_ring_write_bf16(
                    s,
                    Ds41SwaRingWriteBf16Params {
                        kv_in: scr.kva.dev_ptr() + (off * dh * 4) as u64,
                        positions: Some(scr.positions_gpu.dev_ptr() + (off * 4) as u64),
                        swa_ring: swa_ring_ptr,
                        swa_ring_pos: Some(swa_pos_ptr),
                        kv_fq_out: Some(scr.kv_fq.dev_ptr() + (off * dh * 4) as u64),
                        num_tokens: len as u32,
                        d_head: dh as u32,
                        raw_cap: kv_mgr.raw_cap as u32,
                        pos_offset: 0,
                        apply_fp8_fake_quant: true,
                    },
                )?;
                kv_mgr.record_swa_positions(slot, l, pos0, len);
            }

            if meta.is_kv_source(l) && ratio > 0 {
                let src_idx = kv_mgr.layer_to_source_idx[l].ok_or_else(|| {
                    ModelError::InvalidConfig(format!("missing KV source spec for layer {l}"))
                })?;
                let src_spec = kv_mgr.sources[src_idx];
                let ckv_w = ly.comp_kv.ok_or_else(|| {
                    ModelError::MissingTensor(format!("blk.{l}.attn_compressor_kv.weight"))
                })?;
                let cnorm_w = ly.comp_norm.ok_or_else(|| {
                    ModelError::MissingTensor(format!("blk.{l}.attn_compressor_norm.weight"))
                })?;
                let ik_w = ly.idx_k.ok_or_else(|| {
                    ModelError::MissingTensor(format!("blk.{l}.indexer.attn_k.weight"))
                })?;
                let ikn_w = ly.idx_k_norm.ok_or_else(|| {
                    ModelError::MissingTensor(format!("blk.{l}.indexer.k_norm.weight"))
                })?;

                if ratio == 2 {
                    let cgate_w = ly.comp_gate.ok_or_else(|| {
                        ModelError::MissingTensor(format!("blk.{l}.attn_compressor_gate.weight"))
                    })?;
                    let r2_idx = src_spec.ratio2_idx.expect("ratio2_idx set for ratio==2");
                    launch_dense_linear_with_q8_1(
                        s,
                        ds41,
                        sm89,
                        gemm,
                        attn_xn_need_q8,
                        scr.xn.dev_ptr(),
                        ckv_w,
                        scr.comp_cur_kv.dev_ptr(),
                        n,
                        Some(dscr_xn),
                        None,
                    )?;
                    launch_dense_linear_with_q8_1(
                        s,
                        ds41,
                        sm89,
                        gemm,
                        attn_xn_need_q8,
                        scr.xn.dev_ptr(),
                        cgate_w,
                        scr.comp_cur_sc.dev_ptr(),
                        n,
                        Some(dscr_xn),
                        None,
                    )?;
                    for &(slot, off, len, pos0) in &span_meta {
                        let cur_kv_p = scr.comp_cur_kv.dev_ptr() + (off * dh * 4) as u64;
                        let cur_sc_p = scr.comp_cur_sc.dev_ptr() + (off * dh * 4) as u64;
                        kv_mgr.record_ratio2_history_positions(slot, r2_idx, pos0, len);
                        let (st_kv_ptr, st_sc_ptr) = kv_mgr.ratio2_state_ptrs(slot, r2_idx);
                        let (hist_kv_ptr, hist_sc_ptr) = kv_mgr.ratio2_hist_ptrs(slot, r2_idx);
                        ds41.launch_kv_compress_pool2_with_hist_f32(
                            s,
                            Ds41KvCompressPool2WithHistParams {
                                st_kv: st_kv_ptr,
                                st_sc: st_sc_ptr,
                                cur_kv: cur_kv_p,
                                cur_sc: cur_sc_p,
                                latent_out: scr.latent.dev_ptr() + (off * dh * 4) as u64,
                                positions_ptr: Some(scr.positions_gpu.dev_ptr() + (off * 4) as u64),
                                hist_kv: Some(hist_kv_ptr),
                                hist_sc: Some(hist_sc_ptr),
                                num_tokens: len as u32,
                                d_head: dh as u32,
                                pos0: 0,
                                hist_cap: DS41_SWA_SLACK as u32,
                            },
                        )?;
                    }
                } else {
                    launch_dense_linear_with_q8_1(
                        s,
                        ds41,
                        sm89,
                        gemm,
                        attn_xn_need_q8,
                        scr.xn.dev_ptr(),
                        ckv_w,
                        scr.latent.dev_ptr(),
                        n,
                        Some(dscr_xn),
                        None,
                    )?;
                }

                ds41.launch_rms_norm_f32(
                    s,
                    Ds41RmsNormParams {
                        x: scr.latent.dev_ptr(),
                        weight: Some(cnorm_w.ptr),
                        out: scr.latent.dev_ptr(),
                        rows: n as u32,
                        hidden_size: dh as u32,
                        w_dtype: DType::F32,
                        eps: rms_eps,
                    },
                )?;

                let cpos_ptr = if ratio == 2 {
                    scr.cpos_r2_gpu.dev_ptr()
                } else {
                    scr.cpos_r1_gpu.dev_ptr()
                };
                let cslot_ptr = if ratio == 2 {
                    scr.cslot_r2_gpu.dev_ptr()
                } else {
                    scr.cslot_r1_gpu.dev_ptr()
                };

                launch_dense_linear_with_q8_1(
                    s,
                    ds41,
                    sm89,
                    gemm,
                    false,
                    scr.latent.dev_ptr(),
                    ik_w,
                    scr.idx_k.dev_ptr(),
                    n,
                    Some(dscr_aux),
                    None,
                )?;
                ds41.launch_rms_norm_f32(
                    s,
                    Ds41RmsNormParams {
                        x: scr.idx_k.dev_ptr(),
                        weight: Some(ikn_w.ptr),
                        out: scr.idx_k.dev_ptr(),
                        rows: n as u32,
                        hidden_size: id as u32,
                        w_dtype: DType::F32,
                        eps: rms_eps,
                    },
                )?;
                ds41.launch_rope_tail64_normal_f32(
                    s,
                    Ds41RopeTail64Params {
                        src: scr.idx_k.dev_ptr(),
                        dst: scr.idx_k.dev_ptr(),
                        positions: Some(cpos_ptr),
                        num_tokens: n as u32,
                        num_heads: 1,
                        head_dim: id as u32,
                        pos_offset: 0,
                        ratio: ratio as u32,
                        inverse: false,
                        rope_theta,
                        yarn,
                    },
                )?;
                ds41.launch_rope_tail64_normal_f32(
                    s,
                    Ds41RopeTail64Params {
                        src: scr.latent.dev_ptr(),
                        dst: scr.latent_rot.dev_ptr(),
                        positions: Some(cpos_ptr),
                        num_tokens: n as u32,
                        num_heads: 1,
                        head_dim: dh as u32,
                        pos_offset: 0,
                        ratio: ratio as u32,
                        inverse: false,
                        rope_theta,
                        yarn,
                    },
                )?;

                for &(slot, off, len, _pos0) in &span_meta {
                    let (comp_bt_ptr, idxk_bt_ptr) = kv_mgr.source_block_tables(slot, src_idx);
                    ds41.launch_idxk_pack_mxfp4_scatter(
                        s,
                        Ds41KvPackScatterParams {
                            src: scr.idx_k.dev_ptr() + (off * id * 4) as u64,
                            dst_cache: kv_mgr.arena_base_ptr,
                            block_table: Some(idxk_bt_ptr),
                            cslots: Some(cslot_ptr + (off * 4) as u64),
                            num_tokens: len as u32,
                            row_dim: id as u32,
                            page_size: src_spec.rows_per_page as u32,
                            slot_offset: 0,
                        },
                    )?;
                    ds41.launch_kv_pack_nvfp4_scatter(
                        s,
                        Ds41KvPackScatterParams {
                            src: scr.latent_rot.dev_ptr() + (off * dh * 4) as u64,
                            dst_cache: kv_mgr.arena_base_ptr,
                            block_table: Some(comp_bt_ptr),
                            cslots: Some(cslot_ptr + (off * 4) as u64),
                            num_tokens: len as u32,
                            row_dim: dh as u32,
                            page_size: src_spec.rows_per_page as u32,
                            slot_offset: 0,
                        },
                    )?;
                }
            }

            let nvis_ptr = if ratio == 2 {
                scr.nvis_r2_gpu.dev_ptr()
            } else {
                scr.nvis_r1_gpu.dev_ptr()
            };

            let any_gcap = ratio > 0
                && span_meta
                    .iter()
                    .any(|&(slot, _, _, _)| !kv_mgr.slots[slot].page_handles.is_empty());
            if any_gcap && meta.is_index_source(l) {
                let src_idx = kv_mgr.layer_to_source_idx[l].ok_or_else(|| {
                    ModelError::InvalidConfig(format!("missing KV source for index layer {l}"))
                })?;
                let src_spec = kv_mgr.sources[src_idx];
                let iqb_w = ly.idx_q_b.ok_or_else(|| {
                    ModelError::MissingTensor(format!("blk.{l}.indexer.attn_q_b.weight"))
                })?;
                let ip_w = ly.idx_proj.ok_or_else(|| {
                    ModelError::MissingTensor(format!("blk.{l}.indexer.proj.weight"))
                })?;

                launch_dense_linear_with_q8_1(
                    s,
                    ds41,
                    sm89,
                    gemm,
                    false,
                    scr.qr.dev_ptr(),
                    iqb_w,
                    scr.idx_q.dev_ptr(),
                    n,
                    Some(dscr_aux),
                    None,
                )?;
                apply_lora_if_present(
                    s,
                    ds41,
                    lora,
                    l,
                    DenseLoraTarget::IdxQ,
                    scr.qr.dev_ptr(),
                    scr.idx_q.dev_ptr(),
                    n,
                )?;
                ds41.launch_rope_tail64_normal_f32(
                    s,
                    Ds41RopeTail64Params {
                        src: scr.idx_q.dev_ptr(),
                        dst: scr.idx_q.dev_ptr(),
                        positions: Some(scr.positions_gpu.dev_ptr()),
                        num_tokens: n as u32,
                        num_heads: ih as u32,
                        head_dim: id as u32,
                        pos_offset: 0,
                        ratio: ratio as u32,
                        inverse: false,
                        rope_theta,
                        yarn,
                    },
                )?;
                ds41.launch_fake_quant_fp4_pow2_32_f32(
                    s,
                    Ds41FakeQuantFp4Params {
                        src: scr.idx_q.dev_ptr(),
                        dst: scr.idx_q.dev_ptr(),
                        n: (n * ih * id) as u32,
                    },
                )?;
                launch_dense_linear_with_q8_1(
                    s,
                    ds41,
                    sm89,
                    gemm,
                    attn_xn_need_q8,
                    scr.xn.dev_ptr(),
                    ip_w,
                    scr.idx_w.dev_ptr(),
                    n,
                    Some(dscr_xn),
                    None,
                )?;
                apply_lora_if_present(
                    s,
                    ds41,
                    lora,
                    l,
                    DenseLoraTarget::IdxKw,
                    scr.xn.dev_ptr(),
                    scr.idx_w.dev_ptr(),
                    n,
                )?;

                let weight_scale = 1.0f32 / ((id * ih) as f32).sqrt();
                let is_cand_src = meta.candidate_source_layer == Some(l) && cb > 0 && cbs > 0;
                let uses_cand = meta.candidate_source_layer.is_some_and(|cl| {
                    l > cl
                        && cb > 0
                        && cbs > 0
                        && meta.compress_ratios.get(cl).copied().unwrap_or(0) == ratio
                });
                let sel_layer_base = scr.cached_sel[&l].dev_ptr();
                let selm_layer_base = scr.cached_selm[&l].dev_ptr();

                for &(slot, off, len, _pos0) in &span_meta {
                    let gcap = kv_mgr.slots[slot].page_handles.len() * src_spec.rows_per_page;
                    if gcap == 0 {
                        continue;
                    }
                    let (_, idxk_bt_ptr) = kv_mgr.source_block_tables(slot, src_idx);
                    let top_k_pick = gcap.min(itop);
                    let ncb = if cb > 0 && cbs > 0 {
                        cb.min(gcap.div_ceil(cbs))
                    } else {
                        0
                    };
                    let sel_span_base = sel_layer_base + (off * itop * 4) as u64;
                    let selm_span_base = selm_layer_base + (off * itop * 4) as u64;
                    let cand_span_base = scr.cand_blocks.dev_ptr() + (off * cb * 4) as u64;
                    let q_tile_cap = (DS41_INDEXER_SCORE_SCRATCH_FLOATS / gcap.max(1))
                        .max(1)
                        .min(len);
                    let mut q0 = 0usize;
                    while q0 < len {
                        let qc = (len - q0).min(q_tile_cap);
                        let cand_in = if uses_cand && ncb > 0 {
                            Some(cand_span_base + (q0 * ncb * 4) as u64)
                        } else {
                            None
                        };
                        ds41.launch_lightning_indexer_scores_mxfp4(
                            s,
                            Ds41LightningIndexerScoresParams {
                                iq: scr.idx_q.dev_ptr() + ((off + q0) * ih * id * 4) as u64,
                                iw: scr.idx_w.dev_ptr() + ((off + q0) * ih * 4) as u64,
                                idxk_cache: kv_mgr.arena_base_ptr,
                                block_table: Some(idxk_bt_ptr),
                                nvis: Some(nvis_ptr + ((off + q0) * 4) as u64),
                                cand_blocks: cand_in,
                                scores_out: scr.idx_scores.dev_ptr(),
                                q_count: qc as u32,
                                gcap: gcap as u32,
                                n_heads: ih as u32,
                                id_dim: id as u32,
                                page_size: src_spec.rows_per_page as u32,
                                cand_k: if cand_in.is_some() { ncb as u32 } else { 0 },
                                cand_block_size: if cand_in.is_some() { cbs as u32 } else { 0 },
                                weight_scale,
                            },
                        )?;
                        if is_cand_src && ncb > 0 {
                            ds41.launch_cand_block_select(
                                s,
                                Ds41CandBlockSelectParams {
                                    scores: scr.idx_scores.dev_ptr(),
                                    nvis: Some(nvis_ptr + ((off + q0) * 4) as u64),
                                    cand_blocks_out: cand_span_base + (q0 * ncb * 4) as u64,
                                    q_count: qc as u32,
                                    gcap: gcap as u32,
                                    cbs: cbs as u32,
                                    cb: cb as u32,
                                    sort_ascending: true,
                                },
                            )?;
                        }
                        ds41.launch_indexer_topk_sorted(
                            s,
                            Ds41IndexerTopkSortedParams {
                                scores: scr.idx_scores.dev_ptr(),
                                nvis: Some(nvis_ptr + ((off + q0) * 4) as u64),
                                sel_out: sel_span_base + (q0 * top_k_pick * 4) as u64,
                                selm_out: Some(selm_span_base + (q0 * top_k_pick * 4) as u64),
                                q_count: qc as u32,
                                gcap: gcap as u32,
                                top_k: top_k_pick as u32,
                            },
                        )?;
                        q0 += qc;
                    }
                }
            }

            for &(slot, off, len, pos0) in &span_meta {
                let (swa_ring_ptr, swa_pos_ptr) = kv_mgr.layer_swa_ptrs(slot, l);
                let gcap = if ratio > 0 && !kv_mgr.slots[slot].page_handles.is_empty() {
                    let src_idx = kv_mgr.layer_to_source_idx[l].ok_or_else(|| {
                        ModelError::InvalidConfig(format!("missing KV source for layer {l}"))
                    })?;
                    kv_mgr.slots[slot].page_handles.len() * kv_mgr.sources[src_idx].rows_per_page
                } else {
                    0
                };
                let (
                    comp_kv_ptr,
                    comp_bt_opt,
                    comp_idx_opt,
                    comp_mask_opt,
                    comp_nvis_opt,
                    comp_page_sz,
                    comp_topk,
                ) = if ratio > 0 && gcap > 0 {
                    let src_idx = kv_mgr.layer_to_source_idx[l].ok_or_else(|| {
                        ModelError::InvalidConfig(format!("missing KV source for layer {l}"))
                    })?;
                    let src_spec = kv_mgr.sources[src_idx];
                    let (comp_bt_ptr, _) = kv_mgr.source_block_tables(slot, src_idx);
                    let idx_src_l = meta.index_source_for_layer(l).ok_or_else(|| {
                        ModelError::InvalidConfig(format!("missing index source for layer {l}"))
                    })?;
                    let top_k_pick = gcap.min(itop);
                    (
                        Some(kv_mgr.arena_base_ptr),
                        Some(comp_bt_ptr),
                        Some(scr.cached_sel[&idx_src_l].dev_ptr() + (off * itop * 4) as u64),
                        Some(scr.cached_selm[&idx_src_l].dev_ptr() + (off * itop * 4) as u64),
                        Some(nvis_ptr + (off * 4) as u64),
                        src_spec.rows_per_page as u32,
                        top_k_pick as u32,
                    )
                } else {
                    (None, None, None, None, None, 0u32, 0u32)
                };

                let total_kv_est = kv_mgr.sliding_window + comp_topk as usize;
                let num_splits = choose_decode_csa_splits(len, total_kv_est);
                let _ = pos0;

                ds41.launch_csa_flash_attn_d512_mixed(
                    s,
                    Ds41CsaFlashAttnD512MixedParams {
                        q: scr.q.dev_ptr() + (off * nh * dh * 4) as u64,
                        q_positions: Some(scr.positions_gpu.dev_ptr() + (off * 4) as u64),
                        swa_ring_bf16: Some(swa_ring_ptr),
                        swa_ring_pos: Some(swa_pos_ptr),
                        cur_kv_f32: Some(scr.kv_fq.dev_ptr() + (off * dh * 4) as u64),
                        comp_kv_nvfp4: comp_kv_ptr,
                        block_table: comp_bt_opt,
                        comp_indices: comp_idx_opt,
                        comp_mask: comp_mask_opt,
                        comp_nvis: comp_nvis_opt,
                        attn_sinks: ly.attn_sinks.map(|v| v.ptr),
                        splitk_scratch: if num_splits > 1 {
                            Some(scr.splitk_scratch.dev_ptr())
                        } else {
                            None
                        },
                        splitk_scratch_bytes: if num_splits > 1 {
                            scr.splitk_scratch.len()
                        } else {
                            0
                        },
                        out: scr.attn_o.dev_ptr() + (off * nh * dh * 4) as u64,
                        q_len: len as u32,
                        n_head: nh as u32,
                        raw_cap: kv_mgr.raw_cap as u32,
                        swa_window: kv_mgr.sliding_window as u32,
                        page_size: comp_page_sz,
                        comp_cap: gcap as u32,
                        comp_topk,
                        num_splits,
                        pos_offset: 0,
                        cur_kv_pos0: DS41_CUR_KV_POS0_FROM_QPOS,
                        scale: attn_scale,
                        apply_inv_rope: true,
                        bidir_block: false,
                        ratio: ratio as u32,
                        rope_theta,
                        yarn,
                    },
                )?;
            }

            launch_grouped_wo_a_decode(
                s,
                ds41,
                scr.attn_o.dev_ptr(),
                ly.attn_wo_a.ptr,
                ly.attn_wo_a_format,
                scr.oa.dev_ptr(),
                n,
                og,
                ogd,
                ol,
                meta.attn_o_fp8,
                Some(dscr_aux),
            )?;
            launch_dense_linear_with_q8_1(
                s,
                ds41,
                sm89,
                gemm,
                false,
                scr.oa.dev_ptr(),
                ly.attn_output_b,
                scr.attn_out.dev_ptr(),
                n,
                Some(dscr_aux),
                None,
            )?;
            apply_lora_if_present(
                s,
                ds41,
                lora,
                l,
                DenseLoraTarget::AttnOutB,
                scr.oa.dev_ptr(),
                scr.attn_out.dev_ptr(),
                n,
            )?;

            ds41.launch_hc_post_f32(
                s,
                Ds41HcPostParams {
                    delta: scr.attn_out.dev_ptr(),
                    x_state: scr.x_state.dev_ptr(),
                    hc_post: scr.hc_post.dev_ptr(),
                    hc_comb: scr.hc_comb.dev_ptr(),
                    x_out: scr.h_state.dev_ptr(),
                    num_tokens: n as u32,
                    hidden_size: d as u32,
                    hc_count: hc as u32,
                },
            )?;
            if record_timestamps {
                ds41.launch_record_globaltimer_u64(s, stamps_dev, stamp_base + 2)?;
            }

            ds41.launch_hc_pre_f32(
                s,
                Ds41HcPreParams {
                    x_state: scr.h_state.dev_ptr(),
                    hc_pre: scr.hc_pre.dev_ptr(),
                    x_collapsed_out: scr.xin.dev_ptr(),
                    num_tokens: n as u32,
                    hidden_size: d as u32,
                    hc_count: hc as u32,
                },
            )?;
            ds41.launch_rms_norm_f32(
                s,
                Ds41RmsNormParams {
                    x: scr.h_state.dev_ptr(),
                    weight: None,
                    out: scr.hc_flat_norm.dev_ptr(),
                    rows: n as u32,
                    hidden_size: (hc * d) as u32,
                    w_dtype: DType::F32,
                    eps: rms_eps,
                },
            )?;
            launch_dense_linear_with_q8_1(
                s,
                ds41,
                sm89,
                gemm,
                false,
                scr.hc_flat_norm.dev_ptr(),
                ly.hc_ffn_fn,
                scr.hc_mixes.dev_ptr(),
                n,
                Some(dscr_aux),
                None,
            )?;
            ds41.launch_hc_mix_sinkhorn_f32(
                s,
                Ds41HcMixSinkhornParams {
                    mixes: scr.hc_mixes.dev_ptr(),
                    hc_scale: ly.hc_ffn_scale.ptr,
                    hc_base: ly.hc_ffn_base.ptr,
                    x_state: None,
                    pre_override: None,
                    sublayer_out: None,
                    hc_pre_out: Some(scr.pre_state.dev_ptr()),
                    hc_post_out: Some(scr.hc_post.dev_ptr()),
                    hc_comb_out: Some(scr.hc_comb.dev_ptr()),
                    x_collapsed_out: None,
                    x_state_out: None,
                    num_tokens: n as u32,
                    hidden_size: d as u32,
                    hc_iters,
                    hc_eps,
                },
            )?;

            ds41.launch_rms_norm_f32(
                s,
                Ds41RmsNormParams {
                    x: scr.xin.dev_ptr(),
                    weight: Some(ly.ffn_norm.ptr),
                    out: scr.xn.dev_ptr(),
                    rows: n as u32,
                    hidden_size: d as u32,
                    w_dtype: DType::F32,
                    eps: rms_eps,
                },
            )?;
            if record_timestamps {
                ds41.launch_record_globaltimer_u64(s, stamps_dev, stamp_base + 3)?;
            }

            let ffn_need_q8 = (is_q_quant(ly.ffn_gate_inp)
                || is_q_quant(ly.ffn_gate_shexp)
                || is_q_quant(ly.ffn_up_shexp))
                && d.is_multiple_of(32)
                && ds41_q8_1_scratch_offsets(n, d).1 <= dscr_xn.q8_bytes;
            if ffn_need_q8 {
                quantize_decode_x_q8_1(s, ds41, scr.xn.dev_ptr(), n, d, false, dscr_xn)?;
            }

            launch_dense_linear_with_q8_1(
                s,
                ds41,
                sm89,
                gemm,
                ffn_need_q8,
                scr.xn.dev_ptr(),
                ly.ffn_gate_inp,
                scr.router_logits.dev_ptr(),
                n,
                Some(dscr_xn),
                None,
            )?;
            ds41.launch_router_sqrt_softplus_topk_f32(
                s,
                Ds41RouterTopkParams {
                    logits: scr.router_logits.dev_ptr(),
                    bias: ly.exp_probs_b.map(|v| v.ptr),
                    vl_bias: ly.exp_probs_b_vl.map(|v| v.ptr),
                    is_img: None,
                    route_bias: experts
                        .route_bias_gpu
                        .as_ref()
                        .map(|b| b.dev_ptr() + (l * ne * 4) as u64),
                    top_ids: scr.top_ids.dev_ptr(),
                    top_weights: Some(scr.top_weights.dev_ptr()),
                    num_tokens: n as u32,
                    num_experts: ne as u32,
                    top_k: nu as u32,
                    norm_topk: meta.norm_topk_prob,
                    weights_scale: meta.weights_scale as f32,
                },
            )?;
            if record_timestamps {
                ds41.launch_record_globaltimer_u64(s, stamps_dev, stamp_base + 4)?;
            }

            let hit_bytes = execute_layer_shared_and_hybrid_moe(
                rt,
                ds41,
                sm89,
                gemm,
                meta,
                l,
                ly,
                lora,
                experts,
                &mut scr.moe,
                scr.xn.dev_ptr(),
                scr.top_ids.dev_ptr(),
                scr.top_weights.dev_ptr(),
                scr.ffn_delta.dev_ptr(),
                n,
                true,
                ffn_need_q8,
                Some(dscr_xn),
                Some(dscr_aux),
                record_timestamps.then_some((stamps_dev, stamp_base)),
                cancel,
            )?;
            step_metrics.hit_exl3_bytes = step_metrics.hit_exl3_bytes.saturating_add(hit_bytes);

            ds41.launch_hc_post_f32(
                s,
                Ds41HcPostParams {
                    delta: scr.ffn_delta.dev_ptr(),
                    x_state: scr.h_state.dev_ptr(),
                    hc_post: scr.hc_post.dev_ptr(),
                    hc_comb: scr.hc_comb.dev_ptr(),
                    x_out: scr.x_state.dev_ptr(),
                    num_tokens: n as u32,
                    hidden_size: d as u32,
                    hc_count: hc as u32,
                },
            )?;
            if record_timestamps {
                ds41.launch_record_globaltimer_u64(s, stamps_dev, stamp_base + 9)?;
            }
        }

        let tail_slot = (meta.num_layers * DS41_STAMPS_PER_LAYER) as u32;
        if record_timestamps {
            ds41.launch_record_globaltimer_u64(s, stamps_dev, tail_slot)?;
        }

        if populate_drafter
            && let Some(ref mut dsp) = dspark
            && dsp.is_resident()
        {
            for &(slot, off, len, pos0) in &span_meta {
                dsp.feed_main_hidden(
                    rt,
                    ds41,
                    sm89,
                    gemm,
                    meta,
                    lora,
                    slot,
                    scr.dspark_targets.dev_ptr() + (off * 3 * d * 4) as u64,
                    pos0,
                    len,
                )?;
            }
        }

        if record_timestamps {
            ds41.launch_record_globaltimer_u64(s, stamps_dev, tail_slot + 1)?;
        }
        ds41.launch_hc_pre_f32(
            s,
            Ds41HcPreParams {
                x_state: scr.x_state.dev_ptr(),
                hc_pre: scr.pre_state.dev_ptr(),
                x_collapsed_out: scr.xin.dev_ptr(),
                num_tokens: n as u32,
                hidden_size: d as u32,
                hc_count: hc as u32,
            },
        )?;
        ds41.launch_rms_norm_f32(
            s,
            Ds41RmsNormParams {
                x: scr.xin.dev_ptr(),
                weight: Some(dense.output_norm.ptr),
                out: scr.xn.dev_ptr(),
                rows: n as u32,
                hidden_size: d as u32,
                w_dtype: DType::F32,
                eps: rms_eps,
            },
        )?;
        launch_dense_linear_with_q8_1(
            s,
            ds41,
            sm89,
            gemm,
            false,
            scr.xn.dev_ptr(),
            dense.output_weight,
            scr.logits.dev_ptr(),
            n,
            Some(dscr_xn),
            None,
        )?;
        let stamp_count = ds41_decode_stamp_count(meta.num_layers);
        if record_timestamps {
            ds41.launch_record_globaltimer_u64(s, stamps_dev, tail_slot + 2)?;
            rt.copy_dtoh_pinned_async(
                &mut scr.decode_stamps_host,
                0,
                stamps_dev,
                stamp_count * 8,
                s,
            )?;
        }
        let mut all_logits = vec![0.0f32; n * meta.vocab_size];
        rt.copy_dtoh_sync(&mut all_logits, scr.logits.dev_ptr())?;
        if record_timestamps {
            step_metrics.timestamps = Some(read_stamps_u64(&scr.decode_stamps_host, stamp_count));
        }

        for &(slot, _off, len, pos0) in &span_meta {
            kv_mgr.slots[slot].seq_len = pos0 + len;
            if kv_mgr.slots[slot]
                .seq_len
                .is_multiple_of(crate::deepseek_v4::kv::DS41_PARK_PAGE_TOKENS)
            {
                let dsp_bytes = if let Some(ref dsp) = dspark {
                    dsp.export_slot_running_bytes(rt, slot)?
                } else {
                    vec![
                        0u8;
                        crate::deepseek_v4::kv::DS41_DSPARK_STAGES
                            * (crate::deepseek_v4::kv::DS41_DSPARK_SWA_WIN
                                + crate::deepseek_v4::kv::DS41_SWA_SLACK)
                            * (meta.head_dim * 2 + 4)
                            + 3 * meta.hidden_size * 4
                    ]
                };
                kv_mgr.save_page_boundary_checkpoint(rt, slot, engram.as_deref(), dsp_bytes)?;
            }
        }

        Ok(all_logits)
    })();

    if res.is_err() {
        let _ = rt.blocking_sync_copy();
        let _ = rt.blocking_sync_compute();
    }
    scr.drain_all_async();
    if let Some(batch) = cur_engram_batch.take() {
        let _ = batch.wait();
    }
    let all_logits = res?;
    Ok((
        all_logits,
        experts.total_hits.saturating_sub(h0),
        experts.total_misses.saturating_sub(m0),
        step_metrics,
    ))
}
