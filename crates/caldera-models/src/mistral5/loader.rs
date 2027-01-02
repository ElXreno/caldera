use super::aux_kernels::AuxKernelLib;
use super::{
    ActivationScratch, BASE_SCRATCH_CHUNK, BELL_PREFILL_BANK_TASKS, BlockWeightPtrs,
    GpuTimestampProfile, MAX_BATCH, MAX_DRAFT_CHAIN_DEPTH, MAX_GRAPH_TOKENS, MAX_LOGITS_BATCH,
    MAX_VERIFY_REPLAY, MISTRAL5_CUSTOM_SLOT_WEIGHTS, Mistral5LoadOptions, Mistral5Model,
    Mistral5PhaseProfile, Mistral5VheadStats, Mistral5VisionState, MoeWeightPtrs, MtpWeightPtrs,
    SeqRuntimeState, StepParamBuffers, SubPhaseTimers, VisionEncoder, VisionEncoderConfig,
    VisionMediaCache, init_layer_gpu_timings, resolve_max_prompt_chunk,
};
use crate::backend::{ModelTopology, PosEncodingKind, SideTableSchema};
use crate::common::adapters::{RuntimeAdapterSlots, compute_adapter_identity_hash};
use crate::common::arena_host::{
    BasaltDiskFallback, DEFAULT_DEMAND_EMBD_CACHE_ROWS, DensePlanner, HostTokenEmbd,
    capture_mem_audit, decide_host_load_tightness, ensure_two_sided_kv_sbs_mapped,
    lend_free_sbs_to_experts, load_host_vmm_experts_from_basalt_with_fallback, reclaim_expert_sbs,
    two_sided_kv_sbs_need_mapping, upload_dense_slab_from_basalt, usable_live_vmm_slabs,
};
use crate::common::kv::{PrefixBundleDims, park_prefix_block_common, restore_prefix_block_common};
use crate::common::moe::{
    HostBrokerRegistration, HostExpertStoreEvictor, VramOwnerGuard, WarmShadowEvictor,
    adjust_vram_slot_weights_for_host_residency, detect_mxfp4_down_colmajor,
    poll_and_sync_promotions_common, register_store_on_shared_bell, resolve_or_spawn_shared_bell,
    schedule_async_promotions_common, seed_expert_cache_to_vram,
};
use crate::common::spec::{DRAFT_VOCAB_DYN_CAP, DraftVocabState, kept_token_count};
use crate::common::vision::{PinnedVisionWeights, VisionPinGate};
use crate::common::{
    COARSE_VRAM_SLAB_BYTES, KV_HEADROOM_SUPERBLOCKS, MatrixWeightPtr, SUPERBLOCK_BYTES,
    TENSOR_ALIGN, align_up,
};
use crate::mistral5_profile::MISTRAL5_RANKED_EXPERTS;
use crate::{Mistral5BlockKind, Mistral5BlockSpec, Mistral5Config, ModelConfig, ModelError};
use caldera_cpu::BellControlBlock;
use caldera_cuda::{
    CuDevicePtr, CuStream, CudaError, CudaRuntime, CudaRuntimeRef, DEFAULT_FINE_HOST_CHUNK_BYTES,
    GdpCommitLayerWeights, GpuBuffer, HostExpertDiskFallback, HostVmmExpertStore, KernelLibrary,
    MISTRAL5_HOST_CHUNK_BYTES, MXFP4_QUANT3_BLOCK_BYTES, MappedBellBuffer, MxFp8PairPackParams,
    MxHeadProxyPackParams, MxHeadProxyPackSubsetParams, NvrtcGemmBackend, OwnedCuEvent,
    OwnedCuStream, PinnedHostMmap, SDSA_KEY_PANEL_BYTES, SDSA_KEY_PANEL_KEYS,
    SDSA_QUERY_PANEL_ROW_BYTES, SDSA_TOPK_RUNNING_SAMPLED_MAX_TOP_K, SideStreamForkJoin,
    TwoSidedSuperblockArena, VramBroker, WarmGpuSlice, WarmRamBundle, mx_head_proxy_bytes,
    mxfp8_planes_bytes,
};
use caldera_formats::{Abl4File, BasaltFile, DenseLoraFile, ExpertLayoutTable, WeightFormat};
use caldera_hal::{
    DType, EvictionTier, HardwareCaps, RamBudgetController, log_info, read_mem_snapshot,
};
use caldera_io::SharedUringDiskFallback;
use caldera_kv::{
    AsyncPromotionOp, BlockHash, CachePhase, ExpertCacheBank, GdpCheckpointHandle,
    GdpCheckpointPool, K_VICTIM_HALF_LIFE, KvPageHandle, KvPageLayout, KvSlotKind, KvSlotSchema,
    PagedKvAllocator, PrefixDag, RunningStateRegion, RunningStateSchema, SeededSlot,
};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

fn pack_paired_down_weights(
    rt: &Arc<CudaRuntime>,
    kernels: &KernelLibrary,
    blocks: &mut [BlockWeightPtrs],
    mtp_weights: &mut Option<MtpWeightPtrs>,
) -> Result<(), ModelError> {
    if !rt.caps().fp8_tc {
        return Ok(());
    }
    let eligible = |w: MatrixWeightPtr| -> Option<usize> {
        if w.dtype == DType::MxFp8 && w.rows.is_multiple_of(16) && w.cols.is_multiple_of(512) {
            Some(w.rows * (w.cols / 128) * 132)
        } else {
            None
        }
    };
    let mut max_bytes = 0usize;
    for blk in blocks.iter() {
        match blk {
            BlockWeightPtrs::Gdp { moe: Some(m), .. }
            | BlockWeightPtrs::Sdsa { moe: Some(m), .. } => {
                if let Some(b) = eligible(m.shexp_down) {
                    max_bytes = max_bytes.max(b);
                }
            }
            BlockWeightPtrs::Mlp { ffn_down, .. } => {
                if let Some(b) = eligible(*ffn_down) {
                    max_bytes = max_bytes.max(b);
                }
            }
            _ => {}
        }
    }
    if let Some(mtp) = mtp_weights.as_ref()
        && let Some(b) = eligible(mtp.shexp_down)
    {
        max_bytes = max_bytes.max(b);
    }
    if max_bytes == 0 {
        return Ok(());
    }
    let tmp = GpuBuffer::alloc(rt, max_bytes)?;
    let d_flag = GpuBuffer::alloc_zeroed(rt, 4, rt.compute_stream)?;
    let pack_one = |w: &mut MatrixWeightPtr| -> Result<(), ModelError> {
        let Some(bytes) = eligible(*w) else {
            return Ok(());
        };
        kernels.mxfp8_pair_layout_pack(
            rt.compute_stream,
            MxFp8PairPackParams {
                src: w.ptr,
                dst: tmp.dev_ptr(),
                invalid_flag: d_flag.dev_ptr(),
                n: w.rows as u32,
                k: w.cols as u32,
                enable_pdl: true,
            },
        )?;
        let mut flag = [1u32];
        d_flag.copy_to_slice_async(0, &mut flag, rt.compute_stream)?;
        rt.blocking_sync_compute()?;
        if flag[0] == 0 {
            rt.copy_dtod_async(w.ptr, tmp.dev_ptr(), bytes, rt.compute_stream)?;
            w.paired = true;
        }
        Ok(())
    };
    for blk in blocks.iter_mut() {
        match blk {
            BlockWeightPtrs::Gdp { moe: Some(m), .. }
            | BlockWeightPtrs::Sdsa { moe: Some(m), .. } => {
                pack_one(&mut m.shexp_down)?;
            }
            BlockWeightPtrs::Mlp { ffn_down, .. } => {
                pack_one(ffn_down)?;
            }
            _ => {}
        }
    }
    if let Some(mtp) = mtp_weights.as_mut() {
        pack_one(&mut mtp.shexp_down)?;
    }
    rt.blocking_sync_compute()?;
    Ok(())
}

fn build_gdp_commit_weights_buf(
    rt: &Arc<CudaRuntime>,
    blocks: &[BlockWeightPtrs],
    n_gdp: usize,
) -> Result<GpuBuffer, ModelError> {
    if n_gdp == 0 {
        return Ok(GpuBuffer::empty(rt));
    }
    let mut layers = vec![GdpCommitLayerWeights::default(); n_gdp];
    for blk in blocks {
        if let BlockWeightPtrs::Gdp {
            gdp_idx,
            gdp_conv,
            gdp_a_log,
            gdp_dt_bias,
            ..
        } = *blk
            && gdp_idx < n_gdp
        {
            layers[gdp_idx] = GdpCommitLayerWeights {
                conv_w: gdp_conv,
                a_log: gdp_a_log,
                dt_bias: gdp_dt_bias,
            };
        }
    }
    let bytes = n_gdp * std::mem::size_of::<GdpCommitLayerWeights>();
    let buf = GpuBuffer::alloc(rt, bytes)?;
    rt.copy_htod_sync(buf.dev_ptr(), &layers)?;
    Ok(buf)
}

fn plan_mistral5_dense_only(
    basalt: &BasaltFile,
    m5_config: &Mistral5Config,
) -> Result<DensePlanner, ModelError> {
    let mut planner = DensePlanner::new();
    let _ = planner.plan_matrix(basalt, "output")?;
    let _ = planner.plan_vec_f32(basalt, "output_norm")?;
    let _ = planner.plan_vec_f32(basalt, "readout")?;
    let plan_moe_only = |planner: &mut DensePlanner, pfx: &str| -> Result<(), ModelError> {
        let _ = planner.plan_vec_f32(basalt, &format!("{pfx}moe_read"))?;
        let _ = planner.plan_vec_f32(basalt, &format!("{pfx}moe_norm"))?;
        let _ = planner.plan_matrix(basalt, &format!("{pfx}moe_router"))?;
        let _ = planner.plan_vec_f32(basalt, &format!("{pfx}moe_router_bias"))?;
        let _ = planner.plan_matrix(basalt, &format!("{pfx}moe_lat_down"))?;
        let _ = planner.plan_vec_f32(basalt, &format!("{pfx}moe_lat_norm"))?;
        let _ = planner.plan_matrix(basalt, &format!("{pfx}moe_lat_up"))?;
        let _ = planner.plan_vec_f32(basalt, &format!("{pfx}ffn_read"))?;
        let _ = planner.plan_vec_f32(basalt, &format!("{pfx}ffn_norm"))?;
        let _ = planner.plan_vec_f32(basalt, &format!("{pfx}ffn_write"))?;
        let _ = planner.plan_vec_f32(basalt, &format!("{pfx}ffn_retain"))?;
        let _ = planner.plan_matrix(basalt, &format!("{pfx}shexp_up"))?;
        let _ = planner.plan_matrix(basalt, &format!("{pfx}shexp_down"))?;
        Ok(())
    };
    for &b in &m5_config.blocks {
        let pfx = format!("blk.{}.", b.layer_idx);
        match b.kind {
            Mistral5BlockKind::Gdp => {
                if b.moe_idx.is_some() {
                    plan_moe_only(&mut planner, &pfx)?;
                }
                let _ = planner.plan_vec_f32(basalt, &format!("{pfx}attn_read"))?;
                let _ = planner.plan_vec_f32(basalt, &format!("{pfx}attn_norm"))?;
                let _ = planner.plan_vec_f32(basalt, &format!("{pfx}attn_write"))?;
                let _ = planner.plan_vec_f32(basalt, &format!("{pfx}attn_retain"))?;
                let _ = planner.plan_matrix(basalt, &format!("{pfx}gdp_in"))?;
                let _ = planner.plan_matrix(basalt, &format!("{pfx}gdp_ab"))?;
                let _ = planner.plan_vec_f32(basalt, &format!("{pfx}gdp_conv"))?;
                let _ = planner.plan_vec_f32(basalt, &format!("{pfx}gdp_a_log"))?;
                let _ = planner.plan_vec_f32(basalt, &format!("{pfx}gdp_dt_bias"))?;
                let _ = planner.plan_vec_f32(basalt, &format!("{pfx}gdp_norm"))?;
                let _ = planner.plan_matrix(basalt, &format!("{pfx}gdp_out"))?;
            }
            Mistral5BlockKind::Sdsa => {
                if b.moe_idx.is_some() {
                    plan_moe_only(&mut planner, &pfx)?;
                }
                let _ = planner.plan_vec_f32(basalt, &format!("{pfx}attn_read"))?;
                let _ = planner.plan_vec_f32(basalt, &format!("{pfx}attn_norm"))?;
                let _ = planner.plan_vec_f32(basalt, &format!("{pfx}attn_write"))?;
                let _ = planner.plan_vec_f32(basalt, &format!("{pfx}attn_retain"))?;
                let _ = planner.plan_matrix(basalt, &format!("{pfx}attn_qkv"))?;
                let _ = planner.plan_matrix(basalt, &format!("{pfx}attn_out"))?;
                let _ = planner.plan_matrix(basalt, &format!("{pfx}idx_q"))?;
                let _ = planner.plan_matrix(basalt, &format!("{pfx}idx_kw"))?;
                let _ = planner.plan_vec_f32(basalt, &format!("{pfx}idx_q_norm"))?;
                let _ = planner.plan_vec_f32(basalt, &format!("{pfx}idx_q_norm_b"))?;
                let _ = planner.plan_vec_f32(basalt, &format!("{pfx}idx_k_norm"))?;
                let _ = planner.plan_vec_f32(basalt, &format!("{pfx}idx_k_norm_b"))?;
            }
            Mistral5BlockKind::Mlp => {
                let _ = planner.plan_vec_f32(basalt, &format!("{pfx}ffn_read"))?;
                let _ = planner.plan_vec_f32(basalt, &format!("{pfx}ffn_norm"))?;
                let _ = planner.plan_vec_f32(basalt, &format!("{pfx}ffn_write"))?;
                let _ = planner.plan_vec_f32(basalt, &format!("{pfx}ffn_retain"))?;
                let _ = planner.plan_matrix(basalt, &format!("{pfx}ffn_up"))?;
                let _ = planner.plan_matrix(basalt, &format!("{pfx}ffn_down"))?;
            }
        }
    }
    if m5_config.nextn_predict_layers > 0 && basalt.tensor("mtp.eh_proj").is_some() {
        let _ = planner.plan_vec_f32(basalt, "mtp.enorm")?;
        let _ = planner.plan_vec_f32(basalt, "mtp.hnorm")?;
        let _ = planner.plan_matrix(basalt, "mtp.eh_proj")?;
        let _ = planner.plan_vec_f32(basalt, "mtp.attn_norm")?;
        let _ = planner.plan_matrix(basalt, "mtp.attn_qkv")?;
        let _ = planner.plan_matrix(basalt, "mtp.attn_out")?;
        let _ = planner.plan_matrix(basalt, "mtp.idx_q")?;
        let _ = planner.plan_matrix(basalt, "mtp.idx_kw")?;
        let _ = planner.plan_vec_f32(basalt, "mtp.idx_q_norm")?;
        let _ = planner.plan_vec_f32(basalt, "mtp.idx_q_norm_b")?;
        let _ = planner.plan_vec_f32(basalt, "mtp.idx_k_norm")?;
        let _ = planner.plan_vec_f32(basalt, "mtp.idx_k_norm_b")?;
        let _ = planner.plan_vec_f32(basalt, "mtp.ffn_norm")?;
        let _ = planner.plan_vec_f32(basalt, "mtp.moe_norm")?;
        let _ = planner.plan_matrix(basalt, "mtp.moe_router")?;
        let _ = planner.plan_vec_f32(basalt, "mtp.moe_router_bias")?;
        let _ = planner.plan_matrix(basalt, "mtp.moe_lat_down")?;
        let _ = planner.plan_vec_f32(basalt, "mtp.moe_lat_norm")?;
        let _ = planner.plan_matrix(basalt, "mtp.moe_lat_up")?;
        let _ = planner.plan_matrix(basalt, "mtp.shexp_up")?;
        let _ = planner.plan_matrix(basalt, "mtp.shexp_down")?;
        let _ = planner.plan_vec_f32(basalt, "mtp.norm")?;
    }
    Ok(planner)
}

fn compute_decode_dense_read_bytes(basalt: &BasaltFile, m5_config: &Mistral5Config) -> u64 {
    let mut sum = 0u64;
    let mut add = |name: &str| {
        if let Some(meta) = basalt.tensor(name) {
            sum = sum.saturating_add(meta.bytes);
        }
    };
    add("output_norm");
    add("readout");
    for &b in &m5_config.blocks {
        let pfx = format!("blk.{}.", b.layer_idx);
        match b.kind {
            Mistral5BlockKind::Gdp => {
                if b.moe_idx.is_some() {
                    for suf in [
                        "moe_read",
                        "moe_norm",
                        "moe_router",
                        "moe_router_bias",
                        "moe_lat_down",
                        "moe_lat_norm",
                        "moe_lat_up",
                        "ffn_read",
                        "ffn_norm",
                        "ffn_write",
                        "ffn_retain",
                        "shexp_up",
                        "shexp_down",
                    ] {
                        add(&format!("{pfx}{suf}"));
                    }
                }
                for suf in [
                    "attn_read",
                    "attn_norm",
                    "attn_write",
                    "attn_retain",
                    "gdp_in",
                    "gdp_ab",
                    "gdp_conv",
                    "gdp_a_log",
                    "gdp_dt_bias",
                    "gdp_norm",
                    "gdp_out",
                ] {
                    add(&format!("{pfx}{suf}"));
                }
            }
            Mistral5BlockKind::Sdsa => {
                if b.moe_idx.is_some() {
                    for suf in [
                        "moe_read",
                        "moe_norm",
                        "moe_router",
                        "moe_router_bias",
                        "moe_lat_down",
                        "moe_lat_norm",
                        "moe_lat_up",
                        "ffn_read",
                        "ffn_norm",
                        "ffn_write",
                        "ffn_retain",
                        "shexp_up",
                        "shexp_down",
                    ] {
                        add(&format!("{pfx}{suf}"));
                    }
                }
                for suf in [
                    "attn_read",
                    "attn_norm",
                    "attn_write",
                    "attn_retain",
                    "attn_qkv",
                    "attn_out",
                    "idx_q",
                    "idx_kw",
                    "idx_q_norm",
                    "idx_q_norm_b",
                    "idx_k_norm",
                    "idx_k_norm_b",
                ] {
                    add(&format!("{pfx}{suf}"));
                }
            }
            Mistral5BlockKind::Mlp => {
                for suf in [
                    "ffn_read",
                    "ffn_norm",
                    "ffn_write",
                    "ffn_retain",
                    "ffn_up",
                    "ffn_down",
                ] {
                    add(&format!("{pfx}{suf}"));
                }
            }
        }
    }
    sum
}

#[allow(clippy::too_many_arguments)]
fn build_mistral5_topology(
    m5_config: &Mistral5Config,
    kv_dtype: DType,
    kv_layout: &KvPageLayout,
    has_mtp: bool,
    ckpt_bytes: usize,
    embd_row_bytes: usize,
    n_expert_layers: usize,
    expert_count: usize,
    expert_blob_bytes: usize,
) -> ModelTopology {
    let sdsa_layers: Vec<usize> = m5_config
        .blocks
        .iter()
        .filter(|b| b.kind == Mistral5BlockKind::Sdsa)
        .map(|b| b.layer_idx)
        .collect();
    let (sdsa_kv_dtype, sdsa_kv_bits) = if kv_dtype == DType::Bf16 {
        (DType::Bf16, 16u8)
    } else {
        (DType::MxFp8, 0u8)
    };
    let mut kv_slots = vec![
        KvSlotSchema {
            name: "sdsa_kv".to_string(),
            layer_indices: sdsa_layers.clone(),
            kind: KvSlotKind::SeparateKv {
                k_dtype: sdsa_kv_dtype,
                v_dtype: sdsa_kv_dtype,
                kv_heads: m5_config.attn_head_count_kv.max(1),
                head_dim: m5_config.attn_head_dim.max(1),
                k_bits: sdsa_kv_bits,
                v_bits: sdsa_kv_bits,
            },
            page_tokens: kv_layout.tokens_per_page,
            sliding_window: None,
        },
        KvSlotSchema {
            name: "sdsa_indexer".to_string(),
            layer_indices: sdsa_layers,
            kind: KvSlotKind::SparseIndexer {
                index_dim: m5_config.idx_head_dim.max(1),
                heads: 1,
                dtype: DType::MxFp8,
            },
            page_tokens: kv_layout.tokens_per_page,
            sliding_window: None,
        },
    ];
    if has_mtp {
        kv_slots.push(KvSlotSchema {
            name: "mtp_kv".to_string(),
            layer_indices: vec![m5_config.blocks.len()],
            kind: KvSlotKind::DrafterKv {
                depth: m5_config.nextn_predict_layers.max(1),
                kv_heads: m5_config.attn_head_count_kv.max(1),
                head_dim: m5_config.attn_head_dim.max(1),
                dtype: sdsa_kv_dtype,
            },
            page_tokens: kv_layout.tokens_per_page,
            sliding_window: None,
        });
    }
    let running_state = if ckpt_bytes > 0 {
        let align = if ckpt_bytes.is_multiple_of(256) {
            256
        } else if ckpt_bytes.is_multiple_of(64) {
            64
        } else {
            16
        };
        RunningStateSchema {
            regions: vec![RunningStateRegion {
                name: "gdp_s".to_string(),
                byte_len: ckpt_bytes,
                align,
            }],
        }
    } else {
        RunningStateSchema::default()
    };
    let side_tables = vec![SideTableSchema {
        name: "token_embd".to_string(),
        entry_bytes: embd_row_bytes,
        num_entries: m5_config.vocab_size,
        o_direct_async: false,
    }];
    let expert_layout = if n_expert_layers > 0 && expert_count > 0 && expert_blob_bytes > 0 {
        Some(ExpertLayoutTable::Uniform {
            num_layers: n_expert_layers,
            num_experts: expert_count,
            format: WeightFormat::MxFp4,
            expert_bytes: expert_blob_bytes,
        })
    } else {
        None
    };
    ModelTopology {
        model_id: m5_config.name.clone(),
        num_weight_layers: m5_config.blocks.len() + usize::from(has_mtp),
        num_exec_slots: m5_config.blocks.len(),
        residual_streams: m5_config.residual_stream_count.max(1),
        max_batch_slots: MAX_BATCH,
        max_context_len: m5_config.context_length,
        vocab_size: m5_config.vocab_size,
        pos_encoding: PosEncodingKind::Linear1D,
        kv_slots,
        running_state,
        side_tables,
        expert_layout,
    }
}

fn open_basalt_with_trunks(
    basalt_path: &Path,
    trunk_overlays: &[PathBuf],
) -> Result<BasaltFile, ModelError> {
    let mut basalt = BasaltFile::open(basalt_path)?;
    for overlay in trunk_overlays {
        let count = basalt.apply_trunk_overlay(overlay)?;
        log_info(
            "mistral5",
            &format!("trunk overlay path={} matrices={count}", overlay.display()),
        );
    }
    Ok(basalt)
}

impl Mistral5Model {
    pub fn load_basalt(
        rt: impl CudaRuntimeRef,
        kernels: Arc<KernelLibrary>,
        gemm: Arc<NvrtcGemmBackend>,
        basalt_path: impl AsRef<Path>,
        opts: Mistral5LoadOptions,
    ) -> Result<Self, ModelError> {
        Self::open(rt, kernels, gemm, basalt_path, opts)
    }

    pub fn open(
        rt: impl CudaRuntimeRef,
        kernels: Arc<KernelLibrary>,
        gemm: Arc<NvrtcGemmBackend>,
        basalt_path: impl AsRef<Path>,
        opts: Mistral5LoadOptions,
    ) -> Result<Self, ModelError> {
        let rt = rt.into_runtime_arc();
        let load_t0 = Instant::now();
        rt.bind_current_thread()?;
        let basalt_path = basalt_path.as_ref().to_path_buf();
        let trunk_overlays = opts.trunk_overlays.clone();
        let basalt = open_basalt_with_trunks(&basalt_path, &trunk_overlays)?;
        if opts.verify_section_checksums {
            for sec in basalt.sections() {
                if !basalt.verify_section_sha256(&sec.name)? {
                    return Err(ModelError::InvalidConfig(format!(
                        "basalt section {} sha256 mismatch",
                        sec.name
                    )));
                }
            }
        }

        let m5_config = Mistral5Config::from_basalt(&basalt)?;
        let effective_kv_dtype = DType::MxFp8;
        let model_config =
            ModelConfig::from_mistral5(m5_config.name.clone(), &m5_config, effective_kv_dtype);
        let aux = AuxKernelLib::load(&rt, opts.nvrtc_cache_dir.as_deref())?;

        let layout = basalt
            .experts_layout
            .as_ref()
            .ok_or_else(|| ModelError::InvalidConfig("basalt missing experts.layout".into()))?;
        let n_expert_layers = layout.entries.len();
        let expert_count = layout.n_expert;
        let expert_blob_bytes = layout.entries[0].blob_bytes as usize;
        let expert_up_bytes = expert_blob_bytes / 2;
        let cold_weights_bytes = layout.total_bytes;
        let vision_cfg = if let Some(ref v_meta) = m5_config.vision
            && basalt.tensor("v.patch_embd").is_some()
        {
            Some(VisionEncoderConfig::from_pack_meta(
                v_meta,
                m5_config.hidden_size,
                m5_config.rms_eps,
            )?)
        } else {
            None
        };
        let vision_host_est = vision_cfg
            .as_ref()
            .map(PinnedVisionWeights::estimated_host_bytes)
            .unwrap_or(0) as u64;
        let inactive_layer = (!opts.use_mtp && n_expert_layers > m5_config.expert_layer_count)
            .then_some(n_expert_layers - 1);
        let inactive_layer_bytes = inactive_layer
            .and_then(|l| layout.entry(l))
            .map_or(0u64, |e| e.blob_bytes.saturating_mul(expert_count as u64));
        let active_cold_bytes = cold_weights_bytes.saturating_sub(inactive_layer_bytes);

        let mut load_mem_checkpoints = Vec::with_capacity(5);
        load_mem_checkpoints.push(capture_mem_audit("before_embd", Some(&rt)));

        let embd_t0 = Instant::now();
        let token_embd_meta = basalt
            .tensor("token_embd")
            .ok_or_else(|| ModelError::MissingTensor("token_embd".into()))?
            .clone();
        let embd_bytes = m5_config.vocab_size * m5_config.hidden_size * 2;
        let (existing_broker_bytes, broker_max_ram) = if let Some(ref hb) = opts.host_memory_broker
        {
            (
                hb.snapshot().total_tracked_bytes() as u64,
                hb.max_ram_override(),
            )
        } else {
            (0u64, None)
        };
        let eff_max_ram = match (opts.max_ram_bytes, broker_max_ram) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        let tightness = decide_host_load_tightness(
            eff_max_ram,
            existing_broker_bytes,
            active_cold_bytes,
            embd_bytes as u64,
            if vision_cfg.is_some() {
                vision_host_est
            } else {
                0
            },
        );
        let vision_on_demand = vision_cfg.is_some() && tightness.vision_on_demand;
        let vision_eager_est = if vision_on_demand { 0 } else { vision_host_est };
        let tight_for_pinned_embd = tightness.embd_demand_lru;
        let host_embd = if tight_for_pinned_embd {
            let embd = HostTokenEmbd::open_demand_lru_from_basalt(
                &basalt,
                &token_embd_meta,
                m5_config.vocab_size,
                m5_config.hidden_size,
                DEFAULT_DEMAND_EMBD_CACHE_ROWS,
            )?;
            let cache_mib = embd.host_bytes() >> 20;
            let saved_mib = embd_bytes.saturating_sub(embd.host_bytes()) >> 20;
            log_info(
                "ram",
                &format!("using demand-LRU token_embd cache_mib={cache_mib} saved_mib={saved_mib}"),
            );
            embd
        } else {
            HostTokenEmbd::load_from_basalt(
                &rt,
                &basalt,
                &token_embd_meta,
                m5_config.vocab_size,
                m5_config.hidden_size,
                embd_bytes.saturating_add(active_cold_bytes as usize),
            )?
        };
        let load_embd_ms = embd_t0.elapsed().as_secs_f64() * 1000.0;
        let max_prompt_chunk = resolve_max_prompt_chunk(m5_config.hidden_size, rt.info.vram_total);
        let embd_gather_host = PinnedHostMmap::alloc_and_register(
            &rt,
            max_prompt_chunk * m5_config.hidden_size * 2,
            0,
        )?;

        let mut planner = DensePlanner::new();
        let (_, output_w_rel) = planner.plan_matrix(&basalt, "output")?;
        let out_norm_off = planner.plan_vec_f32(&basalt, "output_norm")?;
        let readout_off = planner.plan_vec_f32(&basalt, "readout")?;

        struct PlannedMoe {
            moe_idx: usize,
            moe_read: usize,
            moe_norm: usize,
            moe_router: MatrixWeightPtr,
            moe_router_bias: usize,
            moe_lat_down: MatrixWeightPtr,
            moe_lat_norm: usize,
            moe_lat_up: MatrixWeightPtr,
            ffn_read: usize,
            ffn_norm: usize,
            ffn_write: usize,
            ffn_retain: usize,
            shexp_up: MatrixWeightPtr,
            shexp_down: MatrixWeightPtr,
        }
        enum PlannedBlock {
            Gdp {
                spec: Mistral5BlockSpec,
                gdp_idx: usize,
                attn_read: usize,
                attn_norm: usize,
                attn_write: usize,
                attn_retain: usize,
                gdp_in: MatrixWeightPtr,
                gdp_ab: MatrixWeightPtr,
                gdp_conv: usize,
                gdp_a_log: usize,
                gdp_dt_bias: usize,
                gdp_norm: usize,
                gdp_out: MatrixWeightPtr,
                moe: Option<PlannedMoe>,
            },
            Sdsa {
                spec: Mistral5BlockSpec,
                sdsa_idx: usize,
                attn_read: usize,
                attn_norm: usize,
                attn_write: usize,
                attn_retain: usize,
                attn_qkv: MatrixWeightPtr,
                attn_out: MatrixWeightPtr,
                idx_q: MatrixWeightPtr,
                idx_kw: MatrixWeightPtr,
                idx_q_norm: usize,
                idx_q_norm_b: usize,
                idx_k_norm: usize,
                idx_k_norm_b: usize,
                moe: Option<PlannedMoe>,
            },
            Mlp {
                spec: Mistral5BlockSpec,
                ffn_read: usize,
                ffn_norm: usize,
                ffn_write: usize,
                ffn_retain: usize,
                ffn_up: MatrixWeightPtr,
                ffn_down: MatrixWeightPtr,
            },
        }

        let plan_moe = |planner: &mut DensePlanner,
                        pfx: &str,
                        moe_idx: usize|
         -> Result<PlannedMoe, ModelError> {
            Ok(PlannedMoe {
                moe_idx,
                moe_read: planner.plan_vec_f32(&basalt, &format!("{pfx}moe_read"))?,
                moe_norm: planner.plan_vec_f32(&basalt, &format!("{pfx}moe_norm"))?,
                moe_router: planner.plan_matrix(&basalt, &format!("{pfx}moe_router"))?.1,
                moe_router_bias: planner.plan_vec_f32(&basalt, &format!("{pfx}moe_router_bias"))?,
                moe_lat_down: planner
                    .plan_matrix(&basalt, &format!("{pfx}moe_lat_down"))?
                    .1,
                moe_lat_norm: planner.plan_vec_f32(&basalt, &format!("{pfx}moe_lat_norm"))?,
                moe_lat_up: planner.plan_matrix(&basalt, &format!("{pfx}moe_lat_up"))?.1,
                ffn_read: planner.plan_vec_f32(&basalt, &format!("{pfx}ffn_read"))?,
                ffn_norm: planner.plan_vec_f32(&basalt, &format!("{pfx}ffn_norm"))?,
                ffn_write: planner.plan_vec_f32(&basalt, &format!("{pfx}ffn_write"))?,
                ffn_retain: planner.plan_vec_f32(&basalt, &format!("{pfx}ffn_retain"))?,
                shexp_up: planner.plan_matrix(&basalt, &format!("{pfx}shexp_up"))?.1,
                shexp_down: planner.plan_matrix(&basalt, &format!("{pfx}shexp_down"))?.1,
            })
        };

        let mut planned_blocks = Vec::with_capacity(m5_config.blocks.len());
        for &b in &m5_config.blocks {
            let pfx = format!("blk.{}.", b.layer_idx);
            match b.kind {
                Mistral5BlockKind::Gdp => {
                    let moe = if let Some(mi) = b.moe_idx {
                        Some(plan_moe(&mut planner, &pfx, mi)?)
                    } else {
                        None
                    };
                    planned_blocks.push(PlannedBlock::Gdp {
                        spec: b,
                        gdp_idx: b.gdp_idx.unwrap(),
                        attn_read: planner.plan_vec_f32(&basalt, &format!("{pfx}attn_read"))?,
                        attn_norm: planner.plan_vec_f32(&basalt, &format!("{pfx}attn_norm"))?,
                        attn_write: planner.plan_vec_f32(&basalt, &format!("{pfx}attn_write"))?,
                        attn_retain: planner.plan_vec_f32(&basalt, &format!("{pfx}attn_retain"))?,
                        gdp_in: planner.plan_matrix(&basalt, &format!("{pfx}gdp_in"))?.1,
                        gdp_ab: planner.plan_matrix(&basalt, &format!("{pfx}gdp_ab"))?.1,
                        gdp_conv: planner.plan_vec_f32(&basalt, &format!("{pfx}gdp_conv"))?,
                        gdp_a_log: planner.plan_vec_f32(&basalt, &format!("{pfx}gdp_a_log"))?,
                        gdp_dt_bias: planner.plan_vec_f32(&basalt, &format!("{pfx}gdp_dt_bias"))?,
                        gdp_norm: planner.plan_vec_f32(&basalt, &format!("{pfx}gdp_norm"))?,
                        gdp_out: planner.plan_matrix(&basalt, &format!("{pfx}gdp_out"))?.1,
                        moe,
                    });
                }
                Mistral5BlockKind::Sdsa => {
                    let moe = if let Some(mi) = b.moe_idx {
                        Some(plan_moe(&mut planner, &pfx, mi)?)
                    } else {
                        None
                    };
                    planned_blocks.push(PlannedBlock::Sdsa {
                        spec: b,
                        sdsa_idx: b.sdsa_idx.unwrap(),
                        attn_read: planner.plan_vec_f32(&basalt, &format!("{pfx}attn_read"))?,
                        attn_norm: planner.plan_vec_f32(&basalt, &format!("{pfx}attn_norm"))?,
                        attn_write: planner.plan_vec_f32(&basalt, &format!("{pfx}attn_write"))?,
                        attn_retain: planner.plan_vec_f32(&basalt, &format!("{pfx}attn_retain"))?,
                        attn_qkv: planner.plan_matrix(&basalt, &format!("{pfx}attn_qkv"))?.1,
                        attn_out: planner.plan_matrix(&basalt, &format!("{pfx}attn_out"))?.1,
                        idx_q: planner.plan_matrix(&basalt, &format!("{pfx}idx_q"))?.1,
                        idx_kw: planner.plan_matrix(&basalt, &format!("{pfx}idx_kw"))?.1,
                        idx_q_norm: planner.plan_vec_f32(&basalt, &format!("{pfx}idx_q_norm"))?,
                        idx_q_norm_b: planner
                            .plan_vec_f32(&basalt, &format!("{pfx}idx_q_norm_b"))?,
                        idx_k_norm: planner.plan_vec_f32(&basalt, &format!("{pfx}idx_k_norm"))?,
                        idx_k_norm_b: planner
                            .plan_vec_f32(&basalt, &format!("{pfx}idx_k_norm_b"))?,
                        moe,
                    });
                }
                Mistral5BlockKind::Mlp => {
                    planned_blocks.push(PlannedBlock::Mlp {
                        spec: b,
                        ffn_read: planner.plan_vec_f32(&basalt, &format!("{pfx}ffn_read"))?,
                        ffn_norm: planner.plan_vec_f32(&basalt, &format!("{pfx}ffn_norm"))?,
                        ffn_write: planner.plan_vec_f32(&basalt, &format!("{pfx}ffn_write"))?,
                        ffn_retain: planner.plan_vec_f32(&basalt, &format!("{pfx}ffn_retain"))?,
                        ffn_up: planner.plan_matrix(&basalt, &format!("{pfx}ffn_up"))?.1,
                        ffn_down: planner.plan_matrix(&basalt, &format!("{pfx}ffn_down"))?.1,
                    });
                }
            }
        }

        let planned_mtp =
            if m5_config.nextn_predict_layers > 0 && basalt.tensor("mtp.eh_proj").is_some() {
                Some(MtpWeightPtrs {
                    enorm: planner.plan_vec_f32(&basalt, "mtp.enorm")? as u64,
                    hnorm: planner.plan_vec_f32(&basalt, "mtp.hnorm")? as u64,
                    eh_proj: planner.plan_matrix(&basalt, "mtp.eh_proj")?.1,
                    attn_norm: planner.plan_vec_f32(&basalt, "mtp.attn_norm")? as u64,
                    attn_qkv: planner.plan_matrix(&basalt, "mtp.attn_qkv")?.1,
                    attn_out: planner.plan_matrix(&basalt, "mtp.attn_out")?.1,
                    idx_q: planner.plan_matrix(&basalt, "mtp.idx_q")?.1,
                    idx_kw: planner.plan_matrix(&basalt, "mtp.idx_kw")?.1,
                    idx_q_norm: planner.plan_vec_f32(&basalt, "mtp.idx_q_norm")? as u64,
                    idx_q_norm_b: planner.plan_vec_f32(&basalt, "mtp.idx_q_norm_b")? as u64,
                    idx_k_norm: planner.plan_vec_f32(&basalt, "mtp.idx_k_norm")? as u64,
                    idx_k_norm_b: planner.plan_vec_f32(&basalt, "mtp.idx_k_norm_b")? as u64,
                    ffn_norm: planner.plan_vec_f32(&basalt, "mtp.ffn_norm")? as u64,
                    moe_norm: planner.plan_vec_f32(&basalt, "mtp.moe_norm")? as u64,
                    moe_router: planner.plan_matrix(&basalt, "mtp.moe_router")?.1,
                    moe_router_bias: planner.plan_vec_f32(&basalt, "mtp.moe_router_bias")? as u64,
                    moe_lat_down: planner.plan_matrix(&basalt, "mtp.moe_lat_down")?.1,
                    moe_lat_norm: planner.plan_vec_f32(&basalt, "mtp.moe_lat_norm")? as u64,
                    moe_lat_up: planner.plan_matrix(&basalt, "mtp.moe_lat_up")?.1,
                    shexp_up: planner.plan_matrix(&basalt, "mtp.shexp_up")?.1,
                    shexp_down: planner.plan_matrix(&basalt, "mtp.shexp_down")?.1,
                    norm: planner.plan_vec_f32(&basalt, "mtp.norm")? as u64,
                })
            } else {
                None
            };

        let dense_bytes = align_up(planner.cursor, TENSOR_ALIGN);
        let dense_buf = GpuBuffer::alloc_zeroed(&rt, dense_bytes, rt.copy_stream)?;
        let dense_slab = dense_buf.dev_ptr();
        let dense_t0 = Instant::now();
        let dense_disk_bytes = upload_dense_slab_from_basalt(&rt, &basalt, &planner, dense_slab)?;
        let load_dense_ms = dense_t0.elapsed().as_secs_f64() * 1000.0;

        let shift_mat = |mut m: MatrixWeightPtr| -> MatrixWeightPtr {
            m.ptr += dense_slab;
            m
        };
        let shift_moe = |pm: PlannedMoe| -> MoeWeightPtrs {
            MoeWeightPtrs {
                moe_idx: pm.moe_idx,
                moe_read: dense_slab + pm.moe_read as u64,
                moe_norm: dense_slab + pm.moe_norm as u64,
                moe_router: shift_mat(pm.moe_router),
                moe_router_bias: dense_slab + pm.moe_router_bias as u64,
                moe_lat_down: shift_mat(pm.moe_lat_down),
                moe_lat_norm: dense_slab + pm.moe_lat_norm as u64,
                moe_lat_up: shift_mat(pm.moe_lat_up),
                ffn_read: dense_slab + pm.ffn_read as u64,
                ffn_norm: dense_slab + pm.ffn_norm as u64,
                ffn_write: dense_slab + pm.ffn_write as u64,
                ffn_retain: dense_slab + pm.ffn_retain as u64,
                shexp_up: shift_mat(pm.shexp_up),
                shexp_down: shift_mat(pm.shexp_down),
            }
        };

        let output_weight = shift_mat(output_w_rel);
        let output_norm = dense_slab + out_norm_off as u64;
        let readout_weights = dense_slab + readout_off as u64;
        let mut blocks: Vec<BlockWeightPtrs> = planned_blocks
            .into_iter()
            .map(|pb| match pb {
                PlannedBlock::Gdp {
                    spec,
                    gdp_idx,
                    attn_read,
                    attn_norm,
                    attn_write,
                    attn_retain,
                    gdp_in,
                    gdp_ab,
                    gdp_conv,
                    gdp_a_log,
                    gdp_dt_bias,
                    gdp_norm,
                    gdp_out,
                    moe,
                } => BlockWeightPtrs::Gdp {
                    spec,
                    gdp_idx,
                    attn_read: dense_slab + attn_read as u64,
                    attn_norm: dense_slab + attn_norm as u64,
                    attn_write: dense_slab + attn_write as u64,
                    attn_retain: dense_slab + attn_retain as u64,
                    gdp_in: shift_mat(gdp_in),
                    gdp_ab: shift_mat(gdp_ab),
                    gdp_conv: dense_slab + gdp_conv as u64,
                    gdp_a_log: dense_slab + gdp_a_log as u64,
                    gdp_dt_bias: dense_slab + gdp_dt_bias as u64,
                    gdp_norm: dense_slab + gdp_norm as u64,
                    gdp_out: shift_mat(gdp_out),
                    moe: moe.map(shift_moe),
                },
                PlannedBlock::Sdsa {
                    spec,
                    sdsa_idx,
                    attn_read,
                    attn_norm,
                    attn_write,
                    attn_retain,
                    attn_qkv,
                    attn_out,
                    idx_q,
                    idx_kw,
                    idx_q_norm,
                    idx_q_norm_b,
                    idx_k_norm,
                    idx_k_norm_b,
                    moe,
                } => BlockWeightPtrs::Sdsa {
                    spec,
                    sdsa_idx,
                    attn_read: dense_slab + attn_read as u64,
                    attn_norm: dense_slab + attn_norm as u64,
                    attn_write: dense_slab + attn_write as u64,
                    attn_retain: dense_slab + attn_retain as u64,
                    attn_qkv: shift_mat(attn_qkv),
                    attn_out: shift_mat(attn_out),
                    idx_q: shift_mat(idx_q),
                    idx_kw: shift_mat(idx_kw),
                    idx_q_norm: dense_slab + idx_q_norm as u64,
                    idx_q_norm_b: dense_slab + idx_q_norm_b as u64,
                    idx_k_norm: dense_slab + idx_k_norm as u64,
                    idx_k_norm_b: dense_slab + idx_k_norm_b as u64,
                    moe: moe.map(shift_moe),
                },
                PlannedBlock::Mlp {
                    spec,
                    ffn_read,
                    ffn_norm,
                    ffn_write,
                    ffn_retain,
                    ffn_up,
                    ffn_down,
                } => BlockWeightPtrs::Mlp {
                    spec,
                    ffn_read: dense_slab + ffn_read as u64,
                    ffn_norm: dense_slab + ffn_norm as u64,
                    ffn_write: dense_slab + ffn_write as u64,
                    ffn_retain: dense_slab + ffn_retain as u64,
                    ffn_up: shift_mat(ffn_up),
                    ffn_down: shift_mat(ffn_down),
                },
            })
            .collect();

        let mut mtp_weights = planned_mtp.map(|mut pm| {
            pm.enorm += dense_slab;
            pm.hnorm += dense_slab;
            pm.eh_proj = shift_mat(pm.eh_proj);
            pm.attn_norm += dense_slab;
            pm.attn_qkv = shift_mat(pm.attn_qkv);
            pm.attn_out = shift_mat(pm.attn_out);
            pm.idx_q = shift_mat(pm.idx_q);
            pm.idx_kw = shift_mat(pm.idx_kw);
            pm.idx_q_norm += dense_slab;
            pm.idx_q_norm_b += dense_slab;
            pm.idx_k_norm += dense_slab;
            pm.idx_k_norm_b += dense_slab;
            pm.ffn_norm += dense_slab;
            pm.moe_norm += dense_slab;
            pm.moe_router = shift_mat(pm.moe_router);
            pm.moe_router_bias += dense_slab;
            pm.moe_lat_down = shift_mat(pm.moe_lat_down);
            pm.moe_lat_norm += dense_slab;
            pm.moe_lat_up = shift_mat(pm.moe_lat_up);
            pm.shexp_up = shift_mat(pm.shexp_up);
            pm.shexp_down = shift_mat(pm.shexp_down);
            pm.norm += dense_slab;
            pm
        });

        pack_paired_down_weights(&rt, &kernels, &mut blocks, &mut mtp_weights)?;
        let gdp_commit_weights_buf =
            build_gdp_commit_weights_buf(&rt, &blocks, m5_config.num_gdp_layers())?;
        let gdp_commit_weights_dev = gdp_commit_weights_buf.dev_ptr();

        let supports_head_proxy = rt.caps().fp8_tc;
        let head_proxy_buf = if supports_head_proxy
            && m5_config.vocab_size > 32_768
            && output_weight.dtype == DType::MxFp8
            && output_weight.cols.is_multiple_of(128)
        {
            let proxy_bytes =
                mx_head_proxy_bytes(m5_config.vocab_size as u32, m5_config.hidden_size as u32);
            let buf = GpuBuffer::alloc(&rt, proxy_bytes)?;
            kernels.mx_head_proxy_pack(
                rt.compute_stream,
                MxHeadProxyPackParams {
                    head_mxfp8: output_weight.ptr,
                    proxy_buf: buf.dev_ptr(),
                    vocab: m5_config.vocab_size as u32,
                    k: m5_config.hidden_size as u32,
                    enable_pdl: rt.caps().pdl,
                },
            )?;
            buf
        } else {
            GpuBuffer::empty(&rt)
        };
        let head_proxy = head_proxy_buf.dev_ptr();
        let head_proxy_bytes = head_proxy_buf.len();
        load_mem_checkpoints.push(capture_mem_audit("after_dense_and_embd", Some(&rt)));

        let host_chunk_bytes = if opts.shared_uring.is_some()
            && expert_blob_bytes.is_multiple_of(4096)
            && expert_blob_bytes <= DEFAULT_FINE_HOST_CHUNK_BYTES
        {
            DEFAULT_FINE_HOST_CHUNK_BYTES
        } else {
            MISTRAL5_HOST_CHUNK_BYTES
        };
        let expert_store = Arc::new(HostVmmExpertStore::with_chunk_bytes(
            &rt,
            n_expert_layers,
            expert_count,
            expert_blob_bytes,
            host_chunk_bytes,
        )?);
        load_mem_checkpoints.push(capture_mem_audit("after_host_vmm_va_reserve", Some(&rt)));

        let caps = HardwareCaps::detect();
        let down_colmajor_geom = detect_mxfp4_down_colmajor(
            expert_up_bytes,
            m5_config.expert_latent_length,
            m5_config.expert_feed_forward_length,
        );
        let shared_uring = match opts.shared_uring {
            Some(ref u) => Arc::clone(u),
            None => SharedUringDiskFallback::new_arc().map_err(|e| {
                ModelError::InvalidConfig(format!("SharedUringDiskFallback init: {e}"))
            })?,
        };
        let disk_fallback = Arc::new(BasaltDiskFallback::from_basalt(
            shared_uring,
            &basalt,
            expert_store.experts_per_chunk(),
            expert_store.chunks_per_layer(),
            down_colmajor_geom,
        )?);

        let active_host_vmm_bytes = expert_store
            .reserved_bytes()
            .saturating_sub(inactive_layer.map_or(0, |l| expert_store.layer_reserved_bytes(l)));
        if let Some(skip) = inactive_layer {
            let saved_mib = expert_store.layer_reserved_bytes(skip) >> 20;
            log_info(
                "ram",
                &format!("skipping inactive expert layer={skip} saved_mib={saved_mib}"),
            );
        }
        let host_vmm_full_bytes = active_host_vmm_bytes as u64;
        if let Some(ref hmb) = opts.host_memory_broker {
            hmb.notify_model_load_burst(Duration::from_secs(5));
        }
        let snap = read_mem_snapshot();
        let budget = RamBudgetController::new(opts.max_ram_bytes);
        let min_load_reserve = budget.load_reserve_bytes(&snap).max(
            budget
                .soft_free_bytes
                .saturating_add(512 << 20)
                .saturating_add(vision_eager_est),
        );
        let initial_ram_budget = budget.initial_budget_bytes(&snap, host_vmm_full_bytes).min(
            snap.effective_available_bytes()
                .saturating_sub(min_load_reserve),
        );
        let desired_host_vmm_bytes = match opts.max_ram_bytes {
            Some(0) => 0,
            Some(cap) => usize::try_from(cap)
                .unwrap_or(usize::MAX)
                .min(active_host_vmm_bytes),
            None => active_host_vmm_bytes,
        };
        let mut initial_chunks = 0usize;
        if opts.max_ram_bytes != Some(0) && initial_ram_budget > 0 {
            let mut planned_bytes = 0u64;
            let chunks_per_layer = expert_store.chunks_per_layer();
            for cidx in 0..expert_store.total_chunks() {
                if inactive_layer.is_some_and(|skip| cidx / chunks_per_layer == skip) {
                    continue;
                }
                let cb = expert_store.chunk_alloc_bytes(cidx) as u64;
                if planned_bytes.saturating_add(cb) > initial_ram_budget {
                    break;
                }
                planned_bytes = planned_bytes.saturating_add(cb);
                initial_chunks += 1;
            }
        }
        let experts_t0 = Instant::now();
        let experts_disk_bytes = load_host_vmm_experts_from_basalt_with_fallback(
            &rt,
            &basalt,
            &expert_store,
            initial_chunks,
            min_load_reserve,
            inactive_layer,
            down_colmajor_geom,
            |chunk_idx, slice| disk_fallback.read_chunk(chunk_idx, slice),
        )?;
        let load_experts_ms = experts_t0.elapsed().as_secs_f64() * 1000.0;
        load_mem_checkpoints.push(capture_mem_audit("after_host_vmm_experts", Some(&rt)));

        let vision_pin_gate = VisionPinGate::new();
        struct CancelVisionGateOnDrop<'g>(&'g VisionPinGate);
        impl Drop for CancelVisionGateOnDrop<'_> {
            fn drop(&mut self) {
                self.0.cancel();
            }
        }

        std::thread::scope(|scope| {
            let _cancel_vision = CancelVisionGateOnDrop(&vision_pin_gate);
            let rt_ref = &rt;
            let vision_weights_handle = if vision_on_demand {
                None
            } else {
                vision_cfg.map(|v_cfg| {
                    let basalt_ref = &basalt;
                    let gate_ref = &vision_pin_gate;
                    scope.spawn(move || {
                        PinnedVisionWeights::load_from_basalt_gated(
                            rt_ref,
                            basalt_ref,
                            v_cfg,
                            Some(gate_ref),
                        )
                    })
                })
            };

            let adapters =
                RuntimeAdapterSlots::alloc(&rt, m5_config.block_count, m5_config.hidden_size)?;
            let decode_dense_read_bytes = compute_decode_dense_read_bytes(&basalt, &m5_config);

            let n_gdp = m5_config.num_gdp_layers();
            let n_sdsa = m5_config.num_sdsa_layers();
            let n_moe = m5_config.expert_layer_count;

            let e = m5_config.hidden_size;
            let s_cnt = m5_config.residual_stream_count;
            let ff = m5_config.feed_forward_length;
            let exp_ff = m5_config.expert_feed_forward_length;
            let exp_lat = m5_config.expert_latent_length;
            let top_k = m5_config.expert_used_count;
            let gdp_h = m5_config.gdp_head_count;
            let gdp_k = m5_config.gdp_key_dim;
            let gdp_v = m5_config.gdp_value_dim;
            let gdp_hh = m5_config.gdp_householder_count;
            let conv_cols = m5_config.gdp_conv_cols();
            let z_dim = m5_config.gdp_z_dim();
            let attn_q_dim = m5_config.attn_head_count * m5_config.attn_head_dim;
            let attn_kv_dim = m5_config.attn_head_count_kv * m5_config.attn_head_dim;
            let idx_h = m5_config.idx_head_count;
            let idx_d = m5_config.idx_head_dim;
            let idx_kw_rows = blocks
                .iter()
                .find_map(|b| match b {
                    BlockWeightPtrs::Sdsa { idx_kw, .. } => Some(idx_kw.rows),
                    _ => None,
                })
                .unwrap_or(idx_d + 16);

            let mut max_bf16_cols = 1usize;
            let mut check_bf16 = |w: MatrixWeightPtr| {
                if w.dtype == DType::Bf16 {
                    max_bf16_cols = max_bf16_cols.max(w.cols);
                }
            };
            check_bf16(output_weight);
            for b in &blocks {
                match *b {
                    BlockWeightPtrs::Gdp {
                        gdp_in,
                        gdp_ab,
                        gdp_out,
                        moe,
                        ..
                    } => {
                        check_bf16(gdp_in);
                        check_bf16(gdp_ab);
                        check_bf16(gdp_out);
                        if let Some(m) = moe {
                            check_bf16(m.moe_router);
                            check_bf16(m.moe_lat_down);
                            check_bf16(m.moe_lat_up);
                            check_bf16(m.shexp_up);
                            check_bf16(m.shexp_down);
                        }
                    }
                    BlockWeightPtrs::Sdsa {
                        attn_qkv,
                        attn_out,
                        idx_q,
                        idx_kw,
                        moe,
                        ..
                    } => {
                        check_bf16(attn_qkv);
                        check_bf16(attn_out);
                        check_bf16(idx_q);
                        check_bf16(idx_kw);
                        if let Some(m) = moe {
                            check_bf16(m.moe_router);
                            check_bf16(m.moe_lat_down);
                            check_bf16(m.moe_lat_up);
                            check_bf16(m.shexp_up);
                            check_bf16(m.shexp_down);
                        }
                    }
                    BlockWeightPtrs::Mlp {
                        ffn_up, ffn_down, ..
                    } => {
                        check_bf16(ffn_up);
                        check_bf16(ffn_down);
                    }
                }
            }
            if let Some(mtp) = mtp_weights {
                check_bf16(mtp.eh_proj);
                check_bf16(mtp.attn_qkv);
                check_bf16(mtp.attn_out);
                check_bf16(mtp.idx_q);
                check_bf16(mtp.idx_kw);
                check_bf16(mtp.moe_router);
                check_bf16(mtp.moe_lat_down);
                check_bf16(mtp.moe_lat_up);
                check_bf16(mtp.shexp_up);
                check_bf16(mtp.shexp_down);
            }

            let base_scratch_chunk = if m5_config.hidden_size >= 1024 {
                BASE_SCRATCH_CHUNK
            } else {
                16
            };
            let can_w4a8_base = (rt.caps().mxfp_block_tc || rt.caps().tc_sm80)
                && exp_lat.is_multiple_of(128)
                && exp_ff.is_multiple_of(128)
                && expert_count <= 512;
            let mxfp8_scratch_bytes = if m5_config.vocab_size >= 16384 || ff >= 4096 {
                if can_w4a8_base {
                    let max_in_k = (2 * e)
                        .max(ff)
                        .max(attn_q_dim)
                        .max(z_dim)
                        .max(exp_ff)
                        .max(exp_lat);
                    let need_planes =
                        mxfp8_planes_bytes(base_scratch_chunk as u32, max_in_k as u32);
                    if rt.caps().mxfp_block_tc {
                        (64 << 20).max(align_up(need_planes, 1 << 20))
                    } else {
                        (16 << 20).max(align_up(need_planes, 1 << 20))
                    }
                } else if rt.caps().mxfp_block_tc {
                    let q_lat = align_up(
                        base_scratch_chunk * (exp_lat / 32) * MXFP4_QUANT3_BLOCK_BYTES,
                        256,
                    );
                    let q_exp =
                        base_scratch_chunk * top_k * (exp_ff / 32) * MXFP4_QUANT3_BLOCK_BYTES;
                    (64 << 20).max(align_up(q_lat + q_exp, 1 << 20))
                } else {
                    let q8_mask =
                        align_up(base_scratch_chunk * top_k * (exp_ff / 32).max(1) * 40, 256);
                    (16 << 20).max(align_up(q8_mask, 1 << 20))
                }
            } else {
                4 << 20
            };
            let decode_moe_q_lat = align_up(
                MAX_GRAPH_TOKENS * (exp_lat / 32).max(1) * MXFP4_QUANT3_BLOCK_BYTES,
                256,
            );
            let decode_moe_q_exp =
                MAX_GRAPH_TOKENS * top_k * (exp_ff / 32).max(1) * MXFP4_QUANT3_BLOCK_BYTES;
            let decode_moe_q8_mask =
                align_up(MAX_GRAPH_TOKENS * top_k * (exp_ff / 32).max(1) * 36, 256)
                    + align_up(MAX_GRAPH_TOKENS * top_k * (exp_ff / 32).max(1) * 4, 256);
            let decode_moe_q_scratch_bytes = align_up(
                decode_moe_q_lat + decode_moe_q_exp.max(decode_moe_q8_mask),
                256,
            );
            let sdsa_scores_cap_elems = (4 * m5_config.context_length).min(4 * 1_048_576);
            let sdsa_topk_scratch_bytes = KernelLibrary::sdsa_idx_topk_scratch_bytes(
                m5_config.idx_top_k as u32,
            )
            .max(KernelLibrary::sdsa_attend_splitk_scratch_bytes(
                MAX_GRAPH_TOKENS as u32,
                m5_config.attn_head_count as u32,
            ));

            let mut s_off = 0usize;
            let mut s_res = |bytes: usize| -> usize {
                let off = align_up(s_off, TENSOR_ALIGN);
                s_off = off + bytes.max(TENSOR_ALIGN);
                off
            };
            let off_embd_bf16 = s_res(base_scratch_chunk * e * 2);
            let off_streams = s_res(base_scratch_chunk * s_cnt * e * 4);
            let off_x_attn = s_res(base_scratch_chunk * e * 4);
            let off_x_routed = s_res(base_scratch_chunk * e * 4);
            let off_x_ffn = s_res(base_scratch_chunk * e * 4);
            let off_w_upd = s_res(base_scratch_chunk * e * 4);
            let off_routed_out = s_res(base_scratch_chunk * e * 4);
            let off_sh_out = s_res(base_scratch_chunk * e * 4);
            let off_sdsa_scores = s_res(sdsa_scores_cap_elems * 4);
            let off_moe_router_logits = s_res(base_scratch_chunk * expert_count * 4);
            let off_moe_expert_ids = s_res(base_scratch_chunk * top_k * 4);
            let off_moe_expert_weights = s_res(base_scratch_chunk * top_k * 4);
            let off_moe_lat = s_res(base_scratch_chunk * exp_lat * 4);
            let off_moe_gpu_out = s_res(base_scratch_chunk * top_k * exp_lat * 4);
            let off_moe_lat_sum = s_res(base_scratch_chunk * exp_lat * 4);
            let off_moe_lat_normed = s_res(base_scratch_chunk * exp_lat * 4);
            let off_moe_task_cpu_slot = s_res(MAX_GRAPH_TOKENS * top_k * 4);
            let max_bf16_x_elems = (base_scratch_chunk * max_bf16_cols).max(1);
            let off_bf16_x_tmp = s_res(max_bf16_x_elems * 2);
            let off_logits_f32 = s_res(MAX_LOGITS_BATCH * m5_config.vocab_size * 4);
            let off_mxfp8_scratch = s_res(mxfp8_scratch_bytes);
            let off_mtp_cat = s_res(MAX_BATCH * 2 * e * 4);
            let off_mtp_x = s_res(MAX_BATCH * e * 4);
            let off_mtp_res = s_res(MAX_BATCH * e * 4);
            let off_mtp_pre_norm = s_res(MAX_BATCH * e * 4);
            let off_mtp_hn = s_res(MAX_BATCH * e * 4);
            let off_argmax_idx = s_res(MAX_LOGITS_BATCH * 4);
            let off_argmax_val = s_res(MAX_LOGITS_BATCH * 4);
            let off_prefill_tok_ids = s_res(max_prompt_chunk * top_k * 4);
            let prefill_max_groups = expert_count.max(1);
            let off_prefill_group_eids = [
                s_res(prefill_max_groups * 4),
                s_res(prefill_max_groups * 4),
                s_res(prefill_max_groups * 4),
            ];
            let off_prefill_group_offs = [
                s_res((prefill_max_groups + 1) * 4),
                s_res((prefill_max_groups + 1) * 4),
                s_res((prefill_max_groups + 1) * 4),
            ];
            let off_prefill_sorted_tids = [
                s_res(max_prompt_chunk * top_k * 4),
                s_res(max_prompt_chunk * top_k * 4),
                s_res(max_prompt_chunk * top_k * 4),
            ];
            let off_prefill_w4a8_blk_off = s_res((prefill_max_groups + 1) * 4);
            let bell_bank_tasks = if m5_config.hidden_size >= 1024 {
                BELL_PREFILL_BANK_TASKS
            } else {
                96
            };
            let off_prefill_exp_tab = [s_res(expert_count * 8), s_res(expert_count * 8)];
            let off_prefill_scatter_tids = [s_res(bell_bank_tasks * 4), s_res(bell_bank_tasks * 4)];
            let off_verify_gdp_proj =
                s_res(MAX_BATCH * n_gdp.max(1) * MAX_VERIFY_REPLAY * (conv_cols + z_dim) * 4);
            let off_verify_gdp_ab =
                s_res(MAX_BATCH * n_gdp.max(1) * MAX_VERIFY_REPLAY * gdp_h * (1 + gdp_hh) * 4);
            let off_verify_h_finals = s_res(MAX_BATCH * MAX_VERIFY_REPLAY * e * 4);
            let off_decode_moe_exp_h = s_res(MAX_GRAPH_TOKENS * top_k * exp_ff * 4);
            let off_decode_moe_q_scratch = s_res(decode_moe_q_scratch_bytes);
            let subset_lm_head_scratch_bytes =
                KernelLibrary::mxfp8_subset_lm_head_argmax_scratch_bytes(
                    MAX_BATCH as u32,
                    e as u32,
                );
            let off_subset_lm_head_scratch = s_res(subset_lm_head_scratch_bytes);
            let head_proxy_scratch_bytes = if head_proxy != 0 {
                KernelLibrary::mx_screen_top1_scratch_bytes(MAX_LOGITS_BATCH as u32, e as u32).max(
                    KernelLibrary::mx_vhead_scratch_bytes(MAX_LOGITS_BATCH as u32, e as u32),
                )
            } else {
                256
            };
            let off_head_proxy_scratch = s_res(head_proxy_scratch_bytes);

            let union_base = align_up(s_off, TENSOR_ALIGN);
            let mut u_cur = union_base;
            let u_res = |cur: &mut usize, bytes: usize| -> usize {
                let off = align_up(*cur, TENSOR_ALIGN);
                *cur = off + bytes.max(TENSOR_ALIGN);
                off
            };
            let off_moe_exp_h = u_res(&mut u_cur, base_scratch_chunk * top_k * exp_ff * 4);
            let mut union_end = u_cur;

            u_cur = union_base;
            let off_gdp_proj = u_res(&mut u_cur, base_scratch_chunk * (conv_cols + z_dim) * 4);
            let off_gdp_ab = u_res(&mut u_cur, base_scratch_chunk * gdp_h * (1 + gdp_hh) * 4);
            let off_gdp_conv_y = u_res(&mut u_cur, base_scratch_chunk * conv_cols * 4);
            let off_gdp_o = u_res(&mut u_cur, base_scratch_chunk * z_dim * 4);
            let off_gdp_gn = if conv_cols >= z_dim {
                off_gdp_conv_y
            } else {
                u_res(&mut u_cur, base_scratch_chunk * z_dim * 4)
            };
            let gdp_chunks = base_scratch_chunk.div_ceil(16);
            let use_tf32_gdp = rt.caps().tc_sm80 && gdp_k == 128 && gdp_v == 64 && gdp_hh == 3;
            let gdp_qkv_elem_bytes = if use_tf32_gdp { 2 } else { 4 };
            let off_gdp_qn = u_res(
                &mut u_cur,
                base_scratch_chunk * gdp_h * gdp_k * gdp_qkv_elem_bytes,
            );
            let off_gdp_kn = u_res(
                &mut u_cur,
                base_scratch_chunk * gdp_h * gdp_hh * gdp_k * gdp_qkv_elem_bytes,
            );
            let off_gdp_vn = u_res(
                &mut u_cur,
                base_scratch_chunk * gdp_h * gdp_hh * gdp_v * gdp_qkv_elem_bytes,
            );
            let off_gdp_dec = if use_tf32_gdp {
                None
            } else {
                Some(u_res(&mut u_cur, base_scratch_chunk * gdp_h * 4))
            };
            let off_gdp_beta = if use_tf32_gdp {
                None
            } else {
                Some(u_res(&mut u_cur, base_scratch_chunk * gdp_h * gdp_hh * 4))
            };
            let gkk_bytes = if use_tf32_gdp {
                gdp_h * gdp_chunks * 4880
            } else {
                gdp_h * gdp_chunks * 48 * 48 * 4
            };
            let off_gdp_gkk = u_res(&mut u_cur, gkk_bytes);
            let off_gdp_gkq = if use_tf32_gdp {
                None
            } else {
                Some(u_res(&mut u_cur, gdp_h * gdp_chunks * 48 * 16 * 4))
            };
            union_end = union_end.max(u_cur);

            u_cur = union_base;
            let off_sdsa_qkv = u_res(
                &mut u_cur,
                base_scratch_chunk * (attn_q_dim + 2 * attn_kv_dim) * 4,
            );
            let off_sdsa_qf = u_res(&mut u_cur, base_scratch_chunk * idx_h * idx_d * 4);
            let off_sdsa_qw = u_res(&mut u_cur, base_scratch_chunk * idx_h * 4);
            let off_sdsa_sel_indices =
                u_res(&mut u_cur, base_scratch_chunk * m5_config.idx_top_k * 4);
            let off_sdsa_sel_counts = u_res(&mut u_cur, base_scratch_chunk * 4);
            let off_sdsa_topk_scratch = u_res(&mut u_cur, sdsa_topk_scratch_bytes);
            let sdsa_phase_base = align_up(u_cur, TENSOR_ALIGN);

            u_cur = sdsa_phase_base;
            let off_sdsa_ln_q = u_res(&mut u_cur, base_scratch_chunk * e * 4);
            let off_sdsa_idx_q = u_res(&mut u_cur, base_scratch_chunk * idx_h * idx_d * 4);
            let off_sdsa_idx_kw = u_res(&mut u_cur, base_scratch_chunk * idx_kw_rows * 4);
            let mut sdsa_phase_end = u_cur;

            let can_base_kslice = rt.caps().fp8_tc
                && idx_h == 4
                && idx_d == 128
                && m5_config.idx_top_k <= SDSA_TOPK_RUNNING_SAMPLED_MAX_TOP_K
                && base_scratch_chunk >= 16;
            let (
                base_k_panels_cap_keys,
                off_sdsa_k_panels,
                off_sdsa_q_panels,
                off_sdsa_running_cand,
                off_sdsa_running_min,
                off_sdsa_running_cnt,
            ) = if can_base_kslice {
                u_cur = sdsa_phase_base;
                let k_cap = m5_config
                    .context_length
                    .min(32_768)
                    .next_multiple_of(SDSA_KEY_PANEL_KEYS);
                let kp_bytes = (k_cap / SDSA_KEY_PANEL_KEYS) * SDSA_KEY_PANEL_BYTES;
                let qp_bytes = base_scratch_chunk.next_multiple_of(32) * SDSA_QUERY_PANEL_ROW_BYTES;
                let o_kp = u_res(&mut u_cur, kp_bytes);
                let o_qp = u_res(&mut u_cur, qp_bytes);
                let o_rc = u_res(&mut u_cur, base_scratch_chunk * m5_config.idx_top_k * 8);
                let o_rm = u_res(&mut u_cur, base_scratch_chunk * 4);
                let o_rn = u_res(&mut u_cur, base_scratch_chunk * 4);
                sdsa_phase_end = sdsa_phase_end.max(u_cur);
                (
                    k_cap,
                    Some(o_kp),
                    Some(o_qp),
                    Some(o_rc),
                    Some(o_rm),
                    Some(o_rn),
                )
            } else {
                (0, None, None, None, None, None)
            };

            u_cur = sdsa_phase_base;
            let off_sdsa_attn_cat = u_res(&mut u_cur, base_scratch_chunk * attn_q_dim * 4);
            sdsa_phase_end = sdsa_phase_end.max(u_cur);
            union_end = union_end.max(sdsa_phase_end);

            u_cur = union_base;
            let off_shexp_h = u_res(&mut u_cur, base_scratch_chunk * exp_ff * 4);
            union_end = union_end.max(u_cur);

            u_cur = union_base;
            let off_ffn_h = u_res(&mut u_cur, base_scratch_chunk * ff * 4);
            union_end = union_end.max(u_cur);

            s_off = align_up(union_end, TENSOR_ALIGN);

            let scratch_bytes_cap = s_off;
            let scratch_buf = GpuBuffer::alloc_zeroed(&rt, scratch_bytes_cap, rt.compute_stream)?;
            let scratch_slab = scratch_buf.dev_ptr();
            let scratch = ActivationScratch {
                slab_ptr: scratch_slab,
                chunk_cap: base_scratch_chunk,
                embd_bf16: scratch_slab + off_embd_bf16 as u64,
                streams: scratch_slab + off_streams as u64,
                x_attn: scratch_slab + off_x_attn as u64,
                x_routed: scratch_slab + off_x_routed as u64,
                x_ffn: scratch_slab + off_x_ffn as u64,
                w_upd: scratch_slab + off_w_upd as u64,
                routed_out: scratch_slab + off_routed_out as u64,
                sh_out: scratch_slab + off_sh_out as u64,
                gdp_proj: scratch_slab + off_gdp_proj as u64,
                gdp_ab: scratch_slab + off_gdp_ab as u64,
                gdp_conv_y: scratch_slab + off_gdp_conv_y as u64,
                gdp_o: scratch_slab + off_gdp_o as u64,
                gdp_gn: scratch_slab + off_gdp_gn as u64,
                gdp_qn: scratch_slab + off_gdp_qn as u64,
                gdp_kn: scratch_slab + off_gdp_kn as u64,
                gdp_vn: scratch_slab + off_gdp_vn as u64,
                gdp_dec: off_gdp_dec.map_or(0, |o| scratch_slab + o as u64),
                gdp_beta: off_gdp_beta.map_or(0, |o| scratch_slab + o as u64),
                gdp_gkk: scratch_slab + off_gdp_gkk as u64,
                gdp_gkq: off_gdp_gkq.map_or(0, |o| scratch_slab + o as u64),
                sdsa_qkv: scratch_slab + off_sdsa_qkv as u64,
                sdsa_ln_q: scratch_slab + off_sdsa_ln_q as u64,
                sdsa_idx_q: scratch_slab + off_sdsa_idx_q as u64,
                sdsa_idx_kw: scratch_slab + off_sdsa_idx_kw as u64,
                sdsa_qf: scratch_slab + off_sdsa_qf as u64,
                sdsa_qw: scratch_slab + off_sdsa_qw as u64,
                sdsa_attn_cat: scratch_slab + off_sdsa_attn_cat as u64,
                sdsa_sel_indices: scratch_slab + off_sdsa_sel_indices as u64,
                sdsa_sel_counts: scratch_slab + off_sdsa_sel_counts as u64,
                sdsa_scores: scratch_slab + off_sdsa_scores as u64,
                sdsa_scores_cap_elems,
                sdsa_topk_scratch: scratch_slab + off_sdsa_topk_scratch as u64,
                sdsa_topk_scratch_bytes,
                sdsa_k_panels: off_sdsa_k_panels.map_or(0, |o| scratch_slab + o as u64),
                sdsa_k_panels_cap_keys: base_k_panels_cap_keys,
                sdsa_q_panels: off_sdsa_q_panels.map_or(0, |o| scratch_slab + o as u64),
                sdsa_running_cand: off_sdsa_running_cand.map_or(0, |o| scratch_slab + o as u64),
                sdsa_running_min: off_sdsa_running_min.map_or(0, |o| scratch_slab + o as u64),
                sdsa_running_cnt: off_sdsa_running_cnt.map_or(0, |o| scratch_slab + o as u64),
                moe_router_logits: scratch_slab + off_moe_router_logits as u64,
                moe_expert_ids: scratch_slab + off_moe_expert_ids as u64,
                moe_expert_weights: scratch_slab + off_moe_expert_weights as u64,
                moe_lat: scratch_slab + off_moe_lat as u64,
                moe_exp_h: scratch_slab + off_moe_exp_h as u64,
                moe_gpu_out: scratch_slab + off_moe_gpu_out as u64,
                moe_lat_sum: scratch_slab + off_moe_lat_sum as u64,
                moe_lat_normed: scratch_slab + off_moe_lat_normed as u64,
                moe_task_cpu_slot: scratch_slab + off_moe_task_cpu_slot as u64,
                shexp_h: scratch_slab + off_shexp_h as u64,
                ffn_h: scratch_slab + off_ffn_h as u64,
                bf16_x_tmp: scratch_slab + off_bf16_x_tmp as u64,
                logits_f32: scratch_slab + off_logits_f32 as u64,
                mxfp8_scratch: scratch_slab + off_mxfp8_scratch as u64,
                mxfp8_scratch_bytes,
                mtp_cat: scratch_slab + off_mtp_cat as u64,
                mtp_x: scratch_slab + off_mtp_x as u64,
                mtp_res: scratch_slab + off_mtp_res as u64,
                mtp_pre_norm: scratch_slab + off_mtp_pre_norm as u64,
                mtp_hn: scratch_slab + off_mtp_hn as u64,
                argmax_idx: scratch_slab + off_argmax_idx as u64,
                argmax_val: scratch_slab + off_argmax_val as u64,
                prefill_tok_ids: scratch_slab + off_prefill_tok_ids as u64,
                prefill_group_eids: [
                    scratch_slab + off_prefill_group_eids[0] as u64,
                    scratch_slab + off_prefill_group_eids[1] as u64,
                    scratch_slab + off_prefill_group_eids[2] as u64,
                ],
                prefill_group_offs: [
                    scratch_slab + off_prefill_group_offs[0] as u64,
                    scratch_slab + off_prefill_group_offs[1] as u64,
                    scratch_slab + off_prefill_group_offs[2] as u64,
                ],
                prefill_sorted_tids: [
                    scratch_slab + off_prefill_sorted_tids[0] as u64,
                    scratch_slab + off_prefill_sorted_tids[1] as u64,
                    scratch_slab + off_prefill_sorted_tids[2] as u64,
                ],
                prefill_w4a8_blk_off: scratch_slab + off_prefill_w4a8_blk_off as u64,
                prefill_exp_tab: [
                    scratch_slab + off_prefill_exp_tab[0] as u64,
                    scratch_slab + off_prefill_exp_tab[1] as u64,
                ],
                prefill_scatter_tids: [
                    scratch_slab + off_prefill_scatter_tids[0] as u64,
                    scratch_slab + off_prefill_scatter_tids[1] as u64,
                ],
                verify_gdp_proj: scratch_slab + off_verify_gdp_proj as u64,
                verify_gdp_ab: scratch_slab + off_verify_gdp_ab as u64,
                verify_h_finals: scratch_slab + off_verify_h_finals as u64,
                decode_moe_exp_h: scratch_slab + off_decode_moe_exp_h as u64,
                decode_moe_q_scratch: scratch_slab + off_decode_moe_q_scratch as u64,
                decode_moe_q_scratch_bytes,
                subset_lm_head_scratch: scratch_slab + off_subset_lm_head_scratch as u64,
                subset_lm_head_scratch_bytes,
                head_proxy_scratch: scratch_slab + off_head_proxy_scratch as u64,
                head_proxy_scratch_bytes,
            };
            let mut init_prefill_tok_ids = Vec::with_capacity(max_prompt_chunk * top_k);
            for t in 0..max_prompt_chunk {
                for _ in 0..top_k {
                    init_prefill_tok_ids.push(t as u32);
                }
            }
            rt.copy_htod_sync(scratch.prefill_tok_ids, &init_prefill_tok_ids)?;

            let s_state_layer_bytes = gdp_h * gdp_v * gdp_k * 4;
            let conv_state_layer_bytes =
                m5_config.gdp_conv_kernel.saturating_sub(1) * conv_cols * 4;
            let ckpt_bytes = n_gdp * (s_state_layer_bytes + conv_state_layer_bytes);
            let seq_state_stride = align_up(ckpt_bytes.max(1) + e * 4, TENSOR_ALIGN);
            let seq_states_buf = GpuBuffer::alloc_zeroed(
                &rt,
                (MAX_BATCH + MAX_BATCH) * seq_state_stride,
                rt.compute_stream,
            )?;
            let seq_states_slab = seq_states_buf.dev_ptr();

            let seq_states = [
                SeqRuntimeState {
                    pos: 0,
                    page_handles: vec![Vec::new(); n_sdsa],
                    block_tables: vec![Vec::new(); n_sdsa],
                    s_state_buf: seq_states_slab,
                    last_h_final: seq_states_slab + align_up(ckpt_bytes, TENSOR_ALIGN) as u64,
                    has_last_h: false,
                    mtp_pos: 0,
                    mtp_page_handles: Vec::new(),
                    mtp_block_table: Vec::new(),
                    aligned_ckpt: None,
                    pinned_prefill_ckpt: None,
                    ckpt_ring: Vec::new(),
                },
                SeqRuntimeState {
                    pos: 0,
                    page_handles: vec![Vec::new(); n_sdsa],
                    block_tables: vec![Vec::new(); n_sdsa],
                    s_state_buf: seq_states_slab + seq_state_stride as u64,
                    last_h_final: seq_states_slab
                        + seq_state_stride as u64
                        + align_up(ckpt_bytes, TENSOR_ALIGN) as u64,
                    has_last_h: false,
                    mtp_pos: 0,
                    mtp_page_handles: Vec::new(),
                    mtp_block_table: Vec::new(),
                    aligned_ckpt: None,
                    pinned_prefill_ckpt: None,
                    ckpt_ring: Vec::new(),
                },
            ];
            let verify_backup_s_state = [
                seq_states_slab + (2 * seq_state_stride) as u64,
                seq_states_slab + (3 * seq_state_stride) as u64,
            ];

            let kv_layout = KvPageLayout::mistral5_sdsa();
            let max_pages_per_seq = m5_config
                .context_length
                .div_ceil(kv_layout.tokens_per_page)
                .max(16);
            let mtp_max_pages = max_pages_per_seq;

            let mut sp_off = 0usize;
            let mut sp_res = |bytes: usize| -> usize {
                let off = align_up(sp_off, TENSOR_ALIGN);
                sp_off = off + bytes.max(TENSOR_ALIGN);
                off
            };
            let off_sp_pos = sp_res(MAX_GRAPH_TOKENS * 4);
            let off_sp_kv_lens = sp_res(MAX_BATCH * 4);
            let off_sp_seq_ids = sp_res(MAX_GRAPH_TOKENS * 4);
            let off_sp_bt = sp_res(n_sdsa.max(1) * MAX_BATCH * max_pages_per_seq * 4);
            let off_sp_s_ptrs = sp_res(n_gdp.max(1) * MAX_BATCH * 8);
            let off_sp_conv_ptrs = sp_res(n_gdp.max(1) * MAX_BATCH * 8);
            let off_sp_exp_tabs = sp_res(n_expert_layers * expert_count * 8);
            let off_sp_tok_b1 = sp_res(top_k * 4);
            let off_sp_tok_b2 = sp_res(MAX_BATCH * top_k * 4);
            let off_sp_seq_cnt = sp_res(4);
            let off_sp_layer_seq = sp_res(n_expert_layers.max(1) * 4);
            let off_sp_step_topk = sp_res(n_moe.max(1) * MAX_GRAPH_TOKENS * top_k * 4);
            let draft_vocab = DraftVocabState::new(m5_config.vocab_size);
            let off_sp_mtp_pos = sp_res(MAX_BATCH * 4);
            let off_sp_mtp_kv_len = sp_res(MAX_BATCH * 4);
            let off_sp_mtp_bt = sp_res(MAX_BATCH * mtp_max_pages * 4);
            let off_sp_pref_pos = sp_res(max_prompt_chunk * 4);
            let off_sp_dc_pos = sp_res(MAX_DRAFT_CHAIN_DEPTH * MAX_BATCH * 4);
            let off_sp_dc_kv_len = sp_res(MAX_DRAFT_CHAIN_DEPTH * MAX_BATCH * 4);
            let off_sp_dc_tokens = sp_res((MAX_DRAFT_CHAIN_DEPTH + 1) * MAX_BATCH * 4);
            let off_sp_dc_probs = sp_res(MAX_DRAFT_CHAIN_DEPTH * MAX_BATCH * 4);
            let off_sp_dc_eids = sp_res(MAX_DRAFT_CHAIN_DEPTH * MAX_BATCH * top_k * 4);
            let off_sp_dv_ids = sp_res(draft_vocab.v_sub() * 4);
            let decode_stamp_count = Mistral5Model::decode_stamp_count_for_blocks(blocks.len());
            let draft_stamp_count = Mistral5Model::draft_stamp_count();
            let off_sp_dec_stamps = sp_res(decode_stamp_count * 8);
            let off_sp_drf_stamps = sp_res(draft_stamp_count * 8);

            let step_params_bytes = sp_off;
            let step_params_buf =
                GpuBuffer::alloc_zeroed(&rt, step_params_bytes, rt.compute_stream)?;
            let sp_slab = step_params_buf.dev_ptr();
            let step_params = StepParamBuffers {
                slab_ptr: sp_slab,
                pos: sp_slab + off_sp_pos as u64,
                kv_lens: sp_slab + off_sp_kv_lens as u64,
                seq_ids: sp_slab + off_sp_seq_ids as u64,
                block_tables: sp_slab + off_sp_bt as u64,
                block_table_stride: max_pages_per_seq,
                s_state_ptrs: sp_slab + off_sp_s_ptrs as u64,
                conv_state_ptrs: sp_slab + off_sp_conv_ptrs as u64,
                expert_tables: sp_slab + off_sp_exp_tabs as u64,
                task_tok_ids_b1: sp_slab + off_sp_tok_b1 as u64,
                task_tok_ids_b2: sp_slab + off_sp_tok_b2 as u64,
                seq_counter: sp_slab + off_sp_seq_cnt as u64,
                layer_seq: sp_slab + off_sp_layer_seq as u64,
                step_topk_ids: sp_slab + off_sp_step_topk as u64,
                mtp_pos: sp_slab + off_sp_mtp_pos as u64,
                mtp_kv_len: sp_slab + off_sp_mtp_kv_len as u64,
                mtp_block_table: sp_slab + off_sp_mtp_bt as u64,
                mtp_block_table_stride: mtp_max_pages,
                prefill_positions: sp_slab + off_sp_pref_pos as u64,
                draft_chain_pos: sp_slab + off_sp_dc_pos as u64,
                draft_chain_kv_len: sp_slab + off_sp_dc_kv_len as u64,
                draft_chain_tokens: sp_slab + off_sp_dc_tokens as u64,
                draft_chain_probs: sp_slab + off_sp_dc_probs as u64,
                draft_chain_eids: sp_slab + off_sp_dc_eids as u64,
                draft_vocab_ids: sp_slab + off_sp_dv_ids as u64,
                decode_stamps_dev: sp_slab + off_sp_dec_stamps as u64,
                draft_stamps_dev: sp_slab + off_sp_drf_stamps as u64,
            };

            rt.copy_htod_async(
                step_params.draft_vocab_ids,
                &draft_vocab.ids,
                rt.compute_stream,
            )?;
            let draft_head_proxy_buf = if head_proxy != 0
                && output_weight.dtype == DType::MxFp8
                && output_weight.cols.is_multiple_of(128)
                && draft_vocab.v_sub() > 0
                && draft_vocab.v_sub() < m5_config.vocab_size
            {
                let bytes =
                    mx_head_proxy_bytes(draft_vocab.v_sub() as u32, m5_config.hidden_size as u32);
                let buf = GpuBuffer::alloc(&rt, bytes)?;
                kernels.mx_head_proxy_pack_subset(
                    rt.compute_stream,
                    MxHeadProxyPackSubsetParams {
                        head_mxfp8: output_weight.ptr,
                        vocab_ids: step_params.draft_vocab_ids,
                        proxy_buf: buf.dev_ptr(),
                        row_offset: 0,
                        row_count: draft_vocab.v_sub() as u32,
                        total_rows: draft_vocab.v_sub() as u32,
                        full_vocab: m5_config.vocab_size as u32,
                        k: m5_config.hidden_size as u32,
                        enable_pdl: rt.caps().pdl,
                    },
                )?;
                buf
            } else {
                GpuBuffer::empty(&rt)
            };
            let draft_head_proxy = draft_head_proxy_buf.dev_ptr();
            let draft_head_proxy_bytes = draft_head_proxy_buf.len();
            rt.copy_htod_async(step_params.seq_ids, &[0u32, 1u32], rt.compute_stream)?;
            rt.copy_htod_async(
                step_params.task_tok_ids_b1,
                &vec![0u32; top_k],
                rt.compute_stream,
            )?;
            let tok_b2: Vec<u32> = (0..top_k)
                .map(|_| 0u32)
                .chain((0..top_k).map(|_| 1u32))
                .collect();
            rt.copy_htod_async(step_params.task_tok_ids_b2, &tok_b2, rt.compute_stream)?;
            rt.memset_async(step_params.seq_counter, 0, 4, rt.compute_stream)?;
            rt.memset_async(
                step_params.layer_seq,
                0,
                n_expert_layers.max(1) * 4,
                rt.compute_stream,
            )?;

            let mut h_s_ptrs = vec![0u64; n_gdp.max(1) * MAX_BATCH];
            let mut h_conv_ptrs = vec![0u64; n_gdp.max(1) * MAX_BATCH];
            let layer_stride = s_state_layer_bytes + conv_state_layer_bytes;
            for g in 0..n_gdp {
                for seq in 0..MAX_BATCH {
                    let base = seq_states[seq].s_state_buf + (g * layer_stride) as u64;
                    h_s_ptrs[g * MAX_BATCH + seq] = base;
                    h_conv_ptrs[g * MAX_BATCH + seq] = base + s_state_layer_bytes as u64;
                }
            }
            rt.copy_htod_async(step_params.s_state_ptrs, &h_s_ptrs, rt.compute_stream)?;
            rt.copy_htod_async(step_params.conv_state_ptrs, &h_conv_ptrs, rt.compute_stream)?;

            let n_staging_slots = if expert_count >= 128 { 32 } else { 8 };
            let staging_bytes = n_staging_slots * expert_blob_bytes;
            let staging_buf = GpuBuffer::alloc(&rt, staging_bytes)?;
            let staging_slab = staging_buf.dev_ptr();
            let staging_slots: Vec<CuDevicePtr> = (0..n_staging_slots)
                .map(|i| staging_slab + (i * expert_blob_bytes) as u64)
                .collect();

            let total_cold_bytes = n_expert_layers * expert_count * expert_blob_bytes;
            let (vram_broker, is_shared_vram_broker) = if let Some(ref broker) = opts.vram_broker {
                (Arc::clone(broker), true)
            } else {
                let (free_vram, _) = rt.free_vram()?;
                let desired_arena_bytes = if let Some(b) = opts.max_vram_arena_bytes {
                    (b / COARSE_VRAM_SLAB_BYTES).max(1) * COARSE_VRAM_SLAB_BYTES
                } else if total_cold_bytes < (64 << 20) {
                    COARSE_VRAM_SLAB_BYTES
                } else {
                    let headroom = if free_vram > (4 << 30) {
                        512 << 20
                    } else {
                        256 << 20
                    };
                    let usable = free_vram.saturating_sub(headroom);
                    (usable / COARSE_VRAM_SLAB_BYTES).max(1) * COARSE_VRAM_SLAB_BYTES
                };
                (VramBroker::with_budget(&rt, desired_arena_bytes, 0)?, false)
            };
            let vram_owner_id = vram_broker.register_owner(&m5_config.name);
            let mut owner_guard = VramOwnerGuard::new(Arc::clone(&vram_broker), vram_owner_id);
            let slab_bytes = vram_broker.slab_bytes().max(SUPERBLOCK_BYTES);
            let broker_snap = vram_broker.snapshot();
            let avail_slabs = vram_broker
                .max_slabs()
                .saturating_sub(broker_snap.total_leased_slabs() + broker_snap.transient_slabs)
                .max(1);
            let (free_driver_bytes, total_driver_bytes) = rt.free_vram()?;
            let pooled_bytes = broker_snap.free_physical_slabs.saturating_mul(slab_bytes);
            let usable_live_bytes = free_driver_bytes
                .saturating_sub(broker_snap.headroom_bytes)
                .saturating_add(pooled_bytes);
            let live_slabs = (usable_live_bytes / slab_bytes).max(1).min(avail_slabs);
            let initial_target_slabs = if let Some(b) = opts.max_vram_arena_bytes {
                (b / slab_bytes).max(1).min(live_slabs)
            } else if total_cold_bytes < (64 << 20) {
                1
            } else {
                live_slabs
            };
            let reserve_slabs = if let Some(b) = opts.max_vram_arena_bytes {
                (b / slab_bytes).max(1).min(vram_broker.max_slabs())
            } else if total_cold_bytes < (64 << 20) {
                1
            } else {
                let static_approx = dense_bytes
                    .saturating_add(head_proxy_bytes)
                    .saturating_add(draft_head_proxy_bytes)
                    .saturating_add(gdp_commit_weights_buf.len())
                    .saturating_add(scratch_bytes_cap)
                    .saturating_add(step_params_bytes)
                    .saturating_add(staging_bytes)
                    .saturating_add((MAX_BATCH + MAX_BATCH) * seq_state_stride);
                let other_leased_bytes = broker_snap
                    .total_leased_slabs()
                    .saturating_add(broker_snap.transient_slabs)
                    .saturating_mul(slab_bytes);
                let live_ceiling_bytes = usable_live_bytes.saturating_add(other_leased_bytes);
                let device_max_arena = total_driver_bytes
                    .saturating_sub(static_approx)
                    .saturating_sub(broker_snap.headroom_bytes)
                    .min(live_ceiling_bytes);
                let sbs_per_slab = (slab_bytes / SUPERBLOCK_BYTES).max(1);
                let slots_per_sb_est = (SUPERBLOCK_BYTES / expert_blob_bytes.max(1)).max(1);
                let max_sbs_for_all = (n_expert_layers * expert_count).div_ceil(slots_per_sb_est);
                let model_max_slabs = max_sbs_for_all
                    .saturating_add(KV_HEADROOM_SUPERBLOCKS.max(4))
                    .div_ceil(sbs_per_slab)
                    .max(1);
                let dev_slabs = (device_max_arena / slab_bytes).max(initial_target_slabs);
                dev_slabs
                    .min(vram_broker.max_slabs())
                    .min(model_max_slabs.max(initial_target_slabs))
                    .max(initial_target_slabs)
            };
            let mut vram_vmm =
                vram_broker.create_arena(vram_owner_id, reserve_slabs * slab_bytes)?;
            let mut mapped_slabs = 0usize;
            for idx in 0..initial_target_slabs {
                match vram_vmm.map_slab(idx) {
                    Ok(_) => mapped_slabs += 1,
                    Err(CudaError::OutOfArena) if mapped_slabs >= 1 => break,
                    Err(e) => return Err(ModelError::Cuda(e)),
                }
            }
            let mut arena = TwoSidedSuperblockArena::new(
                vram_vmm.base_ptr(),
                vram_vmm.reserved_bytes(),
                SUPERBLOCK_BYTES,
            );
            vision_pin_gate.allow();

            let max_total_experts = n_expert_layers * expert_count;
            let slots_per_sb = SUPERBLOCK_BYTES / expert_blob_bytes;
            let mapped_sbs = vram_vmm.mapped_bytes() / SUPERBLOCK_BYTES;
            let kv_headroom_sbs = KV_HEADROOM_SUPERBLOCKS.min((mapped_sbs / 4).max(1));
            let allow_dynamic_lending = opts.expert_cache_slots.is_none()
                && max_total_experts > 32
                && mapped_sbs > kv_headroom_sbs;
            let base_slot_weights = if n_expert_layers == 29 && expert_count == 512 {
                MISTRAL5_CUSTOM_SLOT_WEIGHTS.to_vec()
            } else {
                vec![10u32; n_expert_layers]
            };
            let expert_slot_weights = adjust_vram_slot_weights_for_host_residency(
                &base_slot_weights,
                &expert_store,
                inactive_layer,
            );
            let total_expert_slots = if let Some(s) = opts.expert_cache_slots {
                s.min(max_total_experts)
            } else if max_total_experts <= 32 {
                max_total_experts
            } else if allow_dynamic_lending {
                let budget_sbs = mapped_sbs.saturating_sub(kv_headroom_sbs);
                (budget_sbs * slots_per_sb.max(1)).min(max_total_experts)
            } else {
                let budget_sbs = (mapped_sbs * 60) / 100;
                (budget_sbs * slots_per_sb.max(1)).min(max_total_experts)
            };

            let mut expert_cache = if n_expert_layers == 29 && expert_count == 512 {
                let mut w_arr = MISTRAL5_CUSTOM_SLOT_WEIGHTS;
                w_arr.copy_from_slice(&expert_slot_weights[..29]);
                ExpertCacheBank::for_mistral5(total_expert_slots, Some(&w_arr))
            } else {
                let per_layer = caldera_kv::allocate_weighted_slots(
                    total_expert_slots,
                    expert_count,
                    &expert_slot_weights,
                );
                ExpertCacheBank::with_layer_slots(expert_count, &per_layer, K_VICTIM_HALF_LIFE)
            };
            if allow_dynamic_lending {
                expert_cache.allocate_striped_slots_from_arena(
                    &mut arena,
                    expert_blob_bytes,
                    &expert_slot_weights,
                )?;
            } else {
                expert_cache.allocate_slots_from_arena(&mut arena, expert_blob_bytes)?;
            }

            let seeded_slots = if n_expert_layers == 29
                && expert_count == 512
                && total_expert_slots < max_total_experts
            {
                let ranked: Vec<Vec<usize>> = MISTRAL5_RANKED_EXPERTS
                    .iter()
                    .map(|s| s.iter().map(|&id| id as usize).collect())
                    .collect();
                expert_cache.seed_from_layer_profiles(&ranked)
            } else if total_expert_slots < max_total_experts && m5_config.expert_count >= 64 {
                expert_cache.seed_deterministic_fallback()
            } else {
                expert_cache.seeded_slots()
            };

            let vram_cache_t0 = Instant::now();
            seed_expert_cache_to_vram(
                &rt,
                &expert_store,
                disk_fallback.as_ref(),
                seeded_slots,
                expert_blob_bytes,
            )?;
            let load_vram_cache_ms = vram_cache_t0.elapsed().as_secs_f64() * 1000.0;
            if total_expert_slots < max_total_experts && m5_config.expert_count >= 64 {
                expert_cache.set_initial_slot_freq(0);
                expert_cache.set_promote_margin(2);
                expert_cache.set_max_freq(255);
                expert_cache.set_decay_period(K_VICTIM_HALF_LIFE);
            }
            rt.copy_htod_async(
                step_params.expert_tables,
                &expert_cache.flat_vram_table(),
                rt.compute_stream,
            )?;

            let kv_allocator = PagedKvAllocator::for_mistral5_sdsa(&arena)?;
            let gdp_pool = GdpCheckpointPool::empty(ckpt_bytes.max(1))?;
            let prefix_dag = PrefixDag::default();

            let mut bell_ctrl =
                MappedBellBuffer::allocate(&rt, std::mem::size_of::<BellControlBlock>().max(4096))?;
            bell_ctrl.zero_all();
            let bell_bank_elems = 2 * bell_bank_tasks * exp_lat;
            let mut bell_payload = MappedBellBuffer::allocate(&rt, 2 * bell_bank_elems * 4)?;
            bell_payload.zero_all();
            let prefill_eids_host = PinnedHostMmap::alloc_and_register(
                &rt,
                (max_prompt_chunk * top_k * 4).max(256),
                0,
            )?;
            let prefill_tail_eids_host = PinnedHostMmap::alloc_and_register(
                &rt,
                (n_moe.max(1) * 256 * top_k * 4).max(256),
                0,
            )?;
            let prefill_lat_host = MappedBellBuffer::allocate(
                &rt,
                (bell_bank_tasks.max(base_scratch_chunk) * exp_lat * 4).max(256),
            )?;
            let cpu_lat_tids_host =
                MappedBellBuffer::allocate(&rt, (bell_bank_tasks * 4).max(256))?;
            let prefill_scatter_tids_host = [
                PinnedHostMmap::alloc_and_register(&rt, (bell_bank_tasks * 4).max(256), 0)?,
                PinnedHostMmap::alloc_and_register(&rt, (bell_bank_tasks * 4).max(256), 0)?,
            ];
            let meta_slot_bytes = align_up(prefill_max_groups * 4, 64)
                + align_up((prefill_max_groups + 1) * 4, 64)
                + align_up(max_prompt_chunk * top_k * 4, 64);
            let prefill_meta_host = [
                PinnedHostMmap::alloc_and_register(&rt, meta_slot_bytes.max(256), 0)?,
                PinnedHostMmap::alloc_and_register(&rt, meta_slot_bytes.max(256), 0)?,
                PinnedHostMmap::alloc_and_register(&rt, meta_slot_bytes.max(256), 0)?,
            ];
            let prefill_tab_host = [
                PinnedHostMmap::alloc_and_register(
                    &rt,
                    (expert_count * 8 * n_expert_layers.max(1)).max(256),
                    0,
                )?,
                PinnedHostMmap::alloc_and_register(
                    &rt,
                    (expert_count * 8 * n_expert_layers.max(1)).max(256),
                    0,
                )?,
            ];
            let vram_table_bytes = (n_expert_layers * expert_count * 8).max(256);
            let vram_table_host = [
                PinnedHostMmap::alloc_and_register(&rt, vram_table_bytes, 0)?,
                PinnedHostMmap::alloc_and_register(&rt, vram_table_bytes, 0)?,
            ];
            let mtp_tab_host =
                PinnedHostMmap::alloc_and_register(&rt, (expert_count * 8).max(256), 0)?;
            let step_scalars_host = PinnedHostMmap::alloc_and_register(
                &rt,
                align_up((64 + max_prompt_chunk) * 4, 256),
                0,
            )?;
            let s_ptrs_host = PinnedHostMmap::alloc_and_register(
                &rt,
                align_up(n_gdp.max(1) * MAX_BATCH * 8 * 2, 256),
                0,
            )?;
            let mtp_bt_host = PinnedHostMmap::alloc_and_register(
                &rt,
                align_up(
                    2 * MAX_BATCH * step_params.mtp_block_table_stride.max(1) * 4,
                    256,
                ),
                0,
            )?;
            let mtp_draft_embd_host = PinnedHostMmap::alloc_and_register(
                &rt,
                (MAX_VERIFY_REPLAY.max(MAX_BATCH) * m5_config.hidden_size * 2).max(256),
                0,
            )?;
            let mtp_draft_scalars_host = PinnedHostMmap::alloc_and_register(&rt, 512, 0)?;
            let draft_vocab_dyn_host =
                PinnedHostMmap::alloc_and_register(&rt, (DRAFT_VOCAB_DYN_CAP * 4).max(256), 0)?;
            let (_, _, _, _, _, _, readback_bytes) =
                Mistral5Model::readback_layout_offsets(blocks.len(), n_moe, top_k);
            let decode_readback_host =
                PinnedHostMmap::alloc_and_register(&rt, readback_bytes.max(256), 0)?;
            let logits_readback_host = PinnedHostMmap::alloc_and_register(
                &rt,
                (MAX_LOGITS_BATCH * m5_config.vocab_size * 4).max(256),
                0,
            )?;
            let h_finals_readback_host = PinnedHostMmap::alloc_and_register(
                &rt,
                (MAX_LOGITS_BATCH * m5_config.hidden_size * 4).max(256),
                0,
            )?;

            let shared_bell = resolve_or_spawn_shared_bell(
                opts.shared_bell.as_ref(),
                Some(&caps),
                opts.moe_worker_cores.as_deref(),
            )?;
            let bell = register_store_on_shared_bell(
                &shared_bell,
                &bell_ctrl,
                &bell_payload,
                Arc::clone(&expert_store),
                Arc::clone(&disk_fallback) as Arc<dyn HostExpertDiskFallback>,
                down_colmajor_geom.is_some(),
            )?;

            let ring_ev = OwnedCuEvent::new_blocking(&rt)?;
            let mut ring_evs = Vec::with_capacity(n_moe.max(1));
            for _ in 0..n_moe.max(1) {
                ring_evs.push(OwnedCuEvent::new_blocking(&rt)?);
            }
            let decode_done_ev = OwnedCuEvent::new_blocking(&rt)?;
            let meta_ev = OwnedCuEvent::new_blocking(&rt)?;
            let cpu_lat_ev = OwnedCuEvent::new_blocking(&rt)?;
            let promo_comp_ev = OwnedCuEvent::new_blocking(&rt)?;
            let promo_stream = OwnedCuStream::new_non_blocking(&rt)?;
            let side_fj = SideStreamForkJoin::for_runtime_side_stream(&rt)?;
            let prefill_bank_copy_ev = [
                OwnedCuEvent::new_blocking(&rt)?,
                OwnedCuEvent::new_blocking(&rt)?,
            ];
            let prefill_bank_comp_ev = [
                OwnedCuEvent::new_blocking(&rt)?,
                OwnedCuEvent::new_blocking(&rt)?,
            ];
            let prefill_hot_meta_ev = OwnedCuEvent::new_blocking(&rt)?;
            let bell_scatter_ev = [
                OwnedCuEvent::new_blocking(&rt)?,
                OwnedCuEvent::new_blocking(&rt)?,
            ];
            let vram_table_ev = [
                OwnedCuEvent::new_blocking(&rt)?,
                OwnedCuEvent::new_blocking(&rt)?,
            ];
            let mtp_promo_ev = OwnedCuEvent::new_blocking(&rt)?;
            let host_pinned_ev = OwnedCuEvent::new_blocking(&rt)?;

            let all_on_card = (0..n_expert_layers).all(|l| expert_cache.is_layer_all_resident(l));
            let mtp_all_on_card =
                all_on_card || expert_cache.is_layer_all_resident(m5_config.expert_layer_count);

            let vision = if let Some(handle) = vision_weights_handle {
                let weights = handle.join().map_err(|_| {
                    ModelError::InvalidConfig("vision loader thread panicked".into())
                })??;
                let encoder =
                    VisionEncoder::from_weights(&rt, weights, opts.nvrtc_cache_dir.as_deref())?;
                let splice_src_host =
                    MappedBellBuffer::allocate(&rt, (max_prompt_chunk * 4).max(256))?;
                let splice_dst_host =
                    MappedBellBuffer::allocate(&rt, (max_prompt_chunk * 4).max(256))?;
                let splice_ev = OwnedCuEvent::new_blocking(&rt)?;
                Some(Mistral5VisionState {
                    encoder,
                    cache: VisionMediaCache::default(),
                    splice_src_host,
                    splice_dst_host,
                    splice_ev,
                    splice_in_use: false,
                })
            } else if let Some(v_cfg) = vision_cfg {
                let encoder = VisionEncoder::open_on_demand(
                    &rt,
                    &basalt,
                    &basalt_path,
                    v_cfg,
                    opts.nvrtc_cache_dir.as_deref(),
                )?;
                let saved_mib = vision_host_est >> 20;
                log_info(
                    "ram",
                    &format!("using on-demand streaming vision encoder saved_mib={saved_mib}"),
                );
                let splice_src_host =
                    MappedBellBuffer::allocate(&rt, (max_prompt_chunk * 4).max(256))?;
                let splice_dst_host =
                    MappedBellBuffer::allocate(&rt, (max_prompt_chunk * 4).max(256))?;
                let splice_ev = OwnedCuEvent::new_blocking(&rt)?;
                Some(Mistral5VisionState {
                    encoder,
                    cache: VisionMediaCache::default(),
                    splice_src_host,
                    splice_dst_host,
                    splice_ev,
                    splice_in_use: false,
                })
            } else {
                None
            };
            let vision_disk_bytes = vision.as_ref().map(|v| v.encoder.disk_bytes()).unwrap_or(0);

            rt.blocking_sync_compute()?;
            let load_ms = load_t0.elapsed().as_secs_f64() * 1000.0;
            let load_bytes = host_embd
                .loaded_disk_bytes()
                .saturating_add(dense_disk_bytes)
                .saturating_add(experts_disk_bytes)
                .saturating_add(vision_disk_bytes);
            let load_gb_s = if load_ms > 0.0 {
                (load_bytes as f64 / 1e9) / (load_ms / 1000.0)
            } else {
                0.0
            };
            load_mem_checkpoints.push(capture_mem_audit("after_vram_arena_and_bell", Some(&rt)));

            let phase_profile = Mistral5PhaseProfile {
                dense_bytes,
                scratch_bytes: scratch_bytes_cap,
                staging_bytes,
                seq_states_bytes: (MAX_BATCH + MAX_BATCH) * seq_state_stride,
                arena_bytes: vram_vmm.mapped_bytes(),
                arena_total_blocks: arena.total_blocks,
                expert_slots_total: total_expert_slots,
                expert_slots_l0: expert_cache.layer_slots(0).unwrap_or(0),
                expert_slots_l9: expert_cache.layer_slots(9).unwrap_or(0),
                expert_slots_l28: expert_cache.layer_slots(28).unwrap_or(0),
                host_vmm_mapped_bytes: expert_store.mapped_bytes(),
                host_mmap_thp_chunks: expert_store.hugepage_advised_chunks(),
                cold_weights_bytes,
                load_bytes,
                load_ms,
                load_gb_s,
                load_embd_ms,
                load_dense_ms,
                load_experts_ms,
                load_vram_cache_ms,
                load_mem_checkpoints,
                ..Default::default()
            };

            let topology = build_mistral5_topology(
                &m5_config,
                effective_kv_dtype,
                &kv_layout,
                mtp_weights.is_some(),
                ckpt_bytes,
                host_embd.row_bytes(),
                n_expert_layers,
                expert_count,
                expert_blob_bytes,
            );
            let warm_dense_bundle = WarmRamBundle::new_immutable(&rt);
            let is_demoted = Arc::new(AtomicBool::new(false));
            owner_guard.disarm();

            let gpu_ts_profile = GpuTimestampProfile::from_layers(init_layer_gpu_timings(&blocks));
            let mut model = Self {
                bell: Some(bell),
                bell_ctrl,
                bell_payload,
                bell_bank_tasks,
                in_flight_promotions: Vec::new(),
                _host_broker_reg: None,
                expert_store,
                disk_fallback,
                host_embd,
                embd_gather_host,
                prefill_eids_host,
                prefill_tail_eids_host,
                prefill_lat_host,
                cpu_lat_tids_host,
                prefill_scatter_tids_host,
                prefill_meta_host,
                prefill_tab_host,
                vram_table_host,
                mtp_tab_host,
                step_scalars_host,
                s_ptrs_host,
                mtp_bt_host,
                mtp_draft_embd_host,
                mtp_draft_scalars_host,
                draft_vocab_dyn_host,
                decode_readback_host,
                logits_readback_host,
                h_finals_readback_host,
                rt: Arc::clone(&rt),
                kernels,
                gemm,
                aux,
                basalt_path,
                trunk_overlays,
                max_prompt_chunk,
                m5_config,
                model_config,
                topology,
                dense_buf,
                dense_slab,
                dense_bytes,
                output_weight,
                head_proxy_buf,
                head_proxy,
                head_proxy_bytes,
                draft_head_proxy_buf,
                draft_head_proxy,
                draft_head_proxy_bytes,
                gdp_commit_weights_buf,
                gdp_commit_weights_dev,
                output_norm,
                readout_weights,
                blocks,
                mtp_weights,
                adapters,
                active_abl4: None,
                active_lora: None,
                vision,
                vram_broker,
                vram_owner_id,
                is_shared_vram_broker,
                vram_vmm,
                arena,
                expert_cache,
                expert_slot_weights,
                use_mtp: opts.use_mtp,
                initial_expert_cache_slots: opts.expert_cache_slots,
                kv_headroom_sbs,
                allow_dynamic_lending,
                kv_allocator,
                gdp_pool,
                prefix_dag,
                kv_layout,
                scratch_buf,
                scratch_bytes_cap,
                scratch,
                step_params_buf,
                step_params_bytes,
                step_params,
                staging_buf,
                staging_bytes,
                staging_slots,
                seq_states_buf,
                seq_state_stride,
                seq_states,
                verify_backup_s_state,
                graphs: HashMap::new(),
                draft_chain_graphs: HashMap::new(),
                replay_graphs: HashMap::new(),
                graph_capture_count: 0,
                draft_chain_scratch_launches: 0,
                ring_ev,
                ring_evs,
                decode_done_ev,
                meta_ev,
                cpu_lat_ev,
                promo_comp_ev,
                promo_stream,
                side_fj,
                draft_vocab,
                pending_verify_routing: None,
                spec_pending: [None; MAX_BATCH],
                split_verify_state: [None; MAX_BATCH],
                spec_rng_state: 0x243f_6a88_85a3_08d3,
                prefill_bank_copy_ev,
                prefill_bank_comp_ev,
                prefill_bank_leases: [Vec::new(), Vec::new()],
                prefill_bank_in_use: [false, false],
                prefill_bank_comp_in_use: [false, false],
                prefill_next_bank: 0,
                prefill_hot_meta_ev,
                prefill_hot_meta_in_use: false,
                bell_scatter_ev,
                bell_scatter_in_use: [false, false],
                bell_next_bank: 0,
                vram_table_ev,
                vram_table_in_use: [false, false],
                vram_table_idx: 0,
                mtp_promo_ev,
                mtp_promo_leases: Vec::new(),
                mtp_promo_in_use: false,
                mtp_tab_dirty: false,
                host_pinned_ev,
                host_pinned_in_use: false,
                mtp_k0_pinned_in_use: false,
                last_s_ptrs_state: None,
                last_bt_state: None,
                last_seq_ids_shape: Some((2, 1)),
                last_mtp_bt_state: None,
                verify_gdp_replay_slots: [usize::MAX; MAX_BATCH],
                verify_gdp_replay_lens: [0; MAX_BATCH],
                verify_logits_rows: 0,
                verify_logits_exact: true,
                bell_seq: 0,
                n_gdp,
                n_sdsa,
                n_moe,
                _n_expert_layers: n_expert_layers,
                expert_count,
                expert_blob_bytes,
                expert_up_bytes,
                down_colmajor: down_colmajor_geom.is_some(),
                max_bf16_cols,
                idx_kw_rows,
                s_state_layer_bytes,
                conv_state_layer_bytes,
                ckpt_bytes,
                all_on_card,
                mtp_all_on_card,
                defer_wide_prefill_refill: false,
                prefill_loan_needs_refill: false,
                cold_weights_bytes,
                warm_dense_bundle,
                is_demoted,
                profile_gpu_phases: false,
                profile_timestamps: false,
                gpu_ts_profile,
                prefill_layer_disk_misses: vec![0u64; n_expert_layers],
                prefill_bell_layer_disk_misses: vec![0u64; n_expert_layers],
                decode_staging_layer_disk_misses: vec![0u64; n_expert_layers],
                layer_evictions: vec![0u64; n_expert_layers],
                decode_dense_read_bytes,
                decode_gpu_bytes_total: 0,
                decode_ts_gpu_bytes_total: 0,
                decode_byte_steps: 0,
                decode_wall_ns: 0,
                vhead_stats: Mistral5VheadStats::default(),
                phase_profile,
                sub_timers: SubPhaseTimers::default(),
            };

            if let Some(ref hmb) = opts.host_memory_broker {
                let alive = Arc::new(AtomicBool::new(true));
                let mut client_ids = Vec::with_capacity(2);
                client_ids.push(hmb.register_client(
                    EvictionTier::HostExpertVmm,
                    &format!("{}:experts", model.m5_config.name),
                    Arc::new(HostExpertStoreEvictor::new(
                        Arc::clone(&model.expert_store),
                        Arc::clone(&model.disk_fallback) as Arc<dyn HostExpertDiskFallback>,
                        desired_host_vmm_bytes,
                        Arc::clone(&model.is_demoted),
                        Arc::clone(&alive),
                        None,
                    )),
                ));
                client_ids.push(hmb.register_client(
                    EvictionTier::WarmRamStandby,
                    &format!("{}:warm_dense", model.m5_config.name),
                    Arc::new(WarmShadowEvictor::new(Arc::clone(&model.warm_dense_bundle))),
                ));
                let accounted_pinned = model.host_embd.host_bytes()
                    + model.vision_host_weights_bytes()
                    + model.pinned_staging_host_bytes();
                if accounted_pinned > 0
                    && let Ok(pos) = isize::try_from(accounted_pinned)
                {
                    hmb.record_accounted_bytes(EvictionTier::AccountedPinned, pos);
                }
                hmb.notify_model_load_burst(Duration::from_secs(5));
                model._host_broker_reg = Some(HostBrokerRegistration::new(
                    Arc::clone(hmb),
                    client_ids,
                    accounted_pinned,
                    alive,
                ));
            }

            if let Some((ref abl, scale)) = opts.abl4 {
                model.swap_abl4(Some(abl), scale)?;
            } else {
                model.swap_abl4(None, 0.0)?;
            }
            if let Some((ref lora, scale)) = opts.lora {
                model.swap_lora(Some(lora), scale)?;
            } else {
                model.swap_lora(None, 0.0)?;
            }
            model.adapters.identity_hash = compute_adapter_identity_hash(
                opts.abl4.as_ref().map(|(a, _)| a),
                opts.abl4.as_ref().map(|(_, s)| *s).unwrap_or(0.0),
                opts.lora.as_ref().map(|(l, _)| l),
                opts.lora.as_ref().map(|(_, s)| *s).unwrap_or(0.0),
            );
            rt.blocking_sync_compute()?;

            Ok(model)
        })
    }

    pub fn shrink_host_vmm(&mut self, target_release_bytes: usize) -> Result<usize, ModelError> {
        self.rt.bind_current_thread()?;
        self.wait_host_pinned_idle()?;
        self.drain_prefill_banks()?;
        self.drain_mtp_promos(true)?;
        self.sync_all_in_flight_promotions()?;
        self.rt.blocking_sync_copy()?;
        self.rt.blocking_sync_compute()?;
        Ok(self.expert_store.shrink_unpinned(target_release_bytes)?)
    }

    pub fn regrow_host_vmm(&self, target_add_bytes: usize) -> Result<usize, ModelError> {
        let fb = &self.disk_fallback;
        Ok(self
            .expert_store
            .regrow_chunks(target_add_bytes, |chunk_idx, slice| {
                fb.read_chunk(chunk_idx, slice)?;
                Ok(())
            })?)
    }

    pub fn swap_abl4(&mut self, abl: Option<&Abl4File>, scale: f32) -> Result<(), ModelError> {
        self.ensure_not_demoted()?;
        self.adapters
            .swap_abl4(&self.rt, self.m5_config.hidden_size, abl, scale)?;
        self.active_abl4 = abl.cloned().map(|a| (a, scale));
        Ok(())
    }

    pub fn swap_lora(
        &mut self,
        lora: Option<&DenseLoraFile>,
        scale: f32,
    ) -> Result<(), ModelError> {
        self.ensure_not_demoted()?;
        self.adapters
            .swap_lora(&self.rt, self.m5_config.block_count, lora, scale)?;
        self.active_lora = lora.cloned().map(|l| (l, scale));
        Ok(())
    }

    pub fn reset_seq(&mut self, seq_slot: usize) -> Result<(), ModelError> {
        self.ensure_not_demoted()?;
        if seq_slot >= MAX_BATCH {
            return Err(ModelError::InvalidConfig(format!(
                "seq_slot {seq_slot} >= {MAX_BATCH}"
            )));
        }
        self.spec_pending[seq_slot] = None;
        self.split_verify_state[seq_slot] = None;
        self.rt.bind_current_thread()?;
        self.flush_pending_verify_routing()?;
        let seq = &mut self.seq_states[seq_slot];
        for layer_pages in &mut seq.page_handles {
            for h in layer_pages.drain(..) {
                let _ = self.kv_allocator.free_page(h);
            }
        }
        for bt in &mut seq.block_tables {
            bt.clear();
        }
        for h in seq.mtp_page_handles.drain(..) {
            let _ = self.kv_allocator.free_page(h);
        }
        seq.mtp_block_table.clear();
        seq.pos = 0;
        seq.mtp_pos = 0;
        seq.has_last_h = false;
        seq.reset_ckpts(None);
        let s_state_buf = seq.s_state_buf;
        self.last_bt_state = None;
        self.last_mtp_bt_state = None;
        self.verify_gdp_replay_lens = [0; MAX_BATCH];
        self.reclaim_empty_kv_and_gdp_sbs();
        let _ = self.maybe_lend_free_sbs_to_experts();
        self.refresh_all_on_card();
        if self.ckpt_bytes > 0 {
            self.rt
                .memset_async(s_state_buf, 0, self.ckpt_bytes, self.rt.compute_stream)?;
        }
        Ok(())
    }

    pub fn reset_state(&mut self) -> Result<(), ModelError> {
        for s in 0..MAX_BATCH {
            self.reset_seq(s)?;
        }
        self.rt.blocking_sync_compute()?;
        Ok(())
    }

    pub fn snapshot_seq_state(
        &self,
        seq_slot: usize,
        dst_gdp_buf: CuDevicePtr,
    ) -> Result<usize, ModelError> {
        self.rt.bind_current_thread()?;
        let seq = self
            .seq_states
            .get(seq_slot)
            .ok_or_else(|| ModelError::InvalidConfig("invalid seq_slot".into()))?;
        if self.ckpt_bytes > 0 && dst_gdp_buf != 0 {
            self.rt.copy_dtod_async(
                dst_gdp_buf,
                seq.s_state_buf,
                self.ckpt_bytes,
                self.rt.compute_stream,
            )?;
        }
        Ok(seq.pos)
    }

    pub fn restore_seq_state(
        &mut self,
        seq_slot: usize,
        src_gdp_buf: CuDevicePtr,
        target_pos: usize,
    ) -> Result<(), ModelError> {
        self.ensure_not_demoted()?;
        if seq_slot >= MAX_BATCH {
            return Err(ModelError::InvalidConfig("invalid seq_slot".into()));
        }
        self.rt.bind_current_thread()?;
        let should_flush = if let Some(ref mut p) = self.pending_verify_routing {
            p.drop_slot(seq_slot)
        } else {
            false
        };
        if should_flush {
            self.flush_pending_verify_routing()?;
        }
        if self.ckpt_bytes > 0 && src_gdp_buf != 0 {
            self.rt.copy_dtod_async(
                self.seq_states[seq_slot].s_state_buf,
                src_gdp_buf,
                self.ckpt_bytes,
                self.rt.compute_stream,
            )?;
        }
        let tokens_per_page = self.kv_layout.tokens_per_page;
        let page_bytes = self.kv_layout.page_bytes;
        let needed_pages = target_pos.div_ceil(tokens_per_page);
        let new_mtp_pos = self.seq_states[seq_slot].mtp_pos.min(target_pos);
        let needed_mtp_pages = new_mtp_pos.div_ceil(tokens_per_page);

        {
            let seq = &mut self.seq_states[seq_slot];
            seq.pos = target_pos;
            seq.mtp_pos = new_mtp_pos;
            seq.has_last_h = false;
            seq.truncate_ckpts_above(target_pos);
            for l in 0..self.n_sdsa {
                while seq.page_handles[l].len() > needed_pages {
                    if let Some(h) = seq.page_handles[l].pop() {
                        let _ = self.kv_allocator.free_page(h);
                    }
                    seq.block_tables[l].pop();
                }
            }
            while seq.mtp_page_handles.len() > needed_mtp_pages {
                if let Some(h) = seq.mtp_page_handles.pop() {
                    let _ = self.kv_allocator.free_page(h);
                }
                seq.mtp_block_table.pop();
            }
        }

        if needed_pages > 0 && !target_pos.is_multiple_of(tokens_per_page) {
            let tail_idx = needed_pages - 1;
            for l in 0..self.n_sdsa {
                if let Some(&old_h) = self.seq_states[seq_slot].page_handles[l].get(tail_idx)
                    && self.kv_allocator.page_refcount(old_h) > 1
                {
                    let new_h = self.alloc_kv_page_with_reclaim()?;
                    let copy_res = (|| -> Result<(), ModelError> {
                        let old_ptr = self.kv_allocator.page_ptr(old_h)?;
                        let new_ptr = self.kv_allocator.page_ptr(new_h)?;
                        self.rt.copy_dtod_async(
                            new_ptr,
                            old_ptr,
                            page_bytes,
                            self.rt.compute_stream,
                        )?;
                        Ok(())
                    })();
                    if let Err(e) = copy_res {
                        let _ = self.rt.blocking_sync_compute();
                        let _ = self.kv_allocator.free_page(new_h);
                        return Err(e);
                    }
                    let _ = self.kv_allocator.free_page(old_h);
                    self.seq_states[seq_slot].page_handles[l][tail_idx] = new_h;
                    self.seq_states[seq_slot].block_tables[l][tail_idx] = new_h.0;
                }
            }
        }

        if needed_mtp_pages > 0 && !new_mtp_pos.is_multiple_of(tokens_per_page) {
            let tail_mtp = needed_mtp_pages - 1;
            if let Some(&old_h) = self.seq_states[seq_slot].mtp_page_handles.get(tail_mtp)
                && self.kv_allocator.page_refcount(old_h) > 1
            {
                let new_h = self.alloc_kv_page_with_reclaim()?;
                let copy_res = (|| -> Result<(), ModelError> {
                    let old_ptr = self.kv_allocator.page_ptr(old_h)?;
                    let new_ptr = self.kv_allocator.page_ptr(new_h)?;
                    self.rt.copy_dtod_async(
                        new_ptr,
                        old_ptr,
                        page_bytes,
                        self.rt.compute_stream,
                    )?;
                    Ok(())
                })();
                if let Err(e) = copy_res {
                    let _ = self.rt.blocking_sync_compute();
                    let _ = self.kv_allocator.free_page(new_h);
                    return Err(e);
                }
                let _ = self.kv_allocator.free_page(old_h);
                self.seq_states[seq_slot].mtp_page_handles[tail_mtp] = new_h;
                self.seq_states[seq_slot].mtp_block_table[tail_mtp] = new_h.0;
            }
        }

        self.reclaim_empty_kv_and_gdp_sbs();
        let _ = self.maybe_lend_free_sbs_to_experts();
        self.refresh_all_on_card();
        self.last_bt_state = None;
        self.last_mtp_bt_state = None;
        self.verify_gdp_replay_lens = [0; MAX_BATCH];
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn park_prefix_block(
        &mut self,
        hash: BlockHash,
        parent_hash: BlockHash,
        token_count: usize,
        sdsa_pages: &[KvPageHandle],
        gdp_ckpt: Option<GdpCheckpointHandle>,
        park_dir: &Path,
        require_xfs: bool,
    ) -> Result<PathBuf, ModelError> {
        park_prefix_block_common(
            &self.rt,
            &self.kv_allocator,
            &self.gdp_pool,
            PrefixBundleDims {
                page_bytes: self.kv_layout.page_bytes,
                ckpt_bytes: self.ckpt_bytes,
            },
            hash,
            parent_hash,
            token_count,
            sdsa_pages,
            gdp_ckpt,
            park_dir,
            require_xfs,
        )
    }

    pub fn restore_prefix_block(
        &mut self,
        bundle_path: &Path,
        hash: BlockHash,
    ) -> Result<(Vec<KvPageHandle>, Option<GdpCheckpointHandle>), ModelError> {
        self.ensure_not_demoted()?;
        self.quiesce_for_vram_reclaim()?;
        let rt = Arc::clone(&self.rt);
        let expert_cache = RefCell::new(&mut self.expert_cache);
        let vram_vmm = &mut self.vram_vmm;
        let phase_arena_bytes = &mut self.phase_profile.arena_bytes;
        let reclaimed_any = Cell::new(false);
        let mapped_any = Cell::new(false);
        let restored_res = restore_prefix_block_common(
            &rt,
            &mut self.arena,
            &mut self.kv_allocator,
            &mut self.gdp_pool,
            &mut self.prefix_dag,
            PrefixBundleDims {
                page_bytes: self.kv_layout.page_bytes,
                ckpt_bytes: self.ckpt_bytes,
            },
            bundle_path,
            hash,
            |arena, need_sbs| {
                let freed = reclaim_expert_sbs(arena, *expert_cache.borrow_mut(), need_sbs);
                if freed > 0 {
                    reclaimed_any.set(true);
                }
                Ok(freed)
            },
            |arena, need_sbs| {
                let mut outcome = crate::common::arena_host::KvSlabMapOutcome::default();
                let res = ensure_two_sided_kv_sbs_mapped(
                    &rt,
                    vram_vmm,
                    arena,
                    *expert_cache.borrow_mut(),
                    need_sbs,
                    &mut outcome,
                );
                if outcome.reclaimed_experts {
                    reclaimed_any.set(true);
                }
                if outcome.mapped_any {
                    *phase_arena_bytes = vram_vmm.mapped_bytes();
                    mapped_any.set(true);
                }
                res
            },
        );
        let upload_res = if reclaimed_any.get() {
            self.refresh_all_on_card();
            self.refresh_expert_slot_profile();
            self.mtp_tab_dirty = true;
            self.upload_vram_table_async(self.rt.compute_stream)
                .and_then(|()| self.rt.blocking_sync_compute().map_err(ModelError::Cuda))
        } else {
            Ok(())
        };
        if mapped_any.get() {
            self.invalidate_captured_graphs();
        }
        let restored = restored_res?;
        upload_res?;
        Ok((restored.kv_handles, restored.ckpt_handle))
    }

    pub fn park_seq_prefix_bundle(
        &mut self,
        seq_slot: usize,
        hash: BlockHash,
        parent_hash: BlockHash,
        token_count: usize,
        park_dir: &Path,
        require_xfs: bool,
    ) -> Result<(PathBuf, usize, usize), ModelError> {
        if seq_slot >= MAX_BATCH {
            return Err(ModelError::InvalidConfig("invalid seq_slot".into()));
        }
        self.rt.bind_current_thread()?;
        self.rt.blocking_sync_compute()?;

        let needed_pages = token_count.div_ceil(self.kv_layout.tokens_per_page);
        let mut sdsa_pages = Vec::with_capacity(self.n_sdsa * needed_pages);
        for (l, handles) in self.seq_states[seq_slot]
            .page_handles
            .iter()
            .enumerate()
            .take(self.n_sdsa)
        {
            if handles.len() < needed_pages {
                return Err(ModelError::InvalidConfig(format!(
                    "seq_slot {seq_slot} layer {l} has {} pages < needed {needed_pages}",
                    handles.len()
                )));
            }
            sdsa_pages.extend_from_slice(&handles[..needed_pages]);
        }

        let ckpt_h = if self.ckpt_bytes > 0 {
            let h = self.alloc_gdp_slot_with_reclaim(hash, token_count)?;
            let dst = self.gdp_pool.slot_ptr(h)?;
            if self.seq_states[seq_slot].pos == token_count {
                let src = self.seq_states[seq_slot].s_state_buf;
                self.rt
                    .copy_dtod_async(dst, src, self.ckpt_bytes, self.rt.compute_stream)?;
                self.rt.blocking_sync_compute()?;
            } else if let Some(buf) = self.seq_states[seq_slot].find_ckpt_exact(token_count) {
                if let Err(e) = self.rt.copy_htod_sync(dst, &buf) {
                    let _ = self.gdp_pool.free_slot(h);
                    return Err(e.into());
                }
            } else {
                let _ = self.gdp_pool.free_slot(h);
                return Err(ModelError::InvalidConfig(format!(
                    "no gdp checkpoint available for token_count {token_count} at seq pos {}",
                    self.seq_states[seq_slot].pos
                )));
            }
            Some(h)
        } else {
            None
        };

        let res = self.park_prefix_block(
            hash,
            parent_hash,
            token_count,
            &sdsa_pages,
            ckpt_h,
            park_dir,
            require_xfs,
        );
        if let Some(h) = ckpt_h {
            let _ = self.gdp_pool.free_slot(h);
        }
        let bundle_path = res?;
        let kv_bytes = sdsa_pages.len() * self.kv_layout.page_bytes;
        let gdp_bytes = if ckpt_h.is_some() { self.ckpt_bytes } else { 0 };
        Ok((bundle_path, kv_bytes, gdp_bytes))
    }

    pub fn restore_seq_prefix_bundle(
        &mut self,
        seq_slot: usize,
        bundle_path: &Path,
        hash: BlockHash,
        token_count: usize,
    ) -> Result<(usize, usize), ModelError> {
        if seq_slot >= MAX_BATCH {
            return Err(ModelError::InvalidConfig("invalid seq_slot".into()));
        }
        self.rt.bind_current_thread()?;
        let needed_pages = token_count.div_ceil(self.kv_layout.tokens_per_page);
        let expected_pages = self.n_sdsa * needed_pages;

        let (kv_handles, ckpt_handle) = self.restore_prefix_block(bundle_path, hash)?;
        if kv_handles.len() != expected_pages {
            let actual_pages = kv_handles.len();
            for h in kv_handles {
                let _ = self.kv_allocator.free_page(h);
            }
            if let Some(h) = ckpt_handle {
                let _ = self.gdp_pool.free_slot(h);
                if let Some(node) = self.prefix_dag.get_mut(hash)
                    && node.gdp_checkpoint == Some(h)
                {
                    node.gdp_checkpoint = None;
                }
            }
            return Err(ModelError::ShapeMismatch(format!(
                "restored kv page count {actual_pages} != expected {expected_pages}"
            )));
        }

        let gdp_bytes = if let Some(h) = ckpt_handle {
            if self.ckpt_bytes > 0 {
                let src = self.gdp_pool.slot_ptr(h)?;
                let dst = self.seq_states[seq_slot].s_state_buf;
                self.rt
                    .copy_dtod_async(dst, src, self.ckpt_bytes, self.rt.compute_stream)?;
                self.rt.blocking_sync_compute()?;
                let mut gdp_buf = vec![0u8; self.ckpt_bytes];
                self.rt.copy_dtoh_sync(&mut gdp_buf, dst)?;
                self.seq_states[seq_slot].reset_ckpts(Some((token_count, gdp_buf)));
            } else {
                self.seq_states[seq_slot].reset_ckpts(None);
            }
            let _ = self.gdp_pool.free_slot(h);
            if let Some(node) = self.prefix_dag.get_mut(hash)
                && node.gdp_checkpoint == Some(h)
            {
                node.gdp_checkpoint = None;
            }
            self.ckpt_bytes
        } else {
            self.seq_states[seq_slot].reset_ckpts(None);
            0
        };

        let seq = &mut self.seq_states[seq_slot];
        for layer_pages in &mut seq.page_handles {
            for h in layer_pages.drain(..) {
                let _ = self.kv_allocator.free_page(h);
            }
        }
        for bt in &mut seq.block_tables {
            bt.clear();
        }
        for h in seq.mtp_page_handles.drain(..) {
            let _ = self.kv_allocator.free_page(h);
        }
        seq.mtp_block_table.clear();

        if needed_pages > 0 {
            for (l, chunk) in kv_handles.chunks_exact(needed_pages).enumerate() {
                seq.page_handles[l].extend_from_slice(chunk);
                seq.block_tables[l].extend(chunk.iter().map(|h| h.0));
            }
        }
        seq.pos = token_count;
        seq.mtp_pos = 0;
        seq.has_last_h = false;
        self.kv_allocator.reclaim_empty_superblocks(&mut self.arena);
        let _ = self.maybe_lend_free_sbs_to_experts();
        self.last_bt_state = None;
        self.last_mtp_bt_state = None;
        self.verify_gdp_replay_lens = [0; MAX_BATCH];

        let kv_bytes = kv_handles.len() * self.kv_layout.page_bytes;
        Ok((kv_bytes, gdp_bytes))
    }

    pub fn capture_seq_prefix_snapshot(
        &mut self,
        seq_slot: usize,
        token_count: usize,
    ) -> Result<(Vec<u8>, Vec<u8>), ModelError> {
        if seq_slot >= MAX_BATCH {
            return Err(ModelError::InvalidConfig("invalid seq_slot".into()));
        }
        self.rt.bind_current_thread()?;
        self.rt.blocking_sync_compute()?;

        let needed_pages = token_count.div_ceil(self.kv_layout.tokens_per_page);
        let page_bytes = self.kv_layout.page_bytes;
        let mut sdsa_pages = Vec::with_capacity(self.n_sdsa * needed_pages);
        for (l, handles) in self.seq_states[seq_slot]
            .page_handles
            .iter()
            .enumerate()
            .take(self.n_sdsa)
        {
            if handles.len() < needed_pages {
                return Err(ModelError::InvalidConfig(format!(
                    "seq_slot {seq_slot} layer {l} has {} pages < needed {needed_pages}",
                    handles.len()
                )));
            }
            sdsa_pages.extend_from_slice(&handles[..needed_pages]);
        }

        let gdp_buf = if self.ckpt_bytes > 0 {
            if self.seq_states[seq_slot].pos == token_count {
                let mut buf = vec![0u8; self.ckpt_bytes];
                let src = self.seq_states[seq_slot].s_state_buf;
                self.rt.copy_dtoh_sync(&mut buf, src)?;
                buf
            } else if let Some(buf) = self.seq_states[seq_slot].find_ckpt_exact(token_count) {
                buf.as_ref().clone()
            } else {
                return Err(ModelError::InvalidConfig(format!(
                    "no gdp checkpoint available for token_count {token_count} at seq pos {}",
                    self.seq_states[seq_slot].pos
                )));
            }
        } else {
            Vec::new()
        };

        let mut kv_buf = vec![0u8; sdsa_pages.len() * page_bytes];
        for (idx, &h) in sdsa_pages.iter().enumerate() {
            let ptr = self.kv_allocator.page_ptr(h)?;
            let slice = &mut kv_buf[idx * page_bytes..(idx + 1) * page_bytes];
            self.rt.copy_dtoh_sync(slice, ptr)?;
        }

        Ok((kv_buf, gdp_buf))
    }

    pub fn restore_seq_prefix_from_mem(
        &mut self,
        seq_slot: usize,
        token_count: usize,
        kv_buf: &[u8],
        gdp_buf: &[u8],
    ) -> Result<(usize, usize), ModelError> {
        if seq_slot >= MAX_BATCH {
            return Err(ModelError::InvalidConfig("invalid seq_slot".into()));
        }
        self.rt.bind_current_thread()?;
        let page_bytes = self.kv_layout.page_bytes;
        let needed_pages = token_count.div_ceil(self.kv_layout.tokens_per_page);
        let expected_pages = self.n_sdsa * needed_pages;
        if kv_buf.len() != expected_pages * page_bytes {
            return Err(ModelError::ShapeMismatch(format!(
                "mem kv snapshot bytes {} != expected {}",
                kv_buf.len(),
                expected_pages * page_bytes
            )));
        }
        if self.ckpt_bytes > 0 && gdp_buf.len() != self.ckpt_bytes {
            return Err(ModelError::ShapeMismatch(format!(
                "mem gdp snapshot bytes {} != expected {}",
                gdp_buf.len(),
                self.ckpt_bytes
            )));
        }

        let mut kv_handles = Vec::with_capacity(expected_pages);
        let stage_res: Result<(), ModelError> = (|| {
            for idx in 0..expected_pages {
                let h = self.alloc_kv_page_with_reclaim()?;
                kv_handles.push(h);
                let ptr = self.kv_allocator.page_ptr(h)?;
                let slice = &kv_buf[idx * page_bytes..(idx + 1) * page_bytes];
                self.rt
                    .copy_htod_async(ptr, slice, self.rt.compute_stream)?;
            }

            if self.ckpt_bytes > 0 {
                let dst = self.seq_states[seq_slot].s_state_buf;
                self.rt.copy_htod_sync(dst, gdp_buf)?;
            }
            self.rt.blocking_sync_compute()?;
            Ok(())
        })();

        if let Err(e) = stage_res {
            let _ = self.rt.blocking_sync_compute();
            for old in kv_handles {
                let _ = self.kv_allocator.free_page(old);
            }
            self.reclaim_empty_kv_and_gdp_sbs();
            let _ = self.maybe_lend_free_sbs_to_experts();
            self.refresh_all_on_card();
            return Err(e);
        }

        if self.ckpt_bytes > 0 {
            self.seq_states[seq_slot].reset_ckpts(Some((token_count, gdp_buf.to_vec())));
        } else {
            self.seq_states[seq_slot].reset_ckpts(None);
        }

        let seq = &mut self.seq_states[seq_slot];
        for layer_pages in &mut seq.page_handles {
            for h in layer_pages.drain(..) {
                let _ = self.kv_allocator.free_page(h);
            }
        }
        for bt in &mut seq.block_tables {
            bt.clear();
        }
        for h in seq.mtp_page_handles.drain(..) {
            let _ = self.kv_allocator.free_page(h);
        }
        seq.mtp_block_table.clear();

        if needed_pages > 0 {
            for (l, chunk) in kv_handles.chunks_exact(needed_pages).enumerate() {
                seq.page_handles[l].extend_from_slice(chunk);
                seq.block_tables[l].extend(chunk.iter().map(|h| h.0));
            }
        }
        seq.pos = token_count;
        seq.mtp_pos = 0;
        seq.has_last_h = false;
        self.kv_allocator.reclaim_empty_superblocks(&mut self.arena);
        let _ = self.maybe_lend_free_sbs_to_experts();
        self.last_bt_state = None;
        self.last_mtp_bt_state = None;
        self.verify_gdp_replay_lens = [0; MAX_BATCH];

        Ok((kv_buf.len(), gdp_buf.len()))
    }

    pub fn pin_prefill_aligned_ckpt(&mut self, seq_slot: usize) {
        if let Some(seq) = self.seq_states.get_mut(seq_slot)
            && let Some((p, ref buf)) = seq.aligned_ckpt
        {
            seq.pinned_prefill_ckpt = Some((p, Arc::clone(buf)));
        }
    }

    pub fn pinned_prefill_ckpt(&self, seq_slot: usize) -> Option<(usize, Arc<Vec<u8>>)> {
        self.seq_states.get(seq_slot).and_then(|s| {
            s.pinned_prefill_ckpt
                .as_ref()
                .map(|(p, b)| (*p, Arc::clone(b)))
        })
    }

    pub fn ckpt_positions_le(&self, seq_slot: usize, max_pos: usize) -> Vec<usize> {
        let Some(seq) = self.seq_states.get(seq_slot) else {
            return Vec::new();
        };
        let cap = max_pos.min(seq.pos);
        let page_toks = self.kv_layout.tokens_per_page;
        if cap < page_toks {
            return Vec::new();
        }
        if self.ckpt_bytes == 0 {
            return vec![(cap / page_toks) * page_toks];
        }
        let mut out: Vec<usize> = seq
            .ckpt_positions_le(cap)
            .into_iter()
            .filter(|p| p.is_multiple_of(page_toks))
            .collect();
        if seq.pos <= cap && seq.pos.is_multiple_of(page_toks) && !out.contains(&seq.pos) {
            out.push(seq.pos);
            out.sort_unstable_by(|a, b| b.cmp(a));
        }
        out
    }

    pub fn best_rewind_ckpt_pos(&self, seq_slot: usize, max_pos: usize) -> Option<usize> {
        self.ckpt_positions_le(seq_slot, max_pos).into_iter().next()
    }

    pub fn rewind_seq_to_ckpt(
        &mut self,
        seq_slot: usize,
        target_pos: usize,
    ) -> Result<bool, ModelError> {
        if seq_slot >= MAX_BATCH {
            return Err(ModelError::InvalidConfig("invalid seq_slot".into()));
        }
        let page_toks = self.kv_layout.tokens_per_page;
        if target_pos == 0
            || target_pos > self.seq_states[seq_slot].pos
            || !target_pos.is_multiple_of(page_toks)
        {
            return Ok(false);
        }
        let needed_pages = target_pos / page_toks;
        for handles in self.seq_states[seq_slot]
            .page_handles
            .iter()
            .take(self.n_sdsa)
        {
            if handles.len() < needed_pages {
                return Ok(false);
            }
        }
        let gdp_arc = if self.ckpt_bytes > 0 {
            if self.seq_states[seq_slot].pos == target_pos {
                None
            } else {
                match self.seq_states[seq_slot].find_ckpt_exact(target_pos) {
                    Some(buf) if buf.len() == self.ckpt_bytes => Some(buf),
                    _ => return Ok(false),
                }
            }
        } else {
            None
        };

        self.rt.bind_current_thread()?;
        self.flush_pending_verify_routing()?;
        self.rt.blocking_sync_compute()?;

        if let Some(ref gdp_buf) = gdp_arc {
            let dst = self.seq_states[seq_slot].s_state_buf;
            self.rt.copy_htod_sync(dst, gdp_buf)?;
        }

        let seq = &mut self.seq_states[seq_slot];
        for l in 0..self.n_sdsa {
            for h in seq.page_handles[l].drain(needed_pages..) {
                let _ = self.kv_allocator.free_page(h);
            }
            seq.block_tables[l].truncate(needed_pages);
        }
        for h in seq.mtp_page_handles.drain(..) {
            let _ = self.kv_allocator.free_page(h);
        }
        seq.mtp_block_table.clear();
        seq.pos = target_pos;
        seq.mtp_pos = 0;
        seq.has_last_h = false;
        seq.truncate_ckpts_above(target_pos);
        if let Some(arc) = gdp_arc {
            seq.aligned_ckpt = Some((target_pos, arc));
        }
        self.kv_allocator.reclaim_empty_superblocks(&mut self.arena);
        let _ = self.maybe_lend_free_sbs_to_experts();
        self.last_bt_state = None;
        self.last_mtp_bt_state = None;
        self.verify_gdp_replay_lens = [0; MAX_BATCH];
        Ok(true)
    }

    pub fn clone_seq_prefix_from_slot(
        &mut self,
        dst_slot: usize,
        src_slot: usize,
        target_pos: usize,
    ) -> Result<bool, ModelError> {
        if src_slot >= MAX_BATCH || dst_slot >= MAX_BATCH || src_slot == dst_slot {
            return Err(ModelError::InvalidConfig("invalid seq_slot".into()));
        }
        let page_toks = self.kv_layout.tokens_per_page;
        if target_pos == 0
            || target_pos > self.seq_states[src_slot].pos
            || !target_pos.is_multiple_of(page_toks)
        {
            return Ok(false);
        }
        let needed_pages = target_pos / page_toks;
        let mut src_pages = Vec::with_capacity(self.n_sdsa * needed_pages);
        for handles in self.seq_states[src_slot]
            .page_handles
            .iter()
            .take(self.n_sdsa)
        {
            if handles.len() < needed_pages {
                return Ok(false);
            }
            src_pages.extend_from_slice(&handles[..needed_pages]);
        }

        let copy_s_from_gpu = self.ckpt_bytes > 0 && self.seq_states[src_slot].pos == target_pos;
        let gdp_arc = if self.ckpt_bytes > 0 && !copy_s_from_gpu {
            match self.seq_states[src_slot].find_ckpt_exact(target_pos) {
                Some(buf) if buf.len() == self.ckpt_bytes => Some(buf),
                _ => return Ok(false),
            }
        } else {
            None
        };

        self.rt.bind_current_thread()?;
        self.flush_pending_verify_routing()?;
        self.rt.blocking_sync_compute()?;

        for (i, &h) in src_pages.iter().enumerate() {
            if let Err(e) = self.kv_allocator.retain_page(h) {
                for &prev_h in &src_pages[..i] {
                    let _ = self.kv_allocator.free_page(prev_h);
                }
                return Err(e.into());
            }
        }

        let copy_res: Result<Option<Vec<u8>>, ModelError> = (|| {
            if copy_s_from_gpu {
                let src_s = self.seq_states[src_slot].s_state_buf;
                let dst_s = self.seq_states[dst_slot].s_state_buf;
                self.rt
                    .copy_dtod_async(dst_s, src_s, self.ckpt_bytes, self.rt.compute_stream)?;
                self.rt.blocking_sync_compute()?;
                let mut gdp_buf = vec![0u8; self.ckpt_bytes];
                self.rt.copy_dtoh_sync(&mut gdp_buf, dst_s)?;
                Ok(Some(gdp_buf))
            } else if let Some(ref buf) = gdp_arc {
                let dst_s = self.seq_states[dst_slot].s_state_buf;
                self.rt.copy_htod_sync(dst_s, buf)?;
                Ok(None)
            } else {
                Ok(None)
            }
        })();

        let copied_gdp = match copy_res {
            Ok(v) => v,
            Err(e) => {
                let _ = self.rt.blocking_sync_compute();
                for &h in &src_pages {
                    let _ = self.kv_allocator.free_page(h);
                }
                self.reclaim_empty_kv_and_gdp_sbs();
                let _ = self.maybe_lend_free_sbs_to_experts();
                self.refresh_all_on_card();
                return Err(e);
            }
        };

        {
            let dst = &mut self.seq_states[dst_slot];
            for layer_pages in &mut dst.page_handles {
                for h in layer_pages.drain(..) {
                    let _ = self.kv_allocator.free_page(h);
                }
            }
            for bt in &mut dst.block_tables {
                bt.clear();
            }
            for h in dst.mtp_page_handles.drain(..) {
                let _ = self.kv_allocator.free_page(h);
            }
            dst.mtp_block_table.clear();
            dst.pos = 0;
            dst.mtp_pos = 0;
            dst.has_last_h = false;
            dst.reset_ckpts(None);
        }
        self.reclaim_empty_kv_and_gdp_sbs();
        let _ = self.maybe_lend_free_sbs_to_experts();
        self.refresh_all_on_card();

        if let Some(gdp_buf) = copied_gdp {
            self.seq_states[dst_slot].reset_ckpts(Some((target_pos, gdp_buf)));
        } else if let Some(buf) = gdp_arc {
            let dst = &mut self.seq_states[dst_slot];
            dst.ckpt_ring.clear();
            dst.pinned_prefill_ckpt = None;
            dst.aligned_ckpt = Some((target_pos, buf));
        }

        let dst = &mut self.seq_states[dst_slot];
        if needed_pages > 0 {
            for (l, chunk) in src_pages.chunks_exact(needed_pages).enumerate() {
                dst.page_handles[l].extend_from_slice(chunk);
                dst.block_tables[l].extend(chunk.iter().map(|h| h.0));
            }
        }
        dst.pos = target_pos;
        dst.mtp_pos = 0;
        dst.has_last_h = false;
        self.last_bt_state = None;
        self.last_mtp_bt_state = None;
        self.verify_gdp_replay_lens = [0; MAX_BATCH];
        Ok(true)
    }

    pub fn sdsa_page_bundle_bytes(&self) -> usize {
        self.n_sdsa * self.kv_layout.page_bytes
    }

    pub fn capture_seq_pages(
        &mut self,
        seq_slot: usize,
        page_indices: &[usize],
    ) -> Result<Vec<(usize, Vec<u8>)>, ModelError> {
        if seq_slot >= MAX_BATCH {
            return Err(ModelError::InvalidConfig("invalid seq_slot".into()));
        }
        if page_indices.is_empty() {
            return Ok(Vec::new());
        }
        self.rt.bind_current_thread()?;
        self.rt.blocking_sync_compute()?;
        let page_bytes = self.kv_layout.page_bytes;
        let bundle_bytes = self.n_sdsa * page_bytes;
        let mut out = Vec::with_capacity(page_indices.len());
        for &p_idx in page_indices {
            let mut buf = vec![0u8; bundle_bytes];
            for l in 0..self.n_sdsa {
                let h = *self.seq_states[seq_slot].page_handles[l]
                    .get(p_idx)
                    .ok_or_else(|| {
                        ModelError::InvalidConfig(format!(
                            "seq_slot {seq_slot} layer {l} missing page {p_idx}"
                        ))
                    })?;
                let ptr = self.kv_allocator.page_ptr(h)?;
                let dst = &mut buf[l * page_bytes..(l + 1) * page_bytes];
                self.rt.copy_dtoh_sync(dst, ptr)?;
            }
            out.push((p_idx, buf));
        }
        Ok(out)
    }

    pub fn capture_seq_gdp_ckpt(
        &mut self,
        seq_slot: usize,
        token_count: usize,
    ) -> Result<Arc<Vec<u8>>, ModelError> {
        if seq_slot >= MAX_BATCH {
            return Err(ModelError::InvalidConfig("invalid seq_slot".into()));
        }
        if self.ckpt_bytes == 0 {
            return Ok(Arc::new(Vec::new()));
        }
        if self.seq_states[seq_slot].pos == token_count {
            self.rt.bind_current_thread()?;
            self.rt.blocking_sync_compute()?;
            let mut buf = vec![0u8; self.ckpt_bytes];
            let src = self.seq_states[seq_slot].s_state_buf;
            self.rt.copy_dtoh_sync(&mut buf, src)?;
            return Ok(Arc::new(buf));
        }
        self.seq_states[seq_slot]
            .find_ckpt_exact(token_count)
            .ok_or_else(|| {
                ModelError::InvalidConfig(format!(
                    "no gdp checkpoint available for token_count {token_count} at seq pos {}",
                    self.seq_states[seq_slot].pos
                ))
            })
    }

    pub fn restore_seq_paged_from_slices(
        &mut self,
        seq_slot: usize,
        keep_pages: usize,
        new_pages: &[&[u8]],
        gdp_buf: &[u8],
    ) -> Result<usize, ModelError> {
        if seq_slot >= MAX_BATCH {
            return Err(ModelError::InvalidConfig("invalid seq_slot".into()));
        }
        let page_bytes = self.kv_layout.page_bytes;
        let bundle_bytes = self.n_sdsa * page_bytes;
        let total_pages = keep_pages + new_pages.len();
        let token_count = total_pages * self.kv_layout.tokens_per_page;
        if self.ckpt_bytes > 0 && gdp_buf.len() != self.ckpt_bytes {
            return Err(ModelError::ShapeMismatch(format!(
                "paged gdp snapshot bytes {} != expected {}",
                gdp_buf.len(),
                self.ckpt_bytes
            )));
        }
        for (i, p) in new_pages.iter().enumerate() {
            if p.len() != bundle_bytes {
                return Err(ModelError::ShapeMismatch(format!(
                    "paged kv block {i} bytes {} != expected {bundle_bytes}",
                    p.len()
                )));
            }
        }
        for (l, handles) in self.seq_states[seq_slot]
            .page_handles
            .iter()
            .enumerate()
            .take(self.n_sdsa)
        {
            if handles.len() < keep_pages {
                return Err(ModelError::InvalidConfig(format!(
                    "seq_slot {seq_slot} layer {l} has {} pages < keep_pages {keep_pages}",
                    handles.len()
                )));
            }
        }

        self.rt.bind_current_thread()?;
        self.flush_pending_verify_routing()?;
        self.rt.blocking_sync_compute()?;

        {
            let seq = &mut self.seq_states[seq_slot];
            for l in 0..self.n_sdsa {
                for h in seq.page_handles[l].drain(keep_pages..) {
                    let _ = self.kv_allocator.free_page(h);
                }
                seq.block_tables[l].truncate(keep_pages);
            }
            for h in seq.mtp_page_handles.drain(..) {
                let _ = self.kv_allocator.free_page(h);
            }
            seq.mtp_block_table.clear();
            seq.pos = keep_pages * self.kv_layout.tokens_per_page;
            seq.mtp_pos = 0;
            seq.has_last_h = false;
            seq.truncate_ckpts_above(seq.pos);
        }
        self.kv_allocator.reclaim_empty_superblocks(&mut self.arena);

        let mut layer_new: Vec<Vec<KvPageHandle>> = (0..self.n_sdsa)
            .map(|_| Vec::with_capacity(new_pages.len()))
            .collect();
        let stage_res: Result<(), ModelError> = (|| {
            for &page_blob in new_pages {
                for l in 0..self.n_sdsa {
                    let h = self.alloc_kv_page_with_reclaim()?;
                    layer_new[l].push(h);
                    let ptr = self.kv_allocator.page_ptr(h)?;
                    let slice = &page_blob[l * page_bytes..(l + 1) * page_bytes];
                    self.rt
                        .copy_htod_async(ptr, slice, self.rt.compute_stream)?;
                }
            }

            if self.ckpt_bytes > 0 {
                let dst = self.seq_states[seq_slot].s_state_buf;
                self.rt.copy_htod_sync(dst, gdp_buf)?;
            }
            self.rt.blocking_sync_compute()?;
            Ok(())
        })();

        if let Err(e) = stage_res {
            let _ = self.rt.blocking_sync_compute();
            for v in &layer_new {
                for &old in v {
                    let _ = self.kv_allocator.free_page(old);
                }
            }
            self.reclaim_empty_kv_and_gdp_sbs();
            let _ = self.maybe_lend_free_sbs_to_experts();
            self.refresh_all_on_card();
            self.last_bt_state = None;
            self.last_mtp_bt_state = None;
            self.verify_gdp_replay_lens = [0; MAX_BATCH];
            return Err(e);
        }

        if self.ckpt_bytes > 0 {
            self.seq_states[seq_slot].reset_ckpts(Some((token_count, gdp_buf.to_vec())));
        } else {
            self.seq_states[seq_slot].reset_ckpts(None);
        }

        let seq = &mut self.seq_states[seq_slot];
        for (l, handles) in layer_new.into_iter().enumerate() {
            seq.block_tables[l].extend(handles.iter().map(|h| h.0));
            seq.page_handles[l].extend(handles);
        }
        seq.pos = token_count;
        seq.mtp_pos = 0;
        seq.has_last_h = false;
        self.reclaim_empty_kv_and_gdp_sbs();
        let _ = self.maybe_lend_free_sbs_to_experts();
        self.refresh_all_on_card();
        self.last_bt_state = None;
        self.last_mtp_bt_state = None;
        self.verify_gdp_replay_lens = [0; MAX_BATCH];
        Ok(token_count)
    }

    pub(super) fn invalidate_captured_graphs(&mut self) {
        self.graphs.clear();
        self.draft_chain_graphs.clear();
        self.replay_graphs.clear();
        self.last_bt_state = None;
        self.last_mtp_bt_state = None;
        self.last_s_ptrs_state = None;
        self.last_seq_ids_shape = None;
    }

    pub(super) fn refresh_all_on_card(&mut self) -> bool {
        let new_val =
            (0..self._n_expert_layers).all(|l| self.expert_cache.is_layer_all_resident(l));
        let new_mtp = new_val
            || self
                .expert_cache
                .is_layer_all_resident(self.m5_config.expert_layer_count);
        let changed = new_val != self.all_on_card;
        let mtp_changed = new_mtp != self.mtp_all_on_card;
        self.all_on_card = new_val;
        self.mtp_all_on_card = new_mtp;
        if changed {
            self.invalidate_captured_graphs();
        } else if mtp_changed {
            self.draft_chain_graphs.clear();
        }
        changed || mtp_changed
    }

    pub(super) fn reclaim_empty_kv_and_gdp_sbs(&mut self) -> usize {
        let mut total = 0usize;
        loop {
            let r = self.kv_allocator.reclaim_empty_superblocks(&mut self.arena)
                + self.gdp_pool.reclaim_empty_superblocks(&mut self.arena);
            if r == 0 {
                break;
            }
            total += r;
        }
        total
    }

    pub(super) fn quiesce_for_vram_reclaim(&mut self) -> Result<(), ModelError> {
        self.rt.bind_current_thread()?;
        self.flush_pending_verify_routing()?;
        self.wait_host_pinned_idle()?;
        self.drain_prefill_banks()?;
        self.poll_and_sync_promotions(true)?;
        for op in self.expert_cache.drain_pending_promotions() {
            self.expert_cache.abort_promotion(&op);
        }
        self.promo_stream.synchronize()?;
        self.rt.blocking_sync_copy()?;
        self.rt.blocking_sync_side()?;
        self.rt.blocking_sync_compute()?;
        Ok(())
    }

    pub fn shrink_vram_vmm(&mut self, target_release_bytes: usize) -> Result<usize, ModelError> {
        if target_release_bytes == 0 {
            return Ok(0);
        }
        self.quiesce_for_vram_reclaim()?;
        self.reclaim_empty_kv_and_gdp_sbs();
        let slab_bytes = self.vram_vmm.slab_bytes();
        let sbs_per_slab = (slab_bytes / self.arena.superblock_bytes).max(1);
        let target_slabs = target_release_bytes.div_ceil(slab_bytes).max(1);
        let min_expert_sbs = (4 * sbs_per_slab).min(self.arena.total_blocks / 4);

        let max_free_slab_end = (self.arena.kv_lo / sbs_per_slab) * sbs_per_slab;
        let max_free_slab_idx = max_free_slab_end / sbs_per_slab;
        let mut avail_mapped_free = 0usize;
        let mut lowest_mapped_free_slab = max_free_slab_idx;
        for s in (0..max_free_slab_idx).rev() {
            let sb_lo = s * sbs_per_slab;
            if sb_lo < self.arena.expert_hi {
                break;
            }
            if self.vram_vmm.is_slab_mapped(s) {
                avail_mapped_free += 1;
                lowest_mapped_free_slab = s;
            }
        }

        if avail_mapped_free < target_slabs {
            let need_more_slabs = target_slabs - avail_mapped_free;
            let mut cursor_slab = lowest_mapped_free_slab;
            let mut need_expert_sbs = 0usize;
            let mut found = 0usize;
            while cursor_slab > 0 && found < need_more_slabs {
                cursor_slab -= 1;
                let sb_lo = cursor_slab * sbs_per_slab;
                if sb_lo < min_expert_sbs {
                    break;
                }
                if self.vram_vmm.is_slab_mapped(cursor_slab) {
                    found += 1;
                    if self.arena.expert_hi > sb_lo {
                        need_expert_sbs = self.arena.expert_hi - sb_lo;
                    }
                }
            }
            if need_expert_sbs > 0 {
                self.reclaim_expert_sbs_for_kv(need_expert_sbs)?;
            }
        }

        self.quiesce_for_vram_reclaim()?;

        let expert_hi = self.arena.expert_hi;
        let kv_lo = self.arena.kv_lo;
        let released = self
            .vram_vmm
            .shrink_slabs_excluding(target_release_bytes, |s| {
                let sb_lo = s * sbs_per_slab;
                let sb_hi = sb_lo + sbs_per_slab;
                sb_lo < expert_hi || sb_hi > kv_lo
            })?;
        if released > 0 {
            if !self.is_shared_vram_broker {
                let _ = self.vram_broker.release_all_free_slabs();
            }
            self.invalidate_captured_graphs();
            self.phase_profile.arena_bytes = self.vram_vmm.mapped_bytes();
        }
        Ok(released)
    }

    pub fn regrow_vram_vmm(&mut self, target_add_bytes: usize) -> Result<usize, ModelError> {
        self.ensure_not_demoted()?;
        if target_add_bytes == 0 {
            return Ok(0);
        }
        self.rt.bind_current_thread()?;
        let slab_bytes = self.vram_vmm.slab_bytes();
        let mut added = 0usize;
        for idx in 0..self.vram_vmm.slab_count() {
            if added >= target_add_bytes {
                break;
            }
            if !self.vram_vmm.is_slab_mapped(idx) {
                match self.vram_vmm.map_slab(idx) {
                    Ok(_) => added = added.saturating_add(slab_bytes),
                    Err(CudaError::OutOfArena) => break,
                    Err(e) => return Err(ModelError::Cuda(e)),
                }
            }
        }
        if added > 0 {
            self.phase_profile.arena_bytes = self.vram_vmm.mapped_bytes();
            let _ = self.maybe_lend_free_sbs_to_experts();
            let _ = self.refill_empty_expert_slots(usize::MAX);
            self.refresh_all_on_card();
        }
        Ok(added)
    }

    pub(super) fn ensure_kv_sbs_mapped(&mut self, n_sbs: usize) -> Result<(), ModelError> {
        if !two_sided_kv_sbs_need_mapping(&self.vram_vmm, &self.arena, n_sbs) {
            return Ok(());
        }
        self.quiesce_for_vram_reclaim()?;
        let mut outcome = crate::common::arena_host::KvSlabMapOutcome::default();
        let res = ensure_two_sided_kv_sbs_mapped(
            &self.rt,
            &mut self.vram_vmm,
            &mut self.arena,
            &mut self.expert_cache,
            n_sbs,
            &mut outcome,
        );
        let upload_res = if outcome.reclaimed_experts {
            self.refresh_all_on_card();
            self.refresh_expert_slot_profile();
            self.mtp_tab_dirty = true;
            self.upload_vram_table_async(self.rt.compute_stream)
                .and_then(|()| self.rt.blocking_sync_compute().map_err(ModelError::Cuda))
        } else {
            Ok(())
        };
        if outcome.mapped_any {
            self.invalidate_captured_graphs();
            self.phase_profile.arena_bytes = self.vram_vmm.mapped_bytes();
        }
        res?;
        upload_res
    }

    pub(super) fn refresh_expert_slot_profile(&mut self) {
        self.phase_profile.expert_slots_total = self.expert_cache.total_slots();
        self.phase_profile.expert_slots_l0 = self.expert_cache.layer_slots(0).unwrap_or(0);
        self.phase_profile.expert_slots_l9 = self.expert_cache.layer_slots(9).unwrap_or(0);
        self.phase_profile.expert_slots_l28 = self.expert_cache.layer_slots(28).unwrap_or(0);
    }

    pub(super) fn maybe_lend_free_sbs_to_experts(&mut self) -> Result<usize, ModelError> {
        let sbs_per_slab = (self.vram_vmm.slab_bytes() / self.arena.superblock_bytes).max(1);
        let mut mapped_hi = self.arena.expert_hi;
        while mapped_hi < self.arena.kv_lo && self.vram_vmm.is_slab_mapped(mapped_hi / sbs_per_slab)
        {
            mapped_hi += 1;
        }
        let unmapped_gap = self.arena.kv_lo.saturating_sub(mapped_hi);
        let eff_headroom = self.kv_headroom_sbs.saturating_add(unmapped_gap);
        let added = lend_free_sbs_to_experts(
            &mut self.arena,
            &mut self.expert_cache,
            eff_headroom,
            self.allow_dynamic_lending,
            &self.expert_slot_weights,
        )?;
        if added > 0 {
            self.refresh_expert_slot_profile();
            self.refresh_all_on_card();
        }
        Ok(added)
    }

    pub(super) fn migrate_and_shrink_expert_sbs(
        &mut self,
        blocks_to_free: usize,
    ) -> Result<usize, ModelError> {
        if blocks_to_free == 0 || self.arena.expert_hi == 0 {
            return Ok(0);
        }
        self.quiesce_for_vram_reclaim()?;
        let migrations = self
            .expert_cache
            .plan_shrink_migrations(&self.arena, blocks_to_free);
        for m in &migrations {
            self.rt.copy_dtod_async(
                m.dst_ptr,
                m.src_ptr,
                self.expert_blob_bytes,
                self.rt.compute_stream,
            )?;
        }
        if !migrations.is_empty() {
            self.expert_cache.commit_shrink_migrations(&migrations);
        }
        let freed = reclaim_expert_sbs(&mut self.arena, &mut self.expert_cache, blocks_to_free);
        if freed > 0 || !migrations.is_empty() {
            self.refresh_all_on_card();
            self.refresh_expert_slot_profile();
            self.upload_vram_table_async(self.rt.compute_stream)?;
            self.mtp_tab_dirty = true;
            self.rt.blocking_sync_compute()?;
        }
        Ok(freed)
    }

    pub(super) fn refill_empty_expert_slots(
        &mut self,
        max_per_layer: usize,
    ) -> Result<usize, ModelError> {
        if max_per_layer == 0 || self.expert_blob_bytes == 0 {
            return Ok(0);
        }
        self.drain_mtp_promos(true)?;
        let planned: Vec<SeededSlot> = if self._n_expert_layers == 29 && self.expert_count == 512 {
            let ranked: Vec<Vec<usize>> = MISTRAL5_RANKED_EXPERTS
                .iter()
                .map(|s| s.iter().map(|&id| id as usize).collect())
                .collect();
            self.expert_cache
                .refill_empty_slots_plan_with_ranked(max_per_layer, &ranked)
        } else {
            self.expert_cache.refill_empty_slots_plan(max_per_layer)
        };
        if planned.is_empty() {
            return Ok(0);
        }

        let blob_bytes = self.expert_blob_bytes;
        let mut completed_idx = 0usize;
        let mut pending_batch_start = 0usize;
        let mut batch_dsts: Vec<CuDevicePtr> = Vec::with_capacity(planned.len().min(256));
        let mut batch_srcs: Vec<*const c_void> = Vec::with_capacity(planned.len().min(256));
        let mut batch_sizes: Vec<usize> = Vec::with_capacity(planned.len().min(256));
        let mut disk_slots: Vec<usize> = Vec::new();

        let copy_res: Result<(), ModelError> = (|| {
            for (idx, slot) in planned.iter().enumerate() {
                if slot.dst_device_ptr == 0 {
                    continue;
                }
                let coord = self.expert_store.locate(slot.layer, slot.expert_id)?;
                if let Ok(lease) = self.expert_store.pin_chunk_lease(coord.chunk_idx) {
                    let end = coord
                        .offset_in_chunk
                        .checked_add(blob_bytes)
                        .ok_or_else(|| {
                            ModelError::InvalidConfig("refill expert slice offset overflow".into())
                        })?;
                    let chunk_slice = lease.as_slice();
                    if end > chunk_slice.len() {
                        drop(lease);
                        return Err(ModelError::Cuda(CudaError::OutOfArena));
                    }
                    let exp_slice = &chunk_slice[coord.offset_in_chunk..end];
                    if batch_dsts.is_empty() {
                        pending_batch_start = idx;
                    }
                    batch_dsts.push(slot.dst_device_ptr);
                    batch_srcs.push(exp_slice.as_ptr() as *const c_void);
                    batch_sizes.push(blob_bytes);
                    self.mtp_promo_leases.push(lease);
                } else {
                    disk_slots.push(idx);
                }
            }
            if !batch_dsts.is_empty() {
                self.rt.memcpy_htod_batch_async(
                    &batch_dsts,
                    &batch_srcs,
                    &batch_sizes,
                    self.rt.copy_stream,
                )?;
                if disk_slots.is_empty() {
                    self.mtp_promo_ev.record(self.rt.copy_stream)?;
                    self.mtp_promo_in_use = true;
                    self.mtp_promo_ev.stream_wait(self.rt.compute_stream)?;
                    completed_idx = planned.len();
                    return Ok(());
                }
                self.rt.blocking_sync_copy()?;
                batch_dsts.clear();
                batch_srcs.clear();
                batch_sizes.clear();
                self.mtp_promo_leases.clear();
            }
            if !disk_slots.is_empty() {
                let slot_stride = align_up(blob_bytes.max(1), 4096);
                let batch_n = disk_slots.len().min(16);
                let mut stage =
                    PinnedHostMmap::alloc_and_register(&self.rt, batch_n * slot_stride, 0)?;
                for chunk in disk_slots.chunks(batch_n) {
                    {
                        let stage_bytes = &mut stage.as_bytes_mut()[..chunk.len() * slot_stride];
                        let mut reqs: Vec<(usize, usize, &mut [u8])> = chunk
                            .iter()
                            .zip(stage_bytes.chunks_exact_mut(slot_stride))
                            .map(|(&sidx, dst)| {
                                let slot = &planned[sidx];
                                (slot.layer, slot.expert_id, &mut dst[..blob_bytes])
                            })
                            .collect();
                        let _ = self.disk_fallback.read_experts_multi_layer(&mut reqs)?;
                    }
                    for (i, &sidx) in chunk.iter().enumerate() {
                        self.rt.copy_htod_pinned_async(
                            planned[sidx].dst_device_ptr,
                            &stage,
                            i * slot_stride,
                            blob_bytes,
                            self.rt.copy_stream,
                        )?;
                    }
                    self.rt.blocking_sync_copy()?;
                }
            }
            completed_idx = planned.len();
            Ok(())
        })();

        if let Err(e) = copy_res {
            let _ = self.rt.blocking_sync_copy();
            self.mtp_promo_leases.clear();
            self.mtp_promo_in_use = false;
            let rollback_from = if !batch_dsts.is_empty() {
                pending_batch_start.min(completed_idx)
            } else {
                completed_idx
            };
            for slot in &planned[rollback_from..] {
                self.expert_cache.clear_refilled_slot(slot);
            }
            self.refresh_all_on_card();
            self.refresh_expert_slot_profile();
            let _ = self.upload_vram_table_async(self.rt.compute_stream);
            self.mtp_tab_dirty = true;
            return Err(e);
        }

        self.refresh_all_on_card();
        self.refresh_expert_slot_profile();
        self.upload_vram_table_async(self.rt.compute_stream)?;
        self.mtp_tab_dirty = true;
        Ok(planned.len())
    }

    pub(super) fn reclaim_expert_sbs_for_kv(
        &mut self,
        blocks_to_free: usize,
    ) -> Result<usize, ModelError> {
        self.migrate_and_shrink_expert_sbs(blocks_to_free)
    }

    pub(super) fn alloc_kv_page_with_reclaim(&mut self) -> Result<KvPageHandle, ModelError> {
        if !self.kv_allocator.has_free_page() {
            self.ensure_kv_sbs_mapped(1)?;
        }
        let h = match self.kv_allocator.alloc_page(&mut self.arena) {
            Ok(h) => h,
            Err(caldera_kv::KvError::Cuda(CudaError::OutOfArena)) => {
                if self.reclaim_expert_sbs_for_kv(8)? == 0 {
                    return Err(ModelError::Kv(caldera_kv::KvError::Cuda(
                        CudaError::OutOfArena,
                    )));
                }
                self.ensure_kv_sbs_mapped(1)?;
                self.kv_allocator.alloc_page(&mut self.arena)?
            }
            Err(e) => return Err(ModelError::Kv(e)),
        };
        if let Ok(ptr) = self.kv_allocator.page_ptr(h) {
            self.rt
                .memset_async(ptr, 0, self.kv_layout.page_bytes, self.rt.compute_stream)?;
        }
        Ok(h)
    }

    pub(super) fn alloc_gdp_slot_with_reclaim(
        &mut self,
        hash: BlockHash,
        token_pos: usize,
    ) -> Result<GdpCheckpointHandle, ModelError> {
        let need_sbs = self
            .ckpt_bytes
            .div_ceil(self.arena.superblock_bytes.max(1))
            .max(1);
        if self.gdp_pool.free_slots() == 0 {
            self.ensure_kv_sbs_mapped(need_sbs)?;
        }
        match self
            .gdp_pool
            .alloc_slot_or_grow(&mut self.arena, hash, token_pos)
        {
            Ok(h) => Ok(h),
            Err(caldera_kv::KvError::Cuda(CudaError::OutOfArena)) => {
                let reclaim_sbs = need_sbs.max(2);
                if self.reclaim_expert_sbs_for_kv(reclaim_sbs)? == 0 {
                    return Err(ModelError::Kv(caldera_kv::KvError::Cuda(
                        CudaError::OutOfArena,
                    )));
                }
                self.ensure_kv_sbs_mapped(need_sbs)?;
                Ok(self
                    .gdp_pool
                    .alloc_slot_or_grow(&mut self.arena, hash, token_pos)?)
            }
            Err(e) => Err(ModelError::Kv(e)),
        }
    }

    pub(super) fn ensure_seq_pages(
        &mut self,
        seq_slot: usize,
        needed_len: usize,
    ) -> Result<(), ModelError> {
        let needed_pages = needed_len.div_ceil(self.kv_layout.tokens_per_page);
        if needed_pages > self.step_params.block_table_stride {
            return Err(ModelError::InvalidConfig(format!(
                "sequence pages {needed_pages} exceed block_table_stride {}",
                self.step_params.block_table_stride
            )));
        }
        for l in 0..self.n_sdsa {
            while self.seq_states[seq_slot].page_handles[l].len() < needed_pages {
                let h = self.alloc_kv_page_with_reclaim()?;
                self.seq_states[seq_slot].page_handles[l].push(h);
                self.seq_states[seq_slot].block_tables[l].push(h.0);
            }
        }
        Ok(())
    }

    pub(super) fn ensure_mtp_pages(
        &mut self,
        seq_slot: usize,
        needed_len: usize,
    ) -> Result<(), ModelError> {
        let needed_pages = needed_len.div_ceil(self.kv_layout.tokens_per_page);
        if needed_pages > self.step_params.mtp_block_table_stride {
            return Err(ModelError::InvalidConfig(format!(
                "mtp pages {needed_pages} exceed stride {}",
                self.step_params.mtp_block_table_stride
            )));
        }
        while self.seq_states[seq_slot].mtp_page_handles.len() < needed_pages {
            let h = self.alloc_kv_page_with_reclaim()?;
            self.seq_states[seq_slot].mtp_page_handles.push(h);
            self.seq_states[seq_slot].mtp_block_table.push(h.0);
        }
        Ok(())
    }

    pub(super) fn upload_vram_table_async(&mut self, stream: CuStream) -> Result<(), ModelError> {
        let idx = self.vram_table_idx;
        if self.vram_table_in_use[idx] {
            self.vram_table_ev[idx].synchronize()?;
            self.vram_table_in_use[idx] = false;
        }
        let flat = self.expert_cache.flat_vram_table();
        let bytes = flat.len() * 8;
        self.vram_table_host[idx].as_mut_slice::<u64>()[..flat.len()].copy_from_slice(&flat);
        self.rt.copy_htod_pinned_async(
            self.step_params.expert_tables,
            &self.vram_table_host[idx],
            0,
            bytes,
            stream,
        )?;
        self.vram_table_ev[idx].record(stream)?;
        self.vram_table_in_use[idx] = true;
        self.vram_table_idx ^= 1;
        Ok(())
    }

    pub(super) fn wait_host_pinned_idle(&mut self) -> Result<(), ModelError> {
        if self.host_pinned_in_use || self.mtp_k0_pinned_in_use {
            self.host_pinned_ev.synchronize()?;
            self.host_pinned_in_use = false;
            self.mtp_k0_pinned_in_use = false;
        }
        Ok(())
    }

    pub(super) fn drain_prefill_banks(&mut self) -> Result<(), ModelError> {
        for b in 0..2 {
            if self.prefill_bank_in_use[b] {
                self.prefill_bank_copy_ev[b].synchronize()?;
                if self.prefill_bank_comp_in_use[b] {
                    self.prefill_bank_comp_ev[b].synchronize()?;
                    self.prefill_bank_comp_in_use[b] = false;
                }
                self.prefill_bank_leases[b].clear();
                self.prefill_bank_in_use[b] = false;
            } else {
                if self.prefill_bank_comp_in_use[b] {
                    self.prefill_bank_comp_ev[b].synchronize()?;
                    self.prefill_bank_comp_in_use[b] = false;
                }
                if !self.prefill_bank_leases[b].is_empty() {
                    self.rt.blocking_sync_copy()?;
                    self.prefill_bank_leases[b].clear();
                }
            }
            if self.bell_scatter_in_use[b] {
                self.bell_scatter_ev[b].synchronize()?;
                self.bell_scatter_in_use[b] = false;
            }
        }
        Ok(())
    }

    pub(super) fn drain_mtp_promos(&mut self, sync_all: bool) -> Result<(), ModelError> {
        if !self.mtp_promo_in_use {
            return Ok(());
        }
        let ready = if sync_all {
            self.mtp_promo_ev.synchronize()?;
            true
        } else {
            self.mtp_promo_ev.query_ready()?
        };
        if ready {
            self.mtp_promo_leases.clear();
            self.mtp_promo_in_use = false;
        }
        Ok(())
    }

    pub(super) fn poll_and_sync_promotions(&mut self, sync_all: bool) -> Result<(), ModelError> {
        self.drain_mtp_promos(sync_all)?;
        if sync_all {
            self.drain_prefill_banks()?;
        }
        let any_completed = poll_and_sync_promotions_common(
            &self.rt,
            &self.expert_store,
            &mut self.expert_cache,
            &mut self.in_flight_promotions,
            sync_all,
        )?;
        if any_completed {
            self.refresh_all_on_card();
            self.upload_vram_table_async(self.rt.compute_stream)?;
            self.mtp_tab_dirty = true;
        }
        Ok(())
    }

    pub(super) fn resolve_pending_verify_slot(
        &mut self,
        seq_slot: usize,
        accepted_len: usize,
    ) -> Result<(), ModelError> {
        let should_flush = if let Some(ref mut p) = self.pending_verify_routing {
            p.resolve_slot(seq_slot, accepted_len)
        } else {
            false
        };
        if should_flush {
            self.flush_pending_verify_routing()?;
        }
        Ok(())
    }

    pub(super) fn flush_pending_verify_routing(&mut self) -> Result<(), ModelError> {
        let Some(p) = self.pending_verify_routing.take() else {
            return Ok(());
        };
        if self.n_moe == 0 {
            return Ok(());
        }
        let t_promo = Instant::now();
        let top_k = self.m5_config.expert_used_count;
        let row_kept = p.build_row_kept();
        let kept_tokens = kept_token_count(&row_kept);
        let inflight_ops: usize = self.in_flight_promotions.iter().map(|b| b.ops.len()).sum();
        let cap = ExpertCacheBank::default_decode_promo_cap(kept_tokens);
        let promo_budget = cap.saturating_sub(inflight_ops);
        let _ = self.expert_cache.record_step_rows_async(
            &p.layer_experts,
            top_k,
            &row_kept,
            promo_budget,
            CachePhase::Decode,
        );
        let queued = self.expert_cache.drain_pending_promotions();
        self.schedule_async_promotions(queued)?;
        self.phase_profile.decode_promo_ns += t_promo.elapsed().as_nanos() as u64;
        Ok(())
    }

    pub(super) fn sync_all_in_flight_promotions(&mut self) -> Result<(), ModelError> {
        self.poll_and_sync_promotions(true)
    }

    pub(super) fn schedule_async_promotions(
        &mut self,
        queued: Vec<AsyncPromotionOp>,
    ) -> Result<(), ModelError> {
        let mut pending_evicts: Vec<usize> = Vec::new();
        for op in &queued {
            if op.evicted_expert_id.is_some() {
                pending_evicts.push(op.layer);
            }
        }
        let scheduled = schedule_async_promotions_common(
            &self.rt,
            self.promo_stream.raw(),
            &self.promo_comp_ev,
            &self.expert_store,
            self.disk_fallback.as_ref(),
            &mut self.expert_cache,
            &mut self.in_flight_promotions,
            self.expert_blob_bytes,
            queued,
        )?;
        for layer in pending_evicts {
            if let Some(slot) = self.layer_evictions.get_mut(layer) {
                *slot += 1;
            }
        }
        if scheduled {
            self.upload_vram_table_async(self.rt.compute_stream)?;
        }
        Ok(())
    }

    pub(super) fn demote_to_warm_ram_inner(&mut self) -> Result<usize, ModelError> {
        if self.is_demoted.load(Ordering::Acquire) {
            return Ok(0);
        }
        let before_vram = self.static_vram_bytes() + self.vram_vmm.mapped_bytes();
        self.reset_state()?;
        self.quiesce_for_vram_reclaim()?;
        self.invalidate_captured_graphs();
        if let Some(ref mut vst) = self.vision
            && vst.splice_in_use
        {
            vst.splice_ev.synchronize()?;
            vst.splice_in_use = false;
        }

        let mut slices = vec![WarmGpuSlice::new(
            self.dense_buf.dev_ptr(),
            self.dense_bytes,
        )];
        if self.head_proxy_bytes > 0 {
            slices.push(WarmGpuSlice::new(
                self.head_proxy_buf.dev_ptr(),
                self.head_proxy_bytes,
            ));
        }
        self.warm_dense_bundle
            .demote_gpu_slices_to_warm_ram(&slices, self.rt.copy_stream)?;

        let hi = self.arena.expert_hi;
        if hi > 0 {
            let _ = reclaim_expert_sbs(&mut self.arena, &mut self.expert_cache, hi);
        }
        self.vram_vmm.unmap_all()?;
        if !self.is_shared_vram_broker {
            self.vram_broker.release_all_free_slabs()?;
        }
        self.arena = TwoSidedSuperblockArena::new(self.vram_vmm.base_ptr(), 0, SUPERBLOCK_BYTES);
        self.phase_profile.arena_bytes = 0;
        self.refresh_expert_slot_profile();

        self.dense_buf = GpuBuffer::empty(&self.rt);
        self.head_proxy_buf = GpuBuffer::empty(&self.rt);
        self.head_proxy = 0;
        self.draft_head_proxy_buf = GpuBuffer::empty(&self.rt);
        self.draft_head_proxy = 0;
        self.gdp_commit_weights_buf = GpuBuffer::empty(&self.rt);
        self.gdp_commit_weights_dev = 0;
        self.scratch_buf = GpuBuffer::empty(&self.rt);
        self.step_params_buf = GpuBuffer::empty(&self.rt);
        self.staging_buf = GpuBuffer::empty(&self.rt);
        self.seq_states_buf = GpuBuffer::empty(&self.rt);
        self.adapters.release();

        self.is_demoted.store(true, Ordering::Release);
        Ok(before_vram)
    }

    pub(super) fn promote_from_warm_ram_inner(&mut self) -> Result<usize, ModelError> {
        if !self.is_demoted.load(Ordering::Acquire) {
            return Ok(0);
        }
        match self.promote_from_warm_ram_try() {
            Ok(bytes) => Ok(bytes),
            Err(e) => {
                let _ = self.rt.blocking_sync_copy();
                let _ = self.rt.blocking_sync_compute();
                let _ = self.vram_vmm.unmap_all();
                self.arena =
                    TwoSidedSuperblockArena::new(self.vram_vmm.base_ptr(), 0, SUPERBLOCK_BYTES);
                self.phase_profile.arena_bytes = 0;
                self.dense_buf = GpuBuffer::empty(&self.rt);
                self.head_proxy_buf = GpuBuffer::empty(&self.rt);
                self.head_proxy = 0;
                self.draft_head_proxy_buf = GpuBuffer::empty(&self.rt);
                self.draft_head_proxy = 0;
                self.gdp_commit_weights_buf = GpuBuffer::empty(&self.rt);
                self.gdp_commit_weights_dev = 0;
                self.scratch_buf = GpuBuffer::empty(&self.rt);
                self.step_params_buf = GpuBuffer::empty(&self.rt);
                self.staging_buf = GpuBuffer::empty(&self.rt);
                self.seq_states_buf = GpuBuffer::empty(&self.rt);
                self.adapters.release();
                Err(e)
            }
        }
    }

    fn promote_from_warm_ram_try(&mut self) -> Result<usize, ModelError> {
        self.rt.bind_current_thread()?;

        let new_dense_buf =
            GpuBuffer::alloc_zeroed(&self.rt, self.dense_bytes, self.rt.copy_stream)?;
        let new_dense = new_dense_buf.dev_ptr();
        let new_head_proxy_buf = if self.head_proxy_bytes > 0 {
            GpuBuffer::alloc(&self.rt, self.head_proxy_bytes)?
        } else {
            GpuBuffer::empty(&self.rt)
        };
        let new_head_proxy = new_head_proxy_buf.dev_ptr();

        let old_dense = self.dense_slab;
        let rebase_d = |p: CuDevicePtr| -> CuDevicePtr {
            if p == 0 {
                0
            } else {
                (p - old_dense) + new_dense
            }
        };
        let rebase_mat = |mut m: MatrixWeightPtr| -> MatrixWeightPtr {
            m.ptr = rebase_d(m.ptr);
            m
        };
        let rebase_moe = |mut m: MoeWeightPtrs| -> MoeWeightPtrs {
            m.moe_read = rebase_d(m.moe_read);
            m.moe_norm = rebase_d(m.moe_norm);
            m.moe_router = rebase_mat(m.moe_router);
            m.moe_router_bias = rebase_d(m.moe_router_bias);
            m.moe_lat_down = rebase_mat(m.moe_lat_down);
            m.moe_lat_norm = rebase_d(m.moe_lat_norm);
            m.moe_lat_up = rebase_mat(m.moe_lat_up);
            m.ffn_read = rebase_d(m.ffn_read);
            m.ffn_norm = rebase_d(m.ffn_norm);
            m.ffn_write = rebase_d(m.ffn_write);
            m.ffn_retain = rebase_d(m.ffn_retain);
            m.shexp_up = rebase_mat(m.shexp_up);
            m.shexp_down = rebase_mat(m.shexp_down);
            m
        };

        let mut slices = vec![WarmGpuSlice::new(new_dense, self.dense_bytes)];
        if self.head_proxy_bytes > 0 {
            slices.push(WarmGpuSlice::new(new_head_proxy, self.head_proxy_bytes));
        }
        let mut reloaded_from_disk = false;
        if self
            .warm_dense_bundle
            .try_promote_warm_ram_to_gpu(&slices, self.rt.copy_stream)?
            .is_none()
        {
            reloaded_from_disk = true;
            let basalt = open_basalt_with_trunks(&self.basalt_path, &self.trunk_overlays)?;
            let planner = plan_mistral5_dense_only(&basalt, &self.m5_config)?;
            let _ = upload_dense_slab_from_basalt(&self.rt, &basalt, &planner, new_dense)?;
            if self.head_proxy_bytes > 0 {
                let rebased_out = rebase_d(self.output_weight.ptr);
                self.kernels.mx_head_proxy_pack(
                    self.rt.compute_stream,
                    MxHeadProxyPackParams {
                        head_mxfp8: rebased_out,
                        proxy_buf: new_head_proxy,
                        vocab: self.m5_config.vocab_size as u32,
                        k: self.m5_config.hidden_size as u32,
                        enable_pdl: self.rt.caps().pdl,
                    },
                )?;
            }
        }

        self.output_weight = rebase_mat(self.output_weight);
        self.output_norm = rebase_d(self.output_norm);
        self.readout_weights = rebase_d(self.readout_weights);
        for blk in &mut self.blocks {
            match blk {
                BlockWeightPtrs::Gdp {
                    attn_read,
                    attn_norm,
                    attn_write,
                    attn_retain,
                    gdp_in,
                    gdp_ab,
                    gdp_conv,
                    gdp_a_log,
                    gdp_dt_bias,
                    gdp_norm,
                    gdp_out,
                    moe,
                    ..
                } => {
                    *attn_read = rebase_d(*attn_read);
                    *attn_norm = rebase_d(*attn_norm);
                    *attn_write = rebase_d(*attn_write);
                    *attn_retain = rebase_d(*attn_retain);
                    *gdp_in = rebase_mat(*gdp_in);
                    *gdp_ab = rebase_mat(*gdp_ab);
                    *gdp_conv = rebase_d(*gdp_conv);
                    *gdp_a_log = rebase_d(*gdp_a_log);
                    *gdp_dt_bias = rebase_d(*gdp_dt_bias);
                    *gdp_norm = rebase_d(*gdp_norm);
                    *gdp_out = rebase_mat(*gdp_out);
                    *moe = moe.map(rebase_moe);
                }
                BlockWeightPtrs::Sdsa {
                    attn_read,
                    attn_norm,
                    attn_write,
                    attn_retain,
                    attn_qkv,
                    attn_out,
                    idx_q,
                    idx_kw,
                    idx_q_norm,
                    idx_q_norm_b,
                    idx_k_norm,
                    idx_k_norm_b,
                    moe,
                    ..
                } => {
                    *attn_read = rebase_d(*attn_read);
                    *attn_norm = rebase_d(*attn_norm);
                    *attn_write = rebase_d(*attn_write);
                    *attn_retain = rebase_d(*attn_retain);
                    *attn_qkv = rebase_mat(*attn_qkv);
                    *attn_out = rebase_mat(*attn_out);
                    *idx_q = rebase_mat(*idx_q);
                    *idx_kw = rebase_mat(*idx_kw);
                    *idx_q_norm = rebase_d(*idx_q_norm);
                    *idx_q_norm_b = rebase_d(*idx_q_norm_b);
                    *idx_k_norm = rebase_d(*idx_k_norm);
                    *idx_k_norm_b = rebase_d(*idx_k_norm_b);
                    *moe = moe.map(rebase_moe);
                }
                BlockWeightPtrs::Mlp {
                    ffn_read,
                    ffn_norm,
                    ffn_write,
                    ffn_retain,
                    ffn_up,
                    ffn_down,
                    ..
                } => {
                    *ffn_read = rebase_d(*ffn_read);
                    *ffn_norm = rebase_d(*ffn_norm);
                    *ffn_write = rebase_d(*ffn_write);
                    *ffn_retain = rebase_d(*ffn_retain);
                    *ffn_up = rebase_mat(*ffn_up);
                    *ffn_down = rebase_mat(*ffn_down);
                }
            }
        }
        if let Some(ref mut pm) = self.mtp_weights {
            pm.enorm = rebase_d(pm.enorm);
            pm.hnorm = rebase_d(pm.hnorm);
            pm.eh_proj = rebase_mat(pm.eh_proj);
            pm.attn_norm = rebase_d(pm.attn_norm);
            pm.attn_qkv = rebase_mat(pm.attn_qkv);
            pm.attn_out = rebase_mat(pm.attn_out);
            pm.idx_q = rebase_mat(pm.idx_q);
            pm.idx_kw = rebase_mat(pm.idx_kw);
            pm.idx_q_norm = rebase_d(pm.idx_q_norm);
            pm.idx_q_norm_b = rebase_d(pm.idx_q_norm_b);
            pm.idx_k_norm = rebase_d(pm.idx_k_norm);
            pm.idx_k_norm_b = rebase_d(pm.idx_k_norm_b);
            pm.ffn_norm = rebase_d(pm.ffn_norm);
            pm.moe_norm = rebase_d(pm.moe_norm);
            pm.moe_router = rebase_mat(pm.moe_router);
            pm.moe_router_bias = rebase_d(pm.moe_router_bias);
            pm.moe_lat_down = rebase_mat(pm.moe_lat_down);
            pm.moe_lat_norm = rebase_d(pm.moe_lat_norm);
            pm.moe_lat_up = rebase_mat(pm.moe_lat_up);
            pm.shexp_up = rebase_mat(pm.shexp_up);
            pm.shexp_down = rebase_mat(pm.shexp_down);
            pm.norm = rebase_d(pm.norm);
        }
        self.dense_buf = new_dense_buf;
        self.dense_slab = new_dense;
        self.head_proxy_buf = new_head_proxy_buf;
        self.head_proxy = new_head_proxy;
        if reloaded_from_disk {
            for blk in &mut self.blocks {
                match blk {
                    BlockWeightPtrs::Gdp { moe: Some(m), .. }
                    | BlockWeightPtrs::Sdsa { moe: Some(m), .. } => {
                        m.shexp_down.paired = false;
                    }
                    BlockWeightPtrs::Mlp { ffn_down, .. } => {
                        ffn_down.paired = false;
                    }
                    _ => {}
                }
            }
            if let Some(ref mut pm) = self.mtp_weights {
                pm.shexp_down.paired = false;
            }
            pack_paired_down_weights(
                &self.rt,
                &self.kernels,
                &mut self.blocks,
                &mut self.mtp_weights,
            )?;
        }
        self.gdp_commit_weights_buf =
            build_gdp_commit_weights_buf(&self.rt, &self.blocks, self.n_gdp)?;
        self.gdp_commit_weights_dev = self.gdp_commit_weights_buf.dev_ptr();

        self.adapters = RuntimeAdapterSlots::alloc(
            &self.rt,
            self.m5_config.block_count,
            self.m5_config.hidden_size,
        )?;
        let saved_abl = self.active_abl4.clone();
        if let Some((ref abl, scale)) = saved_abl {
            self.adapters
                .swap_abl4(&self.rt, self.m5_config.hidden_size, Some(abl), scale)?;
        } else {
            self.adapters
                .swap_abl4(&self.rt, self.m5_config.hidden_size, None, 0.0)?;
        }
        let saved_lora = self.active_lora.clone();
        if let Some((ref lora, scale)) = saved_lora {
            self.adapters
                .swap_lora(&self.rt, self.m5_config.block_count, Some(lora), scale)?;
        } else {
            self.adapters
                .swap_lora(&self.rt, self.m5_config.block_count, None, 0.0)?;
        }
        self.adapters.identity_hash = compute_adapter_identity_hash(
            saved_abl.as_ref().map(|(a, _)| a),
            saved_abl.as_ref().map(|(_, s)| *s).unwrap_or(0.0),
            saved_lora.as_ref().map(|(l, _)| l),
            saved_lora.as_ref().map(|(_, s)| *s).unwrap_or(0.0),
        );

        let new_scratch_buf =
            GpuBuffer::alloc_zeroed(&self.rt, self.scratch_bytes_cap, self.rt.compute_stream)?;
        let new_scratch = new_scratch_buf.dev_ptr();
        let old_scratch = self.scratch.slab_ptr;
        let rebase_s = |p: CuDevicePtr| -> CuDevicePtr {
            if p == 0 {
                0
            } else {
                (p - old_scratch) + new_scratch
            }
        };
        self.scratch.slab_ptr = new_scratch;
        self.scratch.embd_bf16 = rebase_s(self.scratch.embd_bf16);
        self.scratch.streams = rebase_s(self.scratch.streams);
        self.scratch.x_attn = rebase_s(self.scratch.x_attn);
        self.scratch.x_routed = rebase_s(self.scratch.x_routed);
        self.scratch.x_ffn = rebase_s(self.scratch.x_ffn);
        self.scratch.w_upd = rebase_s(self.scratch.w_upd);
        self.scratch.routed_out = rebase_s(self.scratch.routed_out);
        self.scratch.sh_out = rebase_s(self.scratch.sh_out);
        self.scratch.gdp_proj = rebase_s(self.scratch.gdp_proj);
        self.scratch.gdp_ab = rebase_s(self.scratch.gdp_ab);
        self.scratch.gdp_conv_y = rebase_s(self.scratch.gdp_conv_y);
        self.scratch.gdp_o = rebase_s(self.scratch.gdp_o);
        self.scratch.gdp_gn = rebase_s(self.scratch.gdp_gn);
        self.scratch.gdp_qn = rebase_s(self.scratch.gdp_qn);
        self.scratch.gdp_kn = rebase_s(self.scratch.gdp_kn);
        self.scratch.gdp_vn = rebase_s(self.scratch.gdp_vn);
        self.scratch.gdp_dec = rebase_s(self.scratch.gdp_dec);
        self.scratch.gdp_beta = rebase_s(self.scratch.gdp_beta);
        self.scratch.gdp_gkk = rebase_s(self.scratch.gdp_gkk);
        self.scratch.gdp_gkq = rebase_s(self.scratch.gdp_gkq);
        self.scratch.sdsa_qkv = rebase_s(self.scratch.sdsa_qkv);
        self.scratch.sdsa_ln_q = rebase_s(self.scratch.sdsa_ln_q);
        self.scratch.sdsa_idx_q = rebase_s(self.scratch.sdsa_idx_q);
        self.scratch.sdsa_idx_kw = rebase_s(self.scratch.sdsa_idx_kw);
        self.scratch.sdsa_qf = rebase_s(self.scratch.sdsa_qf);
        self.scratch.sdsa_qw = rebase_s(self.scratch.sdsa_qw);
        self.scratch.sdsa_attn_cat = rebase_s(self.scratch.sdsa_attn_cat);
        self.scratch.sdsa_sel_indices = rebase_s(self.scratch.sdsa_sel_indices);
        self.scratch.sdsa_sel_counts = rebase_s(self.scratch.sdsa_sel_counts);
        self.scratch.sdsa_scores = rebase_s(self.scratch.sdsa_scores);
        self.scratch.sdsa_topk_scratch = rebase_s(self.scratch.sdsa_topk_scratch);
        self.scratch.sdsa_k_panels = rebase_s(self.scratch.sdsa_k_panels);
        self.scratch.sdsa_q_panels = rebase_s(self.scratch.sdsa_q_panels);
        self.scratch.sdsa_running_cand = rebase_s(self.scratch.sdsa_running_cand);
        self.scratch.sdsa_running_min = rebase_s(self.scratch.sdsa_running_min);
        self.scratch.sdsa_running_cnt = rebase_s(self.scratch.sdsa_running_cnt);
        self.scratch.moe_router_logits = rebase_s(self.scratch.moe_router_logits);
        self.scratch.moe_expert_ids = rebase_s(self.scratch.moe_expert_ids);
        self.scratch.moe_expert_weights = rebase_s(self.scratch.moe_expert_weights);
        self.scratch.moe_lat = rebase_s(self.scratch.moe_lat);
        self.scratch.moe_exp_h = rebase_s(self.scratch.moe_exp_h);
        self.scratch.moe_gpu_out = rebase_s(self.scratch.moe_gpu_out);
        self.scratch.moe_lat_sum = rebase_s(self.scratch.moe_lat_sum);
        self.scratch.moe_lat_normed = rebase_s(self.scratch.moe_lat_normed);
        self.scratch.moe_task_cpu_slot = rebase_s(self.scratch.moe_task_cpu_slot);
        self.scratch.shexp_h = rebase_s(self.scratch.shexp_h);
        self.scratch.ffn_h = rebase_s(self.scratch.ffn_h);
        self.scratch.bf16_x_tmp = rebase_s(self.scratch.bf16_x_tmp);
        self.scratch.logits_f32 = rebase_s(self.scratch.logits_f32);
        self.scratch.mxfp8_scratch = rebase_s(self.scratch.mxfp8_scratch);
        self.scratch.mtp_cat = rebase_s(self.scratch.mtp_cat);
        self.scratch.mtp_x = rebase_s(self.scratch.mtp_x);
        self.scratch.mtp_res = rebase_s(self.scratch.mtp_res);
        self.scratch.mtp_pre_norm = rebase_s(self.scratch.mtp_pre_norm);
        self.scratch.mtp_hn = rebase_s(self.scratch.mtp_hn);
        self.scratch.argmax_idx = rebase_s(self.scratch.argmax_idx);
        self.scratch.argmax_val = rebase_s(self.scratch.argmax_val);
        self.scratch.prefill_tok_ids = rebase_s(self.scratch.prefill_tok_ids);
        for i in 0..3 {
            self.scratch.prefill_group_eids[i] = rebase_s(self.scratch.prefill_group_eids[i]);
            self.scratch.prefill_group_offs[i] = rebase_s(self.scratch.prefill_group_offs[i]);
            self.scratch.prefill_sorted_tids[i] = rebase_s(self.scratch.prefill_sorted_tids[i]);
        }
        self.scratch.prefill_w4a8_blk_off = rebase_s(self.scratch.prefill_w4a8_blk_off);
        for i in 0..2 {
            self.scratch.prefill_exp_tab[i] = rebase_s(self.scratch.prefill_exp_tab[i]);
            self.scratch.prefill_scatter_tids[i] = rebase_s(self.scratch.prefill_scatter_tids[i]);
        }
        self.scratch.verify_gdp_proj = rebase_s(self.scratch.verify_gdp_proj);
        self.scratch.verify_gdp_ab = rebase_s(self.scratch.verify_gdp_ab);
        self.scratch.verify_h_finals = rebase_s(self.scratch.verify_h_finals);
        self.scratch.decode_moe_exp_h = rebase_s(self.scratch.decode_moe_exp_h);
        self.scratch.decode_moe_q_scratch = rebase_s(self.scratch.decode_moe_q_scratch);
        self.scratch.subset_lm_head_scratch = rebase_s(self.scratch.subset_lm_head_scratch);
        self.scratch.head_proxy_scratch = rebase_s(self.scratch.head_proxy_scratch);
        self.scratch_buf = new_scratch_buf;

        let max_prompt_chunk = self.max_prompt_chunk;
        let top_k = self.m5_config.expert_used_count;
        let mut init_prefill_tok_ids = Vec::with_capacity(max_prompt_chunk * top_k);
        for t in 0..max_prompt_chunk {
            for _ in 0..top_k {
                init_prefill_tok_ids.push(t as u32);
            }
        }
        self.rt
            .copy_htod_sync(self.scratch.prefill_tok_ids, &init_prefill_tok_ids)?;

        let new_seq_buf = GpuBuffer::alloc_zeroed(
            &self.rt,
            (MAX_BATCH + MAX_BATCH) * self.seq_state_stride,
            self.rt.compute_stream,
        )?;
        let seq_slab = new_seq_buf.dev_ptr();
        let last_h_off = align_up(self.ckpt_bytes, TENSOR_ALIGN) as u64;
        for s in 0..MAX_BATCH {
            let base = seq_slab + (s * self.seq_state_stride) as u64;
            self.seq_states[s].pos = 0;
            self.seq_states[s].mtp_pos = 0;
            self.seq_states[s].has_last_h = false;
            self.seq_states[s].s_state_buf = base;
            self.seq_states[s].last_h_final = base + last_h_off;
            for v in &mut self.seq_states[s].page_handles {
                v.clear();
            }
            for v in &mut self.seq_states[s].block_tables {
                v.clear();
            }
            self.seq_states[s].mtp_page_handles.clear();
            self.seq_states[s].mtp_block_table.clear();
            self.seq_states[s].reset_ckpts(None);
        }
        self.verify_backup_s_state = [
            seq_slab + (2 * self.seq_state_stride) as u64,
            seq_slab + (3 * self.seq_state_stride) as u64,
        ];
        self.seq_states_buf = new_seq_buf;

        let new_sp_buf =
            GpuBuffer::alloc_zeroed(&self.rt, self.step_params_bytes, self.rt.compute_stream)?;
        let new_sp = new_sp_buf.dev_ptr();
        let old_sp = self.step_params.slab_ptr;
        let rebase_sp =
            |p: CuDevicePtr| -> CuDevicePtr { if p == 0 { 0 } else { (p - old_sp) + new_sp } };
        self.step_params.slab_ptr = new_sp;
        self.step_params.pos = rebase_sp(self.step_params.pos);
        self.step_params.kv_lens = rebase_sp(self.step_params.kv_lens);
        self.step_params.seq_ids = rebase_sp(self.step_params.seq_ids);
        self.step_params.block_tables = rebase_sp(self.step_params.block_tables);
        self.step_params.s_state_ptrs = rebase_sp(self.step_params.s_state_ptrs);
        self.step_params.conv_state_ptrs = rebase_sp(self.step_params.conv_state_ptrs);
        self.step_params.expert_tables = rebase_sp(self.step_params.expert_tables);
        self.step_params.task_tok_ids_b1 = rebase_sp(self.step_params.task_tok_ids_b1);
        self.step_params.task_tok_ids_b2 = rebase_sp(self.step_params.task_tok_ids_b2);
        self.step_params.seq_counter = rebase_sp(self.step_params.seq_counter);
        self.step_params.layer_seq = rebase_sp(self.step_params.layer_seq);
        self.step_params.step_topk_ids = rebase_sp(self.step_params.step_topk_ids);
        self.step_params.mtp_pos = rebase_sp(self.step_params.mtp_pos);
        self.step_params.mtp_kv_len = rebase_sp(self.step_params.mtp_kv_len);
        self.step_params.mtp_block_table = rebase_sp(self.step_params.mtp_block_table);
        self.step_params.prefill_positions = rebase_sp(self.step_params.prefill_positions);
        self.step_params.draft_chain_pos = rebase_sp(self.step_params.draft_chain_pos);
        self.step_params.draft_chain_kv_len = rebase_sp(self.step_params.draft_chain_kv_len);
        self.step_params.draft_chain_tokens = rebase_sp(self.step_params.draft_chain_tokens);
        self.step_params.draft_chain_probs = rebase_sp(self.step_params.draft_chain_probs);
        self.step_params.draft_chain_eids = rebase_sp(self.step_params.draft_chain_eids);
        self.step_params.draft_vocab_ids = rebase_sp(self.step_params.draft_vocab_ids);
        self.step_params.decode_stamps_dev = rebase_sp(self.step_params.decode_stamps_dev);
        self.step_params.draft_stamps_dev = rebase_sp(self.step_params.draft_stamps_dev);
        self.step_params_buf = new_sp_buf;

        self.draft_vocab.dirty_dyn = false;
        self.rt.copy_htod_async(
            self.step_params.draft_vocab_ids,
            &self.draft_vocab.ids,
            self.rt.compute_stream,
        )?;
        if self.draft_head_proxy_bytes > 0 {
            self.rt.blocking_sync_copy()?;
            let new_draft_head_proxy_buf = GpuBuffer::alloc(&self.rt, self.draft_head_proxy_bytes)?;
            let new_draft_head_proxy = new_draft_head_proxy_buf.dev_ptr();
            self.kernels.mx_head_proxy_pack_subset(
                self.rt.compute_stream,
                MxHeadProxyPackSubsetParams {
                    head_mxfp8: self.output_weight.ptr,
                    vocab_ids: self.step_params.draft_vocab_ids,
                    proxy_buf: new_draft_head_proxy,
                    row_offset: 0,
                    row_count: self.draft_vocab.v_sub() as u32,
                    total_rows: self.draft_vocab.v_sub() as u32,
                    full_vocab: self.m5_config.vocab_size as u32,
                    k: self.m5_config.hidden_size as u32,
                    enable_pdl: self.rt.caps().pdl,
                },
            )?;
            self.draft_head_proxy_buf = new_draft_head_proxy_buf;
            self.draft_head_proxy = new_draft_head_proxy;
        }
        self.rt.copy_htod_async(
            self.step_params.seq_ids,
            &[0u32, 1u32],
            self.rt.compute_stream,
        )?;
        self.rt.copy_htod_async(
            self.step_params.task_tok_ids_b1,
            &vec![0u32; top_k],
            self.rt.compute_stream,
        )?;
        let tok_b2: Vec<u32> = (0..top_k)
            .map(|_| 0u32)
            .chain((0..top_k).map(|_| 1u32))
            .collect();
        self.rt.copy_htod_async(
            self.step_params.task_tok_ids_b2,
            &tok_b2,
            self.rt.compute_stream,
        )?;

        let mut h_s_ptrs = vec![0u64; self.n_gdp.max(1) * MAX_BATCH];
        let mut h_conv_ptrs = vec![0u64; self.n_gdp.max(1) * MAX_BATCH];
        let layer_stride = self.s_state_layer_bytes + self.conv_state_layer_bytes;
        for g in 0..self.n_gdp {
            for seq in 0..MAX_BATCH {
                let base = self.seq_states[seq].s_state_buf + (g * layer_stride) as u64;
                h_s_ptrs[g * MAX_BATCH + seq] = base;
                h_conv_ptrs[g * MAX_BATCH + seq] = base + self.s_state_layer_bytes as u64;
            }
        }
        self.rt.copy_htod_async(
            self.step_params.s_state_ptrs,
            &h_s_ptrs,
            self.rt.compute_stream,
        )?;
        self.rt.copy_htod_async(
            self.step_params.conv_state_ptrs,
            &h_conv_ptrs,
            self.rt.compute_stream,
        )?;

        let new_staging_buf = GpuBuffer::alloc(&self.rt, self.staging_bytes)?;
        let staging_slab = new_staging_buf.dev_ptr();
        let n_staging_slots = self
            .staging_bytes
            .checked_div(self.expert_blob_bytes)
            .unwrap_or(0);
        self.staging_slots = (0..n_staging_slots)
            .map(|i| staging_slab + (i * self.expert_blob_bytes) as u64)
            .collect();
        self.staging_buf = new_staging_buf;

        let target_slabs = if self.is_shared_vram_broker {
            usable_live_vmm_slabs(&self.rt, &self.vram_broker, self.vram_vmm.slab_count())?
        } else {
            self.vram_vmm.slab_count()
        };
        let slab_bytes = self.vram_vmm.slab_bytes();
        let mut mapped_slabs = 0usize;
        for idx in 0..target_slabs {
            match self.vram_vmm.map_slab(idx) {
                Ok(_) => mapped_slabs += 1,
                Err(CudaError::OutOfArena) if mapped_slabs >= 1 => break,
                Err(e) => return Err(ModelError::Cuda(e)),
            }
        }
        if mapped_slabs == 0 {
            self.vram_vmm.regrow_slabs(slab_bytes)?;
        }
        self.arena = TwoSidedSuperblockArena::new(
            self.vram_vmm.base_ptr(),
            self.vram_vmm.reserved_bytes(),
            SUPERBLOCK_BYTES,
        );
        self.phase_profile.arena_bytes = self.vram_vmm.mapped_bytes();
        self.phase_profile.arena_total_blocks = self.arena.total_blocks;

        let n_expert_layers = self._n_expert_layers;
        let expert_count = self.expert_count;
        let expert_blob_bytes = self.expert_blob_bytes;
        let max_total_experts = n_expert_layers * expert_count;
        let slots_per_sb = SUPERBLOCK_BYTES / expert_blob_bytes.max(1);
        let mapped_sbs = self.vram_vmm.mapped_bytes() / SUPERBLOCK_BYTES;
        self.kv_headroom_sbs = KV_HEADROOM_SUPERBLOCKS.min((mapped_sbs / 4).max(1));
        self.allow_dynamic_lending = self.initial_expert_cache_slots.is_none()
            && max_total_experts > 32
            && mapped_sbs > self.kv_headroom_sbs;
        let total_expert_slots = if let Some(s) = self.initial_expert_cache_slots {
            s.min(max_total_experts)
        } else if max_total_experts <= 32 {
            max_total_experts
        } else if self.allow_dynamic_lending {
            let budget_sbs = mapped_sbs.saturating_sub(self.kv_headroom_sbs);
            (budget_sbs * slots_per_sb.max(1)).min(max_total_experts)
        } else {
            let budget_sbs = (mapped_sbs * 60) / 100;
            (budget_sbs * slots_per_sb.max(1)).min(max_total_experts)
        };
        let base_slot_weights = if n_expert_layers == 29 && expert_count == 512 {
            MISTRAL5_CUSTOM_SLOT_WEIGHTS.to_vec()
        } else {
            vec![10u32; n_expert_layers]
        };
        let inactive_layer = (!self.use_mtp && n_expert_layers > self.m5_config.expert_layer_count)
            .then_some(n_expert_layers - 1);
        self.expert_slot_weights = adjust_vram_slot_weights_for_host_residency(
            &base_slot_weights,
            &self.expert_store,
            inactive_layer,
        );
        let mut expert_cache = if n_expert_layers == 29 && expert_count == 512 {
            let mut w_arr = MISTRAL5_CUSTOM_SLOT_WEIGHTS;
            w_arr.copy_from_slice(&self.expert_slot_weights[..29]);
            ExpertCacheBank::for_mistral5(total_expert_slots, Some(&w_arr))
        } else {
            let per_layer = caldera_kv::allocate_weighted_slots(
                total_expert_slots,
                expert_count,
                &self.expert_slot_weights,
            );
            ExpertCacheBank::with_layer_slots(expert_count, &per_layer, K_VICTIM_HALF_LIFE)
        };
        if self.allow_dynamic_lending {
            expert_cache.allocate_striped_slots_from_arena(
                &mut self.arena,
                expert_blob_bytes,
                &self.expert_slot_weights,
            )?;
        } else {
            expert_cache.allocate_slots_from_arena(&mut self.arena, expert_blob_bytes)?;
        }
        let seeded_slots = if n_expert_layers == 29
            && expert_count == 512
            && total_expert_slots < max_total_experts
        {
            let ranked: Vec<Vec<usize>> = MISTRAL5_RANKED_EXPERTS
                .iter()
                .map(|s| s.iter().map(|&id| id as usize).collect())
                .collect();
            expert_cache.seed_from_layer_profiles(&ranked)
        } else if total_expert_slots < max_total_experts && self.m5_config.expert_count >= 64 {
            expert_cache.seed_deterministic_fallback()
        } else {
            expert_cache.seeded_slots()
        };
        seed_expert_cache_to_vram(
            &self.rt,
            &self.expert_store,
            self.disk_fallback.as_ref(),
            seeded_slots,
            expert_blob_bytes,
        )?;
        if total_expert_slots < max_total_experts && self.m5_config.expert_count >= 64 {
            expert_cache.set_initial_slot_freq(0);
            expert_cache.set_promote_margin(2);
            expert_cache.set_max_freq(255);
            expert_cache.set_decay_period(K_VICTIM_HALF_LIFE);
        }
        self.rt.copy_htod_async(
            self.step_params.expert_tables,
            &expert_cache.flat_vram_table(),
            self.rt.compute_stream,
        )?;
        self.expert_cache = expert_cache;
        self.kv_allocator = PagedKvAllocator::for_mistral5_sdsa(&self.arena)?;
        self.gdp_pool = GdpCheckpointPool::empty(self.ckpt_bytes.max(1))?;
        self.prefix_dag = PrefixDag::default();

        self.all_on_card = (0..n_expert_layers).all(|l| self.expert_cache.is_layer_all_resident(l));
        self.mtp_all_on_card = self.all_on_card
            || self
                .expert_cache
                .is_layer_all_resident(self.m5_config.expert_layer_count);
        self.defer_wide_prefill_refill = false;
        self.prefill_loan_needs_refill = false;
        self.refresh_expert_slot_profile();
        self.invalidate_captured_graphs();
        self.last_seq_ids_shape = Some((2, 1));
        let bell_seq_bytes = self.bell_seq.to_le_bytes();
        self.rt.copy_htod_async(
            self.step_params.seq_counter,
            &bell_seq_bytes,
            self.rt.compute_stream,
        )?;
        self.spec_pending = [None; MAX_BATCH];
        self.split_verify_state = [None; MAX_BATCH];

        self.rt.blocking_sync_copy()?;
        self.rt.blocking_sync_compute()?;
        self.is_demoted.store(false, Ordering::Release);
        Ok(self.static_vram_bytes() + self.vram_vmm.mapped_bytes())
    }
}
