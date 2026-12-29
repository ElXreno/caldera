use crate::backend::EncodedMediaSpan;
use crate::deepseek_v4::forward::yarn_config_from_meta;
use crate::deepseek_v4::kv::DS41_SWA_SLACK;
use crate::deepseek_v4::loader::{
    Ds41MatrixDType, dequant_dense_row_to_f32, find_tensor, find_tensor_opt, read_file_span_into,
    read_gguf_vec_f32, requant_q8_0_matrix_to_q6_k_parallel,
};
use crate::{CapturedLayerOutput, CapturedTrace, ForwardOutput, ModelError};
use caldera_cpu::exl3::{Exl3ExpertLayoutDesc, exl3_expert_swiglu_scaled_cpu};
use caldera_cuda::{
    DS41_MXFP4_BLOCK_BYTES, DS41_NVFP4_BLOCK_BYTES, Ds41YarnConfig, ds41_cpu_cand_block_select,
    ds41_cpu_clamped_swiglu_f32, ds41_cpu_csa_flash_attn_d512_mixed, ds41_cpu_dense_lora_add_f32,
    ds41_cpu_dequantize_q6_k_row, ds41_cpu_engram_gate_add_f32,
    ds41_cpu_fake_quant_fp4_pow2_32_f32, ds41_cpu_grouped_wo_a_f32, ds41_cpu_hc_mix_sinkhorn_f32,
    ds41_cpu_hc_post_f32, ds41_cpu_hc_pre_f32, ds41_cpu_idxk_pack_mxfp4_row,
    ds41_cpu_indexer_topk_sorted, ds41_cpu_kv_compress_pool2_f32, ds41_cpu_kv_pack_nvfp4_row,
    ds41_cpu_lightning_indexer_scores_mxfp4, ds41_cpu_rms_norm_f32,
    ds41_cpu_rope_tail64_normal_f32, ds41_cpu_router_sqrt_softplus_topk_f32,
    ds41_cpu_swa_ring_write_bf16,
};
use caldera_formats::{
    DeepSeek41EngramReader, DeepSeek41GgufMeta, DenseLoraFile, DenseLoraTarget,
    Exl3ExpertMirrorFile, Exl3PackFile, GgufFile, GgufTensorMeta,
};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
struct CpuLayerWeights {
    hc_attn_fn: Vec<f32>,
    hc_attn_base: Vec<f32>,
    hc_attn_scale: Vec<f32>,
    hc_ffn_fn: Vec<f32>,
    hc_ffn_base: Vec<f32>,
    hc_ffn_scale: Vec<f32>,
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    attn_q_a: Vec<f32>,
    attn_q_a_norm: Vec<f32>,
    attn_q_b: Vec<f32>,
    attn_kv: Vec<f32>,
    attn_kv_a_norm: Vec<f32>,
    attn_sinks: Option<Vec<f32>>,
    attn_wo_a: Vec<f32>,
    attn_output_b: Vec<f32>,
    comp_kv: Option<Vec<f32>>,
    comp_gate: Option<Vec<f32>>,
    comp_norm: Option<Vec<f32>>,
    idx_k: Option<Vec<f32>>,
    idx_k_norm: Option<Vec<f32>>,
    idx_q_b: Option<Vec<f32>>,
    idx_proj: Option<Vec<f32>>,
    ffn_gate_inp: Vec<f32>,
    exp_probs_b: Option<Vec<f32>>,
    exp_probs_b_vl: Option<Vec<f32>>,
    ffn_gate_shexp: Vec<f32>,
    ffn_up_shexp: Vec<f32>,
    ffn_down_shexp: Vec<f32>,
    engram_kv: Option<Vec<f32>>,
    engram_wqk: Option<Vec<f32>>,
}

struct CpuKvSourceState {
    comp_rows: Vec<u8>,
    idxk_rows: Vec<u8>,
    comp_row_bytes: usize,
    idxk_row_bytes: usize,
    st_kv: Vec<f32>,
    st_sc: Vec<f32>,
}

pub struct CpuDeepSeekV4Ref {
    pub meta: DeepSeek41GgufMeta,
    pub yarn: Ds41YarnConfig,
    token_embd: Vec<f32>,
    output_norm: Vec<f32>,
    output_weight: Vec<f32>,
    layers: Vec<CpuLayerWeights>,
    exl3_pack: Exl3PackFile,
    exl3_mirror: Option<Exl3ExpertMirrorFile>,
    engram: Option<DeepSeek41EngramReader>,
    lora: Option<DenseLoraFile>,
    lora_scale: f32,
    route_bias: Option<Vec<f32>>,
    seq_len: usize,
    raw_cap: usize,
    swa_rings: Vec<Vec<u16>>,
    swa_pos: Vec<Vec<i32>>,
    kv_sources: HashMap<usize, CpuKvSourceState>,
}

fn cpu_matmul_nt(x: &[f32], w: &[f32], rows: usize, in_dim: usize, out_dim: usize) -> Vec<f32> {
    assert_eq!(x.len(), rows * in_dim);
    assert_eq!(w.len(), out_dim * in_dim);
    let mut y = vec![0.0f32; rows * out_dim];
    for r in 0..rows {
        let xr = &x[r * in_dim..(r + 1) * in_dim];
        let yr = &mut y[r * out_dim..(r + 1) * out_dim];
        for o in 0..out_dim {
            let wr = &w[o * in_dim..(o + 1) * in_dim];
            let mut acc = 0.0f64;
            for k in 0..in_dim {
                acc += (xr[k] as f64) * (wr[k] as f64);
            }
            yr[o] = acc as f32;
        }
    }
    y
}

fn read_matrix_f32(
    gguf: &GgufFile,
    path: &Path,
    info: &GgufTensorMeta,
    in_dim: usize,
    out_dim: usize,
    requant_q6k: bool,
) -> Result<Vec<f32>, ModelError> {
    let (got_in, got_out) = match info.shape.as_slice() {
        [ne0, ne1] => (*ne0, *ne1),
        [ne0, ne1, ne2] => (*ne0, (*ne1) * (*ne2)),
        other => {
            return Err(ModelError::ShapeMismatch(format!(
                "{} expected 2D/3D matrix, got {:?}",
                info.name, other
            )));
        }
    };
    if got_in != in_dim || got_out != out_dim {
        return Err(ModelError::ShapeMismatch(format!(
            "{} expected [{in_dim}, {out_dim}], got [{got_in}, {got_out}]",
            info.name
        )));
    }
    let dt = Ds41MatrixDType::from_gguf_type(info.ggml_type)?;
    let row_b = dt.row_bytes(in_dim)?;
    let (shard_path, file_off, _) = gguf.tensor_file_location(&info.name)?;
    let _ = path;
    let mut raw = vec![0u8; row_b * out_dim];
    read_file_span_into(shard_path, file_off, &mut raw, None)?;

    if requant_q6k && dt == Ds41MatrixDType::Q8_0 && in_dim.is_multiple_of(256) {
        let q6 = requant_q8_0_matrix_to_q6_k_parallel(&raw, in_dim, out_dim);
        let q6_row = (in_dim / 256) * 210;
        let mut out = vec![0.0f32; in_dim * out_dim];
        for r in 0..out_dim {
            let deq = ds41_cpu_dequantize_q6_k_row(&q6[r * q6_row..(r + 1) * q6_row], in_dim);
            out[r * in_dim..(r + 1) * in_dim].copy_from_slice(&deq);
        }
        return Ok(out);
    }

    let mut out = vec![0.0f32; in_dim * out_dim];
    for r in 0..out_dim {
        dequant_dense_row_to_f32(
            &raw[r * row_b..(r + 1) * row_b],
            dt,
            in_dim,
            &mut out[r * in_dim..(r + 1) * in_dim],
        )?;
    }
    Ok(out)
}

impl CpuDeepSeekV4Ref {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        gguf_path: &Path,
        exl3_path: &Path,
        exl3_mirror_path: Option<&Path>,
        engram_paths: &[PathBuf],
        lora_path: Option<&Path>,
        lora_scale: f32,
        dense_requant_q6k: bool,
        route_bias: f32,
    ) -> Result<Self, ModelError> {
        let gguf = GgufFile::open(gguf_path)?;
        let meta = DeepSeek41GgufMeta::from_gguf(&gguf)?;
        let yarn = yarn_config_from_meta(&meta);
        let exl3_pack = Exl3PackFile::open(exl3_path)?;
        let exl3_mirror = match exl3_mirror_path {
            Some(mp) => Some(Exl3ExpertMirrorFile::open(mp, &exl3_pack)?),
            None => None,
        };

        let d = meta.hidden_size;
        let hc = meta.hc_count;
        let mix = meta.hc_mix_dim();
        let nh = meta.num_attention_heads;
        let dh = meta.head_dim;
        let rq = meta.q_lora_rank;
        let og = meta.o_groups;
        let ol = meta.o_lora_rank;
        let ogd = (nh * dh) / og;
        let ih = meta.indexer_heads;
        let id = meta.indexer_head_dim;
        let ne = meta.num_experts;
        let nff_sh = meta.num_shared_experts.max(1) * meta.moe_intermediate_size;
        let vocab = meta.vocab_size;

        let emb_info = find_tensor(&gguf, &["token_embd.weight", "model.embed_tokens.weight"])?;
        let token_embd = read_matrix_f32(&gguf, gguf_path, emb_info, d, vocab, false)?;
        let out_norm_info = find_tensor(&gguf, &["output_norm.weight", "model.norm.weight"])?;
        let output_norm = read_gguf_vec_f32(&gguf, gguf_path, out_norm_info, d, None)?;
        let out_w_info = find_tensor(&gguf, &["output.weight", "lm_head.weight"])?;
        let output_weight = read_matrix_f32(&gguf, gguf_path, out_w_info, d, vocab, false)?;

        let mut layers = Vec::with_capacity(meta.num_layers);
        for l in 0..meta.num_layers {
            let pfx = format!("blk.{l}");
            let hc_attn_fn = read_matrix_f32(
                &gguf,
                gguf_path,
                find_tensor(&gguf, &[&format!("{pfx}.hc_attn_fn.weight")])?,
                hc * d,
                mix,
                false,
            )?;
            let hc_attn_base = read_gguf_vec_f32(
                &gguf,
                gguf_path,
                find_tensor(&gguf, &[&format!("{pfx}.hc_attn_base.weight")])?,
                mix,
                None,
            )?;
            let hc_attn_scale = read_gguf_vec_f32(
                &gguf,
                gguf_path,
                find_tensor(&gguf, &[&format!("{pfx}.hc_attn_scale.weight")])?,
                3,
                None,
            )?;
            let hc_ffn_fn = read_matrix_f32(
                &gguf,
                gguf_path,
                find_tensor(&gguf, &[&format!("{pfx}.hc_ffn_fn.weight")])?,
                hc * d,
                mix,
                false,
            )?;
            let hc_ffn_base = read_gguf_vec_f32(
                &gguf,
                gguf_path,
                find_tensor(&gguf, &[&format!("{pfx}.hc_ffn_base.weight")])?,
                mix,
                None,
            )?;
            let hc_ffn_scale = read_gguf_vec_f32(
                &gguf,
                gguf_path,
                find_tensor(&gguf, &[&format!("{pfx}.hc_ffn_scale.weight")])?,
                3,
                None,
            )?;
            let attn_norm = read_gguf_vec_f32(
                &gguf,
                gguf_path,
                find_tensor(&gguf, &[&format!("{pfx}.attn_norm.weight")])?,
                d,
                None,
            )?;
            let ffn_norm = read_gguf_vec_f32(
                &gguf,
                gguf_path,
                find_tensor(&gguf, &[&format!("{pfx}.ffn_norm.weight")])?,
                d,
                None,
            )?;
            let attn_q_a = read_matrix_f32(
                &gguf,
                gguf_path,
                find_tensor(&gguf, &[&format!("{pfx}.attn_q_a.weight")])?,
                d,
                rq,
                dense_requant_q6k,
            )?;
            let attn_q_a_norm = read_gguf_vec_f32(
                &gguf,
                gguf_path,
                find_tensor(&gguf, &[&format!("{pfx}.attn_q_a_norm.weight")])?,
                rq,
                None,
            )?;
            let attn_q_b = read_matrix_f32(
                &gguf,
                gguf_path,
                find_tensor(&gguf, &[&format!("{pfx}.attn_q_b.weight")])?,
                rq,
                nh * dh,
                dense_requant_q6k,
            )?;
            let attn_kv = read_matrix_f32(
                &gguf,
                gguf_path,
                find_tensor(
                    &gguf,
                    &[
                        &format!("{pfx}.attn_kv.weight"),
                        &format!("{pfx}.attn_kv_a_mqa.weight"),
                    ],
                )?,
                d,
                dh,
                dense_requant_q6k,
            )?;
            let attn_kv_a_norm = read_gguf_vec_f32(
                &gguf,
                gguf_path,
                find_tensor(&gguf, &[&format!("{pfx}.attn_kv_a_norm.weight")])?,
                dh,
                None,
            )?;
            let attn_sinks =
                if let Some(si) = find_tensor_opt(&gguf, &[&format!("{pfx}.attn_sinks.weight")]) {
                    Some(read_gguf_vec_f32(&gguf, gguf_path, si, nh, None)?)
                } else {
                    None
                };
            let attn_wo_a = read_matrix_f32(
                &gguf,
                gguf_path,
                find_tensor(&gguf, &[&format!("{pfx}.attn_output_a.weight")])?,
                ogd,
                og * ol,
                dense_requant_q6k,
            )?;
            let attn_output_b = read_matrix_f32(
                &gguf,
                gguf_path,
                find_tensor(&gguf, &[&format!("{pfx}.attn_output_b.weight")])?,
                og * ol,
                d,
                dense_requant_q6k,
            )?;

            let ratio = meta.compress_ratios[l];
            let (comp_kv, comp_gate, comp_norm, idx_k, idx_k_norm) = if meta.is_kv_source(l) {
                let ckv = read_matrix_f32(
                    &gguf,
                    gguf_path,
                    find_tensor(&gguf, &[&format!("{pfx}.attn_compressor_kv.weight")])?,
                    d,
                    dh,
                    dense_requant_q6k,
                )?;
                let cg = if ratio == 2 {
                    Some(read_matrix_f32(
                        &gguf,
                        gguf_path,
                        find_tensor(&gguf, &[&format!("{pfx}.attn_compressor_gate.weight")])?,
                        d,
                        dh,
                        dense_requant_q6k,
                    )?)
                } else {
                    None
                };
                let cn = read_gguf_vec_f32(
                    &gguf,
                    gguf_path,
                    find_tensor(&gguf, &[&format!("{pfx}.attn_compressor_norm.weight")])?,
                    dh,
                    None,
                )?;
                let ik = read_matrix_f32(
                    &gguf,
                    gguf_path,
                    find_tensor(&gguf, &[&format!("{pfx}.indexer.attn_k.weight")])?,
                    dh,
                    id,
                    dense_requant_q6k,
                )?;
                let ikn = read_gguf_vec_f32(
                    &gguf,
                    gguf_path,
                    find_tensor(&gguf, &[&format!("{pfx}.indexer.k_norm.weight")])?,
                    id,
                    None,
                )?;
                (Some(ckv), cg, Some(cn), Some(ik), Some(ikn))
            } else {
                (None, None, None, None, None)
            };

            let (idx_q_b, idx_proj) = if meta.is_index_source(l) && ratio > 0 {
                let iqb = read_matrix_f32(
                    &gguf,
                    gguf_path,
                    find_tensor(&gguf, &[&format!("{pfx}.indexer.attn_q_b.weight")])?,
                    rq,
                    ih * id,
                    dense_requant_q6k,
                )?;
                let ip = read_matrix_f32(
                    &gguf,
                    gguf_path,
                    find_tensor(&gguf, &[&format!("{pfx}.indexer.proj.weight")])?,
                    d,
                    ih,
                    false,
                )?;
                (Some(iqb), Some(ip))
            } else {
                (None, None)
            };

            let ffn_gate_inp = read_matrix_f32(
                &gguf,
                gguf_path,
                find_tensor(&gguf, &[&format!("{pfx}.ffn_gate_inp.weight")])?,
                d,
                ne,
                false,
            )?;
            let exp_probs_b =
                if let Some(ep) = find_tensor_opt(&gguf, &[&format!("{pfx}.exp_probs_b.bias")]) {
                    Some(read_gguf_vec_f32(&gguf, gguf_path, ep, ne, None)?)
                } else {
                    None
                };
            let exp_probs_b_vl = if let Some(epvl) =
                find_tensor_opt(&gguf, &[&format!("{pfx}.exp_probs_b_vl.bias")])
            {
                Some(read_gguf_vec_f32(&gguf, gguf_path, epvl, ne, None)?)
            } else {
                None
            };
            let ffn_gate_shexp = read_matrix_f32(
                &gguf,
                gguf_path,
                find_tensor(&gguf, &[&format!("{pfx}.ffn_gate_shexp.weight")])?,
                d,
                nff_sh,
                dense_requant_q6k,
            )?;
            let ffn_up_shexp = read_matrix_f32(
                &gguf,
                gguf_path,
                find_tensor(&gguf, &[&format!("{pfx}.ffn_up_shexp.weight")])?,
                d,
                nff_sh,
                dense_requant_q6k,
            )?;
            let ffn_down_shexp = read_matrix_f32(
                &gguf,
                gguf_path,
                find_tensor(&gguf, &[&format!("{pfx}.ffn_down_shexp.weight")])?,
                nff_sh,
                d,
                dense_requant_q6k,
            )?;

            let (engram_kv, engram_wqk) = if meta.engram_layers.contains(&l) {
                let ekv = read_matrix_f32(
                    &gguf,
                    gguf_path,
                    find_tensor(
                        &gguf,
                        &[
                            &format!("{pfx}.engram_kv.weight"),
                            &format!("{pfx}.engram_wkv.weight"),
                        ],
                    )?,
                    meta.engram_cols() * meta.engram_head_dim,
                    (hc + 1) * d,
                    dense_requant_q6k,
                )?;
                let wqk = if let Some(gi) =
                    find_tensor_opt(&gguf, &[&format!("{pfx}.engram_gate.weight")])
                {
                    read_gguf_vec_f32(&gguf, gguf_path, gi, hc * d, None)?
                } else {
                    let qv = read_gguf_vec_f32(
                        &gguf,
                        gguf_path,
                        find_tensor(
                            &gguf,
                            &[
                                &format!("{pfx}.engram_q_norm.weight"),
                                &format!("{pfx}.engram_q.weight"),
                            ],
                        )?,
                        hc * d,
                        None,
                    )?;
                    let kv = read_gguf_vec_f32(
                        &gguf,
                        gguf_path,
                        find_tensor(
                            &gguf,
                            &[
                                &format!("{pfx}.engram_k_norm.weight"),
                                &format!("{pfx}.engram_k.weight"),
                            ],
                        )?,
                        hc * d,
                        None,
                    )?;
                    qv.into_iter().zip(kv).map(|(q, k)| q * k).collect()
                };
                (Some(ekv), Some(wqk))
            } else {
                (None, None)
            };

            layers.push(CpuLayerWeights {
                hc_attn_fn,
                hc_attn_base,
                hc_attn_scale,
                hc_ffn_fn,
                hc_ffn_base,
                hc_ffn_scale,
                attn_norm,
                ffn_norm,
                attn_q_a,
                attn_q_a_norm,
                attn_q_b,
                attn_kv,
                attn_kv_a_norm,
                attn_sinks,
                attn_wo_a,
                attn_output_b,
                comp_kv,
                comp_gate,
                comp_norm,
                idx_k,
                idx_k_norm,
                idx_q_b,
                idx_proj,
                ffn_gate_inp,
                exp_probs_b,
                exp_probs_b_vl,
                ffn_gate_shexp,
                ffn_up_shexp,
                ffn_down_shexp,
                engram_kv,
                engram_wqk,
            });
        }

        let engram = if !engram_paths.is_empty() && !meta.engram_layers.is_empty() {
            Some(DeepSeek41EngramReader::open(
                meta.clone(),
                engram_paths,
                2,
                4096,
            )?)
        } else {
            None
        };
        let lora = match lora_path {
            Some(lp) => Some(DenseLoraFile::open(lp)?),
            None => None,
        };
        let route_bias_opt = if route_bias != 0.0 {
            Some(vec![route_bias; ne])
        } else {
            None
        };

        let raw_cap = meta.sliding_window + DS41_SWA_SLACK;
        let swa_rings = vec![vec![0u16; raw_cap * dh]; meta.num_layers];
        let swa_pos = vec![vec![-1i32; raw_cap]; meta.num_layers];
        let mut kv_sources = HashMap::new();
        let comp_row_bytes = (dh / 16) * DS41_NVFP4_BLOCK_BYTES;
        let idxk_row_bytes = (id / 32) * DS41_MXFP4_BLOCK_BYTES;
        for &src_l in &meta.kv_sources {
            kv_sources.insert(
                src_l,
                CpuKvSourceState {
                    comp_rows: Vec::new(),
                    idxk_rows: Vec::new(),
                    comp_row_bytes,
                    idxk_row_bytes,
                    st_kv: vec![0.0f32; 2 * dh],
                    st_sc: vec![-1.0e30f32; 2 * dh],
                },
            );
        }

        Ok(Self {
            meta,
            yarn,
            token_embd,
            output_norm,
            output_weight,
            layers,
            exl3_pack,
            exl3_mirror,
            engram,
            lora,
            lora_scale,
            route_bias: route_bias_opt,
            seq_len: 0,
            raw_cap,
            swa_rings,
            swa_pos,
            kv_sources,
        })
    }

    pub fn set_lora(&mut self, lora: Option<DenseLoraFile>, scale: f32) {
        self.lora = lora;
        self.lora_scale = scale;
    }

    pub fn reset(&mut self) {
        self.seq_len = 0;
        for ring in &mut self.swa_rings {
            ring.fill(0);
        }
        for rp in &mut self.swa_pos {
            rp.fill(-1);
        }
        for src in self.kv_sources.values_mut() {
            src.comp_rows.clear();
            src.idxk_rows.clear();
            src.st_kv.fill(0.0);
            src.st_sc.fill(-1.0e30);
        }
        if let Some(ref mut eng) = self.engram {
            eng.reset_history(0);
        }
    }

    fn apply_lora_cpu(&self, layer: usize, target: DenseLoraTarget, x: &[f32], y: &mut [f32]) {
        let Some(ref lf) = self.lora else {
            return;
        };
        if self.lora_scale == 0.0 {
            return;
        }
        let Some(entry) = lf.layer(layer, target) else {
            return;
        };
        let eff_scale = entry.scale * self.lora_scale;
        if eff_scale == 0.0 || entry.rank == 0 {
            return;
        }
        let num_tokens = x.len() / entry.in_features;
        ds41_cpu_dense_lora_add_f32(
            x,
            &entry.lora_a,
            &entry.lora_b,
            y,
            num_tokens,
            entry.in_features,
            entry.out_features,
            entry.rank,
            eff_scale,
        );
    }

    fn read_expert_blob_cpu(&self, layer: usize, eid: usize) -> Result<Vec<u8>, ModelError> {
        if let Some(ref m) = self.exl3_mirror
            && m.contains(layer, eid)
        {
            return Ok(m.read_expert_blob(layer, eid)?);
        }
        Ok(self.exl3_pack.read_expert_blob(layer, eid)?)
    }

    pub fn forward_tokens(
        &mut self,
        tokens: &[u32],
        media: &[EncodedMediaSpan],
        is_decode: bool,
    ) -> Result<ForwardOutput, ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::InvalidConfig(
                "CpuDeepSeekV4Ref::forward_tokens requires non-empty tokens".into(),
            ));
        }
        let n = tokens.len();
        let pos0 = self.seq_len;
        let d = self.meta.hidden_size;
        let hc = self.meta.hc_count;
        let nh = self.meta.num_attention_heads;
        let dh = self.meta.head_dim;
        let rq = self.meta.q_lora_rank;
        let og = self.meta.o_groups;
        let ol = self.meta.o_lora_rank;
        let ogd = (nh * dh) / og;
        let ih = self.meta.indexer_heads;
        let id = self.meta.indexer_head_dim;
        let itop = self.meta.indexer_topk;
        let cb = self.meta.candidate_topk_blocks;
        let cbs = self.meta.candidate_block_size;
        let ne = self.meta.num_experts;
        let nu = self.meta.num_experts_per_tok;
        let nff_sh = self.meta.num_shared_experts.max(1) * self.meta.moe_intermediate_size;
        let moe_ff = self.meta.moe_intermediate_size;
        let vocab = self.meta.vocab_size;
        let rms_eps = self.meta.rms_norm_eps as f32;
        let hc_eps = self.meta.hc_eps as f32;
        let hc_iters = self.meta.hc_iters;
        let rope_theta = self.meta.yarn.rope_theta as f32;
        let attn_scale = 1.0f32 / (dh as f32).sqrt();

        let mut emb_rows = vec![0.0f32; n * d];
        let mut is_img = vec![0u8; n];
        for (t, &tok) in tokens.iter().enumerate() {
            let tid = tok as usize;
            if tid >= vocab {
                return Err(ModelError::InvalidConfig(format!(
                    "token_id {tok} >= vocab_size {vocab}"
                )));
            }
            emb_rows[t * d..(t + 1) * d].copy_from_slice(&self.token_embd[tid * d..(tid + 1) * d]);
        }
        for sp in media {
            for t in 0..n {
                if t >= sp.token_start && t < sp.token_end {
                    let mr = t - sp.token_start;
                    emb_rows[t * d..(t + 1) * d]
                        .copy_from_slice(&sp.media.embeddings_f32[mr * d..(mr + 1) * d]);
                    is_img[t] = 1;
                }
            }
        }
        let any_img = is_img.iter().any(|&v| v != 0);

        let mut x_state = vec![0.0f32; n * hc * d];
        let mut pre_state = vec![0.0f32; n * hc];
        for t in 0..n {
            for s_idx in 0..hc {
                x_state[(t * hc + s_idx) * d..(t * hc + s_idx + 1) * d]
                    .copy_from_slice(&emb_rows[t * d..(t + 1) * d]);
            }
            pre_state[t * hc] = 1.0;
        }

        let positions: Vec<i32> = (0..n).map(|t| (pos0 + t) as i32).collect();
        let cpos_r1: Vec<i32> = positions.clone();
        let cpos_r2: Vec<i32> = (0..n).map(|t| (((pos0 + t) / 2) * 2) as i32).collect();
        let nvis_r1: Vec<i32> = (0..n).map(|t| (pos0 + t + 1) as i32).collect();
        let nvis_r2: Vec<i32> = (0..n).map(|t| (pos0 + t).div_ceil(2) as i32).collect();

        let engram_rows = if let Some(ref mut eng) = self.engram {
            eng.select_history(0);
            for (t, &tok) in tokens.iter().enumerate() {
                if is_img[t] != 0 {
                    eng.set_dead_in(0, pos0 + t);
                } else {
                    eng.set_token_in(0, pos0 + t, tok)?;
                }
            }
            Some(eng.read_rows_sync(pos0, n)?)
        } else {
            None
        };

        let mut cached_sel: HashMap<usize, (Vec<i32>, Vec<f32>)> = HashMap::new();
        let mut cached_cand: Option<(Vec<i32>, usize)> = None;
        let mut layer_outputs = Vec::with_capacity(self.meta.num_layers);

        for l in 0..self.meta.num_layers {
            let ratio = self.meta.compress_ratios[l];

            if let Some(eslot) = self.meta.engram_slot(l)
                && let Some(ref erows) = engram_rows
                && let (Some(ekv), Some(ewqk)) =
                    (&self.layers[l].engram_kv, &self.layers[l].engram_wqk)
            {
                let kv_out = cpu_matmul_nt(
                    &erows[eslot],
                    ekv,
                    n,
                    self.meta.engram_cols() * self.meta.engram_head_dim,
                    (hc + 1) * d,
                );
                let _ = ds41_cpu_engram_gate_add_f32(
                    &mut x_state,
                    &kv_out,
                    ewqk,
                    Some(&is_img),
                    n,
                    d,
                    hc,
                    rms_eps,
                );
            }

            let xin = ds41_cpu_hc_pre_f32(&x_state, &pre_state, n, d, hc);
            let flat_norm = ds41_cpu_rms_norm_f32(&x_state, None, n, hc * d, rms_eps);
            let mixes_a = cpu_matmul_nt(
                &flat_norm,
                &self.layers[l].hc_attn_fn,
                n,
                hc * d,
                self.meta.hc_mix_dim(),
            );
            let dummy_sub = vec![0.0f32; n * d];
            let hc_a_scale: &[f32; 3] = self.layers[l]
                .hc_attn_scale
                .as_slice()
                .try_into()
                .map_err(|_| ModelError::ShapeMismatch("hc_attn_scale expected len 3".into()))?;
            let hc_a_base: &[f32; 24] = self.layers[l]
                .hc_attn_base
                .as_slice()
                .try_into()
                .map_err(|_| ModelError::ShapeMismatch("hc_attn_base expected len 24".into()))?;
            let hc_a = ds41_cpu_hc_mix_sinkhorn_f32(
                &mixes_a, hc_a_scale, hc_a_base, &x_state, None, &dummy_sub, n, d, hc_iters, hc_eps,
            );

            let xn = ds41_cpu_rms_norm_f32(&xin, Some(&self.layers[l].attn_norm), n, d, rms_eps);
            let mut qa = cpu_matmul_nt(&xn, &self.layers[l].attn_q_a, n, d, rq);
            self.apply_lora_cpu(l, DenseLoraTarget::AttnQA, &xn, &mut qa);
            let qr =
                ds41_cpu_rms_norm_f32(&qa, Some(&self.layers[l].attn_q_a_norm), n, rq, rms_eps);
            let mut qb = cpu_matmul_nt(&qr, &self.layers[l].attn_q_b, n, rq, nh * dh);
            self.apply_lora_cpu(l, DenseLoraTarget::AttnQB, &qr, &mut qb);
            let q = ds41_cpu_rope_tail64_normal_f32(
                &qb,
                Some(&positions),
                n,
                nh,
                dh,
                0,
                ratio as u32,
                false,
                rope_theta,
                self.yarn,
            );

            let mut kva = cpu_matmul_nt(&xn, &self.layers[l].attn_kv, n, d, dh);
            self.apply_lora_cpu(l, DenseLoraTarget::AttnKv, &xn, &mut kva);
            let kvn =
                ds41_cpu_rms_norm_f32(&kva, Some(&self.layers[l].attn_kv_a_norm), n, dh, rms_eps);
            let kv_rot = ds41_cpu_rope_tail64_normal_f32(
                &kvn,
                Some(&positions),
                n,
                1,
                dh,
                0,
                ratio as u32,
                false,
                rope_theta,
                self.yarn,
            );
            let kv_fq = ds41_cpu_swa_ring_write_bf16(
                &kv_rot,
                Some(&positions),
                &mut self.swa_rings[l],
                Some(&mut self.swa_pos[l]),
                n,
                dh,
                self.raw_cap,
                0,
                true,
            );

            if self.meta.is_kv_source(l) && ratio > 0 {
                let ckv_w = self.layers[l].comp_kv.as_ref().expect("comp_kv");
                let cnorm_w = self.layers[l].comp_norm.as_ref().expect("comp_norm");
                let ik_w = self.layers[l].idx_k.as_ref().expect("idx_k");
                let ikn_w = self.layers[l].idx_k_norm.as_ref().expect("idx_k_norm");

                let latent_raw = if ratio == 2 {
                    let cg_w = self.layers[l].comp_gate.as_ref().expect("comp_gate");
                    let cur_kv = cpu_matmul_nt(&xn, ckv_w, n, d, dh);
                    let cur_sc = cpu_matmul_nt(&xn, cg_w, n, d, dh);
                    let src_st = self.kv_sources.get_mut(&l).expect("kv_source state");
                    ds41_cpu_kv_compress_pool2_f32(
                        &mut src_st.st_kv,
                        &mut src_st.st_sc,
                        &cur_kv,
                        &cur_sc,
                        n,
                        dh,
                        pos0,
                    )
                } else {
                    cpu_matmul_nt(&xn, ckv_w, n, d, dh)
                };
                let latent = ds41_cpu_rms_norm_f32(&latent_raw, Some(cnorm_w), n, dh, rms_eps);
                let cpos = if ratio == 2 { &cpos_r2 } else { &cpos_r1 };

                let ik_raw = cpu_matmul_nt(&latent, ik_w, n, dh, id);
                let ik_norm = ds41_cpu_rms_norm_f32(&ik_raw, Some(ikn_w), n, id, rms_eps);
                let ik_rot = ds41_cpu_rope_tail64_normal_f32(
                    &ik_norm,
                    Some(cpos),
                    n,
                    1,
                    id,
                    0,
                    ratio as u32,
                    false,
                    rope_theta,
                    self.yarn,
                );
                let lat_rot = ds41_cpu_rope_tail64_normal_f32(
                    &latent,
                    Some(cpos),
                    n,
                    1,
                    dh,
                    0,
                    ratio as u32,
                    false,
                    rope_theta,
                    self.yarn,
                );

                let src_st = self.kv_sources.get_mut(&l).expect("kv_source state");
                for t in 0..n {
                    let p = pos0 + t;
                    let done = (p + 1).is_multiple_of(ratio);
                    if !done {
                        continue;
                    }
                    let cslot = p / ratio;
                    let packed_comp = ds41_cpu_kv_pack_nvfp4_row(&lat_rot[t * dh..(t + 1) * dh]);
                    let packed_idxk = ds41_cpu_idxk_pack_mxfp4_row(&ik_rot[t * id..(t + 1) * id]);
                    let need_comp = (cslot + 1) * src_st.comp_row_bytes;
                    if src_st.comp_rows.len() < need_comp {
                        src_st.comp_rows.resize(need_comp, 0);
                    }
                    src_st.comp_rows
                        [cslot * src_st.comp_row_bytes..(cslot + 1) * src_st.comp_row_bytes]
                        .copy_from_slice(&packed_comp);

                    let need_idxk = (cslot + 1) * src_st.idxk_row_bytes;
                    if src_st.idxk_rows.len() < need_idxk {
                        src_st.idxk_rows.resize(need_idxk, 0);
                    }
                    src_st.idxk_rows
                        [cslot * src_st.idxk_row_bytes..(cslot + 1) * src_st.idxk_row_bytes]
                        .copy_from_slice(&packed_idxk);
                }
            }

            let gcap = (pos0 + n).checked_div(ratio).unwrap_or(0);
            let nvis = if ratio == 2 { &nvis_r2 } else { &nvis_r1 };

            if ratio > 0 && gcap > 0 && self.meta.is_index_source(l) {
                let kv_src_l = self.meta.kv_source_for_layer(l).expect("kv_src");
                let iqb_w = self.layers[l].idx_q_b.as_ref().expect("idx_q_b");
                let ip_w = self.layers[l].idx_proj.as_ref().expect("idx_proj");

                let mut iq = cpu_matmul_nt(&qr, iqb_w, n, rq, ih * id);
                self.apply_lora_cpu(l, DenseLoraTarget::IdxQ, &qr, &mut iq);
                let iq_rot = ds41_cpu_rope_tail64_normal_f32(
                    &iq,
                    Some(&positions),
                    n,
                    ih,
                    id,
                    0,
                    ratio as u32,
                    false,
                    rope_theta,
                    self.yarn,
                );
                let iq_fq = ds41_cpu_fake_quant_fp4_pow2_32_f32(&iq_rot);

                let mut iw = cpu_matmul_nt(&xn, ip_w, n, d, ih);
                self.apply_lora_cpu(l, DenseLoraTarget::IdxKw, &xn, &mut iw);

                let uses_cand = self.meta.candidate_source_layer.is_some_and(|cl| {
                    l > cl
                        && cb > 0
                        && cbs > 0
                        && self.meta.compress_ratios.get(cl).copied().unwrap_or(0) == ratio
                });
                let (cand_slice, cand_k) = if uses_cand && let Some((ref cvec, ncb)) = cached_cand {
                    (Some(cvec.as_slice()), ncb)
                } else {
                    (None, 0)
                };

                let src_st = &self.kv_sources[&kv_src_l];
                let scores = ds41_cpu_lightning_indexer_scores_mxfp4(
                    &iq_fq,
                    &iw,
                    &src_st.idxk_rows,
                    None,
                    Some(nvis),
                    cand_slice,
                    n,
                    gcap,
                    ih,
                    id,
                    0,
                    cand_k,
                    if cand_slice.is_some() { cbs } else { 0 },
                    1.0 / ((id * ih) as f32).sqrt(),
                );
                if self.meta.candidate_source_layer == Some(l) && cb > 0 && cbs > 0 {
                    let ncb = cb.min(gcap.div_ceil(cbs));
                    let cands =
                        ds41_cpu_cand_block_select(&scores, Some(nvis), n, gcap, cbs, cb, true);
                    cached_cand = Some((cands, ncb));
                }
                let top_k_pick = gcap.min(itop);
                let (sel, selm) =
                    ds41_cpu_indexer_topk_sorted(&scores, Some(nvis), n, gcap, top_k_pick);
                cached_sel.insert(l, (sel, selm));
            }

            let attn_o = if ratio > 0 && gcap > 0 {
                let kv_src_l = self.meta.kv_source_for_layer(l).expect("kv_src");
                let idx_src_l = self.meta.index_source_for_layer(l).expect("idx_src");
                let (ref sel, ref selm) = cached_sel[&idx_src_l];
                let top_k_pick = gcap.min(itop);
                ds41_cpu_csa_flash_attn_d512_mixed(
                    &q,
                    Some(&positions),
                    Some(&self.swa_rings[l]),
                    Some(&self.swa_pos[l]),
                    Some(&kv_fq),
                    Some(&self.kv_sources[&kv_src_l].comp_rows),
                    None,
                    Some(sel),
                    Some(selm),
                    Some(nvis),
                    self.layers[l].attn_sinks.as_deref(),
                    n,
                    nh,
                    self.raw_cap,
                    self.meta.sliding_window,
                    0,
                    gcap,
                    top_k_pick,
                    0,
                    pos0 as i32,
                    attn_scale,
                    true,
                    ratio as u32,
                    rope_theta,
                    self.yarn,
                )
            } else {
                ds41_cpu_csa_flash_attn_d512_mixed(
                    &q,
                    Some(&positions),
                    Some(&self.swa_rings[l]),
                    Some(&self.swa_pos[l]),
                    Some(&kv_fq),
                    None,
                    None,
                    None,
                    None,
                    None,
                    self.layers[l].attn_sinks.as_deref(),
                    n,
                    nh,
                    self.raw_cap,
                    self.meta.sliding_window,
                    0,
                    0,
                    0,
                    0,
                    pos0 as i32,
                    attn_scale,
                    true,
                    ratio as u32,
                    rope_theta,
                    self.yarn,
                )
            };

            let oa = ds41_cpu_grouped_wo_a_f32(
                &attn_o,
                &self.layers[l].attn_wo_a,
                n,
                og,
                ogd,
                ol,
                self.meta.attn_o_fp8,
            );
            let mut attn_out = cpu_matmul_nt(&oa, &self.layers[l].attn_output_b, n, og * ol, d);
            self.apply_lora_cpu(l, DenseLoraTarget::AttnOutB, &oa, &mut attn_out);

            let h_state =
                ds41_cpu_hc_post_f32(&attn_out, &x_state, &hc_a.hc_post, &hc_a.hc_comb, n, d, hc);
            let xffn = ds41_cpu_hc_pre_f32(&h_state, &hc_a.hc_pre, n, d, hc);
            let flat_h_norm = ds41_cpu_rms_norm_f32(&h_state, None, n, hc * d, rms_eps);
            let mixes_f = cpu_matmul_nt(
                &flat_h_norm,
                &self.layers[l].hc_ffn_fn,
                n,
                hc * d,
                self.meta.hc_mix_dim(),
            );
            let hc_f_scale: &[f32; 3] = self.layers[l]
                .hc_ffn_scale
                .as_slice()
                .try_into()
                .map_err(|_| ModelError::ShapeMismatch("hc_ffn_scale expected len 3".into()))?;
            let hc_f_base: &[f32; 24] = self.layers[l]
                .hc_ffn_base
                .as_slice()
                .try_into()
                .map_err(|_| ModelError::ShapeMismatch("hc_ffn_base expected len 24".into()))?;
            let hc_f = ds41_cpu_hc_mix_sinkhorn_f32(
                &mixes_f, hc_f_scale, hc_f_base, &h_state, None, &dummy_sub, n, d, hc_iters, hc_eps,
            );
            pre_state = hc_f.hc_pre;

            let fn_in = ds41_cpu_rms_norm_f32(&xffn, Some(&self.layers[l].ffn_norm), n, d, rms_eps);
            let router_logits = cpu_matmul_nt(&fn_in, &self.layers[l].ffn_gate_inp, n, d, ne);
            let (top_ids, top_wts) = ds41_cpu_router_sqrt_softplus_topk_f32(
                &router_logits,
                self.layers[l].exp_probs_b.as_deref(),
                self.layers[l].exp_probs_b_vl.as_deref(),
                if any_img { Some(&is_img) } else { None },
                if is_decode {
                    self.route_bias.as_deref()
                } else {
                    None
                },
                n,
                ne,
                nu,
                self.meta.norm_topk_prob,
                self.meta.weights_scale as f32,
            );

            let mut sh_gate = cpu_matmul_nt(&fn_in, &self.layers[l].ffn_gate_shexp, n, d, nff_sh);
            self.apply_lora_cpu(l, DenseLoraTarget::ShexpGate, &fn_in, &mut sh_gate);
            let mut sh_up = cpu_matmul_nt(&fn_in, &self.layers[l].ffn_up_shexp, n, d, nff_sh);
            self.apply_lora_cpu(l, DenseLoraTarget::ShexpUp, &fn_in, &mut sh_up);
            let sh_inter =
                ds41_cpu_clamped_swiglu_f32(&sh_gate, &sh_up, self.meta.swiglu_limit as f32);
            let mut delta = cpu_matmul_nt(&sh_inter, &self.layers[l].ffn_down_shexp, n, nff_sh, d);
            self.apply_lora_cpu(l, DenseLoraTarget::ShexpDown, &sh_inter, &mut delta);

            let mut expert_out = vec![0.0f32; d];
            for t in 0..n {
                let xt = &fn_in[t * d..(t + 1) * d];
                for j in 0..nu {
                    let eid = top_ids[t * nu + j] as usize;
                    let wt = top_wts[t * nu + j];
                    let blob = self.read_expert_blob_cpu(l, eid)?;
                    let layout = self
                        .exl3_pack
                        .expert_layout(l, eid)
                        .ok_or_else(|| ModelError::InvalidConfig("missing EXL3 layout".into()))?;
                    let desc = Exl3ExpertLayoutDesc::from_dims_k2(
                        d,
                        moe_ff,
                        layout.k2[0],
                        layout.k2[1],
                        layout.k2[2],
                    )
                    .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
                    expert_out.fill(0.0);
                    exl3_expert_swiglu_scaled_cpu(
                        &blob,
                        &desc,
                        xt,
                        1,
                        &mut expert_out,
                        self.exl3_pack.header.swiglu_limit,
                        wt,
                    )
                    .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
                    for col in 0..d {
                        delta[t * d + col] += expert_out[col];
                    }
                }
            }

            x_state =
                ds41_cpu_hc_post_f32(&delta, &h_state, &hc_f.hc_post, &hc_f.hc_comb, n, d, hc);
            let collapsed = ds41_cpu_hc_pre_f32(&x_state, &pre_state, n, d, hc);
            layer_outputs.push(CapturedLayerOutput {
                layer_idx: l as u32,
                hidden_state: collapsed,
                router_logits: Some(router_logits),
                topk_ids: Some(top_ids.into_iter().map(|i| i.max(0) as u32).collect()),
            });
        }

        let final_h = ds41_cpu_hc_pre_f32(&x_state, &pre_state, n, d, hc);
        let final_norm = ds41_cpu_rms_norm_f32(&final_h, Some(&self.output_norm), n, d, rms_eps);
        let logits = cpu_matmul_nt(&final_norm, &self.output_weight, n, d, vocab);
        self.seq_len += n;

        Ok(ForwardOutput {
            logits,
            layers: layer_outputs,
        })
    }

    pub fn capture_trace(
        &mut self,
        model_id: impl Into<String>,
        prompt_tokens: &[u32],
    ) -> Result<CapturedTrace, ModelError> {
        self.reset();
        let out = self.forward_tokens(prompt_tokens, &[], false)?;
        let n = prompt_tokens.len();
        let v = self.meta.vocab_size;
        let final_logits = out.logits[(n - 1) * v..n * v].to_vec();
        Ok(CapturedTrace {
            model_id: model_id.into(),
            prompt_tokens: prompt_tokens.to_vec(),
            hidden_size: self.meta.hidden_size as u32,
            vocab_size: v as u32,
            layers: out.layers,
            final_logits,
        })
    }
}
