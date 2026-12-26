use crate::ModelError;
use crate::cpu_backend::{CpuMatrix, dequantize_row_to_f32, read_gguf_vec_f32, rmsnorm_f32};
use crate::embedder::{AuxQwen3Config, EmbedBatchResult, GgufBpeTokenizer, l2_normalize_f32};
use crate::reranker::{
    DEFAULT_QWEN3_RERANK_TEMPLATE, RerankBatchResult, format_rerank_template,
    sort_and_truncate_scores, tokenize_rerank_pair,
};
use caldera_cpu::{
    CpuComputePool, CpuGemmScratch, VarlenQuerySpec, cpu_add_rmsnorm_batch_f32,
    cpu_gqa_attention_queries_f32, cpu_qknorm_rope_heads_f32, cpu_qknorm_rope_qkv_f32,
    cpu_rmsnorm_batch_f32, cpu_swiglu_gate_up_f32, cpu_swiglu_separate_f32,
};
use caldera_formats::GgufFile;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

const MAX_CPU_AUX_BATCH_TOKENS: usize = 8192;

enum AuxQkvWeights {
    Fused(CpuMatrix),
    Separate {
        q: CpuMatrix,
        k: CpuMatrix,
        v: CpuMatrix,
    },
}

impl AuxQkvWeights {
    fn from_parts(q: CpuMatrix, k: CpuMatrix, v: CpuMatrix) -> Self {
        if let Some(qkv) = CpuMatrix::try_concat_rows(&[&q, &k, &v]) {
            Self::Fused(qkv)
        } else {
            Self::Separate { q, k, v }
        }
    }

    fn byte_len(&self) -> usize {
        match self {
            Self::Fused(qkv) => qkv.byte_len(),
            Self::Separate { q, k, v } => q.byte_len() + k.byte_len() + v.byte_len(),
        }
    }
}

enum AuxMlpUpWeights {
    Fused(CpuMatrix),
    Separate { gate: CpuMatrix, up: CpuMatrix },
}

impl AuxMlpUpWeights {
    fn from_parts(gate: CpuMatrix, up: CpuMatrix) -> Self {
        if let Some(gu) = CpuMatrix::try_concat_rows(&[&gate, &up]) {
            Self::Fused(gu)
        } else {
            Self::Separate { gate, up }
        }
    }

    fn byte_len(&self) -> usize {
        match self {
            Self::Fused(gu) => gu.byte_len(),
            Self::Separate { gate, up } => gate.byte_len() + up.byte_len(),
        }
    }
}

struct CpuAuxLayer {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    qkv: AuxQkvWeights,
    o_proj: CpuMatrix,
    mlp_up: AuxMlpUpWeights,
    down_proj: CpuMatrix,
}

impl CpuAuxLayer {
    fn byte_len(&self) -> usize {
        self.attn_norm.len() * 4
            + self.ffn_norm.len() * 4
            + self.q_norm.as_ref().map_or(0, |v| v.len() * 4)
            + self.k_norm.as_ref().map_or(0, |v| v.len() * 4)
            + self.qkv.byte_len()
            + self.o_proj.byte_len()
            + self.mlp_up.byte_len()
            + self.down_proj.byte_len()
    }
}

#[derive(Default)]
struct CpuAuxScratch {
    hidden: Vec<f32>,
    norm_x: Vec<f32>,
    proj_out: Vec<f32>,
    work_a: Vec<f32>,
    work_b: Vec<f32>,
    q_sep: Vec<f32>,
    k_sep: Vec<f32>,
    v_sep: Vec<f32>,
    hidden_last: Vec<f32>,
    norm_last: Vec<f32>,
    cos_table: Vec<f32>,
    sin_table: Vec<f32>,
    rope_cached_positions: usize,
    token_ids: Vec<u32>,
    token_positions: Vec<usize>,
    last_positions: Vec<usize>,
    all_queries: Vec<VarlenQuerySpec>,
    last_queries: Vec<VarlenQuerySpec>,
    doc_suffix_offsets: Vec<usize>,
    gemm: CpuGemmScratch,
}

struct CpuAuxBackbone {
    config: AuxQwen3Config,
    tokenizer: GgufBpeTokenizer,
    pool: Arc<CpuComputePool>,
    rope_inv_freq: Vec<f64>,
    token_embd: CpuMatrix,
    output_norm: Vec<f32>,
    cls_output: Option<Vec<f32>>,
    layers: Vec<CpuAuxLayer>,
    weights_bytes: usize,
    scratch: Mutex<CpuAuxScratch>,
}

fn read_gguf_matrix_row_f32(
    path: &Path,
    gguf: &GgufFile,
    name: &str,
    row_idx: usize,
    cols: usize,
) -> Result<Vec<f32>, ModelError> {
    let meta = gguf
        .tensor_meta(name)
        .ok_or_else(|| ModelError::MissingTensor(name.to_string()))?;
    let row_bytes = meta.weight_format.checked_row_bytes(cols)?;
    let byte_off = meta
        .file_offset
        .checked_add(
            (row_idx as u64)
                .checked_mul(row_bytes as u64)
                .ok_or_else(|| {
                    ModelError::ShapeMismatch(format!("row offset overflow for {name}"))
                })?,
        )
        .ok_or_else(|| ModelError::ShapeMismatch(format!("file offset overflow for {name}")))?;
    let mut raw = vec![0u8; row_bytes];
    let mut file = File::open(path)?;
    file.seek(SeekFrom::Start(byte_off))?;
    file.read_exact(&mut raw)?;
    let mut out = vec![0.0f32; cols];
    dequantize_row_to_f32(meta.weight_format, &raw, cols, &mut out)?;
    Ok(out)
}

#[inline]
fn ensure_f32_len(buf: &mut Vec<f32>, needed: usize) {
    if buf.len() < needed {
        buf.resize(needed, 0.0);
    }
}

fn ensure_rope_tables_f32(inv_freq: &[f64], max_pos_inclusive: usize, sc: &mut CpuAuxScratch) {
    let half = inv_freq.len();
    let needed_positions = max_pos_inclusive + 1;
    if sc.rope_cached_positions >= needed_positions
        && sc.cos_table.len() >= needed_positions * half
        && sc.sin_table.len() >= needed_positions * half
    {
        return;
    }
    let start_pos = sc.rope_cached_positions;
    let total_elems = needed_positions * half;
    ensure_f32_len(&mut sc.cos_table, total_elems);
    ensure_f32_len(&mut sc.sin_table, total_elems);
    for pos in start_pos..needed_positions {
        let pf = pos as f64;
        let base = pos * half;
        for (i, &freq) in inv_freq.iter().enumerate() {
            let (s, c) = (pf * freq).sin_cos();
            sc.cos_table[base + i] = c as f32;
            sc.sin_table[base + i] = s as f32;
        }
    }
    sc.rope_cached_positions = needed_positions;
}

fn pair_causal_prefix_len(a: &[u32], b: &[u32], cap: usize) -> usize {
    let limit = cap
        .min(a.len().saturating_sub(1))
        .min(b.len().saturating_sub(1));
    if limit < 8 {
        return 0;
    }
    let mut p = 0usize;
    while p < limit && a[p] == b[p] {
        p += 1;
    }
    if p >= 8 { p } else { 0 }
}

fn common_causal_prefix_len(seqs: &[&[u32]]) -> usize {
    if seqs.len() < 2 {
        return 0;
    }
    let min_len = seqs.iter().map(|s| s.len()).min().unwrap_or(0);
    let max_prefix = min_len.saturating_sub(1);
    if max_prefix < 8 {
        return 0;
    }
    let first = seqs[0];
    let rest = &seqs[1..];
    let mut p = 0usize;
    while p < max_prefix {
        let tok = first[p];
        if !rest.iter().all(|s| s[p] == tok) {
            break;
        }
        p += 1;
    }
    if p >= 8 { p } else { 0 }
}

fn partition_cpu_microbatches<'a>(
    seqs: &[&'a [u32]],
    token_cap: usize,
    causal: bool,
) -> Vec<Vec<&'a [u32]>> {
    let mut chunks: Vec<Vec<&'a [u32]>> = Vec::new();
    let mut cur: Vec<&'a [u32]> = Vec::new();
    let mut cur_raw_tokens = 0usize;
    let mut cur_prefix = usize::MAX;
    for &s in seqs {
        if !cur.is_empty() {
            let next_prefix = if causal {
                let p = pair_causal_prefix_len(cur[0], s, cur_prefix);
                if p >= 8 { p } else { 0 }
            } else {
                0
            };
            let next_raw = cur_raw_tokens + s.len();
            let next_dedup = next_raw - cur.len() * next_prefix;
            if next_dedup > token_cap {
                chunks.push(cur);
                cur = Vec::new();
                cur_raw_tokens = 0;
                cur_prefix = usize::MAX;
            } else {
                cur_prefix = next_prefix;
            }
        }
        cur.push(s);
        cur_raw_tokens += s.len();
    }
    if !cur.is_empty() {
        chunks.push(cur);
    }
    chunks
}

impl CpuAuxBackbone {
    fn load(path: &Path, want_cls_head: bool) -> Result<(Self, GgufFile), ModelError> {
        let gguf = GgufFile::open(path)?;
        let config = AuxQwen3Config::from_gguf_cpu(&gguf, path)?;
        config.validate_for_role(want_cls_head)?;
        let tokenizer = GgufBpeTokenizer::from_gguf(&gguf)?;

        let h = config.hidden_size;
        let qd = config.q_dim();
        let kvd = config.kv_dim();
        let inter = config.intermediate_size;
        let hd = config.head_dim;

        let token_embd = CpuMatrix::from_gguf(&gguf, "token_embd.weight", config.vocab_size, h)?;
        let output_norm = read_gguf_vec_f32(&gguf, "output_norm.weight", h)?;

        let mut layers = Vec::with_capacity(config.num_layers);
        for l in 0..config.num_layers {
            let lp = format!("blk.{l}");
            let (q_norm, k_norm) = if config.qk_norm {
                (
                    Some(read_gguf_vec_f32(
                        &gguf,
                        &format!("{lp}.attn_q_norm.weight"),
                        hd,
                    )?),
                    Some(read_gguf_vec_f32(
                        &gguf,
                        &format!("{lp}.attn_k_norm.weight"),
                        hd,
                    )?),
                )
            } else {
                (None, None)
            };
            let q_proj = CpuMatrix::from_gguf(&gguf, &format!("{lp}.attn_q.weight"), qd, h)?;
            let k_proj = CpuMatrix::from_gguf(&gguf, &format!("{lp}.attn_k.weight"), kvd, h)?;
            let v_proj = CpuMatrix::from_gguf(&gguf, &format!("{lp}.attn_v.weight"), kvd, h)?;
            let gate_proj =
                CpuMatrix::from_gguf(&gguf, &format!("{lp}.ffn_gate.weight"), inter, h)?;
            let up_proj = CpuMatrix::from_gguf(&gguf, &format!("{lp}.ffn_up.weight"), inter, h)?;
            layers.push(CpuAuxLayer {
                attn_norm: read_gguf_vec_f32(&gguf, &format!("{lp}.attn_norm.weight"), h)?,
                ffn_norm: read_gguf_vec_f32(&gguf, &format!("{lp}.ffn_norm.weight"), h)?,
                q_norm,
                k_norm,
                qkv: AuxQkvWeights::from_parts(q_proj, k_proj, v_proj),
                o_proj: CpuMatrix::from_gguf(&gguf, &format!("{lp}.attn_output.weight"), h, qd)?,
                mlp_up: AuxMlpUpWeights::from_parts(gate_proj, up_proj),
                down_proj: CpuMatrix::from_gguf(&gguf, &format!("{lp}.ffn_down.weight"), h, inter)?,
            });
        }

        let cls_output = if want_cls_head {
            if gguf.tensor("cls.output.weight").is_some() {
                let cls_mat = CpuMatrix::from_gguf(&gguf, "cls.output.weight", 2, h)?;
                let mut cls = vec![0.0f32; 2 * h];
                cls_mat.row_f32(0, &mut cls[..h]);
                cls_mat.row_f32(1, &mut cls[h..]);
                Some(cls)
            } else {
                let yes_id = tokenizer.token_to_id("yes").ok_or_else(|| {
                    ModelError::MissingTensor("cls.output.weight and 'yes' token".into())
                })? as usize;
                let no_id = tokenizer.token_to_id("no").ok_or_else(|| {
                    ModelError::MissingTensor("cls.output.weight and 'no' token".into())
                })? as usize;
                if yes_id >= config.vocab_size || no_id >= config.vocab_size {
                    return Err(ModelError::InvalidConfig(
                        "yes/no token id out of vocab bounds".into(),
                    ));
                }
                let mut cls = vec![0.0f32; 2 * h];
                if gguf.tensor("output.weight").is_some() {
                    let yes_row =
                        read_gguf_matrix_row_f32(path, &gguf, "output.weight", yes_id, h)?;
                    let no_row = read_gguf_matrix_row_f32(path, &gguf, "output.weight", no_id, h)?;
                    cls[..h].copy_from_slice(&yes_row);
                    cls[h..].copy_from_slice(&no_row);
                } else {
                    token_embd.row_f32(yes_id, &mut cls[..h]);
                    token_embd.row_f32(no_id, &mut cls[h..]);
                }
                Some(cls)
            }
        } else {
            None
        };

        let weights_bytes = token_embd.byte_len()
            + output_norm.len() * 4
            + cls_output.as_ref().map_or(0, |v| v.len() * 4)
            + layers.iter().map(CpuAuxLayer::byte_len).sum::<usize>();
        let half = hd / 2;
        let rope_theta = config.rope_theta as f64;
        let rope_inv_freq: Vec<f64> = (0..half)
            .map(|i| rope_theta.powf(-2.0 * (i as f64) / (hd as f64)))
            .collect();
        let pool = CpuComputePool::for_allowed_cpus();

        Ok((
            Self {
                config,
                tokenizer,
                pool,
                rope_inv_freq,
                token_embd,
                output_norm,
                cls_output,
                layers,
                weights_bytes,
                scratch: Mutex::new(CpuAuxScratch::default()),
            },
            gguf,
        ))
    }

    fn run_microbatch_into(&self, chunk: &[&[u32]], sc: &mut CpuAuxScratch, out_batch: &mut [f32]) {
        let b = chunk.len();
        if b == 0 {
            return;
        }
        let h = self.config.hidden_size;
        let qd = self.config.q_dim();
        let kvd = self.config.kv_dim();
        let qkv_d = qd + 2 * kvd;
        let inter = self.config.intermediate_size;
        let hd = self.config.head_dim;
        let n_qh = self.config.num_q_heads;
        let n_kvh = self.config.num_kv_heads;
        let eps = self.config.rms_norm_eps;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let causal = self.config.causal;
        let rotary_half = self.rope_inv_freq.len();
        let pool = &self.pool;

        let prefix_len = if causal {
            common_causal_prefix_len(chunk)
        } else {
            0
        };
        let suffix_sum: usize = chunk.iter().map(|s| s.len() - prefix_len).sum();
        let m = prefix_len + suffix_sum;

        sc.token_ids.clear();
        sc.token_ids.reserve(m);
        sc.token_positions.clear();
        sc.token_positions.reserve(m);
        sc.all_queries.clear();
        sc.all_queries.reserve(m);
        sc.last_queries.clear();
        sc.last_queries.reserve(b);
        sc.last_positions.clear();
        sc.last_positions.reserve(b);
        sc.doc_suffix_offsets.clear();
        sc.doc_suffix_offsets.reserve(b + 1);

        let mut max_pos = 0usize;
        for (t, &tok) in chunk[0][..prefix_len].iter().enumerate() {
            sc.token_ids.push(tok);
            sc.token_positions.push(t);
            max_pos = max_pos.max(t);
            sc.all_queries.push(VarlenQuerySpec {
                q_row_idx: t,
                prefix_end: 0,
                seg_start: 0,
                seg_end: if causal { t + 1 } else { prefix_len },
            });
        }

        let mut cur = prefix_len;
        sc.doc_suffix_offsets.push(cur);
        for (s_idx, &seq) in chunk.iter().enumerate() {
            let suf = &seq[prefix_len..];
            let s_start = cur;
            let s_end = s_start + suf.len();
            for (j, &tok) in suf.iter().enumerate() {
                let gt = s_start + j;
                let pos = prefix_len + j;
                max_pos = max_pos.max(pos);
                sc.token_ids.push(tok);
                sc.token_positions.push(pos);
                sc.all_queries.push(VarlenQuerySpec {
                    q_row_idx: gt,
                    prefix_end: prefix_len,
                    seg_start: s_start,
                    seg_end: if causal { gt + 1 } else { s_end },
                });
            }
            sc.last_positions.push(seq.len() - 1);
            sc.last_queries.push(VarlenQuerySpec {
                q_row_idx: s_idx,
                prefix_end: prefix_len,
                seg_start: s_start,
                seg_end: s_end,
            });
            cur = s_end;
            sc.doc_suffix_offsets.push(cur);
        }

        ensure_rope_tables_f32(&self.rope_inv_freq, max_pos, sc);

        ensure_f32_len(&mut sc.hidden, m * h);
        let vocab_size = self.config.vocab_size;
        let tok_ids = &sc.token_ids[..m];
        if m >= 16 && pool.num_threads() > 1 {
            let chunk_toks = m.div_ceil(pool.num_threads() * 2).max(1);
            pool.parallel_chunks_mut(
                &mut sc.hidden[..m * h],
                chunk_toks * h,
                |_, elem_off, sub| {
                    let t_start = elem_off / h;
                    let n_tok = sub.len() / h;
                    for lt in 0..n_tok {
                        let tok = tok_ids[t_start + lt] as usize;
                        let dst = &mut sub[lt * h..(lt + 1) * h];
                        if tok < vocab_size {
                            self.token_embd.row_f32(tok, dst);
                        } else {
                            dst.fill(0.0);
                        }
                    }
                },
            );
        } else {
            for (t, &tok) in tok_ids.iter().enumerate() {
                let dst = &mut sc.hidden[t * h..(t + 1) * h];
                if (tok as usize) < vocab_size {
                    self.token_embd.row_f32(tok as usize, dst);
                } else {
                    dst.fill(0.0);
                }
            }
        }

        let num_layers = self.layers.len();
        if num_layers == 0 {
            for s in 0..b {
                let last_gt = sc.doc_suffix_offsets[s + 1] - 1;
                rmsnorm_f32(
                    &sc.hidden[last_gt * h..(last_gt + 1) * h],
                    &self.output_norm,
                    eps,
                    &mut out_batch[s * h..(s + 1) * h],
                );
            }
            return;
        }

        ensure_f32_len(&mut sc.norm_x, m * h);
        ensure_f32_len(&mut sc.proj_out, m * h);
        ensure_f32_len(&mut sc.work_a, m * qkv_d.max(2 * inter));
        ensure_f32_len(&mut sc.work_b, m * qd.max(inter));

        cpu_rmsnorm_batch_f32(
            pool,
            &sc.hidden[..m * h],
            &self.layers[0].attn_norm,
            h,
            m,
            eps,
            &mut sc.norm_x[..m * h],
        );

        let interior_layers = num_layers.saturating_sub(1);
        for l in 0..interior_layers {
            let layer = &self.layers[l];
            let qn = layer.q_norm.as_deref();
            let kn = layer.k_norm.as_deref();

            match &layer.qkv {
                AuxQkvWeights::Fused(qkv) => {
                    let qkv_buf = &mut sc.work_a[..m * qkv_d];
                    qkv.matmul_batch_pool(
                        pool,
                        &sc.norm_x[..m * h],
                        m,
                        qkv_buf,
                        None,
                        Some(&mut sc.gemm),
                    );
                    cpu_qknorm_rope_qkv_f32(
                        pool,
                        qkv_buf,
                        qkv_d,
                        m,
                        n_qh,
                        n_kvh,
                        hd,
                        qn,
                        kn,
                        eps,
                        &sc.token_positions,
                        &sc.cos_table,
                        &sc.sin_table,
                        rotary_half,
                        false,
                    );
                    cpu_gqa_attention_queries_f32(
                        pool,
                        qkv_buf,
                        0,
                        qkv_d,
                        qkv_buf,
                        qd,
                        qkv_d,
                        qkv_buf,
                        qd + kvd,
                        qkv_d,
                        &sc.all_queries,
                        n_qh,
                        n_kvh,
                        hd,
                        scale,
                        &mut sc.work_b[..m * qd],
                    );
                }
                AuxQkvWeights::Separate { q, k, v } => {
                    ensure_f32_len(&mut sc.q_sep, m * qd);
                    ensure_f32_len(&mut sc.k_sep, m * kvd);
                    ensure_f32_len(&mut sc.v_sep, m * kvd);
                    q.matmul_batch_pool(
                        pool,
                        &sc.norm_x[..m * h],
                        m,
                        &mut sc.q_sep[..m * qd],
                        None,
                        Some(&mut sc.gemm),
                    );
                    k.matmul_batch_pool(
                        pool,
                        &sc.norm_x[..m * h],
                        m,
                        &mut sc.k_sep[..m * kvd],
                        None,
                        Some(&mut sc.gemm),
                    );
                    v.matmul_batch_pool(
                        pool,
                        &sc.norm_x[..m * h],
                        m,
                        &mut sc.v_sep[..m * kvd],
                        None,
                        Some(&mut sc.gemm),
                    );
                    cpu_qknorm_rope_heads_f32(
                        pool,
                        &mut sc.q_sep[..m * qd],
                        qd,
                        0,
                        m,
                        n_qh,
                        hd,
                        qn,
                        eps,
                        &sc.token_positions,
                        &sc.cos_table,
                        &sc.sin_table,
                        rotary_half,
                        false,
                    );
                    cpu_qknorm_rope_heads_f32(
                        pool,
                        &mut sc.k_sep[..m * kvd],
                        kvd,
                        0,
                        m,
                        n_kvh,
                        hd,
                        kn,
                        eps,
                        &sc.token_positions,
                        &sc.cos_table,
                        &sc.sin_table,
                        rotary_half,
                        false,
                    );
                    cpu_gqa_attention_queries_f32(
                        pool,
                        &sc.q_sep[..m * qd],
                        0,
                        qd,
                        &sc.k_sep[..m * kvd],
                        0,
                        kvd,
                        &sc.v_sep[..m * kvd],
                        0,
                        kvd,
                        &sc.all_queries,
                        n_qh,
                        n_kvh,
                        hd,
                        scale,
                        &mut sc.work_b[..m * qd],
                    );
                }
            }

            layer.o_proj.matmul_batch_pool(
                pool,
                &sc.work_b[..m * qd],
                m,
                &mut sc.proj_out[..m * h],
                None,
                Some(&mut sc.gemm),
            );
            cpu_add_rmsnorm_batch_f32(
                pool,
                &mut sc.hidden[..m * h],
                &sc.proj_out[..m * h],
                &layer.ffn_norm,
                h,
                m,
                eps,
                &mut sc.norm_x[..m * h],
            );

            match &layer.mlp_up {
                AuxMlpUpWeights::Fused(gu) => {
                    let gu_buf = &mut sc.work_a[..m * 2 * inter];
                    gu.matmul_batch_pool(
                        pool,
                        &sc.norm_x[..m * h],
                        m,
                        gu_buf,
                        None,
                        Some(&mut sc.gemm),
                    );
                    cpu_swiglu_gate_up_f32(pool, gu_buf, inter, m, &mut sc.work_b[..m * inter]);
                }
                AuxMlpUpWeights::Separate { gate, up } => {
                    let (gate_buf, up_buf) = sc.work_a[..m * 2 * inter].split_at_mut(m * inter);
                    gate.matmul_batch_pool(
                        pool,
                        &sc.norm_x[..m * h],
                        m,
                        gate_buf,
                        None,
                        Some(&mut sc.gemm),
                    );
                    up.matmul_batch_pool(
                        pool,
                        &sc.norm_x[..m * h],
                        m,
                        up_buf,
                        None,
                        Some(&mut sc.gemm),
                    );
                    cpu_swiglu_separate_f32(pool, gate_buf, up_buf, &mut sc.work_b[..m * inter]);
                }
            }

            layer.down_proj.matmul_batch_pool(
                pool,
                &sc.work_b[..m * inter],
                m,
                &mut sc.proj_out[..m * h],
                None,
                Some(&mut sc.gemm),
            );
            cpu_add_rmsnorm_batch_f32(
                pool,
                &mut sc.hidden[..m * h],
                &sc.proj_out[..m * h],
                &self.layers[l + 1].attn_norm,
                h,
                m,
                eps,
                &mut sc.norm_x[..m * h],
            );
        }

        let last_layer = &self.layers[num_layers - 1];
        let qn = last_layer.q_norm.as_deref();
        let kn = last_layer.k_norm.as_deref();

        ensure_f32_len(&mut sc.hidden_last, b * h);
        ensure_f32_len(&mut sc.norm_last, b * h);
        for s in 0..b {
            let last_gt = sc.doc_suffix_offsets[s + 1] - 1;
            sc.hidden_last[s * h..(s + 1) * h]
                .copy_from_slice(&sc.hidden[last_gt * h..(last_gt + 1) * h]);
            sc.norm_last[s * h..(s + 1) * h]
                .copy_from_slice(&sc.norm_x[last_gt * h..(last_gt + 1) * h]);
        }

        match &last_layer.qkv {
            AuxQkvWeights::Fused(qkv) => {
                let kv_stride = 2 * kvd;
                let kv_buf = &mut sc.work_a[..m * kv_stride];
                qkv.matmul_subrows_batch_pool(
                    pool,
                    qd,
                    kv_stride,
                    &sc.norm_x[..m * h],
                    m,
                    kv_buf,
                    None,
                    Some(&mut sc.gemm),
                );
                cpu_qknorm_rope_heads_f32(
                    pool,
                    kv_buf,
                    kv_stride,
                    0,
                    m,
                    n_kvh,
                    hd,
                    kn,
                    eps,
                    &sc.token_positions,
                    &sc.cos_table,
                    &sc.sin_table,
                    rotary_half,
                    false,
                );
                ensure_f32_len(&mut sc.q_sep, b * qd);
                qkv.matmul_subrows_batch_pool(
                    pool,
                    0,
                    qd,
                    &sc.norm_last[..b * h],
                    b,
                    &mut sc.q_sep[..b * qd],
                    None,
                    Some(&mut sc.gemm),
                );
                cpu_qknorm_rope_heads_f32(
                    pool,
                    &mut sc.q_sep[..b * qd],
                    qd,
                    0,
                    b,
                    n_qh,
                    hd,
                    qn,
                    eps,
                    &sc.last_positions,
                    &sc.cos_table,
                    &sc.sin_table,
                    rotary_half,
                    false,
                );
                cpu_gqa_attention_queries_f32(
                    pool,
                    &sc.q_sep[..b * qd],
                    0,
                    qd,
                    kv_buf,
                    0,
                    kv_stride,
                    kv_buf,
                    kvd,
                    kv_stride,
                    &sc.last_queries,
                    n_qh,
                    n_kvh,
                    hd,
                    scale,
                    &mut sc.work_b[..b * qd],
                );
            }
            AuxQkvWeights::Separate { q, k, v } => {
                ensure_f32_len(&mut sc.q_sep, b * qd);
                ensure_f32_len(&mut sc.k_sep, m * kvd);
                ensure_f32_len(&mut sc.v_sep, m * kvd);
                k.matmul_batch_pool(
                    pool,
                    &sc.norm_x[..m * h],
                    m,
                    &mut sc.k_sep[..m * kvd],
                    None,
                    Some(&mut sc.gemm),
                );
                v.matmul_batch_pool(
                    pool,
                    &sc.norm_x[..m * h],
                    m,
                    &mut sc.v_sep[..m * kvd],
                    None,
                    Some(&mut sc.gemm),
                );
                q.matmul_batch_pool(
                    pool,
                    &sc.norm_last[..b * h],
                    b,
                    &mut sc.q_sep[..b * qd],
                    None,
                    Some(&mut sc.gemm),
                );
                cpu_qknorm_rope_heads_f32(
                    pool,
                    &mut sc.k_sep[..m * kvd],
                    kvd,
                    0,
                    m,
                    n_kvh,
                    hd,
                    kn,
                    eps,
                    &sc.token_positions,
                    &sc.cos_table,
                    &sc.sin_table,
                    rotary_half,
                    false,
                );
                cpu_qknorm_rope_heads_f32(
                    pool,
                    &mut sc.q_sep[..b * qd],
                    qd,
                    0,
                    b,
                    n_qh,
                    hd,
                    qn,
                    eps,
                    &sc.last_positions,
                    &sc.cos_table,
                    &sc.sin_table,
                    rotary_half,
                    false,
                );
                cpu_gqa_attention_queries_f32(
                    pool,
                    &sc.q_sep[..b * qd],
                    0,
                    qd,
                    &sc.k_sep[..m * kvd],
                    0,
                    kvd,
                    &sc.v_sep[..m * kvd],
                    0,
                    kvd,
                    &sc.last_queries,
                    n_qh,
                    n_kvh,
                    hd,
                    scale,
                    &mut sc.work_b[..b * qd],
                );
            }
        }

        last_layer.o_proj.matmul_batch_pool(
            pool,
            &sc.work_b[..b * qd],
            b,
            &mut sc.proj_out[..b * h],
            None,
            Some(&mut sc.gemm),
        );
        cpu_add_rmsnorm_batch_f32(
            pool,
            &mut sc.hidden_last[..b * h],
            &sc.proj_out[..b * h],
            &last_layer.ffn_norm,
            h,
            b,
            eps,
            &mut sc.norm_last[..b * h],
        );

        match &last_layer.mlp_up {
            AuxMlpUpWeights::Fused(gu) => {
                let gu_buf = &mut sc.work_a[..b * 2 * inter];
                gu.matmul_batch_pool(
                    pool,
                    &sc.norm_last[..b * h],
                    b,
                    gu_buf,
                    None,
                    Some(&mut sc.gemm),
                );
                cpu_swiglu_gate_up_f32(pool, gu_buf, inter, b, &mut sc.work_b[..b * inter]);
            }
            AuxMlpUpWeights::Separate { gate, up } => {
                let (gate_buf, up_buf) = sc.work_a[..b * 2 * inter].split_at_mut(b * inter);
                gate.matmul_batch_pool(
                    pool,
                    &sc.norm_last[..b * h],
                    b,
                    gate_buf,
                    None,
                    Some(&mut sc.gemm),
                );
                up.matmul_batch_pool(
                    pool,
                    &sc.norm_last[..b * h],
                    b,
                    up_buf,
                    None,
                    Some(&mut sc.gemm),
                );
                cpu_swiglu_separate_f32(pool, gate_buf, up_buf, &mut sc.work_b[..b * inter]);
            }
        }

        last_layer.down_proj.matmul_batch_pool(
            pool,
            &sc.work_b[..b * inter],
            b,
            &mut sc.proj_out[..b * h],
            None,
            Some(&mut sc.gemm),
        );
        cpu_add_rmsnorm_batch_f32(
            pool,
            &mut sc.hidden_last[..b * h],
            &sc.proj_out[..b * h],
            &self.output_norm,
            h,
            b,
            eps,
            out_batch,
        );
    }

    fn forward_batch_last_hidden_normed(
        &self,
        sequences: &[Vec<u32>],
    ) -> Result<Vec<f32>, ModelError> {
        if sequences.is_empty() {
            return Ok(Vec::new());
        }
        if sequences.iter().any(Vec::is_empty) {
            return Err(ModelError::InvalidConfig(
                "empty token sequence in CPU aux forward".into(),
            ));
        }
        let max_ctx = self.config.max_context_len.max(1);
        let clamped: Vec<&[u32]> = sequences
            .iter()
            .map(|s| &s[..s.len().min(max_ctx)])
            .collect();
        let h = self.config.hidden_size;
        let max_single = clamped.iter().map(|s| s.len()).max().unwrap_or(1);
        let token_cap = MAX_CPU_AUX_BATCH_TOKENS.max(max_single);
        let chunks = partition_cpu_microbatches(&clamped, token_cap, self.config.causal);

        let mut out = vec![0.0f32; sequences.len() * h];
        let mut local_scratch;
        let mut guard = self.scratch.try_lock();
        let sc: &mut CpuAuxScratch = match guard {
            Ok(ref mut g) => g,
            Err(_) => {
                local_scratch = CpuAuxScratch::default();
                &mut local_scratch
            }
        };

        let mut out_idx = 0usize;
        for chunk in &chunks {
            let n = chunk.len();
            self.run_microbatch_into(chunk, sc, &mut out[out_idx * h..(out_idx + n) * h]);
            out_idx += n;
        }
        Ok(out)
    }

    fn score_rerank_batches(&self, sequences: &[Vec<u32>]) -> Result<Vec<f32>, ModelError> {
        if sequences.is_empty() {
            return Ok(Vec::new());
        }
        let cls = self
            .cls_output
            .as_ref()
            .ok_or_else(|| ModelError::InvalidConfig("reranker cls_output not loaded".into()))?;
        let flat_hidden = self.forward_batch_last_hidden_normed(sequences)?;
        let h = self.config.hidden_size;
        let mut scores = Vec::with_capacity(sequences.len());
        for s in 0..sequences.len() {
            let hidden = &flat_hidden[s * h..(s + 1) * h];
            let mut dot_yes = 0.0f64;
            let mut dot_no = 0.0f64;
            for i in 0..h {
                let x = hidden[i] as f64;
                dot_yes += x * (cls[i] as f64);
                dot_no += x * (cls[h + i] as f64);
            }
            let diff = dot_yes - dot_no;
            let score = if diff >= 0.0 {
                (1.0 / (1.0 + (-diff).exp())) as f32
            } else {
                let e = diff.exp();
                (e / (1.0 + e)) as f32
            };
            scores.push(score);
        }
        Ok(scores)
    }
}

pub struct CpuEmbedderModel {
    backbone: CpuAuxBackbone,
}

impl CpuEmbedderModel {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, ModelError> {
        let (backbone, _) = CpuAuxBackbone::load(path.as_ref(), false)?;
        Ok(Self { backbone })
    }

    pub fn open(path: impl AsRef<Path>) -> Result<Self, ModelError> {
        Self::load(path)
    }

    pub fn config(&self) -> &AuxQwen3Config {
        &self.backbone.config
    }

    pub fn tokenizer(&self) -> &GgufBpeTokenizer {
        &self.backbone.tokenizer
    }

    pub fn num_threads(&self) -> usize {
        self.backbone.pool.num_threads()
    }

    pub fn host_ram_used_bytes(&self) -> usize {
        self.backbone.weights_bytes
    }

    pub fn tokenize_texts<S: AsRef<str> + Sync>(
        &self,
        texts: &[S],
    ) -> Result<Vec<Vec<u32>>, ModelError> {
        let max_ctx = self.backbone.config.max_context_len.max(1);
        if texts.len() >= 4 && self.backbone.pool.num_threads() > 1 {
            let results = self.backbone.pool.parallel_map(texts.len(), |i| {
                self.backbone
                    .tokenizer
                    .tokenize_for_embed(texts[i].as_ref(), max_ctx)
            });
            let mut seqs = Vec::with_capacity(results.len());
            for r in results {
                seqs.push(r?);
            }
            return Ok(seqs);
        }
        let mut seqs = Vec::with_capacity(texts.len());
        for text in texts {
            let ids = self
                .backbone
                .tokenizer
                .tokenize_for_embed(text.as_ref(), max_ctx)?;
            seqs.push(ids);
        }
        Ok(seqs)
    }

    pub fn embed_token_batches(
        &self,
        sequences: &[Vec<u32>],
        normalize: bool,
    ) -> Result<EmbedBatchResult, ModelError> {
        let t0 = Instant::now();
        let total_tokens: usize = sequences.iter().map(Vec::len).sum();
        let t_comp = Instant::now();
        let flat = self.backbone.forward_batch_last_hidden_normed(sequences)?;
        let h = self.backbone.config.hidden_size;
        let mut embeddings = Vec::with_capacity(sequences.len());
        for chunk in flat.chunks_exact(h) {
            let mut v = chunk.to_vec();
            if normalize {
                l2_normalize_f32(&mut v);
            }
            embeddings.push(v);
        }
        let compute_ms = t_comp.elapsed().as_secs_f64() * 1000.0;
        Ok(EmbedBatchResult {
            embeddings,
            total_tokens,
            borrow_ms: 0.0,
            h2d_compute_ms: compute_ms,
            total_ms: t0.elapsed().as_secs_f64() * 1000.0,
            borrowed_bytes: 0,
        })
    }

    pub fn embed_texts(&self, texts: &[String]) -> Result<EmbedBatchResult, ModelError> {
        let seqs = self.tokenize_texts(texts)?;
        self.embed_token_batches(&seqs, true)
    }

    pub fn embed_strs(&self, texts: &[&str]) -> Result<EmbedBatchResult, ModelError> {
        let seqs = self.tokenize_texts(texts)?;
        self.embed_token_batches(&seqs, true)
    }
}

pub struct CpuRerankerModel {
    backbone: CpuAuxBackbone,
    rerank_template: String,
}

impl CpuRerankerModel {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, ModelError> {
        let (backbone, gguf) = CpuAuxBackbone::load(path.as_ref(), true)?;
        let rerank_template = gguf
            .meta_str("tokenizer.chat_template.rerank")
            .unwrap_or(DEFAULT_QWEN3_RERANK_TEMPLATE)
            .to_string();
        Ok(Self {
            backbone,
            rerank_template,
        })
    }

    pub fn open(path: impl AsRef<Path>) -> Result<Self, ModelError> {
        Self::load(path)
    }

    pub fn config(&self) -> &AuxQwen3Config {
        &self.backbone.config
    }

    pub fn tokenizer(&self) -> &GgufBpeTokenizer {
        &self.backbone.tokenizer
    }

    pub fn rerank_template(&self) -> &str {
        &self.rerank_template
    }

    pub fn num_threads(&self) -> usize {
        self.backbone.pool.num_threads()
    }

    pub fn host_ram_used_bytes(&self) -> usize {
        self.backbone.weights_bytes
    }

    pub fn format_pair(&self, query: &str, document: &str) -> String {
        format_rerank_template(&self.rerank_template, query, document)
    }

    pub fn tokenize_pairs<S: AsRef<str> + Sync>(
        &self,
        query: &str,
        documents: &[S],
    ) -> Result<Vec<Vec<u32>>, ModelError> {
        let max_ctx = self.backbone.config.max_context_len.max(1);
        if documents.len() >= 4 && self.backbone.pool.num_threads() > 1 {
            let results = self.backbone.pool.parallel_map(documents.len(), |i| {
                tokenize_rerank_pair(
                    &self.backbone.tokenizer,
                    &self.rerank_template,
                    query,
                    documents[i].as_ref(),
                    max_ctx,
                )
            });
            let mut seqs = Vec::with_capacity(results.len());
            for r in results {
                seqs.push(r?);
            }
            return Ok(seqs);
        }
        let mut seqs = Vec::with_capacity(documents.len());
        for doc in documents {
            let ids = tokenize_rerank_pair(
                &self.backbone.tokenizer,
                &self.rerank_template,
                query,
                doc.as_ref(),
                max_ctx,
            )?;
            seqs.push(ids);
        }
        Ok(seqs)
    }

    pub fn score_token_batches(&self, sequences: &[Vec<u32>]) -> Result<Vec<f32>, ModelError> {
        self.backbone.score_rerank_batches(sequences)
    }

    pub fn rerank(
        &self,
        query: &str,
        documents: &[String],
        top_n: Option<usize>,
    ) -> Result<RerankBatchResult, ModelError> {
        self.rerank_generic(query, documents, top_n)
    }

    pub fn rerank_strs(
        &self,
        query: &str,
        documents: &[&str],
        top_n: Option<usize>,
    ) -> Result<RerankBatchResult, ModelError> {
        self.rerank_generic(query, documents, top_n)
    }

    fn rerank_generic<S: AsRef<str> + Sync>(
        &self,
        query: &str,
        documents: &[S],
        top_n: Option<usize>,
    ) -> Result<RerankBatchResult, ModelError> {
        let t0 = Instant::now();
        if documents.is_empty() {
            return Ok(RerankBatchResult {
                results: Vec::new(),
                total_tokens: 0,
                borrow_ms: 0.0,
                h2d_compute_ms: 0.0,
                total_ms: 0.0,
                borrowed_bytes: 0,
            });
        }
        let seqs = self.tokenize_pairs(query, documents)?;
        let total_tokens: usize = seqs.iter().map(Vec::len).sum();
        let t_comp = Instant::now();
        let scores = self.score_token_batches(&seqs)?;
        let compute_ms = t_comp.elapsed().as_secs_f64() * 1000.0;
        let results = sort_and_truncate_scores(scores, top_n);
        Ok(RerankBatchResult {
            results,
            total_tokens,
            borrow_ms: 0.0,
            h2d_compute_ms: compute_ms,
            total_ms: t0.elapsed().as_secs_f64() * 1000.0,
            borrowed_bytes: 0,
        })
    }
}
