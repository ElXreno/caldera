use crate::ModelError;
use crate::cpu_backend::{
    CpuMatrix, dequantize_row_to_f32, read_gguf_vec_f32, rmsnorm_f32, rope_inplace_f32,
};
use crate::embedder::{AuxQwen3Config, EmbedBatchResult, GgufBpeTokenizer, l2_normalize_f32};
use crate::reranker::{
    DEFAULT_QWEN3_RERANK_TEMPLATE, RerankBatchResult, format_rerank_template,
    sort_and_truncate_scores, tokenize_rerank_pair,
};
use caldera_formats::GgufFile;
use caldera_hal::allowed_cpu_set;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::time::Instant;

struct CpuAuxLayer {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    q_proj: CpuMatrix,
    k_proj: CpuMatrix,
    v_proj: CpuMatrix,
    o_proj: CpuMatrix,
    gate_proj: CpuMatrix,
    up_proj: CpuMatrix,
    down_proj: CpuMatrix,
}

impl CpuAuxLayer {
    fn byte_len(&self) -> usize {
        self.attn_norm.len() * 4
            + self.ffn_norm.len() * 4
            + self.q_norm.as_ref().map_or(0, |v| v.len() * 4)
            + self.k_norm.as_ref().map_or(0, |v| v.len() * 4)
            + self.q_proj.byte_len()
            + self.k_proj.byte_len()
            + self.v_proj.byte_len()
            + self.o_proj.byte_len()
            + self.gate_proj.byte_len()
            + self.up_proj.byte_len()
            + self.down_proj.byte_len()
    }
}

struct CpuAuxBackbone {
    config: AuxQwen3Config,
    tokenizer: GgufBpeTokenizer,
    num_threads: usize,
    rope_inv_freq: Vec<f64>,
    token_embd: CpuMatrix,
    output_norm: Vec<f32>,
    cls_output: Option<Vec<f32>>,
    layers: Vec<CpuAuxLayer>,
    weights_bytes: usize,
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
            layers.push(CpuAuxLayer {
                attn_norm: read_gguf_vec_f32(&gguf, &format!("{lp}.attn_norm.weight"), h)?,
                ffn_norm: read_gguf_vec_f32(&gguf, &format!("{lp}.ffn_norm.weight"), h)?,
                q_norm,
                k_norm,
                q_proj: CpuMatrix::from_gguf(&gguf, &format!("{lp}.attn_q.weight"), qd, h)?,
                k_proj: CpuMatrix::from_gguf(&gguf, &format!("{lp}.attn_k.weight"), kvd, h)?,
                v_proj: CpuMatrix::from_gguf(&gguf, &format!("{lp}.attn_v.weight"), kvd, h)?,
                o_proj: CpuMatrix::from_gguf(&gguf, &format!("{lp}.attn_output.weight"), h, qd)?,
                gate_proj: CpuMatrix::from_gguf(&gguf, &format!("{lp}.ffn_gate.weight"), inter, h)?,
                up_proj: CpuMatrix::from_gguf(&gguf, &format!("{lp}.ffn_up.weight"), inter, h)?,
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
        let num_threads = allowed_cpu_set().len().max(1);

        Ok((
            Self {
                config,
                tokenizer,
                num_threads,
                rope_inv_freq,
                token_embd,
                output_norm,
                cls_output,
                layers,
                weights_bytes,
            },
            gguf,
        ))
    }

    fn forward_last_hidden_normed(&self, tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::InvalidConfig(
                "empty token sequence in CPU aux forward".into(),
            ));
        }
        let max_ctx = self.config.max_context_len.max(1);
        let tokens = &tokens[..tokens.len().min(max_ctx)];
        let seq_len = tokens.len();
        let h = self.config.hidden_size;
        let qd = self.config.q_dim();
        let kvd = self.config.kv_dim();
        let inter = self.config.intermediate_size;
        let hd = self.config.head_dim;
        let n_qh = self.config.num_q_heads;
        let n_kvh = self.config.num_kv_heads;
        let gqa = n_qh / n_kvh;
        let eps = self.config.rms_norm_eps;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let threads = self.num_threads;

        let mut hidden = vec![0.0f32; seq_len * h];
        for (t, &tok) in tokens.iter().enumerate() {
            if (tok as usize) < self.config.vocab_size {
                self.token_embd
                    .row_f32(tok as usize, &mut hidden[t * h..(t + 1) * h]);
            }
        }

        let mut norm_x = vec![0.0f32; seq_len * h];
        let mut q = vec![0.0f32; seq_len * qd];
        let mut k = vec![0.0f32; seq_len * kvd];
        let mut v = vec![0.0f32; seq_len * kvd];
        let mut attn_out = vec![0.0f32; seq_len * qd];
        let mut attn_proj = vec![0.0f32; seq_len * h];
        let mut gate = vec![0.0f32; seq_len * inter];
        let mut up = vec![0.0f32; seq_len * inter];
        let mut mlp_out = vec![0.0f32; seq_len * h];
        let mut tmp_hd = vec![0.0f32; hd];
        let mut scores = vec![0.0f32; seq_len];

        for layer in &self.layers {
            for t in 0..seq_len {
                rmsnorm_f32(
                    &hidden[t * h..(t + 1) * h],
                    &layer.attn_norm,
                    eps,
                    &mut norm_x[t * h..(t + 1) * h],
                );
            }

            layer.q_proj.matmul_batch(&norm_x, seq_len, &mut q, threads);
            layer.k_proj.matmul_batch(&norm_x, seq_len, &mut k, threads);
            layer.v_proj.matmul_batch(&norm_x, seq_len, &mut v, threads);

            if let (Some(qn), Some(kn)) = (&layer.q_norm, &layer.k_norm) {
                for t in 0..seq_len {
                    let qs = &mut q[t * qd..(t + 1) * qd];
                    for head in 0..n_qh {
                        let s = head * hd;
                        rmsnorm_f32(&qs[s..s + hd], qn, eps, &mut tmp_hd);
                        qs[s..s + hd].copy_from_slice(&tmp_hd);
                    }
                    let ks = &mut k[t * kvd..(t + 1) * kvd];
                    for head in 0..n_kvh {
                        let s = head * hd;
                        rmsnorm_f32(&ks[s..s + hd], kn, eps, &mut tmp_hd);
                        ks[s..s + hd].copy_from_slice(&tmp_hd);
                    }
                }
            }

            for t in 0..seq_len {
                rope_inplace_f32(
                    &mut q[t * qd..(t + 1) * qd],
                    n_qh,
                    hd,
                    t,
                    &self.rope_inv_freq,
                    false,
                );
                rope_inplace_f32(
                    &mut k[t * kvd..(t + 1) * kvd],
                    n_kvh,
                    hd,
                    t,
                    &self.rope_inv_freq,
                    false,
                );
            }

            for t in 0..seq_len {
                let kv_end = if self.config.causal { t + 1 } else { seq_len };
                let q_tok = &q[t * qd..(t + 1) * qd];
                let out_tok = &mut attn_out[t * qd..(t + 1) * qd];
                for qh in 0..n_qh {
                    let kvh = qh / gqa;
                    let q_sl = &q_tok[qh * hd..(qh + 1) * hd];
                    let kv_col = kvh * hd;
                    let mut max_s = f32::NEG_INFINITY;
                    for kv_t in 0..kv_end {
                        let k_sl = &k[kv_t * kvd + kv_col..kv_t * kvd + kv_col + hd];
                        let mut dot = 0.0f32;
                        for d in 0..hd {
                            dot += q_sl[d] * k_sl[d];
                        }
                        let s = dot * scale;
                        if s > max_s {
                            max_s = s;
                        }
                        scores[kv_t] = s;
                    }
                    let mut sum_p = 0.0f32;
                    for s in scores.iter_mut().take(kv_end) {
                        *s = (*s - max_s).exp();
                        sum_p += *s;
                    }
                    let inv_sum = if sum_p > 0.0 { 1.0f32 / sum_p } else { 0.0 };
                    let out_sl = &mut out_tok[qh * hd..(qh + 1) * hd];
                    out_sl.fill(0.0);
                    for (kv_t, &p) in scores.iter().enumerate().take(kv_end) {
                        let w = p * inv_sum;
                        let v_sl = &v[kv_t * kvd + kv_col..kv_t * kvd + kv_col + hd];
                        for d in 0..hd {
                            out_sl[d] += w * v_sl[d];
                        }
                    }
                }
            }

            layer
                .o_proj
                .matmul_batch(&attn_out, seq_len, &mut attn_proj, threads);
            for i in 0..seq_len * h {
                hidden[i] += attn_proj[i];
            }

            for t in 0..seq_len {
                rmsnorm_f32(
                    &hidden[t * h..(t + 1) * h],
                    &layer.ffn_norm,
                    eps,
                    &mut norm_x[t * h..(t + 1) * h],
                );
            }

            layer
                .gate_proj
                .matmul_batch(&norm_x, seq_len, &mut gate, threads);
            layer
                .up_proj
                .matmul_batch(&norm_x, seq_len, &mut up, threads);
            for i in 0..seq_len * inter {
                let g = gate[i];
                gate[i] = (g / (1.0f32 + (-g).exp())) * up[i];
            }
            layer
                .down_proj
                .matmul_batch(&gate, seq_len, &mut mlp_out, threads);
            for i in 0..seq_len * h {
                hidden[i] += mlp_out[i];
            }
        }

        let mut normed = vec![0.0f32; h];
        rmsnorm_f32(
            &hidden[(seq_len - 1) * h..seq_len * h],
            &self.output_norm,
            eps,
            &mut normed,
        );
        Ok(normed)
    }

    fn score_rerank_tokens(&self, tokens: &[u32]) -> Result<f32, ModelError> {
        let hidden = self.forward_last_hidden_normed(tokens)?;
        let h = self.config.hidden_size;
        let cls = self
            .cls_output
            .as_ref()
            .ok_or_else(|| ModelError::InvalidConfig("reranker cls_output not loaded".into()))?;
        let mut dot_yes = 0.0f64;
        let mut dot_no = 0.0f64;
        for i in 0..h {
            let x = hidden[i] as f64;
            dot_yes += x * (cls[i] as f64);
            dot_no += x * (cls[h + i] as f64);
        }
        let diff = dot_yes - dot_no;
        if diff >= 0.0 {
            Ok((1.0 / (1.0 + (-diff).exp())) as f32)
        } else {
            let e = diff.exp();
            Ok((e / (1.0 + e)) as f32)
        }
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
        self.backbone.num_threads
    }

    pub fn host_ram_used_bytes(&self) -> usize {
        self.backbone.weights_bytes
    }

    pub fn tokenize_texts<S: AsRef<str>>(&self, texts: &[S]) -> Result<Vec<Vec<u32>>, ModelError> {
        let mut seqs = Vec::with_capacity(texts.len());
        let max_ctx = self.backbone.config.max_context_len.max(1);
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
        let mut embeddings = Vec::with_capacity(sequences.len());
        let t_comp = Instant::now();
        for seq in sequences {
            let mut v = self.backbone.forward_last_hidden_normed(seq)?;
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
        self.backbone.num_threads
    }

    pub fn host_ram_used_bytes(&self) -> usize {
        self.backbone.weights_bytes
    }

    pub fn format_pair(&self, query: &str, document: &str) -> String {
        format_rerank_template(&self.rerank_template, query, document)
    }

    pub fn tokenize_pairs<S: AsRef<str>>(
        &self,
        query: &str,
        documents: &[S],
    ) -> Result<Vec<Vec<u32>>, ModelError> {
        let max_ctx = self.backbone.config.max_context_len.max(1);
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
        let mut scores = Vec::with_capacity(sequences.len());
        for seq in sequences {
            scores.push(self.backbone.score_rerank_tokens(seq)?);
        }
        Ok(scores)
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

    fn rerank_generic<S: AsRef<str>>(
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
