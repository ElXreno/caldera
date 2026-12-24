use crate::ModelError;
use crate::embedder::{AuxQwen3Config, AuxQwen3HostWeights, CpuAuxQwen3Ref, GgufBpeTokenizer};
use caldera_cuda::{CudaError, CudaRuntime, NvrtcGemmBackend, TwoSidedSuperblockArena};
use caldera_kv::ExpertCacheBank;
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::time::Instant;

const DEFAULT_QWEN3_RERANK_TEMPLATE: &str = "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n<Instruct>: Given a web search query, retrieve relevant passages that answer the query\n<Query>: {query}\n<Document>: {document}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

pub fn format_rerank_template(template: &str, query: &str, document: &str) -> String {
    let mut out = String::with_capacity(template.len() + query.len() + document.len());
    let mut pos = 0usize;
    let bytes = template.as_bytes();
    while pos < bytes.len() {
        let rest = &template[pos..];
        if rest.starts_with("{query}") {
            out.push_str(query);
            pos += 7;
        } else if rest.starts_with("{document}") {
            out.push_str(document);
            pos += 10;
        } else {
            let ch = rest.chars().next().unwrap();
            out.push(ch);
            pos += ch.len_utf8();
        }
    }
    out
}

fn sort_and_truncate_scores(scores: Vec<f32>, top_n: Option<usize>) -> Vec<RerankScore> {
    let mut results: Vec<RerankScore> = scores
        .into_iter()
        .enumerate()
        .map(|(index, relevance_score)| RerankScore {
            index,
            relevance_score,
        })
        .collect();
    results.sort_by(|a, b| {
        b.relevance_score
            .total_cmp(&a.relevance_score)
            .then_with(|| a.index.cmp(&b.index))
    });
    if let Some(n) = top_n
        && n < results.len()
    {
        results.truncate(n);
    }
    results
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RerankScore {
    pub index: usize,
    pub relevance_score: f32,
}

#[derive(Debug, Clone)]
pub struct RerankBatchResult {
    pub results: Vec<RerankScore>,
    pub total_tokens: usize,
    pub borrow_ms: f64,
    pub h2d_compute_ms: f64,
    pub total_ms: f64,
    pub borrowed_bytes: usize,
}

pub struct RerankerModel<'a> {
    backbone: AuxQwen3HostWeights<'a>,
    rerank_template: String,
}

impl<'a> RerankerModel<'a> {
    pub fn open(
        rt: &'a CudaRuntime,
        gemm: &'a NvrtcGemmBackend<'a>,
        gguf_path: impl AsRef<Path>,
    ) -> Result<Self, ModelError> {
        let (backbone, gguf) = AuxQwen3HostWeights::load_gguf(rt, gemm, gguf_path.as_ref(), true)?;
        let rerank_template = gguf
            .meta_str("tokenizer.chat_template.rerank")
            .unwrap_or(DEFAULT_QWEN3_RERANK_TEMPLATE)
            .to_string();
        Ok(Self {
            backbone,
            rerank_template,
        })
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

    pub fn pinned_host_bytes(&self) -> usize {
        self.backbone.pinned_host_bytes
    }

    pub fn verify_zero_local_spills(&self) -> Result<Vec<(&'static str, i32)>, CudaError> {
        self.backbone.kernels.verify_zero_local_spills()
    }

    pub fn format_pair(&self, query: &str, document: &str) -> String {
        format_rerank_template(&self.rerank_template, query, document)
    }

    pub fn tokenize_pairs(
        &self,
        query: &str,
        documents: &[&str],
    ) -> Result<Vec<Vec<u32>>, ModelError> {
        let max_ctx = self.backbone.config.max_context_len.max(1);
        let mut seqs = Vec::with_capacity(documents.len());
        for &doc in documents {
            let prompt = self.format_pair(query, doc);
            let mut ids = self.backbone.tokenizer.encode(&prompt, true);
            if ids.is_empty() {
                return Err(ModelError::InvalidConfig(
                    "rerank prompt tokenized to 0 tokens".into(),
                ));
            }
            if ids.len() > max_ctx {
                ids.truncate(max_ctx);
            }
            seqs.push(ids);
        }
        Ok(seqs)
    }

    pub fn score_token_batches(
        &self,
        sequences: &[Vec<u32>],
    ) -> Result<(Vec<f32>, f64, f64, usize), ModelError> {
        self.backbone.run_batched_standalone(sequences, true, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn score_token_batches_with_arena(
        &self,
        sequences: &[Vec<u32>],
        arena: &mut TwoSidedSuperblockArena,
        expert_cache: &mut ExpertCacheBank,
        max_shrink_sbs: usize,
        allow_relend: bool,
        slot_weights: &[u32],
    ) -> Result<(Vec<f32>, f64, f64, usize), ModelError> {
        let (scores, borrow_ms, comp_ms, bytes, _) = self.backbone.run_batched_with_arena(
            sequences,
            true,
            false,
            arena,
            expert_cache,
            max_shrink_sbs,
            allow_relend,
            slot_weights,
        )?;
        Ok((scores, borrow_ms, comp_ms, bytes))
    }

    pub fn rerank(
        &self,
        query: &str,
        documents: &[&str],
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
        let (scores, borrow_ms, h2d_compute_ms, borrowed_bytes) =
            self.score_token_batches(&seqs)?;
        let results = sort_and_truncate_scores(scores, top_n);
        Ok(RerankBatchResult {
            results,
            total_tokens,
            borrow_ms,
            h2d_compute_ms,
            total_ms: t0.elapsed().as_secs_f64() * 1000.0,
            borrowed_bytes,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rerank_with_arena(
        &self,
        query: &str,
        documents: &[&str],
        top_n: Option<usize>,
        arena: &mut TwoSidedSuperblockArena,
        expert_cache: &mut ExpertCacheBank,
        max_shrink_sbs: usize,
        allow_relend: bool,
        slot_weights: &[u32],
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
        let (scores, borrow_ms, h2d_compute_ms, borrowed_bytes) = self
            .score_token_batches_with_arena(
                &seqs,
                arena,
                expert_cache,
                max_shrink_sbs,
                allow_relend,
                slot_weights,
            )?;
        let results = sort_and_truncate_scores(scores, top_n);
        Ok(RerankBatchResult {
            results,
            total_tokens,
            borrow_ms,
            h2d_compute_ms,
            total_ms: t0.elapsed().as_secs_f64() * 1000.0,
            borrowed_bytes,
        })
    }
}

pub struct CpuRerankerRef {
    inner: CpuAuxQwen3Ref,
    rerank_template: String,
}

impl CpuRerankerRef {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, ModelError> {
        let (inner, gguf) = CpuAuxQwen3Ref::open(path.as_ref(), true)?;
        let rerank_template = gguf
            .meta_str("tokenizer.chat_template.rerank")
            .unwrap_or(DEFAULT_QWEN3_RERANK_TEMPLATE)
            .to_string();
        Ok(Self {
            inner,
            rerank_template,
        })
    }

    pub fn tokenizer(&self) -> &GgufBpeTokenizer {
        &self.inner.tokenizer
    }

    pub fn format_pair(&self, query: &str, document: &str) -> String {
        format_rerank_template(&self.rerank_template, query, document)
    }

    pub fn score_tokens(&self, tokens: &[u32]) -> f32 {
        let hidden = self.inner.forward_last_hidden_normed(tokens);
        let h = self.inner.config.hidden_size;
        let cls = self.inner.cls_output.as_ref().unwrap();
        let mut dot_yes = 0.0f64;
        let mut dot_no = 0.0f64;
        for i in 0..h {
            let x = hidden[i] as f64;
            dot_yes += x * (cls[i] as f64);
            dot_no += x * (cls[h + i] as f64);
        }
        let diff = dot_yes - dot_no;
        if diff >= 0.0 {
            (1.0 / (1.0 + (-diff).exp())) as f32
        } else {
            let e = diff.exp();
            (e / (1.0 + e)) as f32
        }
    }

    pub fn score_pairs(&self, query: &str, documents: &[&str]) -> Vec<f32> {
        let max_ctx = self.inner.config.max_context_len.max(1);
        documents
            .iter()
            .map(|doc| {
                let prompt = self.format_pair(query, doc);
                let mut ids = self.inner.tokenizer.encode(&prompt, true);
                if ids.len() > max_ctx {
                    ids.truncate(max_ctx);
                }
                self.score_tokens(&ids)
            })
            .collect()
    }

    pub fn rerank(
        &self,
        query: &str,
        documents: &[&str],
        top_n: Option<usize>,
    ) -> Vec<RerankScore> {
        let scores = self.score_pairs(query, documents);
        sort_and_truncate_scores(scores, top_n)
    }
}
