use crate::ModelError;
use crate::embedder::{
    AuxQwen3Config, CpuAuxQwen3Ref, EmbedderModel, GgufBpeTokenizer, NvrtcGemmRef,
};
use caldera_cuda::{
    CudaError, CudaRuntime, CudaRuntimeRef, NvrtcGemmBackend, TwoSidedSuperblockArena, VramBroker,
};
use caldera_kv::ExpertCacheBank;
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

pub(crate) const DEFAULT_QWEN3_RERANK_TEMPLATE: &str = "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n<Instruct>: Given a web search query, retrieve relevant passages that answer the query\n<Query>: {query}\n<Document>: {document}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

#[derive(Clone, Copy)]
enum RerankTemplateSeg<'a> {
    Literal(&'a str),
    Query,
    Document,
}

fn parse_rerank_template(template: &str) -> Vec<RerankTemplateSeg<'_>> {
    let mut segs = Vec::new();
    let mut pos = 0usize;
    let mut lit_start = 0usize;
    while pos < template.len() {
        let rest = &template[pos..];
        if rest.starts_with("{query}") {
            if lit_start < pos {
                segs.push(RerankTemplateSeg::Literal(&template[lit_start..pos]));
            }
            segs.push(RerankTemplateSeg::Query);
            pos += 7;
            lit_start = pos;
        } else if rest.starts_with("{document}") {
            if lit_start < pos {
                segs.push(RerankTemplateSeg::Literal(&template[lit_start..pos]));
            }
            segs.push(RerankTemplateSeg::Document);
            pos += 10;
            lit_start = pos;
        } else {
            let ch = rest.chars().next().expect("pos < template.len()");
            pos += ch.len_utf8();
        }
    }
    if lit_start < template.len() {
        segs.push(RerankTemplateSeg::Literal(&template[lit_start..]));
    }
    segs
}

fn ends_with_qwen2_punct(s: &str) -> bool {
    s.chars()
        .next_back()
        .is_some_and(|c| !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric())
}

fn leading_newline_bytes(s: &str) -> usize {
    let mut n = 0usize;
    for ch in s.chars() {
        if ch == '\n' || ch == '\r' {
            n += ch.len_utf8();
        } else {
            break;
        }
    }
    n
}

pub(crate) fn tokenize_rerank_pair(
    tokenizer: &GgufBpeTokenizer,
    template: &str,
    query: &str,
    document: &str,
    max_ctx: usize,
) -> Result<Vec<u32>, ModelError> {
    let max_ctx = max_ctx.max(1);
    let raw_segs = parse_rerank_template(template);
    enum PreparedSeg<'a> {
        Literal(&'a str),
        Query { lead_space: bool },
        Document { lead_space: bool },
    }
    let mut prepped = Vec::with_capacity(raw_segs.len());
    let mut i = 0usize;
    while i < raw_segs.len() {
        match raw_segs[i] {
            RerankTemplateSeg::Literal(mut lit) => {
                let mut transfer_space = false;
                if lit.ends_with(' ')
                    && lit.len() >= 2
                    && !lit[..lit.len() - 1]
                        .chars()
                        .next_back()
                        .is_none_or(char::is_whitespace)
                    && let Some(next_seg) = raw_segs.get(i + 1)
                {
                    match next_seg {
                        RerankTemplateSeg::Query if !query.is_empty() => {
                            transfer_space = true;
                        }
                        RerankTemplateSeg::Document if !document.is_empty() => {
                            transfer_space = true;
                        }
                        _ => {}
                    }
                }
                if transfer_space {
                    lit = &lit[..lit.len() - 1];
                }
                if !lit.is_empty() {
                    prepped.push(PreparedSeg::Literal(lit));
                }
                if transfer_space {
                    match raw_segs[i + 1] {
                        RerankTemplateSeg::Query => {
                            prepped.push(PreparedSeg::Query { lead_space: true });
                        }
                        RerankTemplateSeg::Document => {
                            prepped.push(PreparedSeg::Document { lead_space: true });
                        }
                        RerankTemplateSeg::Literal(_) => unreachable!(),
                    }
                    i += 2;
                    continue;
                }
            }
            RerankTemplateSeg::Query => {
                prepped.push(PreparedSeg::Query { lead_space: false });
            }
            RerankTemplateSeg::Document => {
                prepped.push(PreparedSeg::Document { lead_space: false });
            }
        }
        i += 1;
    }

    let bos = tokenizer.active_bos();
    let eos = tokenizer.active_eos();
    let mut fixed_len = usize::from(bos.is_some()) + usize::from(eos.is_some());
    enum EncodedSlot<'a> {
        Literal(&'a str, Vec<u32>),
        Query(usize),
        Document(usize),
    }
    let mut slots = Vec::with_capacity(prepped.len());
    let mut q_leads = Vec::new();
    let mut d_leads = Vec::new();
    for seg in prepped {
        match seg {
            PreparedSeg::Literal(lit) => {
                let ids = tokenizer.encode_segment_checked(lit, true, None)?;
                fixed_len += ids.len();
                slots.push(EncodedSlot::Literal(lit, ids));
            }
            PreparedSeg::Query { lead_space } => {
                let idx = q_leads.len();
                q_leads.push(lead_space);
                slots.push(EncodedSlot::Query(idx));
            }
            PreparedSeg::Document { lead_space } => {
                let idx = d_leads.len();
                d_leads.push(lead_space);
                slots.push(EncodedSlot::Document(idx));
            }
        }
    }

    if max_ctx <= fixed_len && (!q_leads.is_empty() || !d_leads.is_empty()) {
        return Err(ModelError::InvalidConfig(format!(
            "max_context_len {max_ctx} too small to preserve rerank template prefix/suffix ({fixed_len} tokens)"
        )));
    }
    let var_budget = max_ctx.saturating_sub(fixed_len);
    let encode_user_field = |text: &str,
                             lead_space: bool,
                             trail_nl: &str,
                             budget: usize|
     -> Result<Vec<u32>, ModelError> {
        if text.is_empty() || budget == 0 {
            return Ok(Vec::new());
        }
        let capped = tokenizer.cap_text_for_budget(text, budget);
        if lead_space || !trail_nl.is_empty() {
            let mut buf = String::with_capacity(1 + capped.len() + trail_nl.len());
            if lead_space {
                buf.push(' ');
            }
            buf.push_str(capped);
            buf.push_str(trail_nl);
            tokenizer.encode_segment_checked(&buf, false, Some(budget))
        } else {
            tokenizer.encode_segment_checked(capped, false, Some(budget))
        }
    };

    let probe_budget = var_budget.saturating_add(1);
    let mut q_vecs = Vec::with_capacity(q_leads.len());
    for &ls in &q_leads {
        q_vecs.push(encode_user_field(query, ls, "", probe_budget)?);
    }
    let mut d_vecs = Vec::with_capacity(d_leads.len());
    for &ls in &d_leads {
        d_vecs.push(encode_user_field(document, ls, "", probe_budget)?);
    }

    let q_total: usize = q_vecs.iter().map(Vec::len).sum();
    let d_total: usize = d_vecs.iter().map(Vec::len).sum();
    if q_total + d_total <= var_budget {
        for s_idx in 0..slots.len().saturating_sub(1) {
            let (is_q, field_idx, field_str, lead_space) = match slots[s_idx] {
                EncodedSlot::Query(idx) if ends_with_qwen2_punct(query) => {
                    (true, idx, query, q_leads[idx])
                }
                EncodedSlot::Document(idx) if ends_with_qwen2_punct(document) => {
                    (false, idx, document, d_leads[idx])
                }
                _ => continue,
            };
            let nl_len = match &slots[s_idx + 1] {
                EncodedSlot::Literal(lit, _) => leading_newline_bytes(lit),
                _ => 0,
            };
            if nl_len > 0
                && let EncodedSlot::Literal(lit, lit_ids) = &mut slots[s_idx + 1]
            {
                let nl_slice = &lit[..nl_len];
                let rem_lit = &lit[nl_len..];
                let new_lit_ids = tokenizer.encode_segment_checked(rem_lit, true, None)?;
                let new_field_ids =
                    encode_user_field(field_str, lead_space, nl_slice, var_budget + lit_ids.len())?;
                *lit = rem_lit;
                *lit_ids = new_lit_ids;
                if is_q {
                    q_vecs[field_idx] = new_field_ids;
                } else {
                    d_vecs[field_idx] = new_field_ids;
                }
            }
        }
    } else {
        let q_keep = if d_total == 0 {
            var_budget
        } else if q_total <= var_budget.saturating_sub(d_total.min(var_budget / 2).max(1)) {
            q_total
        } else {
            var_budget.saturating_sub(d_total.min(var_budget / 2).max(1))
        };
        let mut rem_q = q_keep;
        for qv in &mut q_vecs {
            let take = qv.len().min(rem_q);
            qv.truncate(take);
            rem_q -= take;
        }
        let actual_q: usize = q_vecs.iter().map(Vec::len).sum();
        let mut rem_d = var_budget.saturating_sub(actual_q);
        for dv in &mut d_vecs {
            let take = dv.len().min(rem_d);
            dv.truncate(take);
            rem_d -= take;
        }
    }

    let mut out = Vec::with_capacity(max_ctx.min(fixed_len + q_total + d_total));
    if let Some(b) = bos {
        out.push(b);
    }
    for slot in slots {
        match slot {
            EncodedSlot::Literal(_, ids) => out.extend_from_slice(&ids),
            EncodedSlot::Query(idx) => out.extend_from_slice(&q_vecs[idx]),
            EncodedSlot::Document(idx) => out.extend_from_slice(&d_vecs[idx]),
        }
    }
    if let Some(e) = eos {
        out.push(e);
    }
    if out.len() > max_ctx {
        out.truncate(max_ctx);
    }
    if out.is_empty() {
        return Err(ModelError::InvalidConfig(
            "rerank prompt tokenized to 0 tokens".into(),
        ));
    }
    Ok(out)
}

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
            let ch = rest.chars().next().expect("pos < template.len()");
            out.push(ch);
            pos += ch.len_utf8();
        }
    }
    out
}

pub(crate) fn sort_and_truncate_scores(scores: Vec<f32>, top_n: Option<usize>) -> Vec<RerankScore> {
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

pub struct RerankerModel {
    rt: Arc<CudaRuntime>,
    gemm: Arc<NvrtcGemmBackend>,
    embedder: EmbedderModel,
    rerank_template: String,
}

impl RerankerModel {
    pub fn open(
        rt: impl CudaRuntimeRef,
        gemm: impl NvrtcGemmRef,
        gguf_path: impl AsRef<Path>,
    ) -> Result<Self, ModelError> {
        let rt = rt.into_runtime_arc();
        let gemm = gemm.into_gemm_arc();
        let (embedder, gguf) = EmbedderModel::open_with_role(
            Arc::clone(&rt),
            Arc::clone(&gemm),
            gguf_path.as_ref(),
            true,
        )?;
        let rerank_template = gguf
            .meta_str("tokenizer.chat_template.rerank")
            .unwrap_or(DEFAULT_QWEN3_RERANK_TEMPLATE)
            .to_string();
        Ok(Self {
            rt,
            gemm,
            embedder,
            rerank_template,
        })
    }

    pub fn runtime(&self) -> &Arc<CudaRuntime> {
        &self.rt
    }

    pub fn gemm(&self) -> &Arc<NvrtcGemmBackend> {
        &self.gemm
    }

    pub fn embedder(&self) -> &EmbedderModel {
        &self.embedder
    }

    pub fn config(&self) -> &AuxQwen3Config {
        self.embedder.config()
    }

    pub fn tokenizer(&self) -> &GgufBpeTokenizer {
        self.embedder.tokenizer()
    }

    pub fn rerank_template(&self) -> &str {
        &self.rerank_template
    }

    pub fn pinned_host_bytes(&self) -> usize {
        self.embedder.pinned_host_bytes()
    }

    pub fn evict_vram_cache(&self) -> usize {
        self.embedder.evict_vram_cache()
    }

    pub fn set_vram_cache_suppressed(&self, suppressed: bool) {
        self.embedder.set_vram_cache_suppressed(suppressed);
    }

    pub fn is_vram_cached(&self) -> bool {
        self.embedder.is_vram_cached()
    }

    pub fn vram_cache_bytes(&self) -> usize {
        self.embedder.vram_cache_bytes()
    }

    pub fn layer_h2d_copy_count(&self) -> u64 {
        self.embedder.layer_h2d_copy_count()
    }

    pub fn verify_zero_local_spills(&self) -> Result<Vec<(&'static str, i32)>, CudaError> {
        self.embedder.verify_zero_local_spills()
    }

    pub fn format_pair(&self, query: &str, document: &str) -> String {
        format_rerank_template(&self.rerank_template, query, document)
    }

    pub fn tokenize_pairs(
        &self,
        query: &str,
        documents: &[&str],
    ) -> Result<Vec<Vec<u32>>, ModelError> {
        let max_ctx = self.embedder.config().max_context_len.max(1);
        let pool = caldera_cpu::CpuComputePool::global();
        if documents.len() >= 4 && pool.num_threads() > 1 {
            let results = pool.parallel_map(documents.len(), |i| {
                tokenize_rerank_pair(
                    self.embedder.tokenizer(),
                    &self.rerank_template,
                    query,
                    documents[i],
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
        for &doc in documents {
            let ids = tokenize_rerank_pair(
                self.embedder.tokenizer(),
                &self.rerank_template,
                query,
                doc,
                max_ctx,
            )?;
            seqs.push(ids);
        }
        Ok(seqs)
    }

    pub fn score_token_batches(
        &self,
        sequences: &[Vec<u32>],
    ) -> Result<(Vec<f32>, f64, f64, usize), ModelError> {
        self.embedder
            .backbone
            .run_batched_standalone(sequences, true, false)
    }

    pub fn score_token_batches_with_broker(
        &self,
        broker: &VramBroker,
        sequences: &[Vec<u32>],
    ) -> Result<(Vec<f32>, f64, f64, usize), ModelError> {
        self.embedder
            .backbone
            .run_batched_with_broker(broker, sequences, true, false)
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
        let (scores, borrow_ms, comp_ms, bytes, _) =
            self.embedder.backbone.run_batched_with_arena(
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

    pub fn rerank_with_broker(
        &self,
        broker: &VramBroker,
        query: &str,
        docs: &[&str],
        top_n: Option<usize>,
    ) -> Result<RerankBatchResult, ModelError> {
        let t0 = Instant::now();
        if docs.is_empty() {
            return Ok(RerankBatchResult {
                results: Vec::new(),
                total_tokens: 0,
                borrow_ms: 0.0,
                h2d_compute_ms: 0.0,
                total_ms: 0.0,
                borrowed_bytes: 0,
            });
        }
        let seqs = self.tokenize_pairs(query, docs)?;
        let total_tokens: usize = seqs.iter().map(Vec::len).sum();
        let (scores, borrow_ms, h2d_compute_ms, borrowed_bytes) =
            self.score_token_batches_with_broker(broker, &seqs)?;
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
        let cls = self
            .inner
            .cls_output
            .as_ref()
            .expect("reranker cls_output loaded");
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
                let ids = tokenize_rerank_pair(
                    &self.inner.tokenizer,
                    &self.rerank_template,
                    query,
                    doc,
                    max_ctx,
                )
                .unwrap_or_else(|_| {
                    let prompt = self.format_pair(query, doc);
                    let mut fallback = self.inner.tokenizer.encode(&prompt, true);
                    if fallback.len() > max_ctx {
                        fallback.truncate(max_ctx);
                    }
                    fallback
                });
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
