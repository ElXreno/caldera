use crate::{GoldenTrace, LayerTrace, OracleError, compare_tensors, logits_kl_divergence};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ParityThresholds {
    pub min_cos_sim: f64,
    pub max_abs_err: f64,
    pub max_rmse: f64,
    pub require_top1_match: bool,
    pub max_kl_divergence: f64,
    pub min_topk_overlap: f64,
}

impl ParityThresholds {
    pub fn bf16() -> Self {
        Self {
            min_cos_sim: 0.99995,
            max_abs_err: 1e-2,
            max_rmse: 2e-3,
            require_top1_match: true,
            max_kl_divergence: 1e-4,
            min_topk_overlap: 1.0,
        }
    }

    pub fn quantized() -> Self {
        Self {
            min_cos_sim: 0.999,
            max_abs_err: 5e-2,
            max_rmse: 1e-2,
            require_top1_match: true,
            max_kl_divergence: 1e-3,
            min_topk_overlap: 0.875,
        }
    }

    pub fn mistral5() -> Self {
        Self {
            min_cos_sim: 0.999,
            max_abs_err: 2.5,
            max_rmse: 0.25,
            require_top1_match: true,
            max_kl_divergence: 1e-3,
            min_topk_overlap: 0.875,
        }
    }

    pub fn strict() -> Self {
        Self {
            min_cos_sim: 0.999999,
            max_abs_err: 1e-4,
            max_rmse: 1e-4,
            require_top1_match: true,
            max_kl_divergence: 1e-6,
            min_topk_overlap: 1.0,
        }
    }
}

impl Default for ParityThresholds {
    fn default() -> Self {
        Self::bf16()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayerParityReport {
    pub layer_idx: u32,
    pub passed: bool,
    pub cos_sim: f64,
    pub max_abs_err: f64,
    pub rmse: f64,
    pub top1_match: bool,
    pub kl_divergence: Option<f64>,
    pub topk_overlap: Option<f64>,
    pub router_cos_sim: Option<f64>,
    pub failure_reasons: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LogitsParityReport {
    pub passed: bool,
    pub cos_sim: f64,
    pub max_abs_err: f64,
    pub rmse: f64,
    pub top1_match: bool,
    pub kl_divergence: f64,
    pub failure_reasons: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GoldenParityReport {
    pub model_id: String,
    pub passed: bool,
    pub thresholds: ParityThresholds,
    pub layers: Vec<LayerParityReport>,
    pub final_logits: Option<LogitsParityReport>,
    pub failed_layers: Vec<u32>,
    pub failure_reasons: Vec<String>,
}

impl GoldenParityReport {
    pub fn to_json(&self) -> Result<String, OracleError> {
        Ok(serde_json::to_string(self)?)
    }

    pub fn to_json_pretty(&self) -> Result<String, OracleError> {
        Ok(serde_json::to_string_pretty(self)?)
    }
}

pub fn topk_overlap(reference: &[u32], candidate: &[u32]) -> f64 {
    let denom = reference.len().max(candidate.len());
    if denom == 0 {
        return 1.0;
    }
    let mut counts: HashMap<u32, usize> = HashMap::with_capacity(reference.len());
    for &id in reference {
        *counts.entry(id).or_insert(0) += 1;
    }
    let mut matches = 0usize;
    for &id in candidate {
        if let Some(c) = counts.get_mut(&id)
            && *c > 0
        {
            *c -= 1;
            matches += 1;
        }
    }
    matches as f64 / denom as f64
}

fn sanitize_f64(v: f64) -> f64 {
    if !v.is_finite() || v == 0.0 { 0.0 } else { v }
}

fn verify_layer(
    reference: &LayerTrace,
    candidate: &LayerTrace,
    thresholds: &ParityThresholds,
) -> LayerParityReport {
    let mut failure_reasons = Vec::new();
    if reference.layer_idx != candidate.layer_idx {
        failure_reasons.push(format!(
            "layer index mismatch: ref={} cand={}",
            reference.layer_idx, candidate.layer_idx
        ));
    }

    let (cos_sim, max_abs_err, rmse, top1_match) =
        if reference.hidden_state.len() != candidate.hidden_state.len() {
            failure_reasons.push(format!(
                "hidden_state length mismatch: ref={} cand={}",
                reference.hidden_state.len(),
                candidate.hidden_state.len()
            ));
            (0.0, f64::MAX, f64::MAX, false)
        } else if reference.hidden_state.iter().any(|v| !v.is_finite())
            || candidate.hidden_state.iter().any(|v| !v.is_finite())
        {
            failure_reasons.push("non-finite value in hidden_state".to_string());
            (0.0, f64::MAX, f64::MAX, false)
        } else {
            let m = compare_tensors(&reference.hidden_state, &candidate.hidden_state);
            if !m.cosine_similarity.is_finite() || m.cosine_similarity < thresholds.min_cos_sim {
                failure_reasons.push(format!(
                    "hidden cos_sim {:.6} < {:.6}",
                    m.cosine_similarity, thresholds.min_cos_sim
                ));
            }
            if !m.max_abs_err.is_finite() || m.max_abs_err > thresholds.max_abs_err {
                failure_reasons.push(format!(
                    "hidden max_abs_err {:.6e} > {:.6e}",
                    m.max_abs_err, thresholds.max_abs_err
                ));
            }
            if !m.rmse.is_finite() || m.rmse > thresholds.max_rmse {
                failure_reasons.push(format!(
                    "hidden rmse {:.6e} > {:.6e}",
                    m.rmse, thresholds.max_rmse
                ));
            }
            (
                sanitize_f64(m.cosine_similarity),
                sanitize_f64(m.max_abs_err),
                sanitize_f64(m.rmse),
                m.top1_match,
            )
        };

    let (kl_divergence, router_cos_sim) = match (&reference.router_logits, &candidate.router_logits)
    {
        (Some(r_rl), Some(c_rl)) => {
            if r_rl.len() != c_rl.len() {
                failure_reasons.push(format!(
                    "router_logits length mismatch: ref={} cand={}",
                    r_rl.len(),
                    c_rl.len()
                ));
                (None, None)
            } else if r_rl.is_empty() {
                (Some(0.0), Some(1.0))
            } else if r_rl.iter().any(|v| !v.is_finite()) || c_rl.iter().any(|v| !v.is_finite()) {
                failure_reasons.push("non-finite value in router_logits".to_string());
                (None, None)
            } else {
                let kl = logits_kl_divergence(r_rl, c_rl);
                let rm = compare_tensors(r_rl, c_rl);
                if !kl.is_finite() || kl > thresholds.max_kl_divergence {
                    failure_reasons.push(format!(
                        "router kl_divergence {:.6e} > {:.6e}",
                        kl, thresholds.max_kl_divergence
                    ));
                }
                (
                    Some(sanitize_f64(kl)),
                    Some(sanitize_f64(rm.cosine_similarity)),
                )
            }
        }
        (None, None) => (None, None),
        _ => {
            failure_reasons.push("router_logits presence mismatch".to_string());
            (None, None)
        }
    };

    let topk_overlap_val = match (&reference.topk_ids, &candidate.topk_ids) {
        (Some(r_tk), Some(c_tk)) => {
            let ov = topk_overlap(r_tk, c_tk);
            if ov < thresholds.min_topk_overlap {
                failure_reasons.push(format!(
                    "topk_overlap {:.4} < {:.4}",
                    ov, thresholds.min_topk_overlap
                ));
            }
            Some(sanitize_f64(ov))
        }
        (None, None) => None,
        _ => {
            failure_reasons.push("topk_ids presence mismatch".to_string());
            None
        }
    };

    LayerParityReport {
        layer_idx: reference.layer_idx,
        passed: failure_reasons.is_empty(),
        cos_sim,
        max_abs_err,
        rmse,
        top1_match,
        kl_divergence,
        topk_overlap: topk_overlap_val,
        router_cos_sim,
        failure_reasons,
    }
}

pub fn verify_golden_trace(
    reference: &GoldenTrace,
    candidate: &GoldenTrace,
    thresholds: &ParityThresholds,
) -> GoldenParityReport {
    let mut failure_reasons = Vec::new();
    if reference.layers.len() != candidate.layers.len() {
        failure_reasons.push(format!(
            "layer count mismatch: ref={} cand={}",
            reference.layers.len(),
            candidate.layers.len()
        ));
    }

    let mut layers = Vec::with_capacity(reference.layers.len().min(candidate.layers.len()));
    let mut failed_layers = Vec::new();
    for (r_layer, c_layer) in reference.layers.iter().zip(candidate.layers.iter()) {
        let rep = verify_layer(r_layer, c_layer, thresholds);
        if !rep.passed {
            failed_layers.push(rep.layer_idx);
        }
        layers.push(rep);
    }

    let final_logits = if reference.final_logits.is_empty() && candidate.final_logits.is_empty() {
        None
    } else if reference.final_logits.len() != candidate.final_logits.len() {
        let msg = format!(
            "final_logits length mismatch: ref={} cand={}",
            reference.final_logits.len(),
            candidate.final_logits.len()
        );
        failure_reasons.push(msg.clone());
        Some(LogitsParityReport {
            passed: false,
            cos_sim: 0.0,
            max_abs_err: f64::MAX,
            rmse: f64::MAX,
            top1_match: false,
            kl_divergence: f64::MAX,
            failure_reasons: vec![msg],
        })
    } else if reference.final_logits.iter().any(|v| !v.is_finite())
        || candidate.final_logits.iter().any(|v| !v.is_finite())
    {
        let msg = "non-finite value in final_logits".to_string();
        failure_reasons.push(msg.clone());
        Some(LogitsParityReport {
            passed: false,
            cos_sim: 0.0,
            max_abs_err: f64::MAX,
            rmse: f64::MAX,
            top1_match: false,
            kl_divergence: f64::MAX,
            failure_reasons: vec![msg],
        })
    } else {
        let m = compare_tensors(&reference.final_logits, &candidate.final_logits);
        let kl = logits_kl_divergence(&reference.final_logits, &candidate.final_logits);
        let mut lr = Vec::new();
        if !m.cosine_similarity.is_finite() || m.cosine_similarity < thresholds.min_cos_sim {
            lr.push(format!(
                "final_logits cos_sim {:.6} < {:.6}",
                m.cosine_similarity, thresholds.min_cos_sim
            ));
        }
        if !m.max_abs_err.is_finite() || m.max_abs_err > thresholds.max_abs_err {
            lr.push(format!(
                "final_logits max_abs_err {:.6e} > {:.6e}",
                m.max_abs_err, thresholds.max_abs_err
            ));
        }
        if !m.rmse.is_finite() || m.rmse > thresholds.max_rmse {
            lr.push(format!(
                "final_logits rmse {:.6e} > {:.6e}",
                m.rmse, thresholds.max_rmse
            ));
        }
        if thresholds.require_top1_match && !m.top1_match {
            lr.push("final_logits top1 mismatch".to_string());
        }
        if !kl.is_finite() || kl > thresholds.max_kl_divergence {
            lr.push(format!(
                "final_logits kl_divergence {:.6e} > {:.6e}",
                kl, thresholds.max_kl_divergence
            ));
        }
        let passed = lr.is_empty();
        if !passed {
            failure_reasons.push("final_logits failed parity thresholds".to_string());
        }
        Some(LogitsParityReport {
            passed,
            cos_sim: sanitize_f64(m.cosine_similarity),
            max_abs_err: sanitize_f64(m.max_abs_err),
            rmse: sanitize_f64(m.rmse),
            top1_match: m.top1_match,
            kl_divergence: sanitize_f64(kl),
            failure_reasons: lr,
        })
    };

    let passed = failure_reasons.is_empty() && failed_layers.is_empty();
    GoldenParityReport {
        model_id: reference.model_id.clone(),
        passed,
        thresholds: *thresholds,
        layers,
        final_logits,
        failed_layers,
        failure_reasons,
    }
}
