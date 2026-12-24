use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: u64,
    pub banned_tokens: Vec<u32>,
}

impl SamplingParams {
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            seed: 0,
            banned_tokens: Vec::new(),
        }
    }
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self::greedy()
    }
}

fn splitmix64_f64(seed: u64, step: u64) -> f64 {
    let mut z = seed
        .wrapping_add(step.wrapping_mul(0x9e37_79b9_7f4a_7c15))
        .wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

pub fn sample_next_token(logits: &[f32], params: &SamplingParams, step: u64) -> (u32, f32) {
    if logits.is_empty() {
        return (0, 0.0);
    }

    let owned;
    let adjusted: &[f32] = if params.banned_tokens.is_empty() {
        logits
    } else {
        let mut tmp = logits.to_vec();
        for &ban in &params.banned_tokens {
            if let Some(slot) = tmp.get_mut(ban as usize) {
                *slot = f32::NEG_INFINITY;
            }
        }
        owned = tmp;
        &owned
    };

    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in adjusted.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }

    if !best_val.is_finite() {
        return (0, 0.0);
    }

    let max_f32 = best_val;
    let mut raw_sum = 0.0f32;
    for &v in adjusted {
        let d = v - max_f32;
        if d > -20.0 {
            raw_sum += d.exp();
        }
    }
    let p_max = if raw_sum > 0.0 { 1.0 / raw_sum } else { 1.0 };

    if params.temperature <= 0.0 {
        return (best_idx as u32, p_max);
    }

    let inv_t = 1.0f64 / (params.temperature as f64).max(1e-6);
    let mut scaled_max = f64::NEG_INFINITY;
    for &v in adjusted {
        if v.is_finite() {
            let s = v as f64 * inv_t;
            if s > scaled_max {
                scaled_max = s;
            }
        }
    }

    let mut probs: Vec<(u32, f64)> = Vec::with_capacity(adjusted.len());
    let mut prob_sum = 0.0f64;
    for (i, &v) in adjusted.iter().enumerate() {
        if v.is_finite() {
            let p = (v as f64 * inv_t - scaled_max).exp();
            if p > 0.0 {
                probs.push((i as u32, p));
                prob_sum += p;
            }
        }
    }
    if probs.is_empty() || prob_sum <= 0.0 {
        return (best_idx as u32, p_max);
    }

    for (_, p) in &mut probs {
        *p /= prob_sum;
    }
    probs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let top_prob = probs[0].1;
    let min_p = params.min_p.clamp(0.0, 1.0) as f64;
    if min_p > 0.0 {
        let thresh = top_prob * min_p;
        let keep = probs
            .iter()
            .position(|&(_, p)| p < thresh)
            .unwrap_or(probs.len())
            .max(1);
        probs.truncate(keep);
    }

    let top_p = params.top_p.clamp(0.0, 1.0) as f64;
    if top_p < 1.0 {
        let mut cum = 0.0f64;
        let mut keep = probs.len();
        for (idx, &(_, p)) in probs.iter().enumerate() {
            cum += p;
            if cum >= top_p {
                keep = idx + 1;
                break;
            }
        }
        probs.truncate(keep.max(1));
    }

    let kept_sum: f64 = probs.iter().map(|&(_, p)| p).sum();
    let u = splitmix64_f64(params.seed, step) * kept_sum;
    let mut acc = 0.0f64;
    for &(tok, p) in &probs {
        acc += p;
        if acc >= u {
            return (tok, p_max);
        }
    }
    (
        probs.last().map(|&(t, _)| t).unwrap_or(best_idx as u32),
        p_max,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_and_seeded_stochastic_sampling() {
        let logits = vec![0.2f32, 3.5, 1.8, -1.0, 3.4];
        let (tok, pmax) = sample_next_token(&logits, &SamplingParams::greedy(), 0);
        assert_eq!(tok, 1);
        assert!(pmax > 0.45 && pmax < 0.6);

        let mut banned = SamplingParams::greedy();
        banned.banned_tokens = vec![1];
        let (tok2, _) = sample_next_token(&logits, &banned, 0);
        assert_eq!(tok2, 4);

        let stoch = SamplingParams {
            temperature: 0.8,
            top_p: 0.9,
            min_p: 0.05,
            seed: 42,
            banned_tokens: Vec::new(),
        };
        let a = sample_next_token(&logits, &stoch, 7);
        let b = sample_next_token(&logits, &stoch, 7);
        assert_eq!(a, b);
        assert!(a.0 == 1 || a.0 == 4 || a.0 == 2);
    }
}
