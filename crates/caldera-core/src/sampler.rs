use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::collections::HashMap;

thread_local! {
    static SAMPLE_CAND_BUF: RefCell<Vec<(u32, f64)>> = RefCell::new(Vec::with_capacity(256));
    static PENALTY_COUNTS: RefCell<HashMap<u32, u32>> = RefCell::new(HashMap::with_capacity(256));
    static ALLOWED_LIST_BUF: RefCell<Vec<u32>> = RefCell::new(Vec::with_capacity(64));
}

#[derive(Debug, Clone, Copy)]
pub enum TokenConstraint<'a> {
    Unconstrained,
    AllowedBitset {
        bits: &'a [u32],
        banned: &'a [u32],
    },
    AllowedList {
        tokens: &'a [u32],
        banned: &'a [u32],
    },
    ForceToken(u32),
}

fn default_rep_penalty() -> f32 {
    1.0
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    #[serde(default)]
    pub top_k: usize,
    pub min_p: f32,
    #[serde(default = "default_rep_penalty")]
    pub repetition_penalty: f32,
    #[serde(default)]
    pub presence_penalty: f32,
    #[serde(default)]
    pub frequency_penalty: f32,
    pub seed: u64,
    pub banned_tokens: Vec<u32>,
    #[serde(default)]
    pub eos_fallback_token: Option<u32>,
}

impl SamplingParams {
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: 0,
            banned_tokens: Vec::new(),
            eos_fallback_token: None,
        }
    }

    pub fn has_penalties(&self) -> bool {
        (self.repetition_penalty > 0.0 && (self.repetition_penalty - 1.0).abs() > 1e-6)
            || self.presence_penalty.abs() > 1e-6
            || self.frequency_penalty.abs() > 1e-6
    }
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self::greedy()
    }
}

pub fn apply_token_penalties(logits: &mut [f32], history: &[u32], params: &SamplingParams) {
    if history.is_empty() || !params.has_penalties() {
        return;
    }
    let use_rep = params.repetition_penalty > 0.0 && (params.repetition_penalty - 1.0).abs() > 1e-6;
    let rep = params.repetition_penalty;
    let pres = params.presence_penalty;
    let freq = params.frequency_penalty;
    let window = if history.len() > 256 {
        &history[history.len() - 256..]
    } else {
        history
    };
    PENALTY_COUNTS.with(|cell| {
        let mut counts = cell.borrow_mut();
        counts.clear();
        for &tok in window {
            *counts.entry(tok).or_insert(0) += 1;
        }
        for (&tok, &cnt) in counts.iter() {
            let idx = tok as usize;
            if let Some(v) = logits.get_mut(idx)
                && v.is_finite()
            {
                if use_rep {
                    if *v > 0.0 {
                        *v /= rep;
                    } else {
                        *v *= rep;
                    }
                }
                if pres != 0.0 {
                    *v -= pres;
                }
                if freq != 0.0 {
                    *v -= freq * (cnt as f32);
                }
            }
        }
    });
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

#[inline]
fn is_banned(idx: usize, banned: &[u32]) -> bool {
    !banned.is_empty() && banned.contains(&(idx as u32))
}

#[inline]
fn is_banned_either(idx: usize, banned_a: &[u32], banned_b: &[u32]) -> bool {
    is_banned(idx, banned_a) || is_banned(idx, banned_b)
}

trait IndexSource {
    fn for_each_index(&self, f: impl FnMut(usize));
}

struct SparseBitsetSource<'a> {
    bits: &'a [u32],
    full_words: usize,
    last_mask: Option<(usize, u32)>,
}

impl IndexSource for SparseBitsetSource<'_> {
    #[inline]
    fn for_each_index(&self, mut f: impl FnMut(usize)) {
        for (wi, &word) in self.bits[..self.full_words].iter().enumerate() {
            let mut w = word;
            let base = wi << 5;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                f(base + tz);
                w &= w - 1;
            }
        }
        if let Some((wi, word)) = self.last_mask {
            let mut w = word;
            let base = wi << 5;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                f(base + tz);
                w &= w - 1;
            }
        }
    }
}

struct DenseBitsetSource<'a> {
    bits: &'a [u32],
    full_words: usize,
    last_mask: Option<(usize, u32)>,
}

impl IndexSource for DenseBitsetSource<'_> {
    #[inline]
    fn for_each_index(&self, mut f: impl FnMut(usize)) {
        for (wi, &word) in self.bits[..self.full_words].iter().enumerate() {
            let base = wi << 5;
            if word == 0 {
                continue;
            }
            if word == u32::MAX {
                for bit in 0..32 {
                    f(base + bit);
                }
            } else {
                let mut w = word;
                while w != 0 {
                    let tz = w.trailing_zeros() as usize;
                    f(base + tz);
                    w &= w - 1;
                }
            }
        }
        if let Some((wi, word)) = self.last_mask {
            let mut w = word;
            let base = wi << 5;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                f(base + tz);
                w &= w - 1;
            }
        }
    }
}

struct SliceSource<'a> {
    tokens: &'a [u32],
    limit: usize,
}

impl IndexSource for SliceSource<'_> {
    #[inline]
    fn for_each_index(&self, mut f: impl FnMut(usize)) {
        for &tok in self.tokens {
            let idx = tok as usize;
            if idx < self.limit {
                f(idx);
            }
        }
    }
}

fn sample_with_source<S: IndexSource>(
    logits: &[f32],
    source: &S,
    extra_banned: &[u32],
    params: &SamplingParams,
    step: u64,
) -> Option<(u32, f32)> {
    let params_banned = params.banned_tokens.as_slice();
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    source.for_each_index(|i| {
        let v = logits[i];
        if v > best_val && !is_banned_either(i, extra_banned, params_banned) {
            best_val = v;
            best_idx = i;
        }
    });

    if !best_val.is_finite() {
        return None;
    }

    if params.temperature <= 0.0 {
        let cut = best_val - 20.0;
        let mut raw_sum = 0.0f32;
        source.for_each_index(|i| {
            let v = logits[i];
            if v > cut && !is_banned_either(i, extra_banned, params_banned) {
                raw_sum += (v - best_val).exp();
            }
        });
        let p_max = if raw_sum > 0.0 { 1.0 / raw_sum } else { 1.0 };
        return Some((best_idx as u32, p_max));
    }

    let inv_t = 1.0f64 / (params.temperature as f64).max(1e-6);
    let scaled_max = (best_val as f64) * inv_t;
    let min_p = params.min_p.clamp(0.0, 1.0) as f64;
    let top_p = params.top_p.clamp(0.0, 1.0) as f64;
    let top_k = params.top_k;
    let min_p_cut = if min_p > 0.0 {
        min_p.ln() - 1e-9
    } else {
        f64::NEG_INFINITY
    };
    let fast_cut = if min_p > 0.0 {
        min_p_cut.max(-30.0)
    } else {
        -14.0
    };
    let raw_cut_pmax = best_val - 20.5;
    let raw_cut_prob = (best_val as f64 - 31.0 / inv_t) as f32;
    let raw_cut_any = raw_cut_pmax.min(raw_cut_prob);

    SAMPLE_CAND_BUF.with(|cell| {
        let mut probs = cell.borrow_mut();
        probs.clear();

        let mut raw_sum = 0.0f32;
        let mut prob_sum = 0.0f64;
        let mut fast_sum = 0.0f64;
        source.for_each_index(|i| {
            let v = logits[i];
            if v > raw_cut_any && v.is_finite() && !is_banned_either(i, extra_banned, params_banned)
            {
                let d_raw = v - best_val;
                if d_raw > -20.0 {
                    raw_sum += d_raw.exp();
                }
                let d_t = (v as f64) * inv_t - scaled_max;
                if d_t > -30.0 {
                    let p = d_t.exp();
                    prob_sum += p;
                    if d_t >= fast_cut {
                        probs.push((i as u32, p));
                        fast_sum += p;
                    }
                }
            }
        });

        let p_max = if raw_sum > 0.0 { 1.0 / raw_sum } else { 1.0 };
        if prob_sum <= 0.0 {
            return Some((best_idx as u32, p_max));
        }

        let u_unit = splitmix64_f64(params.seed, step);
        let top_k_satisfied = top_k == 0 || probs.len() >= top_k;
        let fast_sufficient = top_k_satisfied
            && if min_p > 0.0 {
                fast_cut <= min_p_cut && !probs.is_empty()
            } else if top_p < 1.0 {
                fast_sum >= (top_p + 1e-12) * prob_sum
            } else {
                fast_sum >= (u_unit + 1e-12) * prob_sum
            };

        if !fast_sufficient {
            probs.clear();
            prob_sum = 0.0;
            source.for_each_index(|i| {
                let v = logits[i];
                if v.is_finite() && !is_banned_either(i, extra_banned, params_banned) {
                    let p = ((v as f64) * inv_t - scaled_max).exp();
                    if p > 0.0 {
                        probs.push((i as u32, p));
                        prob_sum += p;
                    }
                }
            });
            if probs.is_empty() || prob_sum <= 0.0 {
                return Some((best_idx as u32, p_max));
            }
        }

        let inv_sum = 1.0 / prob_sum;
        for (_, p) in probs.iter_mut() {
            *p *= inv_sum;
        }
        probs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        if top_k > 0 && probs.len() > top_k {
            probs.truncate(top_k);
        }

        let top_prob = probs[0].1;
        if min_p > 0.0 {
            let thresh = top_prob * min_p;
            let keep = probs
                .iter()
                .position(|&(_, p)| p < thresh)
                .unwrap_or(probs.len())
                .max(1);
            probs.truncate(keep);
        }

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

        let kept_sum = if top_k == 0 && min_p <= 0.0 && top_p >= 1.0 && fast_sufficient {
            1.0
        } else {
            probs.iter().map(|&(_, p)| p).sum()
        };
        let u = u_unit * kept_sum;
        let mut acc = 0.0f64;
        for &(tok, p) in probs.iter() {
            acc += p;
            if acc >= u {
                return Some((tok, p_max));
            }
        }
        Some((
            probs.last().map(|&(t, _)| t).unwrap_or(best_idx as u32),
            p_max,
        ))
    })
}

pub fn sample_next_token_constrained(
    logits: &[f32],
    constraint: TokenConstraint<'_>,
    params: &SamplingParams,
    step: u64,
) -> Option<(u32, f32)> {
    match constraint {
        TokenConstraint::Unconstrained => sample_next_token_checked(logits, params, step),
        TokenConstraint::ForceToken(tok) => {
            let idx = tok as usize;
            if idx >= logits.len()
                || is_banned(idx, params.banned_tokens.as_slice())
                || !logits[idx].is_finite()
            {
                return None;
            }
            Some((tok, 1.0))
        }
        TokenConstraint::AllowedList { tokens, banned } => {
            if logits.is_empty() || tokens.is_empty() {
                return None;
            }
            let strictly_ascending = tokens.windows(2).all(|w| w[0] < w[1]);
            if strictly_ascending {
                let src = SliceSource {
                    tokens,
                    limit: logits.len(),
                };
                sample_with_source(logits, &src, banned, params, step)
            } else {
                ALLOWED_LIST_BUF.with(|cell| {
                    let mut buf = cell.borrow_mut();
                    buf.clear();
                    buf.extend_from_slice(tokens);
                    buf.sort_unstable();
                    buf.dedup();
                    let src = SliceSource {
                        tokens: buf.as_slice(),
                        limit: logits.len(),
                    };
                    sample_with_source(logits, &src, banned, params, step)
                })
            }
        }
        TokenConstraint::AllowedBitset { bits, banned } => {
            if logits.is_empty() || bits.is_empty() {
                return None;
            }
            let vocab_len = logits.len();
            let max_words = bits.len().min(vocab_len.div_ceil(32));
            let full_words = (vocab_len / 32).min(max_words);
            let rem_bits = vocab_len % 32;

            let mut allowed_count = 0usize;
            let mut single_word_idx = 0usize;
            let mut single_word_val = 0u32;
            for (wi, &w) in bits[..full_words].iter().enumerate() {
                let c = w.count_ones() as usize;
                if c > 0 {
                    allowed_count += c;
                    single_word_idx = wi;
                    single_word_val = w;
                }
            }
            let last_mask = if rem_bits > 0 && full_words < max_words {
                let m = bits[full_words] & ((1u32 << rem_bits) - 1);
                let c = m.count_ones() as usize;
                if c > 0 {
                    allowed_count += c;
                    single_word_idx = full_words;
                    single_word_val = m;
                }
                Some((full_words, m))
            } else {
                None
            };

            if allowed_count == 0 {
                return None;
            }
            if allowed_count == 1 {
                let idx = (single_word_idx << 5) + single_word_val.trailing_zeros() as usize;
                if is_banned_either(idx, banned, params.banned_tokens.as_slice())
                    || !logits[idx].is_finite()
                {
                    return None;
                }
                return Some((idx as u32, 1.0));
            }
            if allowed_count <= vocab_len / 8 {
                let src = SparseBitsetSource {
                    bits,
                    full_words,
                    last_mask,
                };
                sample_with_source(logits, &src, banned, params, step)
            } else {
                let src = DenseBitsetSource {
                    bits,
                    full_words,
                    last_mask,
                };
                sample_with_source(logits, &src, banned, params, step)
            }
        }
    }
}

pub fn sample_next_token_checked(
    logits: &[f32],
    params: &SamplingParams,
    step: u64,
) -> Option<(u32, f32)> {
    if logits.is_empty() {
        return None;
    }

    let banned = params.banned_tokens.as_slice();
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    if banned.is_empty() {
        let mut max_lanes = [f32::NEG_INFINITY; 8];
        let (chunks, rem) = logits.as_chunks::<8>();
        for ch in chunks {
            for k in 0..8 {
                if ch[k] > max_lanes[k] {
                    max_lanes[k] = ch[k];
                }
            }
        }
        for &v in &max_lanes {
            if v > best_val {
                best_val = v;
            }
        }
        for &v in rem {
            if v > best_val {
                best_val = v;
            }
        }
        if best_val.is_finite()
            && let Some(pos) = logits.iter().position(|&v| v == best_val)
        {
            best_idx = pos;
        }
    } else {
        for (i, &v) in logits.iter().enumerate() {
            if v > best_val && !banned.contains(&(i as u32)) {
                best_val = v;
                best_idx = i;
            }
        }
    }

    if !best_val.is_finite() {
        return None;
    }

    if params.temperature <= 0.0 {
        let cut = best_val - 20.0;
        let mut raw_sum = 0.0f32;
        if banned.is_empty() {
            for &v in logits {
                if v > cut {
                    raw_sum += (v - best_val).exp();
                }
            }
        } else {
            for (i, &v) in logits.iter().enumerate() {
                if v > cut && !banned.contains(&(i as u32)) {
                    raw_sum += (v - best_val).exp();
                }
            }
        }
        let p_max = if raw_sum > 0.0 { 1.0 / raw_sum } else { 1.0 };
        return Some((best_idx as u32, p_max));
    }

    let inv_t = 1.0f64 / (params.temperature as f64).max(1e-6);
    let scaled_max = (best_val as f64) * inv_t;
    let min_p = params.min_p.clamp(0.0, 1.0) as f64;
    let top_p = params.top_p.clamp(0.0, 1.0) as f64;
    let top_k = params.top_k;
    let min_p_cut = if min_p > 0.0 {
        min_p.ln() - 1e-9
    } else {
        f64::NEG_INFINITY
    };
    let fast_cut = if min_p > 0.0 {
        min_p_cut.max(-30.0)
    } else {
        -14.0
    };
    let raw_cut_pmax = best_val - 20.5;
    let raw_cut_prob = (best_val as f64 - 31.0 / inv_t) as f32;
    let raw_cut_any = raw_cut_pmax.min(raw_cut_prob);

    SAMPLE_CAND_BUF.with(|cell| {
        let mut probs = cell.borrow_mut();
        probs.clear();

        let mut raw_sum = 0.0f32;
        let mut prob_sum = 0.0f64;
        let mut fast_sum = 0.0f64;
        for (i, &v) in logits.iter().enumerate() {
            if v > raw_cut_any && v.is_finite() && !is_banned(i, banned) {
                let d_raw = v - best_val;
                if d_raw > -20.0 {
                    raw_sum += d_raw.exp();
                }
                let d_t = (v as f64) * inv_t - scaled_max;
                if d_t > -30.0 {
                    let p = d_t.exp();
                    prob_sum += p;
                    if d_t >= fast_cut {
                        probs.push((i as u32, p));
                        fast_sum += p;
                    }
                }
            }
        }

        let p_max = if raw_sum > 0.0 { 1.0 / raw_sum } else { 1.0 };
        if prob_sum <= 0.0 {
            return Some((best_idx as u32, p_max));
        }

        let u_unit = splitmix64_f64(params.seed, step);
        let top_k_satisfied = top_k == 0 || probs.len() >= top_k;
        let fast_sufficient = top_k_satisfied
            && if min_p > 0.0 {
                fast_cut <= min_p_cut && !probs.is_empty()
            } else if top_p < 1.0 {
                fast_sum >= (top_p + 1e-12) * prob_sum
            } else {
                fast_sum >= (u_unit + 1e-12) * prob_sum
            };

        if !fast_sufficient {
            probs.clear();
            prob_sum = 0.0;
            for (i, &v) in logits.iter().enumerate() {
                if v.is_finite() && !is_banned(i, banned) {
                    let p = ((v as f64) * inv_t - scaled_max).exp();
                    if p > 0.0 {
                        probs.push((i as u32, p));
                        prob_sum += p;
                    }
                }
            }
            if probs.is_empty() || prob_sum <= 0.0 {
                return Some((best_idx as u32, p_max));
            }
        }

        let inv_sum = 1.0 / prob_sum;
        for (_, p) in probs.iter_mut() {
            *p *= inv_sum;
        }
        probs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        if top_k > 0 && probs.len() > top_k {
            probs.truncate(top_k);
        }

        let top_prob = probs[0].1;
        if min_p > 0.0 {
            let thresh = top_prob * min_p;
            let keep = probs
                .iter()
                .position(|&(_, p)| p < thresh)
                .unwrap_or(probs.len())
                .max(1);
            probs.truncate(keep);
        }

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

        let kept_sum = if top_k == 0 && min_p <= 0.0 && top_p >= 1.0 && fast_sufficient {
            1.0
        } else {
            probs.iter().map(|&(_, p)| p).sum()
        };
        let u = u_unit * kept_sum;
        let mut acc = 0.0f64;
        for &(tok, p) in probs.iter() {
            acc += p;
            if acc >= u {
                return Some((tok, p_max));
            }
        }
        Some((
            probs.last().map(|&(t, _)| t).unwrap_or(best_idx as u32),
            p_max,
        ))
    })
}

pub fn sample_next_token(logits: &[f32], params: &SamplingParams, step: u64) -> (u32, f32) {
    sample_next_token_checked(logits, params, step)
        .unwrap_or((params.eos_fallback_token.unwrap_or(0), 0.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_sample_next_token(
        logits: &[f32],
        params: &SamplingParams,
        step: u64,
    ) -> Option<(u32, f32)> {
        if logits.is_empty() {
            return None;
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
            return None;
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
            return Some((best_idx as u32, p_max));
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
            return Some((best_idx as u32, p_max));
        }
        for (_, p) in &mut probs {
            *p /= prob_sum;
        }
        probs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        if params.top_k > 0 && probs.len() > params.top_k {
            probs.truncate(params.top_k);
        }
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
                return Some((tok, p_max));
            }
        }
        Some((
            probs.last().map(|&(t, _)| t).unwrap_or(best_idx as u32),
            p_max,
        ))
    }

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
            ..SamplingParams::greedy()
        };
        let a = sample_next_token(&logits, &stoch, 7);
        let b = sample_next_token(&logits, &stoch, 7);
        assert_eq!(a, b);
        assert!(a.0 == 1 || a.0 == 4 || a.0 == 2);

        let all_neg_inf = vec![f32::NEG_INFINITY; 16];
        assert_eq!(
            sample_next_token_checked(&all_neg_inf, &SamplingParams::greedy(), 0),
            None
        );
        let mut with_eos = SamplingParams::greedy();
        with_eos.eos_fallback_token = Some(2);
        assert_eq!(sample_next_token(&all_neg_inf, &with_eos, 0), (2, 0.0));
    }

    #[test]
    fn token_penalties_adjust_positive_and_negative_logits() {
        let mut logits = vec![2.0f32, -2.0, 1.5, 0.5];
        let params = SamplingParams {
            repetition_penalty: 2.0,
            presence_penalty: 0.5,
            frequency_penalty: 0.25,
            ..SamplingParams::greedy()
        };
        apply_token_penalties(&mut logits, &[0, 0, 1], &params);
        assert!((logits[0] - (2.0 / 2.0 - 0.5 - 0.5)).abs() < 1e-6);
        assert!((logits[1] - (-2.0 * 2.0 - 0.5 - 0.25)).abs() < 1e-6);
        assert!((logits[2] - 1.5).abs() < 1e-6);
        assert!((logits[3] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn fast_sampler_matches_reference_across_distributions() {
        let mut rng = 0xdead_beef_cafe_1234u64;
        let mut next_u64 = || {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            rng
        };
        let mut sharp = vec![0.0f32; 4096];
        for v in &mut sharp {
            *v = ((next_u64() >> 40) as f32 / 16777216.0) * 18.0 - 12.0;
        }
        sharp[17] = 16.5;
        sharp[99] = 16.1;
        sharp[512] = 15.2;
        sharp[1024] = f32::NEG_INFINITY;

        let mut flat = vec![0.0f32; 4096];
        for v in &mut flat {
            *v = ((next_u64() >> 40) as f32 / 16777216.0) * 2.0 - 1.0;
        }

        let configs = [
            SamplingParams::greedy(),
            SamplingParams {
                temperature: 0.7,
                top_p: 0.95,
                seed: 1,
                ..SamplingParams::greedy()
            },
            SamplingParams {
                temperature: 0.7,
                top_p: 1.0,
                top_k: 40,
                seed: 2,
                ..SamplingParams::greedy()
            },
            SamplingParams {
                temperature: 0.8,
                top_p: 0.9,
                top_k: 5,
                min_p: 0.05,
                seed: 3,
                banned_tokens: vec![17],
                ..SamplingParams::greedy()
            },
            SamplingParams {
                temperature: 1.5,
                top_p: 0.95,
                seed: 4,
                ..SamplingParams::greedy()
            },
            SamplingParams {
                temperature: 0.3,
                top_p: 1.0,
                min_p: 1e-6,
                seed: 5,
                banned_tokens: vec![17, 99],
                ..SamplingParams::greedy()
            },
        ];

        for dist in [&sharp, &flat] {
            for cfg in &configs {
                for step in 0..25u64 {
                    let got = sample_next_token_checked(dist, cfg, step).unwrap();
                    let exp = reference_sample_next_token(dist, cfg, step).unwrap();
                    assert_eq!(got.0, exp.0, "cfg={cfg:?} step={step}");
                    assert!((got.1 - exp.1).abs() < 1e-5, "pmax cfg={cfg:?} step={step}");
                }
            }
        }
    }

    #[test]
    fn constrained_sampler_exact_parity_across_all_modes() {
        let mut rng = 0x51a7_9911_0042_cafeu64;
        let mut next_u64 = || {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            rng
        };
        let vocab = 1037usize;
        let mut logits = vec![0.0f32; vocab];
        for v in &mut logits {
            *v = ((next_u64() >> 40) as f32 / 16777216.0) * 14.0 - 7.0;
        }
        logits[42] = 9.5;
        logits[311] = 9.2;
        logits[900] = 8.9;
        logits[1001] = f32::NEG_INFINITY;
        let snapshot = logits.clone();

        let words = vocab.div_ceil(32);
        let trailing_oob = !((1u32 << (vocab % 32)) - 1);
        let mut empty_bits = vec![0u32; words];
        empty_bits[words - 1] = trailing_oob;
        assert_eq!(
            sample_next_token_constrained(
                &logits,
                TokenConstraint::AllowedBitset {
                    bits: &empty_bits,
                    banned: &[],
                },
                &SamplingParams::greedy(),
                0,
            ),
            None
        );

        let mut single_bits = vec![0u32; words];
        single_bits[42 / 32] |= 1u32 << (42 % 32);
        single_bits[words - 1] |= trailing_oob;
        assert_eq!(
            sample_next_token_constrained(
                &logits,
                TokenConstraint::AllowedBitset {
                    bits: &single_bits,
                    banned: &[],
                },
                &SamplingParams::greedy(),
                0,
            ),
            Some((42, 1.0))
        );
        assert_eq!(
            sample_next_token_constrained(
                &logits,
                TokenConstraint::AllowedBitset {
                    bits: &single_bits,
                    banned: &[42],
                },
                &SamplingParams::greedy(),
                0,
            ),
            None
        );

        let mut single_inf_bits = vec![0u32; words];
        single_inf_bits[1001 / 32] |= 1u32 << (1001 % 32);
        assert_eq!(
            sample_next_token_constrained(
                &logits,
                TokenConstraint::AllowedBitset {
                    bits: &single_inf_bits,
                    banned: &[],
                },
                &SamplingParams::greedy(),
                0,
            ),
            None
        );

        assert_eq!(
            sample_next_token_constrained(
                &logits,
                TokenConstraint::ForceToken(777),
                &SamplingParams::greedy(),
                0,
            ),
            Some((777, 1.0))
        );
        assert_eq!(
            sample_next_token_constrained(
                &logits,
                TokenConstraint::ForceToken(vocab as u32),
                &SamplingParams::greedy(),
                0,
            ),
            None
        );

        let mut sparse_bits = vec![0u32; words];
        let sparse_tokens = [3u32, 17, 42, 64, 127, 255, 311, 512, 777, 900, 1001, 1036];
        for &t in &sparse_tokens {
            sparse_bits[(t as usize) / 32] |= 1u32 << ((t as usize) % 32);
        }
        sparse_bits[words - 1] |= trailing_oob;

        let mut dense_bits = vec![0u32; words];
        for i in 0..vocab {
            if i % 3 != 0 {
                dense_bits[i / 32] |= 1u32 << (i % 32);
            }
        }
        dense_bits[words - 1] |= trailing_oob;

        let extra_banned_cases: [&[u32]; 2] = [&[], &[42, 900]];
        let configs = [
            SamplingParams::greedy(),
            SamplingParams {
                temperature: 0.7,
                top_p: 0.9,
                top_k: 40,
                min_p: 0.05,
                seed: 19,
                ..SamplingParams::greedy()
            },
            SamplingParams {
                temperature: 0.7,
                top_p: 0.95,
                top_k: 0,
                min_p: 0.0,
                seed: 23,
                banned_tokens: vec![311],
                ..SamplingParams::greedy()
            },
            SamplingParams {
                temperature: 1.2,
                top_p: 1.0,
                top_k: 5,
                min_p: 0.02,
                seed: 31,
                banned_tokens: vec![42, 777],
                ..SamplingParams::greedy()
            },
        ];

        for bits in [&sparse_bits, &dense_bits] {
            for &extra_banned in &extra_banned_cases {
                let mut masked_ref = logits.clone();
                for (i, slot) in masked_ref.iter_mut().enumerate() {
                    let allowed = (bits[i / 32] & (1u32 << (i % 32))) != 0;
                    if !allowed || extra_banned.contains(&(i as u32)) {
                        *slot = f32::NEG_INFINITY;
                    }
                }
                for cfg in &configs {
                    for step in 0..20u64 {
                        let got = sample_next_token_constrained(
                            &logits,
                            TokenConstraint::AllowedBitset {
                                bits,
                                banned: extra_banned,
                            },
                            cfg,
                            step,
                        );
                        let exp = sample_next_token_checked(&masked_ref, cfg, step);
                        assert_eq!(got.map(|x| x.0), exp.map(|x| x.0));
                        if let (Some(g), Some(e)) = (got, exp) {
                            assert_eq!(g.1.to_bits(), e.1.to_bits());
                        }
                    }
                }
            }
        }

        let unsorted_dups = [900u32, 42, 42, 311, 3, 1001, 1036, 99999, 17, 3];
        let mut list_ref = vec![f32::NEG_INFINITY; vocab];
        for &t in &unsorted_dups {
            if (t as usize) < vocab && t != 42 {
                list_ref[t as usize] = logits[t as usize];
            }
        }
        for cfg in &configs {
            for step in 0..15u64 {
                let got = sample_next_token_constrained(
                    &logits,
                    TokenConstraint::AllowedList {
                        tokens: &unsorted_dups,
                        banned: &[42],
                    },
                    cfg,
                    step,
                );
                let exp = sample_next_token_checked(&list_ref, cfg, step);
                assert_eq!(got.map(|x| x.0), exp.map(|x| x.0));
                if let (Some(g), Some(e)) = (got, exp) {
                    assert_eq!(g.1.to_bits(), e.1.to_bits());
                }
            }
        }
        assert_eq!(logits, snapshot);
    }
}
