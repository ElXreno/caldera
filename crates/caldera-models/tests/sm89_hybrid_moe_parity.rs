#![forbid(unsafe_code)]

use caldera_codec::{ChatCodec, ChatMessage, ChatRenderRequest, GgufChatCodec};
use caldera_cpu::{
    Q4_K_BLOCK_BYTES, Q4_K_BLOCK_ELEMS, Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMS, SharedMoeBell,
    bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, q4_k_dot, q8_0_dot,
};
use caldera_cuda::{SharedDeviceRuntime, Sm89QsaKvFormat, VramBrokerConfig};
use caldera_formats::{GgufFile, GgufValueType, fp8_e4m3_to_f32};
use caldera_hal::{DType, HardwareCaps};
use caldera_models::{
    HybridMoeGgufModel, HybridMoeLoadOptions, ModelBackend, VramShrinkable, WarmRamStandby,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

fn unique_test_dir(tag: &str) -> PathBuf {
    let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "caldera_sm89_hybrid_moe_{}_{}_{}",
        std::process::id(),
        seq,
        tag
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn lcg_u32(state: &mut u64) -> u32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*state >> 32) as u32
}

fn lcg_f32(state: &mut u64) -> f32 {
    let u = (lcg_u32(state) >> 8) as f32 / ((1u32 << 24) as f32);
    u * 2.0 - 1.0
}

fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        x.exp().ln_1p()
    }
}

fn argmax_f32(xs: &[f32]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in xs.iter().enumerate() {
        assert!(v.is_finite(), "non-finite logit at {i}: {v}");
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

fn cos_sim_and_max_abs(expected: &[f32], actual: &[f32]) -> (f64, f32) {
    assert_eq!(expected.len(), actual.len());
    let mut dot = 0.0f64;
    let mut ne = 0.0f64;
    let mut na = 0.0f64;
    let mut max_abs = 0.0f32;
    for (&e, &a) in expected.iter().zip(actual.iter()) {
        assert!(e.is_finite() && a.is_finite(), "non-finite {e} vs {a}");
        dot += (e as f64) * (a as f64);
        ne += (e as f64) * (e as f64);
        na += (a as f64) * (a as f64);
        let diff = (e - a).abs();
        if diff > max_abs {
            max_abs = diff;
        }
    }
    let denom = (ne * na).sqrt();
    let cos = if denom > 0.0 { dot / denom } else { 1.0 };
    (cos, max_abs)
}

fn rms_norm_cpu(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut sq = 0.0f64;
    for &v in x {
        sq += (v as f64) * (v as f64);
    }
    let inv = (((sq / (x.len() as f64)) as f32) + eps).sqrt().recip();
    x.iter()
        .zip(w.iter())
        .map(|(&xi, &wi)| xi * inv * wi)
        .collect()
}

fn f32_to_fp8_e4m3_host(x: f32) -> u8 {
    let sign = if x.is_sign_negative() { 0x80u8 } else { 0u8 };
    let ax = x.abs().min(448.0);
    let mut best_code = 0u8;
    let mut best_err = f32::INFINITY;
    for c in 0u8..=0x7eu8 {
        let v = fp8_e4m3_to_f32(c);
        let err = (v - ax).abs();
        if err < best_err {
            best_err = err;
            best_code = c;
        }
    }
    sign | best_code
}

fn pack_k4_scales(sc: [u8; 8], m: [u8; 8]) -> [u8; 12] {
    let mut out = [0u8; 12];
    for j in 0..4 {
        out[j] = (sc[j] & 63) | ((sc[j + 4] & 0x30) << 2);
        out[j + 4] = (m[j] & 63) | ((m[j + 4] & 0x30) << 2);
        out[j + 8] = (sc[j + 4] & 0x0f) | ((m[j + 4] & 0x0f) << 4);
    }
    out
}

#[derive(Clone)]
struct QuantMat {
    ggml_type: u32,
    rows: usize,
    cols: usize,
    raw: Vec<u8>,
}

impl QuantMat {
    fn gen_q4k(rows: usize, cols: usize, scale: f32, rng: &mut u64) -> Self {
        assert!(cols.is_multiple_of(Q4_K_BLOCK_ELEMS));
        let nb = cols / Q4_K_BLOCK_ELEMS;
        let rb = nb * Q4_K_BLOCK_BYTES;
        let mut raw = vec![0u8; rows * rb];
        for r in 0..rows {
            for b in 0..nb {
                let off = r * rb + b * Q4_K_BLOCK_BYTES;
                let d = f32_to_f16(scale).to_le_bytes();
                let dm = f32_to_f16(scale * 0.45).to_le_bytes();
                raw[off..off + 2].copy_from_slice(&d);
                raw[off + 2..off + 4].copy_from_slice(&dm);
                let mut sc = [0u8; 8];
                let mut mn = [0u8; 8];
                for j in 0..8 {
                    sc[j] = ((lcg_u32(rng) % 24) + 1) as u8;
                    mn[j] = (lcg_u32(rng) % 16) as u8;
                }
                raw[off + 4..off + 16].copy_from_slice(&pack_k4_scales(sc, mn));
                for i in 0..128 {
                    raw[off + 16 + i] = (lcg_u32(rng) & 0xff) as u8;
                }
            }
        }
        Self {
            ggml_type: 12,
            rows,
            cols,
            raw,
        }
    }

    fn gen_q8_0(rows: usize, cols: usize, scale: f32, rng: &mut u64) -> Self {
        assert!(cols.is_multiple_of(Q8_0_BLOCK_ELEMS));
        let nb = cols / Q8_0_BLOCK_ELEMS;
        let rb = nb * Q8_0_BLOCK_BYTES;
        let mut raw = vec![0u8; rows * rb];
        for r in 0..rows {
            for b in 0..nb {
                let off = r * rb + b * Q8_0_BLOCK_BYTES;
                let d16 = f32_to_f16(scale * (0.6 + 0.8 * lcg_f32(rng).abs()));
                raw[off..off + 2].copy_from_slice(&d16.to_le_bytes());
                for i in 0..32 {
                    let qi = ((lcg_u32(rng) % 201) as i32 - 100) as i8;
                    raw[off + 2 + i] = qi as u8;
                }
            }
        }
        Self {
            ggml_type: 8,
            rows,
            cols,
            raw,
        }
    }

    fn gen_bf16(rows: usize, cols: usize, scale: f32, rng: &mut u64) -> Self {
        let mut raw = Vec::with_capacity(rows * cols * 2);
        for _ in 0..(rows * cols) {
            let b = f32_to_bf16(lcg_f32(rng) * scale);
            raw.extend_from_slice(&b.to_le_bytes());
        }
        Self {
            ggml_type: 30,
            rows,
            cols,
            raw,
        }
    }

    fn gen_f16(rows: usize, cols: usize, scale: f32, rng: &mut u64) -> Self {
        let mut raw = Vec::with_capacity(rows * cols * 2);
        for _ in 0..(rows * cols) {
            let h = f32_to_f16(lcg_f32(rng) * scale);
            raw.extend_from_slice(&h.to_le_bytes());
        }
        Self {
            ggml_type: 1,
            rows,
            cols,
            raw,
        }
    }

    fn from_f32(rows: usize, cols: usize, vals: &[f32]) -> Self {
        assert_eq!(vals.len(), rows * cols);
        let mut raw = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        Self {
            ggml_type: 0,
            rows,
            cols,
            raw,
        }
    }

    fn row_bytes(&self) -> usize {
        self.raw.len() / self.rows
    }

    fn matvec(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.cols);
        let rb = self.row_bytes();
        let mut out = vec![0.0f32; self.rows];
        for (r, slot) in out.iter_mut().enumerate().take(self.rows) {
            let r_raw = &self.raw[r * rb..(r + 1) * rb];
            *slot = match self.ggml_type {
                12 => q4_k_dot(r_raw, x),
                8 => q8_0_dot(r_raw, x),
                30 => {
                    let mut acc = 0.0f64;
                    for c in 0..self.cols {
                        let b = u16::from_le_bytes([r_raw[2 * c], r_raw[2 * c + 1]]);
                        acc += (bf16_to_f32(b) as f64) * (x[c] as f64);
                    }
                    acc as f32
                }
                1 => {
                    let mut acc = 0.0f64;
                    for c in 0..self.cols {
                        let b = u16::from_le_bytes([r_raw[2 * c], r_raw[2 * c + 1]]);
                        acc += (f16_to_f32(b) as f64) * (x[c] as f64);
                    }
                    acc as f32
                }
                0 => {
                    let mut acc = 0.0f64;
                    for c in 0..self.cols {
                        let f = f32::from_le_bytes([
                            r_raw[4 * c],
                            r_raw[4 * c + 1],
                            r_raw[4 * c + 2],
                            r_raw[4 * c + 3],
                        ]);
                        acc += (f as f64) * (x[c] as f64);
                    }
                    acc as f32
                }
                other => panic!("unsupported QuantMat type {other}"),
            };
        }
        out
    }

    fn dequant_row_bf16_rt(&self, row: usize) -> Vec<f32> {
        let rb = self.row_bytes();
        let r_raw = &self.raw[row * rb..(row + 1) * rb];
        let mut out = vec![0.0f32; self.cols];
        match self.ggml_type {
            8 => {
                let nb = self.cols / 32;
                for b in 0..nb {
                    let off = b * 34;
                    let d = f16_to_f32(u16::from_le_bytes([r_raw[off], r_raw[off + 1]]));
                    for j in 0..32 {
                        let v = d * (r_raw[off + 2 + j] as i8 as f32);
                        out[b * 32 + j] = bf16_to_f32(f32_to_bf16(v));
                    }
                }
            }
            30 => {
                for c in 0..self.cols {
                    let b = u16::from_le_bytes([r_raw[2 * c], r_raw[2 * c + 1]]);
                    out[c] = bf16_to_f32(b);
                }
            }
            other => panic!("unsupported embed dequant type {other}"),
        }
        out
    }
}

fn quantize_q8_0_vec_cpu(vec: &[f32]) -> Vec<f32> {
    assert!(vec.len().is_multiple_of(32));
    let nb = vec.len() / 32;
    let mut deq = vec![0.0f32; vec.len()];
    for b in 0..nb {
        let sl = &vec[b * 32..(b + 1) * 32];
        let amax = sl.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let d16 = f32_to_f16(if amax > 0.0 { amax / 127.0 } else { 0.0 });
        let d_rt = f16_to_f32(d16);
        let inv = if d_rt > 0.0 { 1.0 / d_rt } else { 0.0 };
        for j in 0..32 {
            let qi = (sl[j] * inv).clamp(-127.0, 127.0).round_ties_even() as i8;
            deq[b * 32 + j] = d_rt * (qi as f32);
        }
    }
    deq
}

fn f32_vec_bytes(xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 4);
    for &v in xs {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn bf16_vec_bytes(xs: &[f32]) -> (Vec<u8>, Vec<f32>) {
    let mut raw = Vec::with_capacity(xs.len() * 2);
    let mut rt = Vec::with_capacity(xs.len());
    for &v in xs {
        let b = f32_to_bf16(v);
        raw.extend_from_slice(&b.to_le_bytes());
        rt.push(bf16_to_f32(b));
    }
    (raw, rt)
}

fn f16_vec_bytes(xs: &[f32]) -> (Vec<u8>, Vec<f32>) {
    let mut raw = Vec::with_capacity(xs.len() * 2);
    let mut rt = Vec::with_capacity(xs.len());
    for &v in xs {
        let h = f32_to_f16(v);
        raw.extend_from_slice(&h.to_le_bytes());
        rt.push(f16_to_f32(h));
    }
    (raw, rt)
}

fn push_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn push_kv_raw(buf: &mut Vec<u8>, key: &str, vt: GgufValueType, payload: &[u8]) {
    push_str(buf, key);
    buf.extend_from_slice(&(vt as u32).to_le_bytes());
    buf.extend_from_slice(payload);
}

fn push_tensor_info(buf: &mut Vec<u8>, name: &str, dims: &[u64], ggml_type: u32, rel_off: u64) {
    push_str(buf, name);
    buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
    for &d in dims {
        buf.extend_from_slice(&d.to_le_bytes());
    }
    buf.extend_from_slice(&ggml_type.to_le_bytes());
    buf.extend_from_slice(&rel_off.to_le_bytes());
}

fn align_up_u64(v: u64, align: u64) -> u64 {
    v.div_ceil(align) * align
}

fn kv_str(s: &str) -> Vec<u8> {
    let mut out = Vec::new();
    push_str(&mut out, s);
    out
}

fn kv_u32_arr(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(GgufValueType::U32 as u32).to_le_bytes());
    out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn kv_u64_arr(vals: &[u64]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(GgufValueType::U64 as u32).to_le_bytes());
    out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn kv_str_arr(vals: &[String]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(GgufValueType::String as u32).to_le_bytes());
    out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for s in vals {
        push_str(&mut out, s);
    }
    out
}

fn build_synthetic_gguf(
    kvs: &[(&str, GgufValueType, Vec<u8>)],
    tensors: &[(&str, Vec<u64>, u32, Vec<u8>)],
) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (k, vt, payload) in kvs {
        push_kv_raw(&mut buf, k, *vt, payload);
    }
    let mut rel = 0u64;
    let mut offsets = Vec::with_capacity(tensors.len());
    for (name, dims, gtype, payload) in tensors {
        push_tensor_info(&mut buf, name, dims, *gtype, rel);
        offsets.push(rel);
        rel = align_up_u64(rel + payload.len() as u64, 32);
    }
    let pad = (32 - (buf.len() % 32)) % 32;
    buf.resize(buf.len() + pad, 0);
    let data_start = buf.len();
    buf.resize(data_start + rel as usize, 0);
    for (idx, (_, _, _, payload)) in tensors.iter().enumerate() {
        let start = data_start + offsets[idx] as usize;
        buf[start..start + payload.len()].copy_from_slice(payload);
    }
    buf
}

fn build_vocab_tokens(vocab_size: usize) -> Vec<String> {
    let mut toks = Vec::with_capacity(vocab_size);
    for i in 0..vocab_size {
        let s = match i {
            250 => "<|endoftext|>".to_string(),
            251 => "<|im_start|>".to_string(),
            252 => "<|im_end|>".to_string(),
            32..=126 => ((i as u8) as char).to_string(),
            _ => format!("t{i}"),
        };
        toks.push(s);
    }
    toks
}

fn mrope_axis_cpu(pair: usize, sec: [u32; 3], interleaved: bool) -> usize {
    let p = pair as u32;
    if interleaved {
        let rem = p % 3;
        if rem == 1 && (sec[1] == 0 || p < 3 * sec[1]) {
            return 1;
        }
        if rem == 2 && (sec[2] == 0 || p < 3 * sec[2]) {
            return 2;
        }
        return 0;
    }
    if p < sec[0] {
        0
    } else if p < sec[0] + sec[1] {
        1
    } else {
        2
    }
}

fn apply_mrope_cpu(
    vec: &mut [f32],
    rotary_dim: usize,
    pos3: [i32; 3],
    sec: [u32; 3],
    interleaved: bool,
    theta: f32,
) {
    let half = rotary_dim / 2;
    for pair in 0..half {
        let axis = mrope_axis_cpu(pair, sec, interleaved);
        let rpos = pos3[axis] as f32;
        let inv_freq = theta.powf(-(2.0 * (pair as f32)) / (rotary_dim as f32));
        let angle = (rpos * inv_freq) as f64;
        let (sn, cs) = angle.sin_cos();
        let x0 = vec[pair] as f64;
        let x1 = vec[pair + half] as f64;
        vec[pair] = (x0 * cs - x1 * sn) as f32;
        vec[pair + half] = (x1 * cs + x0 * sn) as f32;
    }
}

fn apply_rope_half_split_cpu(vec: &mut [f32], rotary_dim: usize, pos: usize, theta: f32) {
    let half = rotary_dim / 2;
    for pair in 0..half {
        let inv_freq = theta.powf(-(2.0 * (pair as f32)) / (rotary_dim as f32));
        let angle = ((pos as f32) * inv_freq) as f64;
        let (sn, cs) = angle.sin_cos();
        let x0 = vec[pair] as f64;
        let x1 = vec[pair + half] as f64;
        vec[pair] = (x0 * cs - x1 * sn) as f32;
        vec[pair + half] = (x1 * cs + x0 * sn) as f32;
    }
}

struct SynthHcRef {
    norm: Vec<f32>,
    down: QuantMat,
    up: QuantMat,
    inject: Option<QuantMat>,
}

impl SynthHcRef {
    fn read(&self, r_streams: &[f32], h: usize, hc: usize, eps: f32) -> (Vec<f32>, Vec<f32>) {
        let hc_dim = hc * h;
        let lr = self.down.rows;
        let inv_hc = 1.0f32 / (hc as f32);
        let mut xn = vec![0.0f32; hc_dim];
        for c in 0..hc {
            let sl = &r_streams[c * h..(c + 1) * h];
            let wn = &self.norm[c * h..(c + 1) * h];
            xn[c * h..(c + 1) * h].copy_from_slice(&rms_norm_cpu(sl, wn, eps));
        }
        let down_raw = self.down.matvec(&xn);
        let lo: Vec<f32> = down_raw[..lr]
            .iter()
            .map(|&v| silu_f32(v * inv_hc))
            .collect();
        let inject_scale: Vec<f32> = if let Some(ref inj) = self.inject {
            inj.matvec(&xn)
                .into_iter()
                .map(|v| 2.0 * sigmoid_f32(v * inv_hc))
                .collect()
        } else {
            vec![1.0f32; hc]
        };
        let up_raw = self.up.matvec(&lo);
        let mut x_in = vec![0.0f32; h];
        for c in 0..hc {
            for (d, dst) in x_in.iter_mut().enumerate().take(h) {
                let col_idx = c * h + d;
                let gate = sigmoid_f32(up_raw[col_idx]);
                *dst += xn[col_idx] * gate * inv_hc;
            }
        }
        (x_in, inject_scale)
    }
}

struct SynthMoeRef {
    router: QuantMat,
    gates: Vec<QuantMat>,
    ups: Vec<QuantMat>,
    downs: Vec<QuantMat>,
    shexp_gate: Option<QuantMat>,
    shexp_up: Option<QuantMat>,
    shexp_down: Option<QuantMat>,
    shexp_gate_inp: Option<Vec<f32>>,
    top_k: usize,
}

impl SynthMoeRef {
    fn forward_token(&self, x: &[f32]) -> (Vec<f32>, Vec<usize>) {
        let h = x.len();
        let logits = self.router.matvec(x);
        let n_exp = logits.len();
        let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = logits.iter().map(|&v| (v - mx).exp()).collect();
        let sum_e: f32 = exps.iter().sum();
        let probs: Vec<f32> = exps.iter().map(|&e| e / sum_e).collect();
        let mut ranked: Vec<(usize, f32)> = probs.iter().copied().enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(self.top_k);
        let w_sum: f32 = ranked.iter().map(|&(_, w)| w).sum();
        let mut chosen = Vec::with_capacity(self.top_k);
        let mut out = vec![0.0f32; h];
        for (eid, w_raw) in ranked {
            let w = if w_sum > 0.0 { w_raw / w_sum } else { 0.0 };
            chosen.push(eid);
            let g = self.gates[eid].matvec(x);
            let u = self.ups[eid].matvec(x);
            let inter: Vec<f32> = g
                .iter()
                .zip(u.iter())
                .map(|(&gv, &uv)| silu_f32(gv) * uv)
                .collect();
            let d = self.downs[eid].matvec(&inter);
            for i in 0..h {
                out[i] += w * d[i];
            }
        }
        if let (Some(sg), Some(su), Some(sd)) = (&self.shexp_gate, &self.shexp_up, &self.shexp_down)
        {
            let gv = sg.matvec(x);
            let uv = su.matvec(x);
            let inter: Vec<f32> = gv
                .iter()
                .zip(uv.iter())
                .map(|(&a, &b)| bf16_to_f32(f32_to_bf16(silu_f32(a) * b)))
                .collect();
            let dv = sd.matvec(&inter);
            let g_mult = if let Some(ref gi) = self.shexp_gate_inp {
                let dot: f64 = gi
                    .iter()
                    .zip(x.iter())
                    .map(|(&a, &b)| (a as f64) * (b as f64))
                    .sum();
                sigmoid_f32(dot as f32)
            } else {
                1.0
            };
            for i in 0..h {
                out[i] += g_mult * dv[i];
            }
        }
        let _ = n_exp;
        (out, chosen)
    }
}

struct SynthQwen4ExpRef {
    h: usize,
    hc: usize,
    vocab: usize,
    eps: f32,
    theta: f32,
    rotary_dim: usize,
    mrope_sections: [u32; 3],
    embed: QuantMat,
    lm_head: QuantMat,
    output_hc: SynthHcRef,
    ple_table_deq: Vec<f32>,
    ple_head_dim: usize,
    ple_heads: usize,
    ple_mults: [u64; 3],
    ple_vocabs: [u64; 2],
    ple_offsets: [u64; 2],
    ple_eos: i32,
    ple_conv_k: usize,
    ple_conv_d: usize,
    ple_key: QuantMat,
    ple_val: QuantMat,
    ple_norm_k: Vec<f32>,
    ple_norm_q: Vec<f32>,
    ple_norm_c: Vec<f32>,
    ple_conv_w: Vec<f32>,
    l0_hc_attn: SynthHcRef,
    l0_qkv_gate: QuantMat,
    l0_ba: QuantMat,
    l0_conv_w: Vec<f32>,
    l0_dt_bias: Vec<f32>,
    l0_ssm_a: Vec<f32>,
    l0_ssm_norm: Vec<f32>,
    l0_ssm_out: QuantMat,
    l0_hc_ffn: SynthHcRef,
    l0_moe: SynthMoeRef,
    l1_hc_attn: SynthHcRef,
    l1_q_gate: QuantMat,
    l1_k: QuantMat,
    l1_v: QuantMat,
    l1_o: QuantMat,
    l1_q_norm: Vec<f32>,
    l1_k_norm: Vec<f32>,
    l1_idx_q: QuantMat,
    l1_idx_k: QuantMat,
    l1_idx_qn: Vec<f32>,
    l1_idx_kn: Vec<f32>,
    l1_hc_ffn: SynthHcRef,
    l1_moe: SynthMoeRef,
    gdn_qk_heads: usize,
    gdn_v_heads: usize,
    gdn_hd: usize,
    qsa_nq: usize,
    qsa_nkv: usize,
    qsa_hd: usize,
    qsa_idx_h: usize,
    qsa_idx_d: usize,
    qsa_compress: usize,
    qsa_top_k_blocks: usize,
}

struct Qwen4ExpCpuState {
    kv_fmt: Sm89QsaKvFormat,
    ple_prev: [i32; 2],
    ple_hist: Vec<f32>,
    gdn_conv_hist: Vec<f32>,
    gdn_s: Vec<f32>,
    k_cache: Vec<Vec<f32>>,
    v_cache: Vec<Vec<f32>>,
    idx_k_raw: Vec<Vec<f32>>,
    idx_pooled: Vec<Vec<f32>>,
    pos: usize,
}

impl Qwen4ExpCpuState {
    fn new(m: &SynthQwen4ExpRef, kv_fmt: Sm89QsaKvFormat) -> Self {
        let hc_dim = m.hc * m.h;
        let ple_hist_len = (m.ple_conv_k - 1) * m.ple_conv_d;
        let conv_ch = (2 * m.gdn_qk_heads + m.gdn_v_heads) * m.gdn_hd;
        Self {
            kv_fmt,
            ple_prev: [-1, -1],
            ple_hist: vec![0.0f32; hc_dim * ple_hist_len],
            gdn_conv_hist: vec![0.0f32; conv_ch * 3],
            gdn_s: vec![0.0f32; m.gdn_v_heads * m.gdn_hd * m.gdn_hd],
            k_cache: Vec::new(),
            v_cache: Vec::new(),
            idx_k_raw: Vec::new(),
            idx_pooled: Vec::new(),
            pos: 0,
        }
    }
}

impl SynthQwen4ExpRef {
    fn forward_tokens(
        &self,
        st: &mut Qwen4ExpCpuState,
        tokens: &[u32],
    ) -> (Vec<f32>, Vec<Vec<usize>>) {
        let h = self.h;
        let hc = self.hc;
        let hc_dim = hc * h;
        let m = tokens.len();
        let ple_dim = self.ple_heads * self.ple_head_dim;
        let conv_ch = (2 * self.gdn_qk_heads + self.gdn_v_heads) * self.gdn_hd;
        let val_dim = self.gdn_v_heads * self.gdn_hd;
        let ple_hist_len = (self.ple_conv_k - 1) * self.ple_conv_d;

        let mut last_logits = vec![0.0f32; self.vocab];
        let mut chosen_l0 = Vec::new();
        let mut chosen_l1 = Vec::new();

        for (ti, &tok) in tokens.iter().enumerate() {
            let p1 = self.ple_prev_at(st, tokens, ti, 1);
            let p2 = self.ple_prev_at(st, tokens, ti, 2);
            let cut1 = p1 < 0 || p1 == self.ple_eos;
            let c1 = if cut1 { self.ple_eos as u64 } else { p1 as u64 };
            let cut2 = cut1 || p2 < 0 || p2 == self.ple_eos;
            let c2 = if cut2 { self.ple_eos as u64 } else { p2 as u64 };
            let mix2 = ((tok as u64).wrapping_mul(self.ple_mults[0]))
                ^ (c1.wrapping_mul(self.ple_mults[1]));
            let mix3 = mix2 ^ (c2.wrapping_mul(self.ple_mults[2]));
            let mut ple_emb = vec![0.0f32; ple_dim];
            for hi in 0..self.ple_heads {
                let mx = if hi < self.ple_heads / 2 { mix2 } else { mix3 };
                let row = ((mx % self.ple_vocabs[hi]) + self.ple_offsets[hi]) as usize;
                ple_emb[hi * self.ple_head_dim..(hi + 1) * self.ple_head_dim].copy_from_slice(
                    &self.ple_table_deq[row * self.ple_head_dim..(row + 1) * self.ple_head_dim],
                );
            }

            let emb = self.embed.dequant_row_bf16_rt(tok as usize);
            let mut r = vec![0.0f32; hc_dim];
            for c in 0..hc {
                r[c * h..(c + 1) * h].copy_from_slice(&emb);
            }

            let ple_k = self.ple_key.matvec(&ple_emb);
            let ple_v = self.ple_val.matvec(&ple_emb);
            for c in 0..hc {
                let w_off = c * h;
                let kn = rms_norm_cpu(
                    &ple_k[w_off..w_off + h],
                    &self.ple_norm_k[w_off..w_off + h],
                    self.eps,
                );
                let qn = rms_norm_cpu(
                    &r[w_off..w_off + h],
                    &self.ple_norm_q[w_off..w_off + h],
                    self.eps,
                );
                let dot_kq: f32 = kn.iter().zip(qn.iter()).map(|(a, b)| a * b).sum();
                let s = dot_kq / (h as f32).sqrt();
                let mag = s.abs().max(self.eps).sqrt();
                let gate = sigmoid_f32(if s < 0.0 { -mag } else { mag });
                let gated: Vec<f32> = ple_v.iter().map(|&v| v * gate).collect();
                let nv = rms_norm_cpu(&gated, &self.ple_norm_c[w_off..w_off + h], self.eps);
                for d in 0..h {
                    let ch = w_off + d;
                    let hcol = &mut st.ple_hist[ch * ple_hist_len..(ch + 1) * ple_hist_len];
                    let cv = hcol[0] * self.ple_conv_w[ch * 4]
                        + hcol[3] * self.ple_conv_w[ch * 4 + 1]
                        + hcol[6] * self.ple_conv_w[ch * 4 + 2]
                        + nv[d] * self.ple_conv_w[ch * 4 + 3];
                    for k in 0..(ple_hist_len - 1) {
                        hcol[k] = hcol[k + 1];
                    }
                    hcol[ple_hist_len - 1] = nv[d];
                    r[w_off + d] += gated[d] + silu_f32(cv);
                }
            }

            let (x0_a, inj0_a) = self.l0_hc_attn.read(&r, h, hc, self.eps);
            let qkvz = self.l0_qkv_gate.matvec(&x0_a);
            let qkv = &qkvz[..conv_ch];
            let z = &qkvz[conv_ch..conv_ch + val_dim];
            let ba = self.l0_ba.matvec(&x0_a);
            let beta_raw = &ba[..self.gdn_v_heads];
            let alpha_raw = &ba[self.gdn_v_heads..2 * self.gdn_v_heads];

            let mut conv_out = vec![0.0f32; conv_ch];
            for ch in 0..conv_ch {
                let x = qkv[ch];
                let sum = st.gdn_conv_hist[ch * 3] * self.l0_conv_w[ch * 4]
                    + st.gdn_conv_hist[ch * 3 + 1] * self.l0_conv_w[ch * 4 + 1]
                    + st.gdn_conv_hist[ch * 3 + 2] * self.l0_conv_w[ch * 4 + 2]
                    + x * self.l0_conv_w[ch * 4 + 3];
                st.gdn_conv_hist[ch * 3] = st.gdn_conv_hist[ch * 3 + 1];
                st.gdn_conv_hist[ch * 3 + 1] = st.gdn_conv_hist[ch * 3 + 2];
                st.gdn_conv_hist[ch * 3 + 2] = x;
                conv_out[ch] = silu_f32(sum);
            }

            let mut gdn_y = vec![0.0f32; val_dim];
            let hd = self.gdn_hd;
            let nk = self.gdn_qk_heads;
            for hv in 0..self.gdn_v_heads {
                let g = self.l0_ssm_a[hv] * softplus_f32(alpha_raw[hv] + self.l0_dt_bias[hv]);
                let beta = sigmoid_f32(beta_raw[hv]);
                let hk = hv % nk;
                let q_raw = &conv_out[hk * hd..(hk + 1) * hd];
                let k_raw = &conv_out[nk * hd + hk * hd..nk * hd + (hk + 1) * hd];
                let v_vec = &conv_out[2 * nk * hd + hv * hd..2 * nk * hd + (hv + 1) * hd];
                let q_sq: f32 = q_raw.iter().map(|v| v * v).sum();
                let k_sq: f32 = k_raw.iter().map(|v| v * v).sum();
                let q_mult = (q_sq + self.eps).sqrt().recip() * (hd as f32).sqrt().recip();
                let k_mult = (k_sq + self.eps).sqrt().recip();
                let q_norm: Vec<f32> = q_raw.iter().map(|&v| v * q_mult).collect();
                let k_norm: Vec<f32> = k_raw.iter().map(|&v| v * k_mult).collect();
                let decay = g.exp();
                let s_mat = &mut st.gdn_s[hv * hd * hd..(hv + 1) * hd * hd];
                let mut o_vec = vec![0.0f32; hd];
                for col in 0..hd {
                    let mut vp = 0.0f64;
                    for row in 0..hd {
                        s_mat[row * hd + col] *= decay;
                        vp += (s_mat[row * hd + col] as f64) * (k_norm[row] as f64);
                    }
                    let delta = (v_vec[col] - (vp as f32)) * beta;
                    let mut o = 0.0f64;
                    for row in 0..hd {
                        s_mat[row * hd + col] += k_norm[row] * delta;
                        o += (s_mat[row * hd + col] as f64) * (q_norm[row] as f64);
                    }
                    o_vec[col] = o as f32;
                }
                let o_norm = rms_norm_cpu(&o_vec, &self.l0_ssm_norm, self.eps);
                for col in 0..hd {
                    gdn_y[hv * hd + col] = o_norm[col] * sigmoid_f32(z[hv * hd + col]);
                }
            }
            let l0_attn_out = self.l0_ssm_out.matvec(&gdn_y);
            for c in 0..hc {
                for d in 0..h {
                    r[c * h + d] += inj0_a[c] * l0_attn_out[d];
                }
            }

            let (x0_f, inj0_f) = self.l0_hc_ffn.read(&r, h, hc, self.eps);
            let (l0_ffn_out, e0) = self.l0_moe.forward_token(&x0_f);
            chosen_l0.extend(e0);
            for c in 0..hc {
                for d in 0..h {
                    r[c * h + d] += inj0_f[c] * l0_ffn_out[d];
                }
            }

            let (x1_a, inj1_a) = self.l1_hc_attn.read(&r, h, hc, self.eps);
            let qg = self.l1_q_gate.matvec(&x1_a);
            let k_in = self.l1_k.matvec(&x1_a);
            let v_in = self.l1_v.matvec(&x1_a);
            let iq_in = self.l1_idx_q.matvec(&x1_a);
            let ik_in = self.l1_idx_k.matvec(&x1_a);
            let pos = st.pos;
            let p3 = [pos as i32, pos as i32, pos as i32];

            let mut q_tok = vec![0.0f32; self.qsa_nq * self.qsa_hd];
            let mut g_tok = vec![0.0f32; self.qsa_nq * self.qsa_hd];
            for qh in 0..self.qsa_nq {
                let base = qh * 2 * self.qsa_hd;
                let mut qv = rms_norm_cpu(&qg[base..base + self.qsa_hd], &self.l1_q_norm, self.eps);
                apply_mrope_cpu(
                    &mut qv,
                    self.rotary_dim,
                    p3,
                    self.mrope_sections,
                    true,
                    self.theta,
                );
                q_tok[qh * self.qsa_hd..(qh + 1) * self.qsa_hd].copy_from_slice(&qv);
                g_tok[qh * self.qsa_hd..(qh + 1) * self.qsa_hd]
                    .copy_from_slice(&qg[base + self.qsa_hd..base + 2 * self.qsa_hd]);
            }

            let mut k_tok = vec![0.0f32; self.qsa_nkv * self.qsa_hd];
            let mut v_tok = vec![0.0f32; self.qsa_nkv * self.qsa_hd];
            for kh in 0..self.qsa_nkv {
                let base = kh * self.qsa_hd;
                let mut kv =
                    rms_norm_cpu(&k_in[base..base + self.qsa_hd], &self.l1_k_norm, self.eps);
                apply_mrope_cpu(
                    &mut kv,
                    self.rotary_dim,
                    p3,
                    self.mrope_sections,
                    true,
                    self.theta,
                );
                let vv = &v_in[base..base + self.qsa_hd];
                match st.kv_fmt {
                    Sm89QsaKvFormat::Bf16 => {
                        for d in 0..self.qsa_hd {
                            k_tok[base + d] = bf16_to_f32(f32_to_bf16(kv[d]));
                            v_tok[base + d] = bf16_to_f32(f32_to_bf16(vv[d]));
                        }
                    }
                    Sm89QsaKvFormat::Q8_0 => {
                        k_tok[base..base + self.qsa_hd]
                            .copy_from_slice(&quantize_q8_0_vec_cpu(&kv));
                        v_tok[base..base + self.qsa_hd].copy_from_slice(&quantize_q8_0_vec_cpu(vv));
                    }
                }
            }
            st.k_cache.push(k_tok);
            st.v_cache.push(v_tok);
            st.idx_k_raw.push(ik_in);
            let cur_len = st.k_cache.len();
            if cur_len.is_multiple_of(self.qsa_compress) {
                let b_idx = cur_len / self.qsa_compress - 1;
                let mut mean_k = vec![0.0f32; self.qsa_idx_d];
                for j in 0..self.qsa_compress {
                    let row = &st.idx_k_raw[b_idx * self.qsa_compress + j];
                    for d in 0..self.qsa_idx_d {
                        mean_k[d] += row[d] / (self.qsa_compress as f32);
                    }
                }
                let mut pk = rms_norm_cpu(&mean_k, &self.l1_idx_kn, self.eps);
                let bp = (b_idx * self.qsa_compress) as i32;
                apply_mrope_cpu(
                    &mut pk,
                    self.rotary_dim,
                    [bp, bp, bp],
                    self.mrope_sections,
                    true,
                    self.theta,
                );
                st.idx_pooled.push(pk);
            }

            let mut iq_tok = vec![0.0f32; self.qsa_idx_h * self.qsa_idx_d];
            for ih in 0..self.qsa_idx_h {
                let base = ih * self.qsa_idx_d;
                let mut v = rms_norm_cpu(
                    &iq_in[base..base + self.qsa_idx_d],
                    &self.l1_idx_qn,
                    self.eps,
                );
                apply_mrope_cpu(
                    &mut v,
                    self.rotary_dim,
                    p3,
                    self.mrope_sections,
                    true,
                    self.theta,
                );
                iq_tok[base..base + self.qsa_idx_d].copy_from_slice(&v);
            }

            let nb = cur_len / self.qsa_compress;
            let tail_c = cur_len - nb * self.qsa_compress;
            let mut b_sc: Vec<(f32, usize)> = (0..nb)
                .map(|b| {
                    let mut tot = 0.0f32;
                    for ih in 0..self.qsa_idx_h {
                        let qv = &iq_tok[ih * self.qsa_idx_d..(ih + 1) * self.qsa_idx_d];
                        let kv = &st.idx_pooled[b];
                        let dot: f32 = qv.iter().zip(kv.iter()).map(|(a, c)| a * c).sum();
                        tot += dot.max(0.0);
                    }
                    (tot, b)
                })
                .collect();
            b_sc.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let mut sel_blks: Vec<usize> = if nb <= self.qsa_top_k_blocks {
                (0..nb).collect()
            } else {
                let mut pb: Vec<usize> = b_sc[..self.qsa_top_k_blocks]
                    .iter()
                    .map(|&(_, b)| b)
                    .collect();
                pb.sort_unstable();
                pb
            };
            if tail_c > 0 {
                sel_blks.push(nb);
            }
            let mut attended = Vec::new();
            for b in sel_blks {
                for j in 0..self.qsa_compress {
                    let tp = b * self.qsa_compress + j;
                    if tp < cur_len {
                        attended.push(tp);
                    }
                }
            }

            let scale = (self.qsa_hd as f32).sqrt().recip();
            let mut attn_out = vec![0.0f32; self.qsa_nq * self.qsa_hd];
            for qh in 0..self.qsa_nq {
                let kvh = qh / (self.qsa_nq / self.qsa_nkv);
                let qv = &q_tok[qh * self.qsa_hd..(qh + 1) * self.qsa_hd];
                let gv = &g_tok[qh * self.qsa_hd..(qh + 1) * self.qsa_hd];
                let scores: Vec<f32> = attended
                    .iter()
                    .map(|&tp| {
                        let kv = &st.k_cache[tp][kvh * self.qsa_hd..(kvh + 1) * self.qsa_hd];
                        let dot: f64 = qv
                            .iter()
                            .zip(kv.iter())
                            .map(|(&a, &c)| (a as f64) * (c as f64))
                            .sum();
                        (dot as f32) * scale
                    })
                    .collect();
                let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f64> = scores.iter().map(|&s| ((s - mx) as f64).exp()).collect();
                let sum_e: f64 = exps.iter().sum();
                for d in 0..self.qsa_hd {
                    let mut acc = 0.0f64;
                    for (si, &tp) in attended.iter().enumerate() {
                        acc += exps[si] * (st.v_cache[tp][kvh * self.qsa_hd + d] as f64);
                    }
                    let val = ((acc / sum_e) as f32) * sigmoid_f32(gv[d]);
                    attn_out[qh * self.qsa_hd + d] = if m > 8 {
                        bf16_to_f32(f32_to_bf16(val))
                    } else {
                        val
                    };
                }
            }

            let l1_attn_out = self.l1_o.matvec(&attn_out);
            for c in 0..hc {
                for d in 0..h {
                    r[c * h + d] += inj1_a[c] * l1_attn_out[d];
                }
            }

            let (x1_f, inj1_f) = self.l1_hc_ffn.read(&r, h, hc, self.eps);
            let (l1_ffn_out, e1) = self.l1_moe.forward_token(&x1_f);
            chosen_l1.extend(e1);
            for c in 0..hc {
                for d in 0..h {
                    r[c * h + d] += inj1_f[c] * l1_ffn_out[d];
                }
            }

            if ti + 1 == m {
                let (head_in, _) = self.output_hc.read(&r, h, hc, self.eps);
                last_logits = self.lm_head.matvec(&head_in);
            }
            st.pos += 1;
        }

        if m >= 2 {
            st.ple_prev = [tokens[m - 2] as i32, tokens[m - 1] as i32];
        } else if m == 1 {
            st.ple_prev = [st.ple_prev[1], tokens[0] as i32];
        }

        (last_logits, vec![chosen_l0, chosen_l1])
    }

    fn ple_prev_at(&self, st: &Qwen4ExpCpuState, chunk: &[u32], ti: usize, back: usize) -> i32 {
        if ti >= back {
            chunk[ti - back] as i32
        } else {
            let rem = back - ti;
            if rem == 1 {
                st.ple_prev[1]
            } else if rem == 2 {
                st.ple_prev[0]
            } else {
                -1
            }
        }
    }
}

fn build_biased_router(
    h: usize,
    n_exp: usize,
    hot_a: usize,
    hot_b: usize,
    rng: &mut u64,
) -> QuantMat {
    let mut vals = vec![0.0f32; n_exp * h];
    for e in 0..n_exp {
        let bias_mag = if e == hot_a || e == hot_b { 0.45 } else { 0.04 };
        for c in 0..h {
            let v = if (e == hot_a && c % 2 == 0) || (e == hot_b && c % 2 == 1) {
                bias_mag
            } else {
                lcg_f32(rng) * 0.03
            };
            vals[e * h + c] = v;
        }
    }
    QuantMat::from_f32(n_exp, h, &vals)
}

fn create_synthetic_qwen4exp_sharded_gguf(
    dir: &Path,
    seed: u64,
    hot_experts: (usize, usize),
) -> (PathBuf, SynthQwen4ExpRef) {
    let mut rng = seed;
    let h = 256usize;
    let vocab = 256usize;
    let hc = 4usize;
    let hc_lr = 32usize;
    let hc_dim = hc * h;
    let n_exp = 8usize;
    let top_k = 2usize;
    let eff = 256usize;
    let sh_ff = 256usize;
    let gdn_qk_heads = 2usize;
    let gdn_v_heads = 4usize;
    let gdn_hd = 64usize;
    let gdn_conv_ch = (2 * gdn_qk_heads + gdn_v_heads) * gdn_hd;
    let gdn_inner = gdn_v_heads * gdn_hd;
    let qsa_nq = 4usize;
    let qsa_nkv = 2usize;
    let qsa_hd = 64usize;
    let qsa_idx_h = 2usize;
    let qsa_idx_d = 64usize;
    let qsa_compress = 4usize;
    let qsa_top_k = 8usize;
    let ple_head_dim = 128usize;
    let ple_heads = 2usize;
    let ple_in_dim = ple_heads * ple_head_dim;
    let ple_rows = 128usize;
    let ple_scale = 0.125f32;
    let eps = 1e-6f32;
    let theta = 10_000_000.0f32;
    let rotary_dim = 64usize;
    let mrope_sections = [11u32, 11, 10];
    let ple_mults = [10007u64, 20011, 30013];
    let ple_vocabs = [64u64, 64];
    let ple_offsets = [0u64, 64];
    let ple_eos = 250i32;

    let embed = QuantMat::gen_q8_0(vocab, h, 0.008, &mut rng);
    let lm_head = QuantMat::gen_q8_0(vocab, h, 0.004, &mut rng);

    let mut ple_raw = vec![0u8; ple_rows * ple_head_dim];
    let mut ple_deq = vec![0.0f32; ple_rows * ple_head_dim];
    for i in 0..ple_raw.len() {
        let code = f32_to_fp8_e4m3_host((lcg_f32(&mut rng) * 0.5) / ple_scale);
        ple_raw[i] = code;
        ple_deq[i] = fp8_e4m3_to_f32(code) * ple_scale;
    }

    let ple_key = QuantMat::gen_q8_0(hc_dim, ple_in_dim, 0.002, &mut rng);
    let ple_val = QuantMat::gen_q8_0(h, ple_in_dim, 0.002, &mut rng);
    let ple_norm_k: Vec<f32> = (0..hc_dim)
        .map(|_| 0.8 + 0.3 * lcg_f32(&mut rng).abs())
        .collect();
    let ple_norm_q: Vec<f32> = (0..hc_dim)
        .map(|_| 0.8 + 0.3 * lcg_f32(&mut rng).abs())
        .collect();
    let ple_norm_c: Vec<f32> = (0..hc_dim)
        .map(|_| 0.8 + 0.3 * lcg_f32(&mut rng).abs())
        .collect();
    let ple_conv_f32: Vec<f32> = (0..hc_dim * 4).map(|_| lcg_f32(&mut rng) * 0.25).collect();
    let (ple_conv_raw, ple_conv_w) = f16_vec_bytes(&ple_conv_f32);

    let mk_hc_merged_bf16 = |rng: &mut u64| -> (Vec<f32>, Vec<u8>, QuantMat, SynthHcRef) {
        let norm: Vec<f32> = (0..hc_dim)
            .map(|_| 0.85 + 0.3 * lcg_f32(rng).abs())
            .collect();
        let di = QuantMat::gen_bf16(hc_lr + hc, hc_dim, 0.06, rng);
        let up = QuantMat::gen_bf16(hc_dim, hc_lr, 0.08, rng);
        let down_bytes = hc_lr * hc_dim * 2;
        let down = QuantMat {
            ggml_type: 30,
            rows: hc_lr,
            cols: hc_dim,
            raw: di.raw[..down_bytes].to_vec(),
        };
        let inject = QuantMat {
            ggml_type: 30,
            rows: hc,
            cols: hc_dim,
            raw: di.raw[down_bytes..].to_vec(),
        };
        let norm_raw = f32_vec_bytes(&norm);
        let r = SynthHcRef {
            norm,
            down,
            up: up.clone(),
            inject: Some(inject),
        };
        (Vec::new(), norm_raw, di, r)
    };
    let (_, l0_hca_n_raw, l0_hca_di, l0_hc_attn) = mk_hc_merged_bf16(&mut rng);
    let l0_hca_up_raw = l0_hc_attn.up.raw.clone();

    let l0_hcf_norm: Vec<f32> = (0..hc_dim)
        .map(|_| 0.85 + 0.3 * lcg_f32(&mut rng).abs())
        .collect();
    let l0_hcf_di = QuantMat::gen_f16(hc_lr + hc, hc_dim, 0.06, &mut rng);
    let l0_hcf_up = QuantMat::gen_f16(hc_dim, hc_lr, 0.08, &mut rng);
    let l0_hcf_down_bytes = hc_lr * hc_dim * 2;
    let l0_hc_ffn = SynthHcRef {
        norm: l0_hcf_norm.clone(),
        down: QuantMat {
            ggml_type: 1,
            rows: hc_lr,
            cols: hc_dim,
            raw: l0_hcf_di.raw[..l0_hcf_down_bytes].to_vec(),
        },
        up: l0_hcf_up.clone(),
        inject: Some(QuantMat {
            ggml_type: 1,
            rows: hc,
            cols: hc_dim,
            raw: l0_hcf_di.raw[l0_hcf_down_bytes..].to_vec(),
        }),
    };

    let l0_qkv_gate = QuantMat::gen_q4k(gdn_conv_ch + gdn_inner, h, 0.0008, &mut rng);
    let l0_ba = QuantMat::gen_bf16(2 * gdn_v_heads, h, 0.06, &mut rng);
    let l0_conv_w: Vec<f32> = (0..gdn_conv_ch * 4)
        .map(|_| lcg_f32(&mut rng) * 0.25)
        .collect();
    let l0_dt_bias: Vec<f32> = (0..gdn_v_heads).map(|_| lcg_f32(&mut rng) * 0.2).collect();
    let l0_ssm_a: Vec<f32> = (0..gdn_v_heads)
        .map(|_| -(-1.2 + 0.4 * lcg_f32(&mut rng)).exp())
        .collect();
    let l0_ssm_norm: Vec<f32> = (0..gdn_hd)
        .map(|_| 0.8 + 0.3 * lcg_f32(&mut rng).abs())
        .collect();
    let l0_ssm_out = QuantMat::gen_q4k(h, gdn_inner, 0.0008, &mut rng);

    let l0_router = build_biased_router(h, n_exp, hot_experts.0, hot_experts.1, &mut rng);
    let mut l0_gates = Vec::with_capacity(n_exp);
    let mut l0_ups = Vec::with_capacity(n_exp);
    let mut l0_downs = Vec::with_capacity(n_exp);
    let mut l0_gate_blob = Vec::new();
    let mut l0_up_blob = Vec::new();
    let mut l0_down_blob = Vec::new();
    for _ in 0..n_exp {
        let g = QuantMat::gen_q4k(eff, h, 0.0007, &mut rng);
        let u = QuantMat::gen_q4k(eff, h, 0.0007, &mut rng);
        let d = QuantMat::gen_q8_0(h, eff, 0.0012, &mut rng);
        l0_gate_blob.extend_from_slice(&g.raw);
        l0_up_blob.extend_from_slice(&u.raw);
        l0_down_blob.extend_from_slice(&d.raw);
        l0_gates.push(g);
        l0_ups.push(u);
        l0_downs.push(d);
    }
    let l0_sh_g = QuantMat::gen_q4k(sh_ff, h, 0.0007, &mut rng);
    let l0_sh_u = QuantMat::gen_q4k(sh_ff, h, 0.0007, &mut rng);
    let l0_sh_d = QuantMat::gen_q8_0(h, sh_ff, 0.0012, &mut rng);
    let l0_sh_gi: Vec<f32> = (0..h).map(|_| lcg_f32(&mut rng) * 0.1).collect();
    let l0_moe = SynthMoeRef {
        router: l0_router.clone(),
        gates: l0_gates,
        ups: l0_ups,
        downs: l0_downs,
        shexp_gate: Some(l0_sh_g.clone()),
        shexp_up: Some(l0_sh_u.clone()),
        shexp_down: Some(l0_sh_d.clone()),
        shexp_gate_inp: Some(l0_sh_gi.clone()),
        top_k,
    };

    let l1_hca_norm: Vec<f32> = (0..hc_dim)
        .map(|_| 0.85 + 0.3 * lcg_f32(&mut rng).abs())
        .collect();
    let l1_hca_down = QuantMat::gen_bf16(hc_lr, hc_dim, 0.06, &mut rng);
    let l1_hca_up = QuantMat::gen_bf16(hc_dim, hc_lr, 0.08, &mut rng);
    let l1_hca_inj = QuantMat::gen_bf16(hc, hc_dim, 0.06, &mut rng);
    let l1_hc_attn = SynthHcRef {
        norm: l1_hca_norm.clone(),
        down: l1_hca_down.clone(),
        up: l1_hca_up.clone(),
        inject: Some(l1_hca_inj.clone()),
    };

    let l1_hcf_norm: Vec<f32> = (0..hc_dim)
        .map(|_| 0.85 + 0.3 * lcg_f32(&mut rng).abs())
        .collect();
    let l1_hcf_down_v: Vec<f32> = (0..hc_lr * hc_dim)
        .map(|_| lcg_f32(&mut rng) * 0.06)
        .collect();
    let l1_hcf_down = QuantMat::from_f32(hc_lr, hc_dim, &l1_hcf_down_v);
    let l1_hcf_up = QuantMat::gen_bf16(hc_dim, hc_lr, 0.08, &mut rng);
    let l1_hcf_inj = QuantMat::gen_bf16(hc, hc_dim, 0.06, &mut rng);
    let l1_hc_ffn = SynthHcRef {
        norm: l1_hcf_norm.clone(),
        down: l1_hcf_down.clone(),
        up: l1_hcf_up.clone(),
        inject: Some(l1_hcf_inj.clone()),
    };

    let l1_q_gate = QuantMat::gen_q4k(2 * qsa_nq * qsa_hd, h, 0.0008, &mut rng);
    let l1_k = QuantMat::gen_q8_0(qsa_nkv * qsa_hd, h, 0.0018, &mut rng);
    let l1_v = QuantMat::gen_q8_0(qsa_nkv * qsa_hd, h, 0.0018, &mut rng);
    let l1_o = QuantMat::gen_q4k(h, qsa_nq * qsa_hd, 0.0008, &mut rng);
    let l1_q_norm: Vec<f32> = (0..qsa_hd)
        .map(|_| 0.85 + 0.3 * lcg_f32(&mut rng).abs())
        .collect();
    let l1_k_norm: Vec<f32> = (0..qsa_hd)
        .map(|_| 0.85 + 0.3 * lcg_f32(&mut rng).abs())
        .collect();
    let l1_idx_q = QuantMat::gen_q8_0(qsa_idx_h * qsa_idx_d, h, 0.002, &mut rng);
    let l1_idx_k = QuantMat::gen_q8_0(qsa_idx_d, h, 0.002, &mut rng);
    let l1_idx_qn: Vec<f32> = (0..qsa_idx_d)
        .map(|_| 0.85 + 0.3 * lcg_f32(&mut rng).abs())
        .collect();
    let l1_idx_kn: Vec<f32> = (0..qsa_idx_d)
        .map(|_| 0.85 + 0.3 * lcg_f32(&mut rng).abs())
        .collect();

    let l1_router = build_biased_router(h, n_exp, hot_experts.0, hot_experts.1, &mut rng);
    let mut l1_gates = Vec::with_capacity(n_exp);
    let mut l1_ups = Vec::with_capacity(n_exp);
    let mut l1_downs = Vec::with_capacity(n_exp);
    let mut l1_gate_up_blob = Vec::new();
    let mut l1_down_blob = Vec::new();
    for _ in 0..n_exp {
        let g = QuantMat::gen_q4k(eff, h, 0.0007, &mut rng);
        let u = QuantMat::gen_q4k(eff, h, 0.0007, &mut rng);
        let d = QuantMat::gen_q4k(h, eff, 0.0007, &mut rng);
        l1_gate_up_blob.extend_from_slice(&g.raw);
        l1_gate_up_blob.extend_from_slice(&u.raw);
        l1_down_blob.extend_from_slice(&d.raw);
        l1_gates.push(g);
        l1_ups.push(u);
        l1_downs.push(d);
    }
    let l1_sh_g = QuantMat::gen_q4k(sh_ff, h, 0.0007, &mut rng);
    let l1_sh_u = QuantMat::gen_q4k(sh_ff, h, 0.0007, &mut rng);
    let l1_sh_d = QuantMat::gen_q8_0(h, sh_ff, 0.0012, &mut rng);
    let l1_moe = SynthMoeRef {
        router: l1_router.clone(),
        gates: l1_gates,
        ups: l1_ups,
        downs: l1_downs,
        shexp_gate: Some(l1_sh_g.clone()),
        shexp_up: Some(l1_sh_u.clone()),
        shexp_down: Some(l1_sh_d.clone()),
        shexp_gate_inp: None,
        top_k,
    };

    let out_hc_norm: Vec<f32> = (0..hc_dim)
        .map(|_| 0.85 + 0.3 * lcg_f32(&mut rng).abs())
        .collect();
    let out_hc_down = QuantMat::gen_bf16(hc_lr, hc_dim, 0.06, &mut rng);
    let out_hc_up = QuantMat::gen_bf16(hc_dim, hc_lr, 0.08, &mut rng);
    let output_hc = SynthHcRef {
        norm: out_hc_norm.clone(),
        down: out_hc_down.clone(),
        up: out_hc_up.clone(),
        inject: None,
    };

    let shard0_tensors: Vec<(&str, Vec<u64>, u32, Vec<u8>)> = vec![
        (
            "token_embd.weight",
            vec![h as u64, vocab as u64],
            embed.ggml_type,
            embed.raw.clone(),
        ),
        (
            "per_layer_token_embd.weight",
            vec![ple_head_dim as u64, ple_rows as u64],
            43,
            ple_raw,
        ),
        (
            "per_layer_token_embd.scale",
            vec![1],
            0,
            ple_scale.to_le_bytes().to_vec(),
        ),
        (
            "blk.0.ple_key.weight",
            vec![ple_in_dim as u64, hc_dim as u64],
            ple_key.ggml_type,
            ple_key.raw.clone(),
        ),
        (
            "blk.0.ple_value.weight",
            vec![ple_in_dim as u64, h as u64],
            ple_val.ggml_type,
            ple_val.raw.clone(),
        ),
        (
            "blk.0.ple_norm_key.weight",
            vec![hc_dim as u64],
            0,
            f32_vec_bytes(&ple_norm_k),
        ),
        (
            "blk.0.ple_norm_query.weight",
            vec![hc_dim as u64],
            0,
            f32_vec_bytes(&ple_norm_q),
        ),
        (
            "blk.0.ple_norm_conv.weight",
            vec![hc_dim as u64],
            0,
            f32_vec_bytes(&ple_norm_c),
        ),
        (
            "blk.0.ple_conv1d.weight",
            vec![4, hc_dim as u64],
            1,
            ple_conv_raw,
        ),
        (
            "blk.0.hc_attn_norm.weight",
            vec![hc_dim as u64],
            0,
            l0_hca_n_raw,
        ),
        (
            "blk.0.hc_attn_down_inject.weight",
            vec![hc_dim as u64, (hc_lr + hc) as u64],
            l0_hca_di.ggml_type,
            l0_hca_di.raw.clone(),
        ),
        (
            "blk.0.hc_attn_up.weight",
            vec![hc_lr as u64, hc_dim as u64],
            30,
            l0_hca_up_raw,
        ),
        (
            "blk.0.hc_ffn_norm.weight",
            vec![hc_dim as u64],
            0,
            f32_vec_bytes(&l0_hcf_norm),
        ),
        (
            "blk.0.hc_ffn_down_inject.weight",
            vec![hc_dim as u64, (hc_lr + hc) as u64],
            l0_hcf_di.ggml_type,
            l0_hcf_di.raw.clone(),
        ),
        (
            "blk.0.hc_ffn_up.weight",
            vec![hc_lr as u64, hc_dim as u64],
            l0_hcf_up.ggml_type,
            l0_hcf_up.raw.clone(),
        ),
        (
            "blk.0.attn_qkv_gate.weight",
            vec![h as u64, (gdn_conv_ch + gdn_inner) as u64],
            l0_qkv_gate.ggml_type,
            l0_qkv_gate.raw.clone(),
        ),
        (
            "blk.0.ssm_beta_alpha.weight",
            vec![h as u64, (2 * gdn_v_heads) as u64],
            l0_ba.ggml_type,
            l0_ba.raw.clone(),
        ),
        (
            "blk.0.ssm_conv1d.weight",
            vec![4, gdn_conv_ch as u64],
            0,
            f32_vec_bytes(&l0_conv_w),
        ),
        (
            "blk.0.ssm_dt.bias",
            vec![gdn_v_heads as u64],
            0,
            f32_vec_bytes(&l0_dt_bias),
        ),
        (
            "blk.0.ssm_a",
            vec![gdn_v_heads as u64],
            0,
            f32_vec_bytes(&l0_ssm_a),
        ),
        (
            "blk.0.ssm_norm.weight",
            vec![gdn_hd as u64],
            0,
            f32_vec_bytes(&l0_ssm_norm),
        ),
        (
            "blk.0.ssm_out.weight",
            vec![gdn_inner as u64, h as u64],
            l0_ssm_out.ggml_type,
            l0_ssm_out.raw.clone(),
        ),
        (
            "blk.0.ffn_gate_inp.weight",
            vec![h as u64, n_exp as u64],
            l0_router.ggml_type,
            l0_router.raw.clone(),
        ),
        (
            "blk.0.ffn_gate_exps.weight",
            vec![h as u64, eff as u64, n_exp as u64],
            12,
            l0_gate_blob,
        ),
        (
            "blk.0.ffn_up_exps.weight",
            vec![h as u64, eff as u64, n_exp as u64],
            12,
            l0_up_blob,
        ),
        (
            "blk.0.ffn_down_exps.weight",
            vec![eff as u64, h as u64, n_exp as u64],
            8,
            l0_down_blob,
        ),
        (
            "blk.0.ffn_gate_shexp.weight",
            vec![h as u64, sh_ff as u64],
            l0_sh_g.ggml_type,
            l0_sh_g.raw.clone(),
        ),
        (
            "blk.0.ffn_up_shexp.weight",
            vec![h as u64, sh_ff as u64],
            l0_sh_u.ggml_type,
            l0_sh_u.raw.clone(),
        ),
        (
            "blk.0.ffn_down_shexp.weight",
            vec![sh_ff as u64, h as u64],
            l0_sh_d.ggml_type,
            l0_sh_d.raw.clone(),
        ),
        (
            "blk.0.ffn_gate_inp_shexp.weight",
            vec![h as u64],
            0,
            f32_vec_bytes(&l0_sh_gi),
        ),
    ];

    let shard1_tensors: Vec<(&str, Vec<u64>, u32, Vec<u8>)> = vec![
        (
            "blk.1.hc_attn_norm.weight",
            vec![hc_dim as u64],
            0,
            f32_vec_bytes(&l1_hca_norm),
        ),
        (
            "blk.1.hc_attn_down.weight",
            vec![hc_dim as u64, hc_lr as u64],
            l1_hca_down.ggml_type,
            l1_hca_down.raw.clone(),
        ),
        (
            "blk.1.hc_attn_up.weight",
            vec![hc_lr as u64, hc_dim as u64],
            l1_hca_up.ggml_type,
            l1_hca_up.raw.clone(),
        ),
        (
            "blk.1.hc_attn_inject.weight",
            vec![hc_dim as u64, hc as u64],
            l1_hca_inj.ggml_type,
            l1_hca_inj.raw.clone(),
        ),
        (
            "blk.1.hc_ffn_norm.weight",
            vec![hc_dim as u64],
            0,
            f32_vec_bytes(&l1_hcf_norm),
        ),
        (
            "blk.1.hc_ffn_down.weight",
            vec![hc_dim as u64, hc_lr as u64],
            l1_hcf_down.ggml_type,
            l1_hcf_down.raw.clone(),
        ),
        (
            "blk.1.hc_ffn_up.weight",
            vec![hc_lr as u64, hc_dim as u64],
            l1_hcf_up.ggml_type,
            l1_hcf_up.raw.clone(),
        ),
        (
            "blk.1.hc_ffn_inject.weight",
            vec![hc_dim as u64, hc as u64],
            l1_hcf_inj.ggml_type,
            l1_hcf_inj.raw.clone(),
        ),
        (
            "blk.1.attn_q.weight",
            vec![h as u64, (2 * qsa_nq * qsa_hd) as u64],
            l1_q_gate.ggml_type,
            l1_q_gate.raw.clone(),
        ),
        (
            "blk.1.attn_k.weight",
            vec![h as u64, (qsa_nkv * qsa_hd) as u64],
            l1_k.ggml_type,
            l1_k.raw.clone(),
        ),
        (
            "blk.1.attn_v.weight",
            vec![h as u64, (qsa_nkv * qsa_hd) as u64],
            l1_v.ggml_type,
            l1_v.raw.clone(),
        ),
        (
            "blk.1.attn_output.weight",
            vec![(qsa_nq * qsa_hd) as u64, h as u64],
            l1_o.ggml_type,
            l1_o.raw.clone(),
        ),
        (
            "blk.1.attn_q_norm.weight",
            vec![qsa_hd as u64],
            0,
            f32_vec_bytes(&l1_q_norm),
        ),
        (
            "blk.1.attn_k_norm.weight",
            vec![qsa_hd as u64],
            0,
            f32_vec_bytes(&l1_k_norm),
        ),
        (
            "blk.1.indexer.q_proj.weight",
            vec![h as u64, (qsa_idx_h * qsa_idx_d) as u64],
            l1_idx_q.ggml_type,
            l1_idx_q.raw.clone(),
        ),
        (
            "blk.1.indexer.k_proj.weight",
            vec![h as u64, qsa_idx_d as u64],
            l1_idx_k.ggml_type,
            l1_idx_k.raw.clone(),
        ),
        (
            "blk.1.indexer.q_norm.weight",
            vec![qsa_idx_d as u64],
            0,
            f32_vec_bytes(&l1_idx_qn),
        ),
        (
            "blk.1.indexer.k_norm.weight",
            vec![qsa_idx_d as u64],
            0,
            f32_vec_bytes(&l1_idx_kn),
        ),
        (
            "blk.1.ffn_gate_inp.weight",
            vec![h as u64, n_exp as u64],
            l1_router.ggml_type,
            l1_router.raw.clone(),
        ),
        (
            "blk.1.ffn_gate_up_exps.weight",
            vec![h as u64, (2 * eff) as u64, n_exp as u64],
            12,
            l1_gate_up_blob,
        ),
        (
            "blk.1.ffn_down_exps.weight",
            vec![eff as u64, h as u64, n_exp as u64],
            12,
            l1_down_blob,
        ),
        (
            "blk.1.ffn_gate_shexp.weight",
            vec![h as u64, sh_ff as u64],
            l1_sh_g.ggml_type,
            l1_sh_g.raw.clone(),
        ),
        (
            "blk.1.ffn_up_shexp.weight",
            vec![h as u64, sh_ff as u64],
            l1_sh_u.ggml_type,
            l1_sh_u.raw.clone(),
        ),
        (
            "blk.1.ffn_down_shexp.weight",
            vec![sh_ff as u64, h as u64],
            l1_sh_d.ggml_type,
            l1_sh_d.raw.clone(),
        ),
        (
            "output_hc_norm.weight",
            vec![hc_dim as u64],
            0,
            f32_vec_bytes(&out_hc_norm),
        ),
        (
            "output_hc_down.weight",
            vec![hc_dim as u64, hc_lr as u64],
            out_hc_down.ggml_type,
            out_hc_down.raw.clone(),
        ),
        (
            "output_hc_up.weight",
            vec![hc_lr as u64, hc_dim as u64],
            out_hc_up.ggml_type,
            out_hc_up.raw.clone(),
        ),
        (
            "output.weight",
            vec![h as u64, vocab as u64],
            lm_head.ggml_type,
            lm_head.raw.clone(),
        ),
    ];

    let total_tensors = (shard0_tensors.len() + shard1_tensors.len()) as i32;
    let vocab_tokens = build_vocab_tokens(vocab);
    let empty_merges: Vec<String> = Vec::new();

    let shard0_kvs: Vec<(&str, GgufValueType, Vec<u8>)> = vec![
        (
            "general.architecture",
            GgufValueType::String,
            kv_str("qwen4exp"),
        ),
        (
            "general.name",
            GgufValueType::String,
            kv_str("synth-qwen4exp"),
        ),
        ("split.no", GgufValueType::U16, 0u16.to_le_bytes().to_vec()),
        (
            "split.count",
            GgufValueType::U16,
            2u16.to_le_bytes().to_vec(),
        ),
        (
            "split.tensors.count",
            GgufValueType::I32,
            total_tensors.to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.embedding_length",
            GgufValueType::U32,
            (h as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.block_count",
            GgufValueType::U32,
            2u32.to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.vocab_size",
            GgufValueType::U32,
            (vocab as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.context_length",
            GgufValueType::U32,
            256u32.to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.attention.layer_norm_rms_epsilon",
            GgufValueType::F32,
            eps.to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.rope.freq_base",
            GgufValueType::F32,
            theta.to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.rope.dimension_count",
            GgufValueType::U32,
            (rotary_dim as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.rope.dimension_sections",
            GgufValueType::Array,
            kv_u32_arr(&[11, 11, 10, 0]),
        ),
        (
            "qwen4exp.rope.mrope_interleaved",
            GgufValueType::Bool,
            vec![1u8],
        ),
        (
            "qwen4exp.hyper_connection.count",
            GgufValueType::U32,
            (hc as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.hyper_connection.low_rank",
            GgufValueType::U32,
            (hc_lr as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.expert_count",
            GgufValueType::U32,
            (n_exp as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.expert_used_count",
            GgufValueType::U32,
            (top_k as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.expert_feed_forward_length",
            GgufValueType::U32,
            (eff as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.expert_shared_feed_forward_length",
            GgufValueType::U32,
            (sh_ff as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.ssm.conv_kernel",
            GgufValueType::U32,
            4u32.to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.ssm.inner_size",
            GgufValueType::U32,
            (gdn_inner as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.ssm.state_size",
            GgufValueType::U32,
            (gdn_hd as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.ssm.time_step_rank",
            GgufValueType::U32,
            (gdn_v_heads as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.ssm.group_count",
            GgufValueType::U32,
            (gdn_qk_heads as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.attention.head_count",
            GgufValueType::U32,
            (qsa_nq as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.attention.head_count_kv",
            GgufValueType::U32,
            (qsa_nkv as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.attention.key_length",
            GgufValueType::U32,
            (qsa_hd as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.attention.value_length",
            GgufValueType::U32,
            (qsa_hd as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.full_attention_interval",
            GgufValueType::U32,
            2u32.to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.attention.compress_ratios",
            GgufValueType::Array,
            kv_u32_arr(&[0, qsa_compress as u32]),
        ),
        (
            "qwen4exp.attention.indexer.head_count",
            GgufValueType::U32,
            (qsa_idx_h as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.attention.indexer.key_length",
            GgufValueType::U32,
            (qsa_idx_d as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.attention.indexer.top_k",
            GgufValueType::U32,
            (qsa_top_k as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.ple.layers",
            GgufValueType::Array,
            kv_u32_arr(&[0]),
        ),
        (
            "qwen4exp.ple.ngram_size",
            GgufValueType::U32,
            3u32.to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.ple.heads_per_ngram",
            GgufValueType::U32,
            1u32.to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.ple.conv_kernel",
            GgufValueType::U32,
            4u32.to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.ple.layer_multipliers",
            GgufValueType::Array,
            kv_u64_arr(&ple_mults),
        ),
        (
            "qwen4exp.ple.head_offsets",
            GgufValueType::Array,
            kv_u64_arr(&ple_offsets),
        ),
        (
            "qwen4exp.ple.head_vocab_sizes",
            GgufValueType::Array,
            kv_u64_arr(&ple_vocabs),
        ),
        (
            "qwen4exp.ple.eos_token_id",
            GgufValueType::U32,
            (ple_eos as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.embedding_length_per_layer_input",
            GgufValueType::U32,
            (ple_head_dim as u32).to_le_bytes().to_vec(),
        ),
        (
            "tokenizer.ggml.model",
            GgufValueType::String,
            kv_str("gpt2"),
        ),
        (
            "tokenizer.ggml.tokens",
            GgufValueType::Array,
            kv_str_arr(&vocab_tokens),
        ),
        (
            "tokenizer.ggml.merges",
            GgufValueType::Array,
            kv_str_arr(&empty_merges),
        ),
        (
            "tokenizer.ggml.bos_token_id",
            GgufValueType::U32,
            250u32.to_le_bytes().to_vec(),
        ),
        (
            "tokenizer.ggml.eos_token_id",
            GgufValueType::U32,
            252u32.to_le_bytes().to_vec(),
        ),
    ];

    let shard1_kvs: Vec<(&str, GgufValueType, Vec<u8>)> = vec![
        ("split.no", GgufValueType::U16, 1u16.to_le_bytes().to_vec()),
        (
            "split.count",
            GgufValueType::U16,
            2u16.to_le_bytes().to_vec(),
        ),
        (
            "split.tensors.count",
            GgufValueType::I32,
            total_tensors.to_le_bytes().to_vec(),
        ),
    ];

    let p0 = dir.join("qwen4exp-00001-of-00002.gguf");
    let p1 = dir.join("qwen4exp-00002-of-00002.gguf");
    fs::write(&p0, build_synthetic_gguf(&shard0_kvs, &shard0_tensors)).unwrap();
    fs::write(&p1, build_synthetic_gguf(&shard1_kvs, &shard1_tensors)).unwrap();

    let cpu_ref = SynthQwen4ExpRef {
        h,
        hc,
        vocab,
        eps,
        theta,
        rotary_dim,
        mrope_sections,
        embed,
        lm_head,
        output_hc,
        ple_table_deq: ple_deq,
        ple_head_dim,
        ple_heads,
        ple_mults,
        ple_vocabs,
        ple_offsets,
        ple_eos,
        ple_conv_k: 4,
        ple_conv_d: 3,
        ple_key,
        ple_val,
        ple_norm_k,
        ple_norm_q,
        ple_norm_c,
        ple_conv_w,
        l0_hc_attn,
        l0_qkv_gate,
        l0_ba,
        l0_conv_w,
        l0_dt_bias,
        l0_ssm_a,
        l0_ssm_norm,
        l0_ssm_out,
        l0_hc_ffn,
        l0_moe,
        l1_hc_attn,
        l1_q_gate,
        l1_k,
        l1_v,
        l1_o,
        l1_q_norm,
        l1_k_norm,
        l1_idx_q,
        l1_idx_k,
        l1_idx_qn,
        l1_idx_kn,
        l1_hc_ffn,
        l1_moe,
        gdn_qk_heads,
        gdn_v_heads,
        gdn_hd,
        qsa_nq,
        qsa_nkv,
        qsa_hd,
        qsa_idx_h,
        qsa_idx_d,
        qsa_compress,
        qsa_top_k_blocks: qsa_top_k / qsa_compress,
    };

    (p0, cpu_ref)
}

struct SynthQwen3MoeLayerRef {
    attn_norm: Vec<f32>,
    q_proj: QuantMat,
    k_proj: QuantMat,
    v_proj: QuantMat,
    o_proj: QuantMat,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    moe: SynthMoeRef,
}

struct SynthQwen3MoeRef {
    h: usize,
    vocab: usize,
    nq: usize,
    nkv: usize,
    hd: usize,
    eps: f32,
    theta: f32,
    embed: QuantMat,
    output_norm: Vec<f32>,
    lm_head: QuantMat,
    layers: Vec<SynthQwen3MoeLayerRef>,
}

struct Qwen3MoeCpuState {
    k_cache: Vec<Vec<Vec<f32>>>,
    v_cache: Vec<Vec<Vec<f32>>>,
    pos: usize,
}

impl Qwen3MoeCpuState {
    fn new(num_layers: usize) -> Self {
        Self {
            k_cache: (0..num_layers).map(|_| Vec::new()).collect(),
            v_cache: (0..num_layers).map(|_| Vec::new()).collect(),
            pos: 0,
        }
    }
}

impl SynthQwen3MoeRef {
    fn forward_tokens(&self, st: &mut Qwen3MoeCpuState, tokens: &[u32]) -> Vec<f32> {
        let h = self.h;
        let m = tokens.len();
        let mut last_logits = vec![0.0f32; self.vocab];
        let scale = (self.hd as f32).sqrt().recip();

        for (ti, &tok) in tokens.iter().enumerate() {
            let mut x = self.embed.dequant_row_bf16_rt(tok as usize);
            let pos = st.pos;
            for (l, lw) in self.layers.iter().enumerate() {
                let xn_raw = rms_norm_cpu(&x, &lw.attn_norm, self.eps);
                let xn: Vec<f32> = xn_raw
                    .iter()
                    .map(|&v| bf16_to_f32(f32_to_bf16(v)))
                    .collect();
                let mut q_raw = lw.q_proj.matvec(&xn);
                let mut k_raw = lw.k_proj.matvec(&xn);
                let mut v_raw = lw.v_proj.matvec(&xn);
                for v in &mut q_raw {
                    *v = bf16_to_f32(f32_to_bf16(*v));
                }
                for v in &mut k_raw {
                    *v = bf16_to_f32(f32_to_bf16(*v));
                }
                for v in &mut v_raw {
                    *v = bf16_to_f32(f32_to_bf16(*v));
                }
                for qh in 0..self.nq {
                    let sl = &mut q_raw[qh * self.hd..(qh + 1) * self.hd];
                    let normed = rms_norm_cpu(sl, &lw.q_norm, self.eps);
                    sl.copy_from_slice(&normed);
                    apply_rope_half_split_cpu(sl, self.hd, pos, self.theta);
                    for v in sl.iter_mut() {
                        *v = bf16_to_f32(f32_to_bf16(*v));
                    }
                }
                for kh in 0..self.nkv {
                    let sl = &mut k_raw[kh * self.hd..(kh + 1) * self.hd];
                    let normed = rms_norm_cpu(sl, &lw.k_norm, self.eps);
                    sl.copy_from_slice(&normed);
                    apply_rope_half_split_cpu(sl, self.hd, pos, self.theta);
                    for v in sl.iter_mut() {
                        *v = bf16_to_f32(f32_to_bf16(*v));
                    }
                }
                st.k_cache[l].push(k_raw);
                st.v_cache[l].push(v_raw);
                let cur_len = st.k_cache[l].len();

                let mut attn_out = vec![0.0f32; self.nq * self.hd];
                for qh in 0..self.nq {
                    let kvh = qh / (self.nq / self.nkv);
                    let qv = &q_raw[qh * self.hd..(qh + 1) * self.hd];
                    let scores: Vec<f32> = (0..cur_len)
                        .map(|tp| {
                            let kv = &st.k_cache[l][tp][kvh * self.hd..(kvh + 1) * self.hd];
                            let dot: f64 = qv
                                .iter()
                                .zip(kv.iter())
                                .map(|(&a, &b)| (a as f64) * (b as f64))
                                .sum();
                            (dot as f32) * scale
                        })
                        .collect();
                    let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let exps: Vec<f64> = scores.iter().map(|&s| ((s - mx) as f64).exp()).collect();
                    let sum_e: f64 = exps.iter().sum();
                    for d in 0..self.hd {
                        let mut acc = 0.0f64;
                        for (tp, &ex) in exps.iter().enumerate().take(cur_len) {
                            acc += ex * (st.v_cache[l][tp][kvh * self.hd + d] as f64);
                        }
                        attn_out[qh * self.hd + d] = bf16_to_f32(f32_to_bf16((acc / sum_e) as f32));
                    }
                }
                let o_out = lw.o_proj.matvec(&attn_out);
                for d in 0..h {
                    x[d] += o_out[d];
                }

                let fn_raw = rms_norm_cpu(&x, &lw.ffn_norm, self.eps);
                let fn_in: Vec<f32> = fn_raw
                    .iter()
                    .map(|&v| bf16_to_f32(f32_to_bf16(v)))
                    .collect();
                let (ffn_out, _) = lw.moe.forward_token(&fn_in);
                for d in 0..h {
                    x[d] += ffn_out[d];
                }
            }
            if ti + 1 == m {
                let on_raw = rms_norm_cpu(&x, &self.output_norm, self.eps);
                let on: Vec<f32> = on_raw
                    .iter()
                    .map(|&v| bf16_to_f32(f32_to_bf16(v)))
                    .collect();
                last_logits = self.lm_head.matvec(&on);
            }
            st.pos += 1;
        }
        last_logits
    }
}

fn create_synthetic_qwen3moe_gguf(
    dir: &Path,
    seed: u64,
    hot_experts: (usize, usize),
) -> (PathBuf, SynthQwen3MoeRef) {
    let mut rng = seed;
    let h = 256usize;
    let vocab = 256usize;
    let nq = 4usize;
    let nkv = 2usize;
    let hd = 64usize;
    let n_exp = 8usize;
    let top_k = 2usize;
    let eff = 256usize;
    let eps = 1e-6f32;
    let theta = 1_000_000.0f32;

    let embed = QuantMat::gen_q8_0(vocab, h, 0.008, &mut rng);
    let lm_head = QuantMat::gen_q8_0(vocab, h, 0.004, &mut rng);
    let on_f32: Vec<f32> = (0..h)
        .map(|_| 0.85 + 0.3 * lcg_f32(&mut rng).abs())
        .collect();
    let (on_raw, output_norm) = bf16_vec_bytes(&on_f32);

    let mut tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)> = vec![
        (
            "token_embd.weight".into(),
            vec![h as u64, vocab as u64],
            embed.ggml_type,
            embed.raw.clone(),
        ),
        ("output_norm.weight".into(), vec![h as u64], 30, on_raw),
        (
            "output.weight".into(),
            vec![h as u64, vocab as u64],
            lm_head.ggml_type,
            lm_head.raw.clone(),
        ),
    ];

    let mut layers = Vec::with_capacity(2);
    for l in 0..2 {
        let lp = format!("blk.{l}");
        let an_f32: Vec<f32> = (0..h)
            .map(|_| 0.85 + 0.3 * lcg_f32(&mut rng).abs())
            .collect();
        let (an_raw, attn_norm) = bf16_vec_bytes(&an_f32);
        let fn_f32: Vec<f32> = (0..h)
            .map(|_| 0.85 + 0.3 * lcg_f32(&mut rng).abs())
            .collect();
        let (fn_raw, ffn_norm) = bf16_vec_bytes(&fn_f32);
        let q_proj = QuantMat::gen_q4k(nq * hd, h, 0.0008, &mut rng);
        let k_proj = QuantMat::gen_q8_0(nkv * hd, h, 0.0018, &mut rng);
        let v_proj = QuantMat::gen_q8_0(nkv * hd, h, 0.0018, &mut rng);
        let o_proj = QuantMat::gen_q4k(h, nq * hd, 0.0008, &mut rng);
        let qn_f32: Vec<f32> = (0..hd)
            .map(|_| 0.85 + 0.3 * lcg_f32(&mut rng).abs())
            .collect();
        let (qn_raw, q_norm) = bf16_vec_bytes(&qn_f32);
        let kn_f32: Vec<f32> = (0..hd)
            .map(|_| 0.85 + 0.3 * lcg_f32(&mut rng).abs())
            .collect();
        let (kn_raw, k_norm) = bf16_vec_bytes(&kn_f32);

        let router = build_biased_router(h, n_exp, hot_experts.0, hot_experts.1, &mut rng);
        let mut gates = Vec::with_capacity(n_exp);
        let mut ups = Vec::with_capacity(n_exp);
        let mut downs = Vec::with_capacity(n_exp);
        let mut gate_blob = Vec::new();
        let mut up_blob = Vec::new();
        let mut gu_blob = Vec::new();
        let mut down_blob = Vec::new();
        for _ in 0..n_exp {
            let g = QuantMat::gen_q4k(eff, h, 0.0007, &mut rng);
            let u = QuantMat::gen_q4k(eff, h, 0.0007, &mut rng);
            let d = if l == 0 {
                QuantMat::gen_q8_0(h, eff, 0.0012, &mut rng)
            } else {
                QuantMat::gen_q4k(h, eff, 0.0007, &mut rng)
            };
            if l == 0 {
                gu_blob.extend_from_slice(&g.raw);
                gu_blob.extend_from_slice(&u.raw);
            } else {
                gate_blob.extend_from_slice(&g.raw);
                up_blob.extend_from_slice(&u.raw);
            }
            down_blob.extend_from_slice(&d.raw);
            gates.push(g);
            ups.push(u);
            downs.push(d);
        }

        tensors.push((format!("{lp}.attn_norm.weight"), vec![h as u64], 30, an_raw));
        tensors.push((format!("{lp}.ffn_norm.weight"), vec![h as u64], 30, fn_raw));
        tensors.push((
            format!("{lp}.attn_q.weight"),
            vec![h as u64, (nq * hd) as u64],
            q_proj.ggml_type,
            q_proj.raw.clone(),
        ));
        tensors.push((
            format!("{lp}.attn_k.weight"),
            vec![h as u64, (nkv * hd) as u64],
            k_proj.ggml_type,
            k_proj.raw.clone(),
        ));
        tensors.push((
            format!("{lp}.attn_v.weight"),
            vec![h as u64, (nkv * hd) as u64],
            v_proj.ggml_type,
            v_proj.raw.clone(),
        ));
        tensors.push((
            format!("{lp}.attn_output.weight"),
            vec![(nq * hd) as u64, h as u64],
            o_proj.ggml_type,
            o_proj.raw.clone(),
        ));
        tensors.push((
            format!("{lp}.attn_q_norm.weight"),
            vec![hd as u64],
            30,
            qn_raw,
        ));
        tensors.push((
            format!("{lp}.attn_k_norm.weight"),
            vec![hd as u64],
            30,
            kn_raw,
        ));
        tensors.push((
            format!("{lp}.ffn_gate_inp.weight"),
            vec![h as u64, n_exp as u64],
            router.ggml_type,
            router.raw.clone(),
        ));
        if l == 0 {
            tensors.push((
                format!("{lp}.ffn_gate_up_exps.weight"),
                vec![h as u64, (2 * eff) as u64, n_exp as u64],
                12,
                gu_blob,
            ));
            tensors.push((
                format!("{lp}.ffn_down_exps.weight"),
                vec![eff as u64, h as u64, n_exp as u64],
                8,
                down_blob,
            ));
        } else {
            tensors.push((
                format!("{lp}.ffn_gate_exps.weight"),
                vec![h as u64, eff as u64, n_exp as u64],
                12,
                gate_blob,
            ));
            tensors.push((
                format!("{lp}.ffn_up_exps.weight"),
                vec![h as u64, eff as u64, n_exp as u64],
                12,
                up_blob,
            ));
            tensors.push((
                format!("{lp}.ffn_down_exps.weight"),
                vec![eff as u64, h as u64, n_exp as u64],
                12,
                down_blob,
            ));
        }

        layers.push(SynthQwen3MoeLayerRef {
            attn_norm,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            ffn_norm,
            moe: SynthMoeRef {
                router,
                gates,
                ups,
                downs,
                shexp_gate: None,
                shexp_up: None,
                shexp_down: None,
                shexp_gate_inp: None,
                top_k,
            },
        });
    }

    let vocab_tokens = build_vocab_tokens(vocab);
    let empty_merges: Vec<String> = Vec::new();
    let kvs: Vec<(&str, GgufValueType, Vec<u8>)> = vec![
        (
            "general.architecture",
            GgufValueType::String,
            kv_str("qwen3moe"),
        ),
        (
            "general.name",
            GgufValueType::String,
            kv_str("synth-qwen3moe"),
        ),
        (
            "qwen3moe.embedding_length",
            GgufValueType::U32,
            (h as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen3moe.block_count",
            GgufValueType::U32,
            2u32.to_le_bytes().to_vec(),
        ),
        (
            "qwen3moe.vocab_size",
            GgufValueType::U32,
            (vocab as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen3moe.context_length",
            GgufValueType::U32,
            256u32.to_le_bytes().to_vec(),
        ),
        (
            "qwen3moe.attention.head_count",
            GgufValueType::U32,
            (nq as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen3moe.attention.head_count_kv",
            GgufValueType::U32,
            (nkv as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen3moe.attention.key_length",
            GgufValueType::U32,
            (hd as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen3moe.attention.layer_norm_rms_epsilon",
            GgufValueType::F32,
            eps.to_le_bytes().to_vec(),
        ),
        (
            "qwen3moe.rope.freq_base",
            GgufValueType::F32,
            theta.to_le_bytes().to_vec(),
        ),
        (
            "qwen3moe.expert_count",
            GgufValueType::U32,
            (n_exp as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen3moe.expert_used_count",
            GgufValueType::U32,
            (top_k as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen3moe.expert_feed_forward_length",
            GgufValueType::U32,
            (eff as u32).to_le_bytes().to_vec(),
        ),
        (
            "tokenizer.ggml.model",
            GgufValueType::String,
            kv_str("gpt2"),
        ),
        (
            "tokenizer.ggml.tokens",
            GgufValueType::Array,
            kv_str_arr(&vocab_tokens),
        ),
        (
            "tokenizer.ggml.merges",
            GgufValueType::Array,
            kv_str_arr(&empty_merges),
        ),
        (
            "tokenizer.ggml.bos_token_id",
            GgufValueType::U32,
            250u32.to_le_bytes().to_vec(),
        ),
        (
            "tokenizer.ggml.eos_token_id",
            GgufValueType::U32,
            252u32.to_le_bytes().to_vec(),
        ),
    ];

    let tensor_refs: Vec<(&str, Vec<u64>, u32, Vec<u8>)> = tensors
        .into_iter()
        .map(|(n, d, t, b)| (Box::leak(n.into_boxed_str()) as &str, d, t, b))
        .collect();
    let path = dir.join("qwen3moe-synth.gguf");
    fs::write(&path, build_synthetic_gguf(&kvs, &tensor_refs)).unwrap();

    let cpu_ref = SynthQwen3MoeRef {
        h,
        vocab,
        nq,
        nkv,
        hd,
        eps,
        theta,
        embed,
        output_norm,
        lm_head,
        layers,
    };
    (path, cpu_ref)
}

fn make_shared_rt() -> Option<Arc<SharedDeviceRuntime>> {
    let srt = SharedDeviceRuntime::new_lazy(
        0,
        VramBrokerConfig {
            budget_bytes: Some(64 << 20),
            headroom_bytes: 0,
            slab_bytes: 2 << 20,
            enforce_live_headroom: false,
        },
        None,
    );
    if srt.runtime().is_err() {
        return None;
    }
    Some(srt)
}

fn make_shared_bell() -> Arc<SharedMoeBell> {
    let caps = HardwareCaps::detect();
    SharedMoeBell::from_topology(&caps.cpu).unwrap()
}

#[test]
fn sm89_hybrid_moe_qwen4exp_all_vram_bf16_and_q8_kv_parity() {
    let Some(srt) = make_shared_rt() else {
        return;
    };
    let rt = srt.runtime().unwrap();
    let sm89 = srt.sm89_kernels().unwrap();
    let sm89_moe = srt.sm89_moe_kernels().unwrap();
    let gemm = srt.gemm_backend().unwrap();
    let broker = srt.vram_broker().unwrap();
    let bell = make_shared_bell();

    let dir = unique_test_dir("qwen4exp_all_vram");
    let (shard0_path, cpu_ref) = create_synthetic_qwen4exp_sharded_gguf(&dir, 0x2026_0001, (5, 6));

    let gguf = GgufFile::open(&shard0_path).unwrap();
    assert_eq!(gguf.shard_paths.len(), 2);
    assert!(HybridMoeGgufModel::is_hybrid_moe_gguf(&gguf));

    let codec = GgufChatCodec::from_gguf_path(&shard0_path).unwrap();
    let encoded = codec
        .encode_chat(&ChatRenderRequest {
            messages: vec![ChatMessage::user("hi")],
            tools: Vec::new(),
            add_generation_prompt: true,
            enable_thinking: None,
            reasoning_effort: None,
            json_schema: None,
        })
        .unwrap();
    assert!(!encoded.tokens.is_empty());

    let prompt = [12u32, 47, 83, 250, 19, 64, 105, 132, 7, 91];
    let decode_steps = 4usize;

    for &(kv_dt, kv_fmt) in &[
        (DType::Bf16, Sm89QsaKvFormat::Bf16),
        (DType::Q8_0, Sm89QsaKvFormat::Q8_0),
    ] {
        let mut model = HybridMoeGgufModel::open_gguf(
            Arc::clone(&rt),
            Arc::clone(&sm89),
            Arc::clone(&sm89_moe),
            Arc::clone(&gemm),
            &shard0_path,
            HybridMoeLoadOptions {
                max_ram_bytes: Some(256 << 20),
                max_vram_arena_bytes: Some(32 << 20),
                expert_cache_slots: Some(16),
                kv_dtype: kv_dt,
                max_context_len: 128,
                vram_broker: Some(Arc::clone(&broker)),
                shared_bell: Some(Arc::clone(&bell)),
                shared_uring: None,
                host_memory_broker: None,
            },
        )
        .unwrap();

        let prof = model.phase_profile();
        assert_eq!(prof.expert_slots_total, 16);
        assert!(prof.dense_vram_bytes > 0);
        assert!(prof.expert_cache_vram_bytes > 0);
        assert!(prof.ple_host_bytes > 0);

        let mut cpu_st = Qwen4ExpCpuState::new(&cpu_ref, kv_fmt);
        let (ref_pf_logits, _) = cpu_ref.forward_tokens(&mut cpu_st, &prompt);
        let gpu_pf = model.prefill_chunk(0, &prompt, &[]).unwrap();
        let gpu_pf_logits = gpu_pf.logits_f32.as_ref().unwrap();
        let (cos_pf, max_pf) = cos_sim_and_max_abs(&ref_pf_logits, gpu_pf_logits);
        let ref_top = argmax_f32(&ref_pf_logits);
        let gpu_top = argmax_f32(gpu_pf_logits);
        eprintln!(
            "qwen4exp_all_vram [{kv_dt:?}] prefill(m={}): cos={cos_pf:.7} max_abs={max_pf:.3e} argmax={gpu_top}=={ref_top}",
            prompt.len()
        );
        assert!(cos_pf >= 0.9999, "prefill cos={cos_pf} < 0.9999");
        assert_eq!(gpu_top, ref_top);
        assert_eq!(gpu_pf.argmax_token as usize, ref_top);

        let mut next_tok = gpu_top as u32;
        for step in 0..decode_steps {
            let (ref_dec, _) = cpu_ref.forward_tokens(&mut cpu_st, &[next_tok]);
            let gpu_dec = model.decode_one(0, next_tok, true).unwrap();
            let gpu_dec_logits = gpu_dec.logits_f32.as_ref().unwrap();
            let (cos_d, max_d) = cos_sim_and_max_abs(&ref_dec, gpu_dec_logits);
            let r_top = argmax_f32(&ref_dec);
            let g_top = argmax_f32(gpu_dec_logits);
            eprintln!(
                "qwen4exp_all_vram [{kv_dt:?}] decode[{step}]: cos={cos_d:.7} max_abs={max_d:.3e} argmax={g_top}=={r_top}"
            );
            assert!(cos_d >= 0.9999, "decode[{step}] cos={cos_d} < 0.9999");
            assert_eq!(g_top, r_top);
            next_tok = g_top as u32;
        }
        drop(model);
    }

    let mut disk_model = HybridMoeGgufModel::open_gguf(
        Arc::clone(&rt),
        Arc::clone(&sm89),
        Arc::clone(&sm89_moe),
        Arc::clone(&gemm),
        &shard0_path,
        HybridMoeLoadOptions {
            max_ram_bytes: Some(0),
            max_vram_arena_bytes: Some(16 << 20),
            expert_cache_slots: Some(4),
            kv_dtype: DType::Bf16,
            max_context_len: 128,
            vram_broker: Some(Arc::clone(&broker)),
            shared_bell: Some(Arc::clone(&bell)),
            shared_uring: None,
            host_memory_broker: None,
        },
    )
    .unwrap();
    assert_eq!(disk_model.phase_profile().ple_host_bytes, 0);
    let mut cpu_st_disk = Qwen4ExpCpuState::new(&cpu_ref, Sm89QsaKvFormat::Bf16);
    let (ref_disk_pf, _) = cpu_ref.forward_tokens(&mut cpu_st_disk, &prompt);
    let gpu_disk_pf = disk_model.prefill_chunk(0, &prompt, &[]).unwrap();
    let (cos_disk, max_disk) =
        cos_sim_and_max_abs(&ref_disk_pf, gpu_disk_pf.logits_f32.as_ref().unwrap());
    eprintln!(
        "qwen4exp_lazy_disk_ple_and_experts prefill: cos={cos_disk:.7} max_abs={max_disk:.3e} argmax={}=={}",
        gpu_disk_pf.argmax_token,
        argmax_f32(&ref_disk_pf)
    );
    assert!(cos_disk >= 0.9999);
    assert_eq!(gpu_disk_pf.argmax_token as usize, argmax_f32(&ref_disk_pf));
    drop(disk_model);

    let snap = broker.snapshot();
    assert_eq!(
        snap.total_leased_slabs(),
        0,
        "leaked VRAM broker slabs: {snap:?}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn sm89_hybrid_moe_qwen3moe_all_vram_and_hybrid_split_lfu_promotion() {
    let Some(srt) = make_shared_rt() else {
        return;
    };
    let rt = srt.runtime().unwrap();
    let sm89 = srt.sm89_kernels().unwrap();
    let sm89_moe = srt.sm89_moe_kernels().unwrap();
    let gemm = srt.gemm_backend().unwrap();
    let broker = srt.vram_broker().unwrap();
    let bell = make_shared_bell();

    let dir = unique_test_dir("qwen3moe_hybrid");
    let (gguf_path, cpu_ref) = create_synthetic_qwen3moe_gguf(&dir, 0x2026_0002, (5, 6));
    let prompt = [5u32, 18, 42, 77, 103, 129, 14, 58, 99, 11];
    let decode_steps = 8usize;

    let mut full_model = HybridMoeGgufModel::open_gguf(
        Arc::clone(&rt),
        Arc::clone(&sm89),
        Arc::clone(&sm89_moe),
        Arc::clone(&gemm),
        &gguf_path,
        HybridMoeLoadOptions {
            max_ram_bytes: Some(256 << 20),
            max_vram_arena_bytes: Some(32 << 20),
            expert_cache_slots: Some(16),
            kv_dtype: DType::Bf16,
            max_context_len: 128,
            vram_broker: Some(Arc::clone(&broker)),
            shared_bell: Some(Arc::clone(&bell)),
            shared_uring: None,
            host_memory_broker: None,
        },
    )
    .unwrap();

    let mut hybrid_model = HybridMoeGgufModel::open_gguf(
        Arc::clone(&rt),
        Arc::clone(&sm89),
        Arc::clone(&sm89_moe),
        Arc::clone(&gemm),
        &gguf_path,
        HybridMoeLoadOptions {
            max_ram_bytes: Some(256 << 20),
            max_vram_arena_bytes: Some(16 << 20),
            expert_cache_slots: Some(4),
            kv_dtype: DType::Bf16,
            max_context_len: 128,
            vram_broker: Some(Arc::clone(&broker)),
            shared_bell: Some(Arc::clone(&bell)),
            shared_uring: None,
            host_memory_broker: None,
        },
    )
    .unwrap();
    assert_eq!(hybrid_model.phase_profile().expert_slots_total, 4);

    let mut cpu_st = Qwen3MoeCpuState::new(2);
    let ref_pf = cpu_ref.forward_tokens(&mut cpu_st, &prompt);
    let full_pf = full_model.prefill_chunk(0, &prompt, &[]).unwrap();
    let hyb_pf = hybrid_model.prefill_chunk(0, &prompt, &[]).unwrap();

    let (cos_full_ref, _) = cos_sim_and_max_abs(&ref_pf, full_pf.logits_f32.as_ref().unwrap());
    let (cos_hyb_ref, _) = cos_sim_and_max_abs(&ref_pf, hyb_pf.logits_f32.as_ref().unwrap());
    let (cos_hyb_full, max_hyb_full) = cos_sim_and_max_abs(
        full_pf.logits_f32.as_ref().unwrap(),
        hyb_pf.logits_f32.as_ref().unwrap(),
    );
    let ref_top = argmax_f32(&ref_pf);
    eprintln!(
        "qwen3moe prefill: full_vs_ref={cos_full_ref:.7} hyb_vs_ref={cos_hyb_ref:.7} hyb_vs_full={cos_hyb_full:.7} max_diff={max_hyb_full:.3e} hits={} misses={}",
        hyb_pf.expert_hits, hyb_pf.expert_misses
    );
    assert!(cos_full_ref >= 0.9999);
    assert!(cos_hyb_ref >= 0.9999);
    assert!(cos_hyb_full >= 0.99995);
    assert_eq!(full_pf.argmax_token as usize, ref_top);
    assert_eq!(hyb_pf.argmax_token as usize, ref_top);
    assert!(
        hyb_pf.expert_misses > 0,
        "expected cold CPU experts on initial prefill"
    );

    let initial_hit_pct = (hyb_pf.expert_hits as f64)
        / ((hyb_pf.expert_hits + hyb_pf.expert_misses).max(1) as f64)
        * 100.0;
    let mut late_hits = 0u64;
    let mut late_misses = 0u64;
    let mut next_tok = ref_top as u32;

    for step in 0..decode_steps {
        let ref_d = cpu_ref.forward_tokens(&mut cpu_st, &[next_tok]);
        let full_d = full_model.decode_one(0, next_tok, true).unwrap();
        let hyb_d = hybrid_model.decode_one(0, next_tok, true).unwrap();
        let (c_fr, _) = cos_sim_and_max_abs(&ref_d, full_d.logits_f32.as_ref().unwrap());
        let (c_hr, _) = cos_sim_and_max_abs(&ref_d, hyb_d.logits_f32.as_ref().unwrap());
        let (c_hf, _) = cos_sim_and_max_abs(
            full_d.logits_f32.as_ref().unwrap(),
            hyb_d.logits_f32.as_ref().unwrap(),
        );
        let r_top = argmax_f32(&ref_d);
        assert!(c_fr >= 0.9999, "qwen3moe step {step} full_vs_ref={c_fr}");
        assert!(c_hr >= 0.9999, "qwen3moe step {step} hyb_vs_ref={c_hr}");
        assert!(c_hf >= 0.99995, "qwen3moe step {step} hyb_vs_full={c_hf}");
        assert_eq!(full_d.argmax_token as usize, r_top);
        assert_eq!(hyb_d.argmax_token as usize, r_top);
        if step >= 4 {
            late_hits += hyb_d.expert_hits;
            late_misses += hyb_d.expert_misses;
        }
        next_tok = r_top as u32;
    }

    let late_hit_pct = (late_hits as f64) / ((late_hits + late_misses).max(1) as f64) * 100.0;
    let (cum_hits, cum_misses) = hybrid_model.expert_cache_stats();
    eprintln!(
        "qwen3moe LFU promotion: initial_hit_pct={initial_hit_pct:.1}% -> late_hit_pct={late_hit_pct:.1}% (cum hits={cum_hits} misses={cum_misses})"
    );
    assert!(
        late_hit_pct > initial_hit_pct,
        "expected LFU promotion to improve hit rate: initial={initial_hit_pct:.1}% late={late_hit_pct:.1}%"
    );

    drop(hybrid_model);
    drop(full_model);
    let snap = broker.snapshot();
    assert_eq!(
        snap.total_leased_slabs(),
        0,
        "leaked VRAM broker slabs: {snap:?}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn sm89_hybrid_moe_qwen4exp_partial_vram_lfu_shrink_and_warm_ram_standby() {
    let Some(srt) = make_shared_rt() else {
        return;
    };
    let rt = srt.runtime().unwrap();
    let sm89 = srt.sm89_kernels().unwrap();
    let sm89_moe = srt.sm89_moe_kernels().unwrap();
    let gemm = srt.gemm_backend().unwrap();
    let broker = srt.vram_broker().unwrap();
    let bell = make_shared_bell();

    let dir = unique_test_dir("qwen4exp_hybrid_lifecycle");
    let (shard0_path, cpu_ref) = create_synthetic_qwen4exp_sharded_gguf(&dir, 0x2026_0003, (4, 5));
    let prompt = [21u32, 33, 66, 98, 12, 44, 71, 250, 15, 88];

    let mut full_model = HybridMoeGgufModel::open_gguf(
        Arc::clone(&rt),
        Arc::clone(&sm89),
        Arc::clone(&sm89_moe),
        Arc::clone(&gemm),
        &shard0_path,
        HybridMoeLoadOptions {
            max_ram_bytes: Some(256 << 20),
            max_vram_arena_bytes: Some(32 << 20),
            expert_cache_slots: Some(16),
            kv_dtype: DType::Bf16,
            max_context_len: 128,
            vram_broker: Some(Arc::clone(&broker)),
            shared_bell: Some(Arc::clone(&bell)),
            shared_uring: None,
            host_memory_broker: None,
        },
    )
    .unwrap();

    let mut hyb_model = HybridMoeGgufModel::open_gguf(
        Arc::clone(&rt),
        Arc::clone(&sm89),
        Arc::clone(&sm89_moe),
        Arc::clone(&gemm),
        &shard0_path,
        HybridMoeLoadOptions {
            max_ram_bytes: Some(256 << 20),
            max_vram_arena_bytes: Some(16 << 20),
            expert_cache_slots: Some(4),
            kv_dtype: DType::Bf16,
            max_context_len: 128,
            vram_broker: Some(Arc::clone(&broker)),
            shared_bell: Some(Arc::clone(&bell)),
            shared_uring: None,
            host_memory_broker: None,
        },
    )
    .unwrap();
    assert_eq!(hyb_model.phase_profile().expert_slots_total, 4);

    let mut cpu_st = Qwen4ExpCpuState::new(&cpu_ref, Sm89QsaKvFormat::Bf16);
    let (ref_pf, _) = cpu_ref.forward_tokens(&mut cpu_st, &prompt);
    let full_pf = full_model.prefill_chunk(0, &prompt, &[]).unwrap();
    let hyb_pf = hyb_model.prefill_chunk(0, &prompt, &[]).unwrap();
    let (c_hr, _) = cos_sim_and_max_abs(&ref_pf, hyb_pf.logits_f32.as_ref().unwrap());
    let (c_hf, max_hf) = cos_sim_and_max_abs(
        full_pf.logits_f32.as_ref().unwrap(),
        hyb_pf.logits_f32.as_ref().unwrap(),
    );
    let ref_top = argmax_f32(&ref_pf);
    eprintln!(
        "qwen4exp hybrid prefill: hyb_vs_ref={c_hr:.7} hyb_vs_full={c_hf:.7} max_diff={max_hf:.3e} hits={} misses={}",
        hyb_pf.expert_hits, hyb_pf.expert_misses
    );
    assert!(c_hr >= 0.9999);
    assert!(c_hf >= 0.99995);
    assert_eq!(hyb_pf.argmax_token as usize, ref_top);
    assert!(hyb_pf.expert_misses > 0);

    let initial_hit_pct = (hyb_pf.expert_hits as f64)
        / ((hyb_pf.expert_hits + hyb_pf.expert_misses).max(1) as f64)
        * 100.0;
    let mut late_hits = 0u64;
    let mut late_misses = 0u64;
    let mut next_tok = ref_top as u32;
    for step in 0..8 {
        let (ref_d, _) = cpu_ref.forward_tokens(&mut cpu_st, &[next_tok]);
        let full_d = full_model.decode_one(0, next_tok, true).unwrap();
        let hyb_d = hyb_model.decode_one(0, next_tok, true).unwrap();
        let (c_hr, _) = cos_sim_and_max_abs(&ref_d, hyb_d.logits_f32.as_ref().unwrap());
        let (c_hf, _) = cos_sim_and_max_abs(
            full_d.logits_f32.as_ref().unwrap(),
            hyb_d.logits_f32.as_ref().unwrap(),
        );
        let r_top = argmax_f32(&ref_d);
        assert!(c_hr >= 0.9999, "qwen4exp hybrid step {step} vs ref={c_hr}");
        assert!(
            c_hf >= 0.99995,
            "qwen4exp hybrid step {step} vs full={c_hf}"
        );
        assert_eq!(hyb_d.argmax_token as usize, r_top);
        if step >= 4 {
            late_hits += hyb_d.expert_hits;
            late_misses += hyb_d.expert_misses;
        }
        next_tok = r_top as u32;
    }
    let late_hit_pct = (late_hits as f64) / ((late_hits + late_misses).max(1) as f64) * 100.0;
    eprintln!(
        "qwen4exp LFU promotion: initial_hit_pct={initial_hit_pct:.1}% -> late_hit_pct={late_hit_pct:.1}%"
    );
    assert!(
        late_hit_pct > initial_hit_pct,
        "qwen4exp LFU promotion did not raise hit_pct: {initial_hit_pct:.1}% -> {late_hit_pct:.1}%"
    );

    let elastic_before = hyb_model.vram_elastic_bytes();
    assert!(elastic_before > 0);
    let shrunk = hyb_model.shrink_vram_bytes(usize::MAX).unwrap();
    assert_eq!(shrunk, elastic_before);
    assert_eq!(hyb_model.vram_elastic_bytes(), 0);

    let (ref_cold, _) = cpu_ref.forward_tokens(&mut cpu_st, &[next_tok]);
    let full_cold = full_model.decode_one(0, next_tok, true).unwrap();
    let hyb_cold = hyb_model.decode_one(0, next_tok, true).unwrap();
    assert_eq!(hyb_cold.expert_hits, 0);
    assert!(hyb_cold.expert_misses > 0);
    let (c_cold_full, max_cold_full) = cos_sim_and_max_abs(
        full_cold.logits_f32.as_ref().unwrap(),
        hyb_cold.logits_f32.as_ref().unwrap(),
    );
    let (c_cold_ref, _) = cos_sim_and_max_abs(&ref_cold, hyb_cold.logits_f32.as_ref().unwrap());
    eprintln!(
        "qwen4exp post-shrink all-CPU decode: vs_full={c_cold_full:.7} max_diff={max_cold_full:.3e} vs_ref={c_cold_ref:.7}"
    );
    assert!(c_cold_full >= 0.99995);
    assert!(c_cold_ref >= 0.9999);
    assert_eq!(hyb_cold.argmax_token, full_cold.argmax_token);

    let regrown = hyb_model.regrow_vram_bytes(elastic_before).unwrap();
    assert_eq!(regrown, elastic_before);
    assert_eq!(hyb_model.vram_elastic_bytes(), elastic_before);
    assert!(hyb_model.phase_profile().expert_slots_total > 0);

    drop(full_model);

    hyb_model.reset_seq(0).unwrap();
    let pre_demote = hyb_model.prefill_chunk(0, &prompt, &[]).unwrap();
    let pre_demote_logits = pre_demote.logits_f32.unwrap();
    let vram_before_demote = hyb_model.vram_used_bytes();
    assert!(vram_before_demote > 0);

    let freed = hyb_model.demote_to_warm_ram().unwrap();
    assert_eq!(freed, vram_before_demote);
    assert!(hyb_model.is_demoted());
    assert_eq!(hyb_model.vram_used_bytes(), 0);
    assert_eq!(broker.snapshot().total_leased_slabs(), 0);

    let restored = hyb_model.promote_from_warm_ram().unwrap();
    assert!(!hyb_model.is_demoted());
    assert!(restored > 0);
    let post_promote = hyb_model.prefill_chunk(0, &prompt, &[]).unwrap();
    let post_promote_logits = post_promote.logits_f32.unwrap();
    let (cos_restore, max_restore) = cos_sim_and_max_abs(&pre_demote_logits, &post_promote_logits);
    eprintln!(
        "qwen4exp WarmRamStandby round-trip: cos={cos_restore:.7} max_abs={max_restore:.3e} argmax={}=={}",
        post_promote.argmax_token, pre_demote.argmax_token
    );
    assert!(
        cos_restore >= 0.99999,
        "WarmRamStandby cos={cos_restore} < 0.99999"
    );
    assert_eq!(post_promote.argmax_token, pre_demote.argmax_token);

    drop(hyb_model);
    let snap = broker.snapshot();
    assert_eq!(
        snap.total_leased_slabs(),
        0,
        "leaked VRAM broker slabs after drop: {snap:?}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn sm89_hybrid_moe_multichunk_prefill_partial_vram_no_dma_race() {
    let Some(srt) = make_shared_rt() else {
        return;
    };
    let rt = srt.runtime().unwrap();
    let sm89 = srt.sm89_kernels().unwrap();
    let sm89_moe = srt.sm89_moe_kernels().unwrap();
    let gemm = srt.gemm_backend().unwrap();
    let broker = srt.vram_broker().unwrap();
    let bell = make_shared_bell();

    let dir = unique_test_dir("qwen4exp_multichunk_p0_1");
    let (shard0_path, cpu_ref) = create_synthetic_qwen4exp_sharded_gguf(&dir, 0x2026_0010, (4, 5));
    let mut prompt = Vec::with_capacity(140);
    for i in 0..140usize {
        let t = ((i * 19 + 7) % 240) as u32;
        prompt.push(if i == 63 { 250 } else { t });
    }

    let mut full_model = HybridMoeGgufModel::open_gguf(
        Arc::clone(&rt),
        Arc::clone(&sm89),
        Arc::clone(&sm89_moe),
        Arc::clone(&gemm),
        &shard0_path,
        HybridMoeLoadOptions {
            max_ram_bytes: Some(256 << 20),
            max_vram_arena_bytes: Some(32 << 20),
            expert_cache_slots: Some(16),
            kv_dtype: DType::Bf16,
            max_context_len: 256,
            vram_broker: Some(Arc::clone(&broker)),
            shared_bell: Some(Arc::clone(&bell)),
            shared_uring: None,
            host_memory_broker: None,
        },
    )
    .unwrap();

    let mut hyb_model = HybridMoeGgufModel::open_gguf(
        Arc::clone(&rt),
        Arc::clone(&sm89),
        Arc::clone(&sm89_moe),
        Arc::clone(&gemm),
        &shard0_path,
        HybridMoeLoadOptions {
            max_ram_bytes: Some(256 << 20),
            max_vram_arena_bytes: Some(16 << 20),
            expert_cache_slots: Some(4),
            kv_dtype: DType::Bf16,
            max_context_len: 256,
            vram_broker: Some(Arc::clone(&broker)),
            shared_bell: Some(Arc::clone(&bell)),
            shared_uring: None,
            host_memory_broker: None,
        },
    )
    .unwrap();

    let mut cpu_st = Qwen4ExpCpuState::new(&cpu_ref, Sm89QsaKvFormat::Bf16);
    let (ref_pf, _) = cpu_ref.forward_tokens(&mut cpu_st, &prompt);
    let full_pf = full_model.prefill_chunk(0, &prompt, &[]).unwrap();
    let hyb_pf = hyb_model.prefill_chunk(0, &prompt, &[]).unwrap();

    let (c_fr, _) = cos_sim_and_max_abs(&ref_pf, full_pf.logits_f32.as_ref().unwrap());
    let (c_hr, _) = cos_sim_and_max_abs(&ref_pf, hyb_pf.logits_f32.as_ref().unwrap());
    let (c_hf, max_hf) = cos_sim_and_max_abs(
        full_pf.logits_f32.as_ref().unwrap(),
        hyb_pf.logits_f32.as_ref().unwrap(),
    );
    let ref_top = argmax_f32(&ref_pf);
    eprintln!(
        "multichunk_prefill(m={}): full_vs_ref={c_fr:.7} hyb_vs_ref={c_hr:.7} hyb_vs_full={c_hf:.7} max_diff={max_hf:.3e} hits={} misses={}",
        prompt.len(),
        hyb_pf.expert_hits,
        hyb_pf.expert_misses
    );
    assert!(c_fr >= 0.9999);
    assert!(c_hr >= 0.9999);
    assert!(c_hf >= 0.99995);
    assert_eq!(full_pf.argmax_token as usize, ref_top);
    assert_eq!(hyb_pf.argmax_token as usize, ref_top);

    let mut next_tok = ref_top as u32;
    for step in 0..2 {
        let (ref_d, _) = cpu_ref.forward_tokens(&mut cpu_st, &[next_tok]);
        let full_d = full_model.decode_one(0, next_tok, true).unwrap();
        let hyb_d = hyb_model.decode_one(0, next_tok, true).unwrap();
        let (c_hr_d, _) = cos_sim_and_max_abs(&ref_d, hyb_d.logits_f32.as_ref().unwrap());
        let (c_hf_d, _) = cos_sim_and_max_abs(
            full_d.logits_f32.as_ref().unwrap(),
            hyb_d.logits_f32.as_ref().unwrap(),
        );
        let r_top = argmax_f32(&ref_d);
        assert!(
            c_hr_d >= 0.9999,
            "multichunk decode[{step}] vs ref={c_hr_d}"
        );
        assert!(
            c_hf_d >= 0.99995,
            "multichunk decode[{step}] vs full={c_hf_d}"
        );
        assert_eq!(hyb_d.argmax_token as usize, r_top);
        next_tok = r_top as u32;
    }

    drop(hyb_model);
    drop(full_model);
    assert_eq!(broker.snapshot().total_leased_slabs(), 0);
    let _ = fs::remove_dir_all(&dir);
}

fn create_synthetic_unaligned_q8_qwen3moe_gguf(
    dir: &Path,
    seed: u64,
    hot_experts: (usize, usize),
) -> (PathBuf, SynthQwen3MoeRef) {
    let mut rng = seed;
    let h = 96usize;
    let vocab = 128usize;
    let nq = 3usize;
    let nkv = 1usize;
    let hd = 32usize;
    let n_exp = 8usize;
    let top_k = 2usize;
    let eff = 64usize;
    let eps = 1e-6f32;
    let theta = 1_000_000.0f32;

    let embed = QuantMat::gen_q8_0(vocab, h, 0.01, &mut rng);
    let lm_head = QuantMat::gen_q8_0(vocab, h, 0.006, &mut rng);
    let on_f32: Vec<f32> = (0..h)
        .map(|_| 0.85 + 0.3 * lcg_f32(&mut rng).abs())
        .collect();
    let (on_raw, output_norm) = bf16_vec_bytes(&on_f32);

    let mut tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)> = vec![
        (
            "token_embd.weight".into(),
            vec![h as u64, vocab as u64],
            embed.ggml_type,
            embed.raw.clone(),
        ),
        ("output_norm.weight".into(), vec![h as u64], 30, on_raw),
        (
            "output.weight".into(),
            vec![h as u64, vocab as u64],
            lm_head.ggml_type,
            lm_head.raw.clone(),
        ),
    ];

    let mut layers = Vec::with_capacity(2);
    for l in 0..2 {
        let lp = format!("blk.{l}");
        let an_f32: Vec<f32> = (0..h)
            .map(|_| 0.85 + 0.3 * lcg_f32(&mut rng).abs())
            .collect();
        let (an_raw, attn_norm) = bf16_vec_bytes(&an_f32);
        let fn_f32: Vec<f32> = (0..h)
            .map(|_| 0.85 + 0.3 * lcg_f32(&mut rng).abs())
            .collect();
        let (fn_raw, ffn_norm) = bf16_vec_bytes(&fn_f32);
        let q_proj = QuantMat::gen_q8_0(nq * hd, h, 0.002, &mut rng);
        let k_proj = QuantMat::gen_q8_0(nkv * hd, h, 0.002, &mut rng);
        let v_proj = QuantMat::gen_q8_0(nkv * hd, h, 0.002, &mut rng);
        let o_proj = QuantMat::gen_q8_0(h, nq * hd, 0.002, &mut rng);
        let qn_f32: Vec<f32> = (0..hd)
            .map(|_| 0.85 + 0.3 * lcg_f32(&mut rng).abs())
            .collect();
        let (qn_raw, q_norm) = bf16_vec_bytes(&qn_f32);
        let kn_f32: Vec<f32> = (0..hd)
            .map(|_| 0.85 + 0.3 * lcg_f32(&mut rng).abs())
            .collect();
        let (kn_raw, k_norm) = bf16_vec_bytes(&kn_f32);

        let router = build_biased_router(h, n_exp, hot_experts.0, hot_experts.1, &mut rng);
        let mut gates = Vec::with_capacity(n_exp);
        let mut ups = Vec::with_capacity(n_exp);
        let mut downs = Vec::with_capacity(n_exp);
        let mut gate_blob = Vec::new();
        let mut up_blob = Vec::new();
        let mut down_blob = Vec::new();
        for _ in 0..n_exp {
            let g = QuantMat::gen_q8_0(eff, h, 0.0018, &mut rng);
            let u = QuantMat::gen_q8_0(eff, h, 0.0018, &mut rng);
            let d = QuantMat::gen_q8_0(h, eff, 0.0018, &mut rng);
            assert_ne!(d.raw.len() % 256, 0);
            gate_blob.extend_from_slice(&g.raw);
            up_blob.extend_from_slice(&u.raw);
            down_blob.extend_from_slice(&d.raw);
            gates.push(g);
            ups.push(u);
            downs.push(d);
        }

        tensors.push((format!("{lp}.attn_norm.weight"), vec![h as u64], 30, an_raw));
        tensors.push((format!("{lp}.ffn_norm.weight"), vec![h as u64], 30, fn_raw));
        tensors.push((
            format!("{lp}.attn_q.weight"),
            vec![h as u64, (nq * hd) as u64],
            q_proj.ggml_type,
            q_proj.raw.clone(),
        ));
        tensors.push((
            format!("{lp}.attn_k.weight"),
            vec![h as u64, (nkv * hd) as u64],
            k_proj.ggml_type,
            k_proj.raw.clone(),
        ));
        tensors.push((
            format!("{lp}.attn_v.weight"),
            vec![h as u64, (nkv * hd) as u64],
            v_proj.ggml_type,
            v_proj.raw.clone(),
        ));
        tensors.push((
            format!("{lp}.attn_output.weight"),
            vec![(nq * hd) as u64, h as u64],
            o_proj.ggml_type,
            o_proj.raw.clone(),
        ));
        tensors.push((
            format!("{lp}.attn_q_norm.weight"),
            vec![hd as u64],
            30,
            qn_raw,
        ));
        tensors.push((
            format!("{lp}.attn_k_norm.weight"),
            vec![hd as u64],
            30,
            kn_raw,
        ));
        tensors.push((
            format!("{lp}.ffn_gate_inp.weight"),
            vec![h as u64, n_exp as u64],
            router.ggml_type,
            router.raw.clone(),
        ));
        tensors.push((
            format!("{lp}.ffn_gate_exps.weight"),
            vec![h as u64, eff as u64, n_exp as u64],
            8,
            gate_blob,
        ));
        tensors.push((
            format!("{lp}.ffn_up_exps.weight"),
            vec![h as u64, eff as u64, n_exp as u64],
            8,
            up_blob,
        ));
        tensors.push((
            format!("{lp}.ffn_down_exps.weight"),
            vec![eff as u64, h as u64, n_exp as u64],
            8,
            down_blob,
        ));

        layers.push(SynthQwen3MoeLayerRef {
            attn_norm,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            ffn_norm,
            moe: SynthMoeRef {
                router,
                gates,
                ups,
                downs,
                shexp_gate: None,
                shexp_up: None,
                shexp_down: None,
                shexp_gate_inp: None,
                top_k,
            },
        });
    }

    let kvs: Vec<(&str, GgufValueType, Vec<u8>)> = vec![
        (
            "general.architecture",
            GgufValueType::String,
            kv_str("qwen3moe"),
        ),
        (
            "general.name",
            GgufValueType::String,
            kv_str("synth-qwen3moe-unaligned"),
        ),
        (
            "qwen3moe.embedding_length",
            GgufValueType::U32,
            (h as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen3moe.block_count",
            GgufValueType::U32,
            2u32.to_le_bytes().to_vec(),
        ),
        (
            "qwen3moe.vocab_size",
            GgufValueType::U32,
            (vocab as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen3moe.context_length",
            GgufValueType::U32,
            128u32.to_le_bytes().to_vec(),
        ),
        (
            "qwen3moe.attention.head_count",
            GgufValueType::U32,
            (nq as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen3moe.attention.head_count_kv",
            GgufValueType::U32,
            (nkv as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen3moe.attention.key_length",
            GgufValueType::U32,
            (hd as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen3moe.attention.layer_norm_rms_epsilon",
            GgufValueType::F32,
            eps.to_le_bytes().to_vec(),
        ),
        (
            "qwen3moe.rope.freq_base",
            GgufValueType::F32,
            theta.to_le_bytes().to_vec(),
        ),
        (
            "qwen3moe.expert_count",
            GgufValueType::U32,
            (n_exp as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen3moe.expert_used_count",
            GgufValueType::U32,
            (top_k as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen3moe.expert_feed_forward_length",
            GgufValueType::U32,
            (eff as u32).to_le_bytes().to_vec(),
        ),
    ];
    let tensor_refs: Vec<(&str, Vec<u64>, u32, Vec<u8>)> = tensors
        .iter()
        .map(|(n, d, t, b)| (n.as_str(), d.clone(), *t, b.clone()))
        .collect();
    let path = dir.join("qwen3moe-unaligned-q8.gguf");
    fs::write(&path, build_synthetic_gguf(&kvs, &tensor_refs)).unwrap();

    let cpu_ref = SynthQwen3MoeRef {
        h,
        vocab,
        nq,
        nkv,
        hd,
        eps,
        theta,
        embed,
        output_norm,
        lm_head,
        layers,
    };
    (path, cpu_ref)
}

#[test]
fn sm89_hybrid_moe_disk_fallback_promotion_and_unaligned_down_bytes() {
    let Some(srt) = make_shared_rt() else {
        return;
    };
    let rt = srt.runtime().unwrap();
    let sm89 = srt.sm89_kernels().unwrap();
    let sm89_moe = srt.sm89_moe_kernels().unwrap();
    let gemm = srt.gemm_backend().unwrap();
    let broker = srt.vram_broker().unwrap();
    let bell = make_shared_bell();

    let dir = unique_test_dir("disk_fallback_promo_p0_2");
    let (gguf_path, cpu_ref) =
        create_synthetic_unaligned_q8_qwen3moe_gguf(&dir, 0x2026_0020, (5, 6));
    let prompt = [3u32, 11, 29, 44, 67, 81, 95, 12, 50, 73];

    let mut full_model = HybridMoeGgufModel::open_gguf(
        Arc::clone(&rt),
        Arc::clone(&sm89),
        Arc::clone(&sm89_moe),
        Arc::clone(&gemm),
        &gguf_path,
        HybridMoeLoadOptions {
            max_ram_bytes: Some(64 << 20),
            max_vram_arena_bytes: Some(32 << 20),
            expert_cache_slots: Some(16),
            kv_dtype: DType::Bf16,
            max_context_len: 128,
            vram_broker: Some(Arc::clone(&broker)),
            shared_bell: Some(Arc::clone(&bell)),
            shared_uring: None,
            host_memory_broker: None,
        },
    )
    .unwrap();

    let mut disk_hyb = HybridMoeGgufModel::open_gguf(
        Arc::clone(&rt),
        Arc::clone(&sm89),
        Arc::clone(&sm89_moe),
        Arc::clone(&gemm),
        &gguf_path,
        HybridMoeLoadOptions {
            max_ram_bytes: Some(0),
            max_vram_arena_bytes: Some(16 << 20),
            expert_cache_slots: Some(4),
            kv_dtype: DType::Bf16,
            max_context_len: 128,
            vram_broker: Some(Arc::clone(&broker)),
            shared_bell: Some(Arc::clone(&bell)),
            shared_uring: None,
            host_memory_broker: None,
        },
    )
    .unwrap();
    assert_eq!(disk_hyb.phase_profile().host_ram_bytes, 0);
    assert_eq!(disk_hyb.phase_profile().expert_slots_total, 4);

    let mut cpu_st = Qwen3MoeCpuState::new(2);
    let ref_pf = cpu_ref.forward_tokens(&mut cpu_st, &prompt);
    let full_pf = full_model.prefill_chunk(0, &prompt, &[]).unwrap();
    let disk_pf = disk_hyb.prefill_chunk(0, &prompt, &[]).unwrap();
    let ref_top = argmax_f32(&ref_pf);
    let (c_df, max_df) = cos_sim_and_max_abs(
        full_pf.logits_f32.as_ref().unwrap(),
        disk_pf.logits_f32.as_ref().unwrap(),
    );
    let (c_dr, _) = cos_sim_and_max_abs(&ref_pf, disk_pf.logits_f32.as_ref().unwrap());
    assert!(c_df >= 0.99995, "disk prefill vs full={c_df}");
    assert!(c_dr >= 0.9999, "disk prefill vs ref={c_dr}");
    assert_eq!(disk_pf.argmax_token as usize, ref_top);
    assert!(disk_pf.expert_misses > 0);

    let initial_hit_pct = (disk_pf.expert_hits as f64)
        / ((disk_pf.expert_hits + disk_pf.expert_misses).max(1) as f64)
        * 100.0;
    let mut late_hits = 0u64;
    let mut late_misses = 0u64;
    let mut next_tok = ref_top as u32;
    for step in 0..10 {
        let ref_d = cpu_ref.forward_tokens(&mut cpu_st, &[next_tok]);
        let full_d = full_model.decode_one(0, next_tok, true).unwrap();
        let disk_d = disk_hyb.decode_one(0, next_tok, true).unwrap();
        let (c_df_d, _) = cos_sim_and_max_abs(
            full_d.logits_f32.as_ref().unwrap(),
            disk_d.logits_f32.as_ref().unwrap(),
        );
        let (c_dr_d, _) = cos_sim_and_max_abs(&ref_d, disk_d.logits_f32.as_ref().unwrap());
        let r_top = argmax_f32(&ref_d);
        assert!(c_df_d >= 0.99995, "disk decode[{step}] vs full={c_df_d}");
        assert!(c_dr_d >= 0.9999, "disk decode[{step}] vs ref={c_dr_d}");
        assert_eq!(disk_d.argmax_token as usize, r_top);
        if step >= 5 {
            late_hits += disk_d.expert_hits;
            late_misses += disk_d.expert_misses;
        }
        next_tok = r_top as u32;
    }
    let late_hit_pct = (late_hits as f64) / ((late_hits + late_misses).max(1) as f64) * 100.0;
    eprintln!(
        "disk_fallback_promotion (unaligned down_bytes=6528): prefill vs_full={c_df:.7} max_diff={max_df:.3e} hit_pct={initial_hit_pct:.1}% -> {late_hit_pct:.1}%"
    );
    assert!(
        late_hit_pct > initial_hit_pct,
        "disk-fallback LFU promotion did not update GPU expert_ptrs_buf: {initial_hit_pct:.1}% -> {late_hit_pct:.1}%"
    );

    drop(disk_hyb);
    drop(full_model);
    assert_eq!(broker.snapshot().total_leased_slabs(), 0);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn sm89_hybrid_moe_rejects_corrupt_and_malformed_ggufs() {
    let Some(srt) = make_shared_rt() else {
        return;
    };
    let rt = srt.runtime().unwrap();
    let sm89 = srt.sm89_kernels().unwrap();
    let sm89_moe = srt.sm89_moe_kernels().unwrap();
    let gemm = srt.gemm_backend().unwrap();
    let broker = srt.vram_broker().unwrap();
    let bell = make_shared_bell();

    let dir = unique_test_dir("corrupt_ggufs_p1_6_7");

    let huge_shard_path = dir.join("bad-00001-of-99999.gguf");
    fs::write(
        &huge_shard_path,
        build_synthetic_gguf(
            &[
                (
                    "general.architecture",
                    GgufValueType::String,
                    kv_str("qwen3moe"),
                ),
                ("split.no", GgufValueType::U16, 0u16.to_le_bytes().to_vec()),
                (
                    "split.count",
                    GgufValueType::U32,
                    99999u32.to_le_bytes().to_vec(),
                ),
            ],
            &[],
        ),
    )
    .unwrap();
    assert!(GgufFile::open(&huge_shard_path).is_err());

    let overflow_split_path = dir.join("overflow-00001-of-00002.gguf");
    fs::write(
        &overflow_split_path,
        build_synthetic_gguf(
            &[
                (
                    "general.architecture",
                    GgufValueType::String,
                    kv_str("qwen3moe"),
                ),
                (
                    "split.no",
                    GgufValueType::U64,
                    u64::MAX.to_le_bytes().to_vec(),
                ),
                (
                    "split.count",
                    GgufValueType::U16,
                    2u16.to_le_bytes().to_vec(),
                ),
            ],
            &[],
        ),
    )
    .unwrap();
    assert!(GgufFile::open(&overflow_split_path).is_err());

    let mismatched_qsa_path = dir.join("qwen4exp-mixed-compress.gguf");
    fs::write(
        &mismatched_qsa_path,
        build_synthetic_gguf(
            &[
                (
                    "general.architecture",
                    GgufValueType::String,
                    kv_str("qwen4exp"),
                ),
                (
                    "qwen4exp.embedding_length",
                    GgufValueType::U32,
                    256u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen4exp.block_count",
                    GgufValueType::U32,
                    4u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen4exp.vocab_size",
                    GgufValueType::U32,
                    256u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen4exp.context_length",
                    GgufValueType::U32,
                    128u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen4exp.attention.layer_norm_rms_epsilon",
                    GgufValueType::F32,
                    1e-6f32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen4exp.rope.freq_base",
                    GgufValueType::F32,
                    1e7f32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen4exp.rope.dimension_count",
                    GgufValueType::U32,
                    64u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen4exp.rope.dimension_sections",
                    GgufValueType::Array,
                    kv_u32_arr(&[11, 11, 10, 0]),
                ),
                (
                    "qwen4exp.hyper_connection.count",
                    GgufValueType::U32,
                    4u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen4exp.hyper_connection.low_rank",
                    GgufValueType::U32,
                    32u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen4exp.expert_count",
                    GgufValueType::U32,
                    8u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen4exp.expert_used_count",
                    GgufValueType::U32,
                    2u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen4exp.expert_feed_forward_length",
                    GgufValueType::U32,
                    256u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen4exp.ssm.conv_kernel",
                    GgufValueType::U32,
                    4u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen4exp.ssm.inner_size",
                    GgufValueType::U32,
                    256u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen4exp.ssm.state_size",
                    GgufValueType::U32,
                    64u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen4exp.ssm.time_step_rank",
                    GgufValueType::U32,
                    4u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen4exp.ssm.group_count",
                    GgufValueType::U32,
                    2u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen4exp.attention.head_count",
                    GgufValueType::U32,
                    4u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen4exp.attention.head_count_kv",
                    GgufValueType::U32,
                    2u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen4exp.attention.key_length",
                    GgufValueType::U32,
                    64u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen4exp.attention.value_length",
                    GgufValueType::U32,
                    64u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen4exp.full_attention_interval",
                    GgufValueType::U32,
                    2u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen4exp.attention.compress_ratios",
                    GgufValueType::Array,
                    kv_u32_arr(&[0, 4, 0, 8]),
                ),
                (
                    "qwen4exp.attention.indexer.head_count",
                    GgufValueType::U32,
                    2u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen4exp.attention.indexer.key_length",
                    GgufValueType::U32,
                    64u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen4exp.attention.indexer.top_k",
                    GgufValueType::U32,
                    8u32.to_le_bytes().to_vec(),
                ),
            ],
            &[],
        ),
    )
    .unwrap();
    let mixed_err = match HybridMoeGgufModel::open_gguf(
        Arc::clone(&rt),
        Arc::clone(&sm89),
        Arc::clone(&sm89_moe),
        Arc::clone(&gemm),
        &mismatched_qsa_path,
        HybridMoeLoadOptions {
            vram_broker: Some(Arc::clone(&broker)),
            shared_bell: Some(Arc::clone(&bell)),
            ..HybridMoeLoadOptions::default()
        },
    ) {
        Err(e) => e,
        Ok(_) => panic!("expected mismatched compress_ratios to fail"),
    };
    assert!(
        mixed_err.to_string().contains("compress"),
        "unexpected error for mismatched compress_ratios: {mixed_err}"
    );

    let zero_topk_path = dir.join("qwen3moe-zero-topk.gguf");
    fs::write(
        &zero_topk_path,
        build_synthetic_gguf(
            &[
                (
                    "general.architecture",
                    GgufValueType::String,
                    kv_str("qwen3moe"),
                ),
                (
                    "qwen3moe.embedding_length",
                    GgufValueType::U32,
                    256u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen3moe.block_count",
                    GgufValueType::U32,
                    2u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen3moe.vocab_size",
                    GgufValueType::U32,
                    256u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen3moe.attention.head_count",
                    GgufValueType::U32,
                    4u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen3moe.attention.head_count_kv",
                    GgufValueType::U32,
                    2u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen3moe.attention.key_length",
                    GgufValueType::U32,
                    64u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen3moe.expert_count",
                    GgufValueType::U32,
                    8u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen3moe.expert_used_count",
                    GgufValueType::U32,
                    0u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen3moe.expert_feed_forward_length",
                    GgufValueType::U32,
                    256u32.to_le_bytes().to_vec(),
                ),
            ],
            &[],
        ),
    )
    .unwrap();
    assert!(
        HybridMoeGgufModel::open_gguf(
            Arc::clone(&rt),
            Arc::clone(&sm89),
            Arc::clone(&sm89_moe),
            Arc::clone(&gemm),
            &zero_topk_path,
            HybridMoeLoadOptions {
                vram_broker: Some(Arc::clone(&broker)),
                shared_bell: Some(Arc::clone(&bell)),
                ..HybridMoeLoadOptions::default()
            },
        )
        .is_err()
    );

    let zero_ff_path = dir.join("qwen3moe-zero-ff.gguf");
    fs::write(
        &zero_ff_path,
        build_synthetic_gguf(
            &[
                (
                    "general.architecture",
                    GgufValueType::String,
                    kv_str("qwen3moe"),
                ),
                (
                    "qwen3moe.embedding_length",
                    GgufValueType::U32,
                    256u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen3moe.block_count",
                    GgufValueType::U32,
                    2u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen3moe.vocab_size",
                    GgufValueType::U32,
                    256u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen3moe.attention.head_count",
                    GgufValueType::U32,
                    4u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen3moe.attention.head_count_kv",
                    GgufValueType::U32,
                    2u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen3moe.attention.key_length",
                    GgufValueType::U32,
                    64u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen3moe.expert_count",
                    GgufValueType::U32,
                    8u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen3moe.expert_used_count",
                    GgufValueType::U32,
                    2u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen3moe.expert_feed_forward_length",
                    GgufValueType::U32,
                    0u32.to_le_bytes().to_vec(),
                ),
            ],
            &[],
        ),
    )
    .unwrap();
    assert!(
        HybridMoeGgufModel::open_gguf(
            Arc::clone(&rt),
            Arc::clone(&sm89),
            Arc::clone(&sm89_moe),
            Arc::clone(&gemm),
            &zero_ff_path,
            HybridMoeLoadOptions {
                vram_broker: Some(Arc::clone(&broker)),
                shared_bell: Some(Arc::clone(&bell)),
                ..HybridMoeLoadOptions::default()
            },
        )
        .is_err()
    );

    assert_eq!(broker.snapshot().total_leased_slabs(), 0);
    let _ = fs::remove_dir_all(&dir);
}
