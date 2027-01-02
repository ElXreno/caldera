use caldera_cpu::SharedMoeBell;
use caldera_cuda::{
    CudaRuntime, EagerDebugTap, GpuBuffer, KernelLibrary, NvrtcGemmBackend, VramBroker,
    VramBrokerConfig,
};
use caldera_formats::{
    Abl4File, Abl4Header, Abl4Layer, BASALT_FILE_HEADER_BYTES, BASALT_MAGIC, BASALT_SECTION_ALIGN,
    BASALT_SECTION_ENTRY_BYTES, BASALT_TENSOR_ALIGN, BasaltFile, DenseLoraFile, DenseLoraLayer,
    DenseLoraTarget, sha256,
};
use caldera_hal::{HardwareCaps, HostMemoryBroker, HostMemoryBrokerConfig};
use caldera_io::SharedUringDiskFallback;
use caldera_kv::BlockHash;
use caldera_models::backend::{
    DraftProposal, ModelBackend, PosEncodingKind, PrefixParkable, SpeculativeBackend,
    VramShrinkable, WarmRamStandby,
};
use caldera_models::{
    CapturedLayerOutput, CapturedTrace, CpuMistral5Ref, GpuSampleSpec, Mistral5Config,
    Mistral5LoadOptions, Mistral5Model,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

fn shared_nvrtc_cache_dir() -> PathBuf {
    let dir = std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
        .unwrap_or_else(std::env::temp_dir)
        .join("caldera")
        .join("cubin");
    let _ = fs::create_dir_all(&dir);
    dir
}

const GOLDEN_MAGIC: [u8; 8] = *b"CLDGOLD\0";
const GOLDEN_VERSION: u32 = 1;

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("caldera_{prefix}_{}_{nanos}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

struct GpuCtx {
    gemm: Arc<NvrtcGemmBackend>,
    kernels: Arc<KernelLibrary>,
    rt: Arc<CudaRuntime>,
}

impl GpuCtx {
    fn new(nvrtc_cache: Option<&Path>) -> Self {
        let rt = CudaRuntime::new(0).expect("CUDA runtime required");
        let kernels =
            Arc::new(KernelLibrary::load(&rt, nvrtc_cache).expect("NVRTC kernel compile failed"));
        let gemm =
            Arc::new(NvrtcGemmBackend::new(&rt, nvrtc_cache).expect("NVRTC GEMM init failed"));
        Self { gemm, kernels, rt }
    }

    fn refs(&self) -> (Arc<CudaRuntime>, Arc<KernelLibrary>, Arc<NvrtcGemmBackend>) {
        (
            Arc::clone(&self.rt),
            Arc::clone(&self.kernels),
            Arc::clone(&self.gemm),
        )
    }
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

fn write_golden_bin(path: &Path, trace: &CapturedTrace) {
    let mut body = Vec::new();
    let model_id_bytes = trace.model_id.as_bytes();
    body.extend_from_slice(&(model_id_bytes.len() as u32).to_le_bytes());
    body.extend_from_slice(model_id_bytes);
    body.extend_from_slice(&(trace.prompt_tokens.len() as u32).to_le_bytes());
    for &tok in &trace.prompt_tokens {
        body.extend_from_slice(&tok.to_le_bytes());
    }
    body.extend_from_slice(&trace.hidden_size.to_le_bytes());
    body.extend_from_slice(&trace.vocab_size.to_le_bytes());
    body.extend_from_slice(&(trace.layers.len() as u32).to_le_bytes());
    for layer in &trace.layers {
        body.extend_from_slice(&layer.layer_idx.to_le_bytes());
        body.extend_from_slice(&(layer.hidden_state.len() as u32).to_le_bytes());
        for &v in &layer.hidden_state {
            body.extend_from_slice(&v.to_le_bytes());
        }
    }
    body.extend_from_slice(&(trace.final_logits.len() as u32).to_le_bytes());
    for &v in &trace.final_logits {
        body.extend_from_slice(&v.to_le_bytes());
    }

    let checksum = fnv1a_64(&body);
    let mut file = Vec::with_capacity(20 + body.len());
    file.extend_from_slice(&GOLDEN_MAGIC);
    file.extend_from_slice(&GOLDEN_VERSION.to_le_bytes());
    file.extend_from_slice(&checksum.to_le_bytes());
    file.extend_from_slice(&body);
    fs::write(path, file).unwrap();
}

fn read_golden_bin(path: &Path) -> CapturedTrace {
    let bytes = fs::read(path).unwrap();
    assert!(bytes.len() >= 20);
    assert_eq!(&bytes[0..8], &GOLDEN_MAGIC);
    let ver = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    assert_eq!(ver, GOLDEN_VERSION);
    let expected_sum = u64::from_le_bytes(bytes[12..20].try_into().unwrap());
    let body = &bytes[20..];
    assert_eq!(fnv1a_64(body), expected_sum);

    let mut pos = 0usize;
    let take_u32 = |pos: &mut usize| -> u32 {
        let v = u32::from_le_bytes(body[*pos..*pos + 4].try_into().unwrap());
        *pos += 4;
        v
    };
    let take_f32 = |pos: &mut usize| -> f32 {
        let v = f32::from_le_bytes(body[*pos..*pos + 4].try_into().unwrap());
        *pos += 4;
        v
    };

    let model_id_len = take_u32(&mut pos) as usize;
    let model_id = std::str::from_utf8(&body[pos..pos + model_id_len])
        .unwrap()
        .to_string();
    pos += model_id_len;

    let n_tokens = take_u32(&mut pos) as usize;
    let mut prompt_tokens = Vec::with_capacity(n_tokens);
    for _ in 0..n_tokens {
        prompt_tokens.push(take_u32(&mut pos));
    }

    let hidden_size = take_u32(&mut pos);
    let vocab_size = take_u32(&mut pos);
    let n_layers = take_u32(&mut pos) as usize;
    let mut layers = Vec::with_capacity(n_layers);
    for _ in 0..n_layers {
        let layer_idx = take_u32(&mut pos);
        let h_len = take_u32(&mut pos) as usize;
        let mut hidden_state = Vec::with_capacity(h_len);
        for _ in 0..h_len {
            hidden_state.push(take_f32(&mut pos));
        }
        layers.push(CapturedLayerOutput {
            layer_idx,
            hidden_state,
            router_logits: None,
            topk_ids: None,
        });
    }

    let n_logits = take_u32(&mut pos) as usize;
    let mut final_logits = Vec::with_capacity(n_logits);
    for _ in 0..n_logits {
        final_logits.push(take_f32(&mut pos));
    }
    assert_eq!(pos, body.len());

    CapturedTrace {
        model_id,
        prompt_tokens,
        hidden_size,
        vocab_size,
        layers,
        final_logits,
    }
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        assert!(x.is_finite(), "non-finite expected value");
        assert!(y.is_finite(), "non-finite actual value");
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom == 0.0 {
        if na == 0.0 && nb == 0.0 { 1.0 } else { 0.0 }
    } else {
        (dot / denom) as f32
    }
}

fn softmax_f64(logits: &[f32]) -> Vec<f64> {
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let mut exps = Vec::with_capacity(logits.len());
    let mut sum = 0.0f64;
    for &v in logits {
        let e = ((v as f64) - max_v).exp();
        sum += e;
        exps.push(e);
    }
    let inv = 1.0 / sum.max(1e-30);
    for e in &mut exps {
        *e *= inv;
    }
    exps
}

fn kl_divergence(expected_logits: &[f32], actual_logits: &[f32]) -> f64 {
    assert_eq!(expected_logits.len(), actual_logits.len());
    let p = softmax_f64(expected_logits);
    let q = softmax_f64(actual_logits);
    let mut kl = 0.0f64;
    for (&pi, &qi) in p.iter().zip(q.iter()) {
        if pi > 1e-12 {
            kl += pi * (pi / qi.max(1e-30)).ln();
        }
    }
    kl
}

fn topk_indices(logits: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    let keep = k.min(idx.len());
    idx.sort_by(|&a, &b| {
        logits[b]
            .partial_cmp(&logits[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });
    idx.truncate(keep);
    idx
}

fn topk_overlap(expected_logits: &[f32], actual_logits: &[f32], k: usize) -> f64 {
    let keep = k.min(expected_logits.len()).min(actual_logits.len());
    if keep == 0 {
        return 1.0;
    }
    let a = topk_indices(expected_logits, keep);
    let b = topk_indices(actual_logits, keep);
    let hits = a.iter().filter(|x| b.contains(x)).count();
    hits as f64 / keep as f64
}

fn argmax(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

fn assert_trace_parity(golden: &CapturedTrace, actual: &CapturedTrace, label: &str) {
    assert_eq!(
        golden.layers.len(),
        actual.layers.len(),
        "{label}: block count mismatch"
    );
    for (g, a) in golden.layers.iter().zip(actual.layers.iter()) {
        assert_eq!(g.layer_idx, a.layer_idx);
        let cos = cosine_similarity(&g.hidden_state, &a.hidden_state);
        assert!(
            cos >= 0.999,
            "{label}: layer {} cos_sim {cos} < 0.999",
            g.layer_idx
        );
    }
    assert_logits_parity(&golden.final_logits, &actual.final_logits, label);
}

fn assert_logits_parity(expected: &[f32], actual: &[f32], label: &str) {
    let cos = cosine_similarity(expected, actual);
    let kl = kl_divergence(expected, actual);
    let overlap = topk_overlap(expected, actual, 16);
    let exp_top1 = argmax(expected);
    let act_top1 = argmax(actual);
    assert!(
        cos >= 0.999,
        "{label}: logits cos_sim {cos} < 0.999 (exp_top1={exp_top1}, act_top1={act_top1})"
    );
    assert!(kl < 3e-3, "{label}: KL divergence {kl} >= 3e-3");
    assert!(overlap >= 0.875, "{label}: topk overlap {overlap} < 0.875");
    assert_eq!(
        exp_top1, act_top1,
        "{label}: top-1 mismatch expected {exp_top1} vs actual {act_top1}"
    );
}

fn align_up(v: usize, align: usize) -> usize {
    v.div_ceil(align) * align
}

fn encode_f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn encode_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        let bits = (v.to_bits() >> 16) as u16;
        out.extend_from_slice(&bits.to_le_bytes());
    }
    out
}

fn pow2_e8m0(amax: f32, max_quant: f32) -> (u8, f32) {
    if amax <= 0.0 || !amax.is_finite() {
        return (0, 0.0);
    }
    let need = amax / max_quant;
    let mut exp = -126i32;
    while exp < 127 {
        let scale = f32::from_bits(((exp + 127) as u32) << 23);
        if scale >= need {
            return ((exp + 127) as u8, scale);
        }
        exp += 1;
    }
    (254, f32::from_bits(254u32 << 23))
}

fn f32_to_fp8_e4m3(val: f32) -> u8 {
    if val.is_nan() {
        return 0x7f;
    }
    let sign = if val.is_sign_negative() { 0x80u8 } else { 0u8 };
    let abs_val = val.abs();
    if abs_val == 0.0 {
        return sign;
    }
    if abs_val >= 448.0 {
        return sign | 0x7e;
    }
    if abs_val < (1.0f32 / 64.0f32) {
        let scaled = (abs_val as f64) * 512.0;
        let m = scaled.round_ties_even() as u8;
        if m == 0 {
            return sign;
        }
        if m >= 8 {
            return sign | 0x08;
        }
        return sign | m;
    }
    let bits = abs_val.to_bits();
    let exp_f32 = ((bits >> 23) & 0xff) as i32 - 127;
    let mant_f32 = bits & 0x007f_ffff;
    let mut e4m3_exp = exp_f32 + 7;
    let rem = mant_f32 & 0x000f_ffff;
    let half = 0x0008_0000u32;
    let mut m3 = mant_f32 >> 20;
    if rem > half || (rem == half && (m3 & 1) == 1) {
        m3 += 1;
        if m3 == 8 {
            m3 = 0;
            e4m3_exp += 1;
        }
    }
    if e4m3_exp > 15 || (e4m3_exp == 15 && m3 >= 7) {
        return sign | 0x7e;
    }
    sign | ((e4m3_exp as u8) << 3) | (m3 as u8)
}

fn encode_mxfp8_row(vals: &[f32]) -> Vec<u8> {
    assert!(vals.len().is_multiple_of(128));
    let mut out = Vec::with_capacity((vals.len() / 128) * 132);
    for blk in vals.as_chunks::<128>().0 {
        let mut scales = [127u8; 4];
        let mut codes = [0u8; 128];
        for g in 0..4 {
            let sub = &blk[g * 32..(g + 1) * 32];
            let amax = sub.iter().copied().map(f32::abs).fold(0.0f32, f32::max);
            let (e8, scale) = if amax == 0.0 {
                (127u8, 1.0f32)
            } else {
                pow2_e8m0(amax, 448.0)
            };
            scales[g] = e8;
            let inv = 1.0 / scale;
            for j in 0..32 {
                codes[g * 32 + j] = f32_to_fp8_e4m3(sub[j] * inv);
            }
        }
        out.extend_from_slice(&scales);
        out.extend_from_slice(&codes);
    }
    out
}

fn encode_mxfp4_nibble(v: f32) -> u8 {
    let lut = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let sign = if v.is_sign_negative() && v != 0.0 {
        8u8
    } else {
        0u8
    };
    let a = v.abs();
    let mut best_i = 0usize;
    let mut best_d = f32::INFINITY;
    for (i, &c) in lut.iter().enumerate() {
        let d = (a - c).abs();
        if d < best_d {
            best_d = d;
            best_i = i;
        }
    }
    sign | (best_i as u8)
}

fn encode_mxfp4_row(vals: &[f32]) -> Vec<u8> {
    assert!(vals.len().is_multiple_of(32));
    let mut out = Vec::with_capacity((vals.len() / 32) * 17);
    for group in vals.as_chunks::<32>().0 {
        let amax = group.iter().copied().map(f32::abs).fold(0.0f32, f32::max);
        let (e8, scale) = if amax == 0.0 {
            (127u8, 1.0f32)
        } else {
            pow2_e8m0(amax, 6.0)
        };
        out.push(e8);
        let inv = 1.0 / scale;
        let mut nibs = [0u8; 32];
        for (i, &v) in group.iter().enumerate() {
            nibs[i] = encode_mxfp4_nibble(v * inv) & 0x0f;
        }
        for i in 0..16 {
            out.push(nibs[i] | (nibs[i + 16] << 4));
        }
    }
    out
}

fn build_synthetic_mistral5_basalt(dir: &Path) -> PathBuf {
    build_synthetic_mistral5_basalt_with_ctx(dir, 4096)
}

fn build_synthetic_mistral5_basalt_with_ctx(dir: &Path, context_length: usize) -> PathBuf {
    build_synthetic_mistral5_basalt_with_ctx_and_vocab(dir, context_length, 128)
}

fn build_synthetic_mistral5_basalt_with_ctx_and_vocab(
    dir: &Path,
    context_length: usize,
    vocab: usize,
) -> PathBuf {
    let e = 128usize;
    let ff = 128usize;
    let n_exp = 4usize;
    let exp_used = 2usize;
    let exp_ff = 128usize;
    let exp_lat = 128usize;
    let gdp_h = 2usize;
    let gdp_k = 64usize;
    let gdp_v = 64usize;
    let gdp_hh = 3usize;
    let gdp_conv_k = 4usize;
    let gdp_in_out = gdp_h * (gdp_k + gdp_hh * gdp_k + gdp_hh * gdp_v + gdp_v);
    let gdp_conv_cols = gdp_h * (gdp_k + gdp_hh * gdp_k + gdp_hh * gdp_v);
    let gdp_z = gdp_h * gdp_v;
    let attn_h = 1usize;
    let attn_kv = 1usize;
    let attn_d = 256usize;
    let idx_h = 2usize;
    let idx_d = 128usize;

    let mut gguf_payload: Vec<u8> = Vec::new();
    let mut tensor_entries: Vec<String> = Vec::new();

    let mut add_tensor = |name: &str,
                          type_id: u32,
                          type_name: &str,
                          shape: Vec<usize>,
                          bytes: Vec<u8>| {
        let aligned_off = align_up(gguf_payload.len(), BASALT_TENSOR_ALIGN as usize);
        gguf_payload.resize(aligned_off, 0);
        let byte_len = bytes.len() as u64;
        gguf_payload.extend_from_slice(&bytes);
        let shape_str = shape
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(",");
        tensor_entries.push(format!(
            "\"{name}\":{{\"type\":\"{type_name}\",\"type_id\":{type_id},\"shape\":[{shape_str}],\"bytes\":{byte_len},\"offset\":{aligned_off}}}"
        ));
    };

    let mut emb_vals = vec![0.0f32; vocab * e];
    for r in 0..vocab {
        for c in 0..e {
            emb_vals[r * e + c] = (((r * 7 + c * 3) % 11) as f32 - 5.0) * 0.05;
        }
    }
    add_tensor(
        "token_embd",
        30,
        "BF16",
        vec![e, vocab],
        encode_bf16_bytes(&emb_vals),
    );

    let mut out_raw = Vec::new();
    for r in 0..vocab {
        let mut row = vec![0.0f32; e];
        row[r % e] = 1.0;
        row[(r + 1) % e] = -0.25;
        out_raw.extend_from_slice(&encode_mxfp8_row(&row));
    }
    add_tensor("output", 46, "MXFP8", vec![e, vocab], out_raw);
    add_tensor(
        "output_norm",
        0,
        "F32",
        vec![e],
        encode_f32_bytes(&vec![1.0f32; e]),
    );
    add_tensor(
        "readout",
        0,
        "F32",
        vec![3],
        encode_f32_bytes(&[0.5, 0.25, 0.25]),
    );

    let make_mxfp8_mat = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
        let mut raw = Vec::new();
        for r in 0..rows {
            let mut row = vec![0.0f32; cols];
            row[(r + seed) % cols] = 0.25;
            row[(r * 3 + seed + 1) % cols] += -0.125;
            raw.extend_from_slice(&encode_mxfp8_row(&row));
        }
        raw
    };
    let make_bf16_mat = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
        let mut vals = vec![0.0f32; rows * cols];
        for r in 0..rows {
            vals[r * cols + (r + seed) % cols] = 0.25;
        }
        encode_bf16_bytes(&vals)
    };

    add_tensor(
        "blk.0.attn_read",
        0,
        "F32",
        vec![3],
        encode_f32_bytes(&[0.2, 0.3, 0.5]),
    );
    add_tensor(
        "blk.0.attn_norm",
        0,
        "F32",
        vec![e],
        encode_f32_bytes(&vec![1.0; e]),
    );
    add_tensor(
        "blk.0.attn_write",
        0,
        "F32",
        vec![3],
        encode_f32_bytes(&[0.1, 0.2, 0.3]),
    );
    add_tensor(
        "blk.0.attn_retain",
        0,
        "F32",
        vec![3],
        encode_f32_bytes(&[1.0, 1.0, 1.0]),
    );
    add_tensor(
        "blk.0.gdp_in",
        46,
        "MXFP8",
        vec![e, gdp_in_out],
        make_mxfp8_mat(gdp_in_out, e, 1),
    );
    add_tensor(
        "blk.0.gdp_ab",
        30,
        "BF16",
        vec![e, gdp_h * (1 + gdp_hh)],
        make_bf16_mat(gdp_h * (1 + gdp_hh), e, 2),
    );
    add_tensor(
        "blk.0.gdp_conv",
        0,
        "F32",
        vec![gdp_conv_k, gdp_conv_cols],
        encode_f32_bytes(&vec![0.25; gdp_conv_cols * gdp_conv_k]),
    );
    add_tensor(
        "blk.0.gdp_a_log",
        0,
        "F32",
        vec![gdp_h],
        encode_f32_bytes(&vec![-1.0; gdp_h]),
    );
    add_tensor(
        "blk.0.gdp_dt_bias",
        0,
        "F32",
        vec![gdp_h],
        encode_f32_bytes(&vec![0.0; gdp_h]),
    );
    add_tensor(
        "blk.0.gdp_norm",
        0,
        "F32",
        vec![gdp_z],
        encode_f32_bytes(&vec![1.0; gdp_z]),
    );
    add_tensor(
        "blk.0.gdp_out",
        46,
        "MXFP8",
        vec![gdp_z, e],
        make_mxfp8_mat(e, gdp_z, 3),
    );

    add_tensor(
        "blk.1.attn_read",
        0,
        "F32",
        vec![3],
        encode_f32_bytes(&[0.5, 0.0, 0.0]),
    );
    add_tensor(
        "blk.1.attn_norm",
        0,
        "F32",
        vec![e],
        encode_f32_bytes(&vec![1.0; e]),
    );
    add_tensor(
        "blk.1.attn_write",
        0,
        "F32",
        vec![3],
        encode_f32_bytes(&[0.0, 0.5, 0.0]),
    );
    add_tensor(
        "blk.1.attn_retain",
        0,
        "F32",
        vec![3],
        encode_f32_bytes(&[0.5, 0.5, 0.5]),
    );
    add_tensor(
        "blk.1.attn_qkv",
        46,
        "MXFP8",
        vec![e, attn_h * attn_d + 2 * attn_kv * attn_d],
        make_mxfp8_mat(attn_h * attn_d + 2 * attn_kv * attn_d, e, 4),
    );
    add_tensor(
        "blk.1.attn_out",
        46,
        "MXFP8",
        vec![attn_h * attn_d, e],
        make_mxfp8_mat(e, attn_h * attn_d, 5),
    );
    add_tensor(
        "blk.1.idx_q",
        46,
        "MXFP8",
        vec![e, idx_h * idx_d],
        make_mxfp8_mat(idx_h * idx_d, e, 6),
    );
    add_tensor(
        "blk.1.idx_kw",
        30,
        "BF16",
        vec![e, idx_d + 16],
        make_bf16_mat(idx_d + 16, e, 7),
    );
    add_tensor(
        "blk.1.idx_q_norm",
        0,
        "F32",
        vec![e],
        encode_f32_bytes(&vec![1.0; e]),
    );
    add_tensor(
        "blk.1.idx_q_norm_b",
        0,
        "F32",
        vec![e],
        encode_f32_bytes(&vec![0.0; e]),
    );
    add_tensor(
        "blk.1.idx_k_norm",
        0,
        "F32",
        vec![idx_d],
        encode_f32_bytes(&vec![1.0; idx_d]),
    );
    add_tensor(
        "blk.1.idx_k_norm_b",
        0,
        "F32",
        vec![idx_d],
        encode_f32_bytes(&vec![0.0; idx_d]),
    );
    add_tensor(
        "blk.1.moe_read",
        0,
        "F32",
        vec![3],
        encode_f32_bytes(&[0.1, 0.2, 0.3]),
    );
    add_tensor(
        "blk.1.moe_norm",
        0,
        "F32",
        vec![e],
        encode_f32_bytes(&vec![1.0; e]),
    );
    add_tensor(
        "blk.1.moe_router",
        30,
        "BF16",
        vec![e, n_exp],
        make_bf16_mat(n_exp, e, 8),
    );
    add_tensor(
        "blk.1.moe_router_bias",
        0,
        "F32",
        vec![n_exp],
        encode_f32_bytes(&[0.1, -0.1, 0.2, 0.0]),
    );
    add_tensor(
        "blk.1.moe_lat_down",
        30,
        "BF16",
        vec![e, exp_lat],
        make_bf16_mat(exp_lat, e, 9),
    );
    add_tensor(
        "blk.1.moe_lat_norm",
        0,
        "F32",
        vec![exp_lat],
        encode_f32_bytes(&vec![1.0; exp_lat]),
    );
    add_tensor(
        "blk.1.moe_lat_up",
        30,
        "BF16",
        vec![exp_lat, e],
        make_bf16_mat(e, exp_lat, 10),
    );
    add_tensor(
        "blk.1.ffn_read",
        0,
        "F32",
        vec![3],
        encode_f32_bytes(&[0.0, 0.0, 0.5]),
    );
    add_tensor(
        "blk.1.ffn_norm",
        0,
        "F32",
        vec![e],
        encode_f32_bytes(&vec![1.0; e]),
    );
    add_tensor(
        "blk.1.ffn_write",
        0,
        "F32",
        vec![3],
        encode_f32_bytes(&[0.2, 0.2, 0.2]),
    );
    add_tensor(
        "blk.1.ffn_retain",
        0,
        "F32",
        vec![3],
        encode_f32_bytes(&[0.5, 0.5, 0.5]),
    );
    add_tensor(
        "blk.1.shexp_up",
        46,
        "MXFP8",
        vec![e, exp_ff],
        make_mxfp8_mat(exp_ff, e, 11),
    );
    add_tensor(
        "blk.1.shexp_down",
        46,
        "MXFP8",
        vec![exp_ff, e],
        make_mxfp8_mat(e, exp_ff, 12),
    );

    add_tensor(
        "blk.3.ffn_read",
        0,
        "F32",
        vec![3],
        encode_f32_bytes(&[0.3, 0.3, 0.3]),
    );
    add_tensor(
        "blk.3.ffn_norm",
        0,
        "F32",
        vec![e],
        encode_f32_bytes(&vec![1.0; e]),
    );
    add_tensor(
        "blk.3.ffn_write",
        0,
        "F32",
        vec![3],
        encode_f32_bytes(&[0.1, 0.1, 0.1]),
    );
    add_tensor(
        "blk.3.ffn_retain",
        0,
        "F32",
        vec![3],
        encode_f32_bytes(&[1.0, 1.0, 1.0]),
    );
    add_tensor(
        "blk.3.ffn_up",
        46,
        "MXFP8",
        vec![e, ff],
        make_mxfp8_mat(ff, e, 13),
    );
    add_tensor(
        "blk.3.ffn_down",
        46,
        "MXFP8",
        vec![ff, e],
        make_mxfp8_mat(e, ff, 14),
    );

    add_tensor(
        "mtp.enorm",
        0,
        "F32",
        vec![e],
        encode_f32_bytes(&vec![1.0; e]),
    );
    add_tensor(
        "mtp.hnorm",
        0,
        "F32",
        vec![e],
        encode_f32_bytes(&vec![1.0; e]),
    );
    add_tensor(
        "mtp.eh_proj",
        46,
        "MXFP8",
        vec![2 * e, e],
        make_mxfp8_mat(e, 2 * e, 15),
    );
    add_tensor(
        "mtp.attn_norm",
        0,
        "F32",
        vec![e],
        encode_f32_bytes(&vec![1.0; e]),
    );
    add_tensor(
        "mtp.attn_qkv",
        46,
        "MXFP8",
        vec![e, attn_h * attn_d + 2 * attn_kv * attn_d],
        make_mxfp8_mat(attn_h * attn_d + 2 * attn_kv * attn_d, e, 16),
    );
    add_tensor(
        "mtp.attn_out",
        46,
        "MXFP8",
        vec![attn_h * attn_d, e],
        make_mxfp8_mat(e, attn_h * attn_d, 17),
    );
    add_tensor(
        "mtp.idx_q",
        46,
        "MXFP8",
        vec![e, idx_h * idx_d],
        make_mxfp8_mat(idx_h * idx_d, e, 18),
    );
    add_tensor(
        "mtp.idx_kw",
        30,
        "BF16",
        vec![e, idx_d + 16],
        make_bf16_mat(idx_d + 16, e, 19),
    );
    add_tensor(
        "mtp.idx_q_norm",
        0,
        "F32",
        vec![e],
        encode_f32_bytes(&vec![1.0; e]),
    );
    add_tensor(
        "mtp.idx_q_norm_b",
        0,
        "F32",
        vec![e],
        encode_f32_bytes(&vec![0.0; e]),
    );
    add_tensor(
        "mtp.idx_k_norm",
        0,
        "F32",
        vec![idx_d],
        encode_f32_bytes(&vec![1.0; idx_d]),
    );
    add_tensor(
        "mtp.idx_k_norm_b",
        0,
        "F32",
        vec![idx_d],
        encode_f32_bytes(&vec![0.0; idx_d]),
    );
    add_tensor(
        "mtp.ffn_norm",
        0,
        "F32",
        vec![e],
        encode_f32_bytes(&vec![1.0; e]),
    );
    add_tensor(
        "mtp.moe_norm",
        0,
        "F32",
        vec![e],
        encode_f32_bytes(&vec![1.0; e]),
    );
    add_tensor(
        "mtp.moe_router",
        30,
        "BF16",
        vec![e, n_exp],
        make_bf16_mat(n_exp, e, 20),
    );
    add_tensor(
        "mtp.moe_router_bias",
        0,
        "F32",
        vec![n_exp],
        encode_f32_bytes(&[0.0, 0.2, 0.1, -0.1]),
    );
    add_tensor(
        "mtp.moe_lat_down",
        30,
        "BF16",
        vec![e, exp_lat],
        make_bf16_mat(exp_lat, e, 21),
    );
    add_tensor(
        "mtp.moe_lat_norm",
        0,
        "F32",
        vec![exp_lat],
        encode_f32_bytes(&vec![1.0; exp_lat]),
    );
    add_tensor(
        "mtp.moe_lat_up",
        30,
        "BF16",
        vec![exp_lat, e],
        make_bf16_mat(e, exp_lat, 22),
    );
    add_tensor(
        "mtp.shexp_up",
        46,
        "MXFP8",
        vec![e, exp_ff],
        make_mxfp8_mat(exp_ff, e, 23),
    );
    add_tensor(
        "mtp.shexp_down",
        46,
        "MXFP8",
        vec![exp_ff, e],
        make_mxfp8_mat(e, exp_ff, 24),
    );
    add_tensor(
        "mtp.norm",
        0,
        "F32",
        vec![e],
        encode_f32_bytes(&vec![1.0; e]),
    );

    let up_bytes = exp_ff * (exp_lat / 32) * 17;
    let down_bytes = exp_lat * (exp_ff / 32) * 17;
    let blob_bytes = up_bytes + down_bytes;
    let mut experts_payload = Vec::new();
    for layer in 0..2usize {
        for eid in 0..n_exp {
            let mut up_data = Vec::with_capacity(up_bytes);
            for r in 0..exp_ff {
                let mut row = vec![0.0f32; exp_lat];
                row[(r + eid + layer) % exp_lat] = 0.5;
                up_data.extend_from_slice(&encode_mxfp4_row(&row));
            }
            let mut down_data = Vec::with_capacity(down_bytes);
            for r in 0..exp_lat {
                let mut row = vec![0.0f32; exp_ff];
                row[(r + eid + layer * 2) % exp_ff] = 0.25;
                down_data.extend_from_slice(&encode_mxfp4_row(&row));
            }
            experts_payload.extend_from_slice(&up_data);
            experts_payload.extend_from_slice(&down_data);
        }
    }
    let layer_bytes = n_exp * blob_bytes;
    let layout_text = format!(
        "# experts v6: layer gu_type d_type offset blob_bytes (n_expert {n_exp}, total {})\n\
         0 39 39 0 {blob_bytes}\n\
         1 39 39 {layer_bytes} {blob_bytes}\n",
        2 * layer_bytes
    );

    let meta_str = format!(
        "{{\
            \"format\":\"basalt\",\
            \"version\":2,\
            \"name\":\"Synthetic-Mistral5-Tiny\",\
            \"arch\":\"mistral5\",\
            \"gguf_kv\":{{\
                \"general.architecture\":\"mistral5\",\
                \"mistral5.block_count\":4,\
                \"mistral5.layer_pattern\":\"M*E-\",\
                \"mistral5.context_length\":{context_length},\
                \"mistral5.embedding_length\":{e},\
                \"mistral5.feed_forward_length\":{ff},\
                \"mistral5.vocab_size\":{vocab},\
                \"mistral5.attention.layer_norm_rms_epsilon\":1e-5,\
                \"mistral5.attention.head_count\":{attn_h},\
                \"mistral5.attention.head_count_kv\":{attn_kv},\
                \"mistral5.attention.key_length\":{attn_d},\
                \"mistral5.attention.indexer.head_count\":{idx_h},\
                \"mistral5.attention.indexer.key_length\":{idx_d},\
                \"mistral5.attention.indexer.top_k\":4,\
                \"mistral5.attention.indexer.layer_norm_epsilon\":1e-6,\
                \"mistral5.gdp.head_count\":{gdp_h},\
                \"mistral5.gdp.key_length\":{gdp_k},\
                \"mistral5.gdp.value_length\":{gdp_v},\
                \"mistral5.gdp.householder_count\":{gdp_hh},\
                \"mistral5.gdp.conv_kernel\":{gdp_conv_k},\
                \"mistral5.residual.stream_count\":3,\
                \"mistral5.residual.max_forget\":0.1,\
                \"mistral5.expert_count\":{n_exp},\
                \"mistral5.expert_used_count\":{exp_used},\
                \"mistral5.expert_shared_count\":1,\
                \"mistral5.expert_feed_forward_length\":{exp_ff},\
                \"mistral5.expert_latent_length\":{exp_lat},\
                \"mistral5.expert_weights_scale\":3.16,\
                \"mistral5.expert_layer_count\":1,\
                \"mistral5.activation_clamp\":16.0,\
                \"mistral5.nextn_predict_layers\":1,\
                \"mistral5.nextn_depth\":2\
            }},\
            \"tensors\":{{{}}}\
        }}",
        tensor_entries.join(",")
    );
    let meta_bytes = meta_str.into_bytes();
    let layout_bytes = layout_text.as_bytes().to_vec();

    let off0 = BASALT_SECTION_ALIGN as usize;
    let off1 = align_up(off0 + experts_payload.len(), BASALT_SECTION_ALIGN as usize);
    let off2 = align_up(off1 + layout_bytes.len(), BASALT_SECTION_ALIGN as usize);
    let off3 = align_up(off2 + gguf_payload.len(), BASALT_SECTION_ALIGN as usize);
    let total_len = off3 + meta_bytes.len();

    let sections = [
        ("experts", off0 as u64, experts_payload.as_slice()),
        ("experts.layout", off1 as u64, layout_bytes.as_slice()),
        ("gguf", off2 as u64, gguf_payload.as_slice()),
        ("meta", off3 as u64, meta_bytes.as_slice()),
    ];

    let mut file_buf = vec![0u8; total_len];
    file_buf[0..8].copy_from_slice(&BASALT_MAGIC);
    file_buf[8..12].copy_from_slice(&2u32.to_le_bytes());
    file_buf[12..16].copy_from_slice(&(sections.len() as u32).to_le_bytes());
    file_buf[16..24].copy_from_slice(&(total_len as u64).to_le_bytes());

    for (i, &(name, offset, data)) in sections.iter().enumerate() {
        let entry_off = BASALT_FILE_HEADER_BYTES + i * BASALT_SECTION_ENTRY_BYTES;
        file_buf[entry_off..entry_off + name.len()].copy_from_slice(name.as_bytes());
        file_buf[entry_off + 64..entry_off + 72].copy_from_slice(&offset.to_le_bytes());
        file_buf[entry_off + 72..entry_off + 80]
            .copy_from_slice(&(data.len() as u64).to_le_bytes());
        file_buf[entry_off + 80..entry_off + 112].copy_from_slice(&sha256(data));
        file_buf[offset as usize..offset as usize + data.len()].copy_from_slice(data);
    }

    let path = dir.join("synthetic.basalt");
    fs::write(&path, &file_buf).unwrap();
    path
}

fn make_synthetic_abl4(hidden_size: usize, num_layers: usize, seed: f32) -> Abl4File {
    let max_rank = 4usize;
    let mut layers = Vec::with_capacity(num_layers);
    for l in 0..num_layers {
        let mut basis = vec![0.0f32; hidden_size * max_rank];
        for i in 0..hidden_size {
            for j in 0..max_rank {
                basis[i * max_rank + j] = (((i + j * 5 + l * 3) % 9) as f32 - 4.0) * 0.015 * seed;
            }
        }
        let mut attn_matrix = vec![0.0f32; max_rank * max_rank];
        let mut mlp_matrix = vec![0.0f32; max_rank * max_rank];
        for r in 0..max_rank {
            for c in 0..max_rank {
                attn_matrix[r * max_rank + c] = if r == c { 0.4 * seed } else { 0.05 };
                mlp_matrix[r * max_rank + c] = if r == c { 0.3 * seed } else { -0.04 };
            }
        }
        layers.push(Abl4Layer {
            layer_index: l,
            rank: max_rank,
            hidden_size,
            max_rank,
            attn_matrix,
            mlp_matrix,
            basis,
        });
    }
    Abl4File {
        path: None,
        header: Abl4Header {
            hidden_size,
            num_layers,
            max_rank,
        },
        layers,
    }
}

fn make_synthetic_lora(cfg: &Mistral5Config, seed: f32) -> DenseLoraFile {
    let rank = 4usize;
    let mut layers = Vec::new();
    let sdsa_block = cfg
        .blocks
        .iter()
        .find(|b| b.sdsa_idx.is_some())
        .expect("SDSA block required");
    let moe_block = cfg
        .blocks
        .iter()
        .find(|b| b.moe_idx.is_some())
        .expect("MoE block required");

    let attn_in = cfg.attn_head_count * cfg.attn_head_dim;
    let attn_out = cfg.hidden_size;
    let mut a1 = vec![0.0f32; rank * attn_in];
    let mut b1 = vec![0.0f32; attn_out * rank];
    for (i, v) in a1.iter_mut().enumerate() {
        *v = ((i % 7) as f32 - 3.0) * 0.01 * seed;
    }
    for (i, v) in b1.iter_mut().enumerate() {
        *v = ((i % 5) as f32 - 2.0) * 0.015 * seed;
    }
    layers.push(DenseLoraLayer {
        layer_index: sdsa_block.layer_idx,
        target: DenseLoraTarget::AttnOut,
        in_features: attn_in,
        out_features: attn_out,
        rank,
        alpha: 8.0,
        scale: 2.0,
        lora_a: a1,
        lora_b: b1,
    });

    let lat_in = cfg.hidden_size;
    let lat_out = cfg.expert_latent_length;
    let mut a2 = vec![0.0f32; rank * lat_in];
    let mut b2 = vec![0.0f32; lat_out * rank];
    for (i, v) in a2.iter_mut().enumerate() {
        *v = ((i % 9) as f32 - 4.0) * 0.01 * seed;
    }
    for (i, v) in b2.iter_mut().enumerate() {
        *v = ((i % 11) as f32 - 5.0) * 0.01 * seed;
    }
    layers.push(DenseLoraLayer {
        layer_index: moe_block.layer_idx,
        target: DenseLoraTarget::MoeLatDown,
        in_features: lat_in,
        out_features: lat_out,
        rank,
        alpha: 8.0,
        scale: 2.0,
        lora_a: a2,
        lora_b: b2,
    });

    DenseLoraFile {
        path: None,
        rank,
        alpha: 8.0,
        layers,
    }
}

#[test]
fn synthetic_mistral5_full_pipeline_sanitizer() {
    let dir = TempDir::new("m5_syn");
    let basalt_path = build_synthetic_mistral5_basalt(&dir.path);
    let golden_path = dir.path.join("golden.bin");
    let park_dir = dir.path.join("park");
    let prompt = [1u32, 7, 13];

    let mut cpu = CpuMistral5Ref::open(&basalt_path).unwrap();
    let cfg = cpu.config().clone();
    let abl_a = make_synthetic_abl4(cfg.hidden_size, cfg.block_count, 1.0);
    let abl_b = make_synthetic_abl4(cfg.hidden_size, cfg.block_count, 0.5);
    let lora_b = make_synthetic_lora(&cfg, 1.25);

    cpu.set_abl4(Some(abl_a.clone()), 1.0);
    let prompt_out = cpu.forward_tokens(&prompt).unwrap();
    let trace = CapturedTrace {
        model_id: cfg.name.clone(),
        prompt_tokens: prompt.to_vec(),
        hidden_size: (cfg.residual_stream_count * cfg.hidden_size) as u32,
        vocab_size: cfg.vocab_size as u32,
        layers: prompt_out.layers,
        final_logits: prompt_out.logits,
    };
    write_golden_bin(&golden_path, &trace);

    let mtp_ref = cpu.forward_mtp(&prompt_out.h_final, 9, 2).unwrap();

    let b1_warm_ref = cpu.forward_tokens(&[9]).unwrap();
    cpu.set_abl4(Some(abl_b.clone()), 1.0);
    cpu.set_lora(Some(lora_b.clone()), 1.0);
    let b1_swap_ref = cpu.forward_tokens(&[21]).unwrap();
    let b1_shrink_ref = cpu.forward_tokens(&[33]).unwrap();

    cpu.reset_state();
    cpu.set_abl4(Some(abl_a.clone()), 1.0);
    cpu.set_lora(None, 0.0);
    let _ = cpu.forward_tokens(&[2, 5]).unwrap();
    cpu.set_abl4(Some(abl_b.clone()), 1.0);
    cpu.set_lora(Some(lora_b.clone()), 1.0);
    let b2_seq1_ref = cpu.forward_tokens(&[44]).unwrap();
    drop(cpu);

    let nvrtc_cache = shared_nvrtc_cache_dir();
    let gpu = GpuCtx::new(Some(&nvrtc_cache));
    let (rt, kernels, gemm) = gpu.refs();
    let mut model = Mistral5Model::open(
        rt,
        kernels,
        gemm,
        &basalt_path,
        Mistral5LoadOptions {
            expert_cache_slots: Some(4),
            abl4: Some((abl_a.clone(), 1.0)),
            verify_section_checksums: true,
            nvrtc_cache_dir: Some(nvrtc_cache.clone()),
            ..Default::default()
        },
    )
    .unwrap();

    let gpu_trace = model.capture_trace(&prompt).unwrap();
    let loaded_golden = read_golden_bin(&golden_path);
    assert_trace_parity(&loaded_golden, &gpu_trace, "synthetic_trace");

    model.reset_state().unwrap();
    let mut tap = EagerDebugTap::disabled();
    let _ = model.prefill_seq(0, &prompt, &mut tap).unwrap();
    let mtp_gpu = model.draft_mtp(0, 9, 2).unwrap();
    assert_eq!(mtp_gpu.logits_per_step.len(), 2);
    for (d, (exp, act)) in mtp_ref
        .logits_per_step
        .iter()
        .zip(mtp_gpu.logits_per_step.iter())
        .enumerate()
    {
        assert_logits_parity(exp, act, &format!("synthetic_mtp_depth_{d}"));
    }
    model.commit_mtp(0, 0);

    let b1_warm_gpu = model.decode_batch(&[(0, 9)], &mut tap).unwrap();
    assert_eq!(model.pending_promotion_queue_len(), 0);
    assert_logits_parity(
        &b1_warm_ref.logits,
        &b1_warm_gpu[0].logits,
        "synthetic_b1_warm",
    );

    let _ = model.prefill_seq(1, &[2, 5], &mut tap).unwrap();
    let _ = model.decode_batch(&[(0, 9), (1, 11)], &mut tap).unwrap();
    let captures_before = model.graph_capture_count();

    model.reset_seq(0).unwrap();
    model.reset_seq(1).unwrap();
    model.swap_abl4(Some(&abl_a), 1.0).unwrap();
    model.swap_lora(None, 0.0).unwrap();
    let _ = model.prefill_seq(0, &prompt, &mut tap).unwrap();
    let _ = model.decode_batch(&[(0, 9)], &mut tap).unwrap();
    let _ = model.prefill_seq(1, &[2, 5], &mut tap).unwrap();
    assert_eq!(model.graph_capture_count(), captures_before);

    model.swap_abl4(Some(&abl_b), 1.0).unwrap();
    model.swap_lora(Some(&lora_b), 1.0).unwrap();
    let b1_swap_gpu = model.decode_batch(&[(0, 21)], &mut tap).unwrap();
    let captures_after_b1_lora = model.graph_capture_count();
    assert_eq!(captures_after_b1_lora, captures_before + 1);
    assert_logits_parity(
        &b1_swap_ref.logits,
        &b1_swap_gpu[0].logits,
        "synthetic_b1_hotswap",
    );

    let _ = model.shrink_host_vmm(1usize << 30).unwrap();
    let b1_shrink_gpu = model.decode_batch(&[(0, 33)], &mut tap).unwrap();
    assert_eq!(model.graph_capture_count(), captures_after_b1_lora);
    assert_logits_parity(
        &b1_shrink_ref.logits,
        &b1_shrink_gpu[0].logits,
        "synthetic_b1_shrink_fallback",
    );
    let _ = model.regrow_host_vmm(1usize << 30).unwrap();

    let b2_gpu = model.decode_batch(&[(0, 55), (1, 44)], &mut tap).unwrap();
    assert_eq!(model.graph_capture_count(), captures_after_b1_lora + 1);
    assert_logits_parity(
        &b2_seq1_ref.logits,
        &b2_gpu[1].logits,
        "synthetic_b2_seq1_hotswap",
    );

    let block_hash = BlockHash::compute(
        BlockHash::ROOT,
        &prompt,
        "synthetic",
        &[0u8; 32],
        &[0u8; 32],
    );
    let pages = Vec::new();
    let bundle = model
        .park_prefix_block(
            block_hash,
            BlockHash::ROOT,
            prompt.len(),
            &pages,
            None,
            &park_dir,
            false,
        )
        .unwrap();
    let _ = model.restore_prefix_block(&bundle, block_hash).unwrap();
}

#[test]
fn real_mistral5_golden_oracle_and_lifecycle_parity() {
    let Some(real_basalt_os) = std::env::var_os("CALDERA_TEST_MISTRAL5_MODEL") else {
        return;
    };
    let real_basalt_path = PathBuf::from(real_basalt_os);
    if !real_basalt_path.exists() {
        return;
    }
    let Some(real_abl4_os) = std::env::var_os("CALDERA_TEST_MISTRAL5_ABL") else {
        return;
    };
    let real_abl4_path = PathBuf::from(real_abl4_os);
    if !real_abl4_path.exists() {
        return;
    }

    let dir = TempDir::new("m5_real_oracle");
    let golden_path = dir.path.join("golden.bin");
    let abl4 = Abl4File::open(&real_abl4_path).unwrap();
    let cfg = {
        let bf = BasaltFile::open(&real_basalt_path).unwrap();
        Mistral5Config::from_basalt(&bf).unwrap()
    };
    let lora = make_synthetic_lora(&cfg, 1.0);

    let prompt0 = [1u32];
    let prompt1 = [1u32];

    let (mtp_ref, b1_warm_ref, b1_swap_ref) = {
        let mut cpu = CpuMistral5Ref::open(&real_basalt_path).unwrap();
        cpu.set_abl4(Some(abl4.clone()), 1.0);
        let trace = cpu.capture_trace(&prompt0).unwrap();
        assert_eq!(trace.layers.len(), 44);
        write_golden_bin(&golden_path, &trace);

        cpu.reset_state();
        cpu.set_abl4(None, 0.0);
        let out0 = cpu.forward_tokens(&prompt0).unwrap();
        let mtp_ref = cpu.forward_mtp(&out0.h_final, 1468, 3).unwrap();
        let b1_warm_ref = cpu.forward_tokens(&[1504]).unwrap();

        cpu.reset_state();
        cpu.set_abl4(Some(abl4.clone()), 1.0);
        cpu.set_lora(Some(lora.clone()), 1.0);
        let b1_swap_ref = cpu.forward_tokens(&[1]).unwrap();

        (mtp_ref, b1_warm_ref, b1_swap_ref)
    };

    let nvrtc_cache = shared_nvrtc_cache_dir();
    let gpu = GpuCtx::new(Some(&nvrtc_cache));
    let (rt, kernels, gemm) = gpu.refs();
    let is_sm120 = rt.info.is_sm120();
    let mut model = Mistral5Model::open(
        rt,
        kernels,
        gemm,
        &real_basalt_path,
        Mistral5LoadOptions {
            abl4: Some((abl4.clone(), 1.0)),
            nvrtc_cache_dir: Some(nvrtc_cache),
            ..Default::default()
        },
    )
    .unwrap();

    let prof = model.phase_profile();
    assert!(
        prof.expert_slots_l28 <= 220,
        "MTP layer 28 should hold ~182 slots, got {}",
        prof.expert_slots_l28
    );
    assert_eq!(model.draft_vocab_ids().len(), 33_280);
    if is_sm120 {
        assert!(model.supports_gpu_sampling());
    }
    model.observe_draft_vocab_tokens(&[150_000]);
    assert_eq!(model.draft_vocab_ids()[32_768], 150_000);

    let golden = read_golden_bin(&golden_path);
    let gpu_trace = model.capture_trace(&prompt0).unwrap();
    assert_trace_parity(&golden, &gpu_trace, "real_mistral5_44layer");

    model.swap_abl4(None, 0.0).unwrap();
    model.reset_state().unwrap();

    let mut tap = EagerDebugTap::disabled();
    assert_eq!(model.mtp_max_pages(), 2731);
    let _ = model.prefill_seq(0, &prompt0, &mut tap).unwrap();

    let mtp_gpu = model.draft_mtp(0, 1468, 3).unwrap();
    assert_eq!(mtp_gpu.logits_per_step.len(), 3);
    for (d, (exp, act)) in mtp_ref
        .logits_per_step
        .iter()
        .zip(mtp_gpu.logits_per_step.iter())
        .enumerate()
    {
        assert_logits_parity(exp, act, &format!("real_mtp_depth_{d}"));
    }
    model.commit_mtp(0, 0);

    let mtp_greedy = model.draft_mtp_greedy(0, 1468, 3).unwrap();
    assert_eq!(mtp_greedy.len(), 3);
    model.commit_mtp(0, 0);

    if is_sm120 {
        let backup = model.verify_backup_ptr_for(0);
        let snap_pos = model.snapshot_seq_state(0, backup).unwrap();
        let mut cur_tok = 1468u32;
        for _ in 0..10 {
            let g = model.decode_batch_greedy(&[(0, cur_tok)]).unwrap();
            cur_tok = g[0].0;
        }
        let d_toks = model.draft_mtp_greedy(0, cur_tok, 3).unwrap();
        model.commit_mtp(0, 0);
        let v_toks = [cur_tok, d_toks[0], d_toks[1], d_toks[2]];
        let spec = GpuSampleSpec {
            temperature: 0.6,
            top_p: 0.95,
            top_k: 40,
            min_p: 0.05,
            seed: 42,
            base_step: 7,
        };
        let sampled = model.verify_seq_tokens_sampled(0, &v_toks, spec).unwrap();
        assert_eq!(sampled.len(), 4);
        let mut gpu_hits = 0usize;
        for (idx, &(got_tok, got_pm)) in sampled.iter().enumerate() {
            let row = model.try_read_verify_logits_row(idx).unwrap().unwrap();
            let mut best_v = f32::NEG_INFINITY;
            for &v in &row {
                if v > best_v {
                    best_v = v;
                }
            }
            let raw_sum: f32 = row
                .iter()
                .filter(|&&v| v - best_v > -20.0)
                .map(|&v| (v - best_v).exp())
                .sum();
            let exp_pm = if raw_sum > 0.0 { 1.0 / raw_sum } else { 1.0 };
            let inv_t = 1.0f64 / (spec.temperature as f64);
            let smax = (best_v as f64) * inv_t;
            let mut cands: Vec<(u32, f64)> = Vec::new();
            let mut psum = 0.0f64;
            for (i, &v) in row.iter().enumerate() {
                if v.is_finite() {
                    let dt = (v as f64) * inv_t - smax;
                    if dt > -30.0 {
                        let p = dt.exp();
                        psum += p;
                        cands.push((i as u32, p));
                    }
                }
            }
            for (_, p) in &mut cands {
                *p /= psum;
            }
            cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            cands.truncate(spec.top_k as usize);
            let mp_thr = cands[0].1 * (spec.min_p as f64);
            let k_mp = cands
                .iter()
                .position(|&(_, p)| p < mp_thr)
                .unwrap_or(cands.len())
                .max(1);
            cands.truncate(k_mp);
            let mut cum = 0.0f64;
            let mut k_tp = cands.len();
            for (i, &(_, p)) in cands.iter().enumerate() {
                cum += p;
                if cum >= spec.top_p as f64 {
                    k_tp = (i + 1).max(1);
                    break;
                }
            }
            cands.truncate(k_tp);
            let kept_sum: f64 = cands.iter().map(|&(_, p)| p).sum();
            let mut z = spec
                .seed
                .wrapping_add((spec.base_step + idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
                .wrapping_add(0x9e37_79b9_7f4a_7c15);
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            let u = ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * kept_sum;
            let mut acc = 0.0f64;
            let mut exp_tok = cands.last().unwrap().0;
            for &(id, p) in &cands {
                acc += p;
                if acc >= u {
                    exp_tok = id;
                    break;
                }
            }
            if got_tok != u32::MAX {
                gpu_hits += 1;
                assert_eq!(got_tok, exp_tok, "real verify_seq_tokens_sampled row {idx}");
                assert!(
                    (got_pm - exp_pm).abs() < 5e-3,
                    "real verify_seq_tokens_sampled pmax row {idx}: got={got_pm} exp={exp_pm}"
                );
            }
        }
        assert!(
            gpu_hits >= 2,
            "expected GPU stochastic sampler fast-path hits on real Mistral-5, got {gpu_hits}/4"
        );
        model.restore_seq_state(0, backup, snap_pos).unwrap();
    }

    let b1_warm_gpu = model.decode_batch(&[(0, 1504)], &mut tap).unwrap();
    assert_logits_parity(&b1_warm_ref.logits, &b1_warm_gpu[0].logits, "real_b1_warm");

    let _ = model.prefill_seq(1, &prompt1, &mut tap).unwrap();
    let _ = model
        .decode_batch(&[(0, 921), (1, 1504)], &mut tap)
        .unwrap();
    let captures_after_warmup = model.graph_capture_count();
    assert!(captures_after_warmup >= 2);

    model.swap_abl4(Some(&abl4), 1.0).unwrap();
    model.swap_lora(Some(&lora), 1.0).unwrap();

    model.reset_seq(0).unwrap();
    let b1_swap_gpu = model.decode_batch(&[(0, 1)], &mut tap).unwrap();
    let captures_after_b1_lora = model.graph_capture_count();
    assert_eq!(
        captures_after_b1_lora,
        captures_after_warmup + 1,
        "swap_abl4 + swap_lora captured unexpected graph count"
    );
    assert_logits_parity(
        &b1_swap_ref.logits,
        &b1_swap_gpu[0].logits,
        "real_b1_hotswap",
    );

    let initial_mapped = model.host_vmm_mapped_chunks();
    let released = model.shrink_host_vmm(64usize << 30).unwrap();
    assert!(released > 0);
    assert!(model.host_vmm_mapped_chunks() < initial_mapped);

    model.reset_seq(0).unwrap();
    let b1_shrink_gpu = model.decode_batch(&[(0, 1)], &mut tap).unwrap();
    assert_eq!(model.graph_capture_count(), captures_after_b1_lora);
    assert_logits_parity(
        &b1_swap_ref.logits,
        &b1_shrink_gpu[0].logits,
        "real_b1_shrink_disk_fallback",
    );

    let _ = model.regrow_host_vmm(32usize << 30).unwrap();

    model.reset_seq(1).unwrap();
    let b2_swap_gpu = model.decode_batch(&[(0, 1504), (1, 1)], &mut tap).unwrap();
    assert_eq!(model.pending_promotion_queue_len(), 0);
    assert_eq!(model.graph_capture_count(), captures_after_b1_lora + 1);
    assert_logits_parity(
        &b1_swap_ref.logits,
        &b2_swap_gpu[1].logits,
        "real_b2_seq1_hotswap",
    );
}

#[test]
fn synthetic_mistral5_promotion_queue_and_verify_rollback() {
    let dir = TempDir::new("m5_verify_sync");
    let basalt_path = build_synthetic_mistral5_basalt(&dir.path);

    let mut cpu = CpuMistral5Ref::open(&basalt_path).unwrap();
    let prompt = [1u32, 3, 7];
    let p_out = cpu.forward_tokens(&prompt).unwrap();
    let verify_toks = [9u32, 11, 13, 15];
    let mut cpu_verify_outs = Vec::with_capacity(verify_toks.len());
    for &t in &verify_toks {
        cpu_verify_outs.push(cpu.forward_tokens(&[t]).unwrap());
    }

    let mut cpu_rollback = CpuMistral5Ref::open(&basalt_path).unwrap();
    let _ = cpu_rollback.forward_tokens(&prompt).unwrap();
    let _ = cpu_rollback.forward_tokens(&[9u32, 11]).unwrap();
    let post_rollback_ref = cpu_rollback.forward_tokens(&[42u32]).unwrap();

    let mut cpu_mtp = CpuMistral5Ref::open(&basalt_path).unwrap();
    let m0 = cpu_mtp.forward_tokens(&prompt).unwrap();
    let m_draft = cpu_mtp.forward_mtp(&m0.h_final, 9, 3).unwrap();
    let full_seq = [
        9u32,
        m_draft.draft_tokens[0],
        m_draft.draft_tokens[1],
        m_draft.draft_tokens[2],
    ];
    let mut m_verify_cpu = Vec::with_capacity(4);
    for &t in &full_seq {
        m_verify_cpu.push(cpu_mtp.forward_tokens(&[t]).unwrap());
    }
    let _ = cpu_mtp
        .forward_mtp(&m_verify_cpu[2].h_final, m_draft.draft_tokens[2], 1)
        .unwrap();
    let next_mtp_ref = cpu_mtp
        .forward_mtp(&m_verify_cpu[3].h_final, 25, 2)
        .unwrap();

    let nvrtc_cache = shared_nvrtc_cache_dir();
    let gpu = GpuCtx::new(Some(&nvrtc_cache));
    let (rt, kernels, gemm) = gpu.refs();
    let mut model = Mistral5Model::open(
        rt,
        kernels,
        gemm,
        &basalt_path,
        Mistral5LoadOptions {
            expert_cache_slots: Some(2),
            verify_section_checksums: true,
            nvrtc_cache_dir: Some(nvrtc_cache),
            ..Default::default()
        },
    )
    .unwrap();

    let mut tap = EagerDebugTap::disabled();
    let _ = model.prefill_seq(0, &prompt, &mut tap).unwrap();
    for tok in 20u32..32u32 {
        let _ = model.decode_batch(&[(0, tok)], &mut tap).unwrap();
        assert_eq!(model.pending_promotion_queue_len(), 0);
    }

    model.reset_seq(0).unwrap();
    let g_p = model.prefill_seq(0, &prompt, &mut tap).unwrap();
    assert_logits_parity(&p_out.logits, &g_p.logits, "verify_prompt");

    let snap_pos = model
        .snapshot_seq_state(0, model.verify_backup_ptr())
        .unwrap();
    assert_eq!(snap_pos, prompt.len());

    let verify_outs = model.verify_seq_tokens(0, &verify_toks, &mut tap).unwrap();
    assert_eq!(verify_outs.len(), verify_toks.len());
    assert_eq!(model.pending_promotion_queue_len(), 0);
    for (i, (exp, act)) in cpu_verify_outs.iter().zip(verify_outs.iter()).enumerate() {
        assert_logits_parity(&exp.logits, &act.logits, &format!("verify_tok_{i}"));
        let h_cos = cosine_similarity(&exp.h_final, &act.h_final);
        assert!(h_cos >= 0.999, "verify_tok_{i} h_final cos={h_cos}");
    }

    model
        .restore_seq_state(0, model.verify_backup_ptr(), snap_pos)
        .unwrap();
    assert_eq!(model.seq_len(0), snap_pos);
    let replay_outs = model.verify_seq_tokens(0, &[9u32, 11], &mut tap).unwrap();
    assert_eq!(model.seq_len(0), snap_pos + 2);
    model
        .set_seq_last_h_final(0, &replay_outs[1].h_final)
        .unwrap();
    let after_rb = model.decode_batch(&[(0, 42u32)], &mut tap).unwrap();
    assert_logits_parity(
        &post_rollback_ref.logits,
        &after_rb[0].logits,
        "post_verify_rollback",
    );

    model.reset_seq(0).unwrap();
    let _ = model.prefill_seq(0, &prompt, &mut tap).unwrap();
    let g_draft = model.draft_mtp(0, 9, 3).unwrap();
    assert_eq!(g_draft.draft_tokens, m_draft.draft_tokens);
    assert_eq!(model.mtp_pos(0), 3);

    let full_verify = model.verify_seq_tokens(0, &full_seq, &mut tap).unwrap();
    assert_eq!(full_verify.len(), 4);

    model.commit_mtp(0, 4);
    assert_eq!(model.mtp_pos(0), 3);

    model
        .commit_mtp_synced(0, 4, &[(g_draft.draft_tokens[2], &full_verify[2].h_final)])
        .unwrap();
    assert_eq!(model.mtp_pos(0), 4);

    model
        .set_seq_last_h_final(0, &full_verify[3].h_final)
        .unwrap();
    let next_mtp_gpu = model.draft_mtp(0, 25, 2).unwrap();
    assert_eq!(model.mtp_pos(0), 6);
    for (d, (exp, act)) in next_mtp_ref
        .logits_per_step
        .iter()
        .zip(next_mtp_gpu.logits_per_step.iter())
        .enumerate()
    {
        assert_logits_parity(exp, act, &format!("post_full_accept_mtp_{d}"));
    }
}

#[test]
fn synthetic_mistral5_mtp_1m_context_over_12k() {
    let dir = TempDir::new("m5_mtp_1m");
    let basalt_path = build_synthetic_mistral5_basalt_with_ctx(&dir.path, 1_048_576);
    let nvrtc_cache = shared_nvrtc_cache_dir();
    let gpu = GpuCtx::new(Some(&nvrtc_cache));
    let (rt, kernels, gemm) = gpu.refs();
    let mut model = Mistral5Model::open(
        rt,
        kernels,
        gemm,
        &basalt_path,
        Mistral5LoadOptions {
            expert_cache_slots: Some(4),
            max_vram_arena_bytes: Some(256 << 20),
            nvrtc_cache_dir: Some(nvrtc_cache),
            ..Default::default()
        },
    )
    .unwrap();

    assert_eq!(model.mtp_max_pages(), 2731);
    let mut tap = EagerDebugTap::disabled();
    let p_out = model.prefill_seq(0, &[1u32, 2u32], &mut tap).unwrap();
    let mut pairs: Vec<(u32, &[f32])> = Vec::with_capacity(12_295);
    for i in 0..12_295usize {
        pairs.push((((i % 64) + 1) as u32, &p_out.h_final));
    }
    model.commit_mtp_synced(0, 12_295, &pairs).unwrap();
    assert_eq!(model.mtp_pos(0), 12_295);

    let mtp_far = model.draft_mtp(0, 9, 2).unwrap();
    assert_eq!(mtp_far.draft_tokens.len(), 2);
    assert_eq!(model.mtp_pos(0), 12_297);
}

#[test]
fn synthetic_mistral5_park_and_restore_seq_prefix_bundle() {
    let dir = TempDir::new("m5_park_restore");
    let basalt_path = build_synthetic_mistral5_basalt(&dir.path);
    let park_dir = dir.path.join("park_bundles");
    let nvrtc_cache = shared_nvrtc_cache_dir();
    let gpu = GpuCtx::new(Some(&nvrtc_cache));
    let (rt, kernels, gemm) = gpu.refs();
    let mut model = Mistral5Model::open(
        rt,
        kernels,
        gemm,
        &basalt_path,
        Mistral5LoadOptions {
            expert_cache_slots: Some(4),
            nvrtc_cache_dir: Some(nvrtc_cache),
            ..Default::default()
        },
    )
    .unwrap();

    let prompt = [1u32, 3, 7, 11];
    let mut tap = EagerDebugTap::disabled();
    let _ = model.prefill_seq(0, &prompt, &mut tap).unwrap();

    let block_hash = BlockHash::compute(
        BlockHash::ROOT,
        &prompt,
        "synthetic",
        &[0u8; 32],
        &[0u8; 32],
    );
    let (bundle_path, kv_bytes, gdp_bytes) = model
        .park_seq_prefix_bundle(
            0,
            block_hash,
            BlockHash::ROOT,
            prompt.len(),
            &park_dir,
            false,
        )
        .unwrap();
    assert!(kv_bytes > 0);
    assert_eq!(gdp_bytes, model.ckpt_bytes());
    assert!(gdp_bytes > 0);

    let before_out = model.decode_batch(&[(0, 19)], &mut tap).unwrap();

    model.reset_seq(0).unwrap();
    assert_eq!(model.seq_len(0), 0);

    let (restored_kv, restored_gdp) = model
        .restore_seq_prefix_bundle(0, &bundle_path, block_hash, prompt.len())
        .unwrap();
    assert_eq!(restored_kv, kv_bytes);
    assert_eq!(restored_gdp, gdp_bytes);
    assert_eq!(model.seq_len(0), prompt.len());

    let after_out = model.decode_batch(&[(0, 19)], &mut tap).unwrap();
    let cos = cosine_similarity(&before_out[0].logits, &after_out[0].logits);
    let kl = kl_divergence(&before_out[0].logits, &after_out[0].logits);
    assert!(cos >= 0.999999, "restored decode cos={cos}");
    assert!(kl < 1e-6, "restored decode kl={kl}");
    assert_eq!(argmax(&before_out[0].logits), argmax(&after_out[0].logits));
}

#[test]
fn synthetic_mistral5_park_non_aligned_pos_matches_unparked() {
    let dir = TempDir::new("m5_park_non_aligned");
    let basalt_path = build_synthetic_mistral5_basalt(&dir.path);
    let park_dir = dir.path.join("park_bundles");
    let nvrtc_cache = shared_nvrtc_cache_dir();
    let gpu = GpuCtx::new(Some(&nvrtc_cache));
    let (rt, kernels, gemm) = gpu.refs();
    let mut model = Mistral5Model::open(
        rt,
        kernels,
        gemm,
        &basalt_path,
        Mistral5LoadOptions {
            expert_cache_slots: Some(4),
            nvrtc_cache_dir: Some(nvrtc_cache),
            ..Default::default()
        },
    )
    .unwrap();

    let all_tokens: Vec<u32> = (0..404usize).map(|i| ((i * 7 + 1) % 64) as u32).collect();
    let mut tap = EagerDebugTap::disabled();

    let pre_unparked = model.prefill_seq(0, &all_tokens[..400], &mut tap).unwrap();
    let last_h = model.read_seq_last_h_final(0).unwrap().unwrap();
    assert!(cosine_similarity(&pre_unparked.h_final, &last_h) >= 0.999999);
    for &t in &all_tokens[400..404] {
        let _ = model.decode_batch(&[(0, t)], &mut tap).unwrap();
    }
    assert_eq!(model.seq_len(0), 404);
    let expected = model.decode_batch(&[(0, 77)], &mut tap).unwrap();

    model.reset_seq(0).unwrap();
    assert!(model.read_seq_last_h_final(0).unwrap().is_none());

    let _ = model.prefill_seq(0, &all_tokens[..8], &mut tap).unwrap();
    let _ = model.prefill_seq(0, &all_tokens[8..400], &mut tap).unwrap();
    for &t in &all_tokens[400..404] {
        let _ = model.decode_batch(&[(0, t)], &mut tap).unwrap();
    }
    assert_eq!(model.seq_len(0), 404);

    let bad_hash = BlockHash::compute(
        BlockHash::ROOT,
        &all_tokens[..320],
        "synthetic",
        &[0u8; 32],
        &[0u8; 32],
    );
    assert!(
        model
            .park_seq_prefix_bundle(0, bad_hash, BlockHash::ROOT, 320, &park_dir, false)
            .is_err()
    );

    let block_hash = BlockHash::compute(
        BlockHash::ROOT,
        &all_tokens[..384],
        "synthetic",
        &[0u8; 32],
        &[0u8; 32],
    );
    let (bundle_path, kv_bytes, gdp_bytes) = model
        .park_seq_prefix_bundle(0, block_hash, BlockHash::ROOT, 384, &park_dir, false)
        .unwrap();
    assert!(kv_bytes > 0);
    assert_eq!(gdp_bytes, model.ckpt_bytes());

    model.reset_seq(0).unwrap();
    let (restored_kv, restored_gdp) = model
        .restore_seq_prefix_bundle(0, &bundle_path, block_hash, 384)
        .unwrap();
    assert_eq!(restored_kv, kv_bytes);
    assert_eq!(restored_gdp, gdp_bytes);
    assert_eq!(model.seq_len(0), 384);

    let _ = model
        .prefill_seq(0, &all_tokens[384..404], &mut tap)
        .unwrap();
    assert_eq!(model.seq_len(0), 404);
    let actual = model.decode_batch(&[(0, 77)], &mut tap).unwrap();

    let cos = cosine_similarity(&expected[0].logits, &actual[0].logits);
    let kl = kl_divergence(&expected[0].logits, &actual[0].logits);
    assert!(cos >= 0.999999, "non-aligned park/restore cos={cos}");
    assert!(kl < 1e-6, "non-aligned park/restore kl={kl}");
    assert_eq!(argmax(&expected[0].logits), argmax(&actual[0].logits));
}

#[test]
fn synthetic_mistral5_replay_gdp_only_parity() {
    let dir = TempDir::new("m5_replay_gdp_only");
    let basalt_path = build_synthetic_mistral5_basalt(&dir.path);
    let nvrtc_cache = shared_nvrtc_cache_dir();
    let gpu = GpuCtx::new(Some(&nvrtc_cache));
    let (rt, kernels, gemm) = gpu.refs();
    let mut model = Mistral5Model::open(
        rt,
        kernels,
        gemm,
        &basalt_path,
        Mistral5LoadOptions {
            expert_cache_slots: Some(16),
            nvrtc_cache_dir: Some(nvrtc_cache),
            ..Default::default()
        },
    )
    .unwrap();

    let prompt = [1u32, 3, 5, 7, 9, 11, 13, 15, 17, 19];
    let verify_toks = [21u32, 23, 25, 27];
    let mut tap = EagerDebugTap::disabled();
    let _ = model.prefill_seq(0, &prompt, &mut tap).unwrap();

    let backup = model.verify_backup_ptr();
    let snap_pos = model.snapshot_seq_state(0, backup).unwrap();
    assert_eq!(snap_pos, prompt.len());

    let _ = model.verify_seq_tokens_greedy(0, &verify_toks).unwrap();
    let fast_ok = model.replay_gdp_only(0, backup, snap_pos, 2).unwrap();
    assert!(fast_ok);
    assert_eq!(model.seq_len(0), snap_pos + 2);
    let fast_h = model.read_seq_last_h_final(0).unwrap().unwrap();
    let fast_next = model.decode_batch(&[(0, 29)], &mut tap).unwrap();

    model.restore_seq_state(0, backup, snap_pos).unwrap();
    let _ = model.prefill_seq(0, &verify_toks[..2], &mut tap).unwrap();
    assert_eq!(model.seq_len(0), snap_pos + 2);
    let ref_h = model.read_seq_last_h_final(0).unwrap().unwrap();
    let ref_next = model.decode_batch(&[(0, 29)], &mut tap).unwrap();

    let h_cos = cosine_similarity(&fast_h, &ref_h);
    let l_cos = cosine_similarity(&fast_next[0].logits, &ref_next[0].logits);
    let l_kl = kl_divergence(&fast_next[0].logits, &ref_next[0].logits);
    assert!(h_cos >= 0.999999, "replay_gdp_only h_final cos={h_cos}");
    assert!(l_cos >= 0.999999, "replay_gdp_only next logits cos={l_cos}");
    assert!(l_kl < 1e-6, "replay_gdp_only next logits kl={l_kl}");
    assert_eq!(argmax(&fast_next[0].logits), argmax(&ref_next[0].logits));

    model.reset_seq(0).unwrap();
    let _ = model.prefill_seq(0, &prompt, &mut tap).unwrap();
    let backup2 = model.verify_backup_ptr();
    let snap2 = model.snapshot_seq_state(0, backup2).unwrap();
    let mtp_start = model.mtp_pos(0);
    let _ = model.draft_mtp(0, verify_toks[0], 1).unwrap();
    assert_eq!(model.mtp_pos(0), mtp_start + 1);
    let ref_verify = model.verify_seq_tokens(0, &verify_toks, &mut tap).unwrap();
    let target_mtp = mtp_start + 4;
    let tail_pairs: Vec<(u32, &[f32])> = (1..=3)
        .map(|rel| (verify_toks[rel], ref_verify[rel - 1].h_final.as_slice()))
        .collect();
    model.commit_mtp_synced(0, target_mtp, &tail_pairs).unwrap();
    assert_eq!(model.mtp_pos(0), target_mtp);
    let ref_mtp_draft = model.draft_mtp(0, verify_toks[3], 2).unwrap();

    model.restore_seq_state(0, backup2, snap2).unwrap();
    model.commit_mtp(0, mtp_start + 1);
    assert!(model.can_verify_greedy_in_place(0, verify_toks.len()));
    let _ = model.verify_seq_tokens_greedy(0, &verify_toks).unwrap();
    let row0 = model.read_verify_logits_row(0).unwrap();
    assert_eq!(argmax(&row0), argmax(&ref_verify[0].logits));
    let committed = model
        .commit_mtp_from_verify_gpu(0, target_mtp, mtp_start, &verify_toks)
        .unwrap();
    assert!(committed);
    assert_eq!(model.mtp_pos(0), target_mtp);
    let fast_mtp_draft = model.draft_mtp(0, verify_toks[3], 2).unwrap();
    assert_eq!(fast_mtp_draft.draft_tokens, ref_mtp_draft.draft_tokens);
    for step in 0..2 {
        let m_cos = cosine_similarity(
            &fast_mtp_draft.logits_per_step[step],
            &ref_mtp_draft.logits_per_step[step],
        );
        assert!(
            m_cos >= 0.999999,
            "multi-step commit_mtp_from_verify_gpu step {step} cos={m_cos}"
        );
    }

    model.reset_seq(0).unwrap();
    let page_prefix: Vec<u32> = (0..382).map(|i| ((i * 5 + 1) % 256) as u32).collect();
    let _ = model.prefill_seq(0, &page_prefix, &mut tap).unwrap();
    assert!(!model.can_verify_greedy_in_place(0, 4));
    let _ = model.verify_seq_tokens_greedy(0, &verify_toks).unwrap();
    assert!(model.read_verify_logits_row(0).is_err());
}

#[test]
fn synthetic_mistral5_hybrid_verify_and_b2_slot_order_parity() {
    let dir = TempDir::new("m5_hybrid_b2_parity");
    let basalt_path = build_synthetic_mistral5_basalt(&dir.path);
    let nvrtc_cache = shared_nvrtc_cache_dir();
    let gpu = GpuCtx::new(Some(&nvrtc_cache));
    let (rt, kernels, gemm) = gpu.refs();
    let mut model = Mistral5Model::open(
        rt,
        kernels,
        gemm,
        &basalt_path,
        Mistral5LoadOptions {
            expert_cache_slots: Some(8),
            nvrtc_cache_dir: Some(nvrtc_cache),
            ..Default::default()
        },
    )
    .unwrap();

    let pa = [1u32, 3, 5, 7, 9, 11, 13, 15];
    let pb = [2u32, 4, 6, 8, 10, 12, 14, 16, 18, 20];
    let va = [21u32, 23];
    let vb = [22u32, 24];

    model.reset_state().unwrap();
    let _ = model.prefill_seq_greedy(0, &pa).unwrap();
    let ref_a0 = model.decode_batch_greedy(&[(0, va[0])]).unwrap()[0].0;
    let ref_a1 = model.decode_batch_greedy(&[(0, va[1])]).unwrap()[0].0;

    model.reset_state().unwrap();
    let _ = model.prefill_seq_greedy(0, &pb).unwrap();
    let ref_b0 = model.decode_batch_greedy(&[(0, vb[0])]).unwrap()[0].0;
    let ref_b1 = model.decode_batch_greedy(&[(0, vb[1])]).unwrap()[0].0;

    model.reset_state().unwrap();
    let _ = model.prefill_seq_greedy(0, &pa).unwrap();
    let _ = model.prefill_seq_greedy(1, &pb).unwrap();
    let bak_a = model.verify_backup_ptr_for(0);
    let snap_a = model.snapshot_seq_state(0, bak_a).unwrap();
    let bak_b = model.verify_backup_ptr_for(1);
    let snap_b = model.snapshot_seq_state(1, bak_b).unwrap();

    let g_rev = model
        .verify_batch_greedy(&[(1, &vb[..]), (0, &va[..])])
        .unwrap();
    assert_eq!(g_rev[0][0].0, ref_b0);
    assert_eq!(g_rev[0][1].0, ref_b1);
    assert_eq!(g_rev[1][0].0, ref_a0);
    assert_eq!(g_rev[1][1].0, ref_a1);

    assert!(model.replay_gdp_only(1, bak_b, snap_b, 1).unwrap());
    assert!(model.replay_gdp_only(0, bak_a, snap_a, 1).unwrap());
    let g_after = model
        .decode_batch_greedy(&[(0, va[1]), (1, vb[1])])
        .unwrap();
    assert_eq!(g_after[0].0, ref_a1);
    assert_eq!(g_after[1].0, ref_b1);
    assert!(model.expert_cache_telemetry().total_lookups > 0);
}

#[test]
fn synthetic_mistral5_moering_page_boundary_sleeping_bell() {
    let dir = TempDir::new("m5_moering_boundary");
    let basalt_path = build_synthetic_mistral5_basalt(&dir.path);
    let nvrtc_cache = shared_nvrtc_cache_dir();
    let gpu = GpuCtx::new(Some(&nvrtc_cache));
    let (rt, kernels, gemm) = gpu.refs();
    let mut model = Mistral5Model::open(
        rt,
        kernels,
        gemm,
        &basalt_path,
        Mistral5LoadOptions {
            expert_cache_slots: Some(4),
            nvrtc_cache_dir: Some(nvrtc_cache),
            ..Default::default()
        },
    )
    .unwrap();

    let page_prefix: Vec<u32> = (0..381).map(|i| ((i * 5 + 1) % 64) as u32).collect();
    let verify_toks = [11u32, 17, 23, 29];
    let _ = model.prefill_seq_greedy(0, &page_prefix).unwrap();
    let backup = model.verify_backup_ptr();
    let snap_pos = model.snapshot_seq_state(0, backup).unwrap();
    assert_eq!(snap_pos, page_prefix.len());
    assert!(!model.can_verify_greedy_in_place(0, verify_toks.len()));

    std::thread::sleep(Duration::from_millis(5));
    let split_greedy = model.verify_seq_tokens_greedy(0, &verify_toks).unwrap();
    assert_eq!(split_greedy.len(), verify_toks.len());

    let mtp_b1 = model.draft_mtp_greedy(0, split_greedy[3].0, 3).unwrap();
    assert_eq!(mtp_b1.len(), 3);
    let _ = model.prefill_seq_greedy(1, &[3u32, 7, 13]).unwrap();
    let mtp_b2 = model
        .draft_mtp_batch_greedy(&[(0, split_greedy[3].0), (1, 19u32)], 2)
        .unwrap();
    assert_eq!(mtp_b2.len(), 2);
    assert_eq!(mtp_b2[0].len(), 2);
    assert_eq!(mtp_b2[1].len(), 2);

    model.restore_seq_state(0, backup, snap_pos).unwrap();
    for (i, &t) in verify_toks.iter().enumerate() {
        let single = model.decode_batch_greedy(&[(0, t)]).unwrap();
        assert_eq!(
            split_greedy[i].0, single[0].0,
            "page-boundary split token {i} diverged"
        );
    }
}

#[test]
fn synthetic_mistral5_draft_chain_row_kept_and_decode_telemetry() {
    let dir = TempDir::new("m5_draft_chain_row_kept");
    let basalt_path = build_synthetic_mistral5_basalt(&dir.path);
    let nvrtc_cache = shared_nvrtc_cache_dir();
    let gpu = GpuCtx::new(Some(&nvrtc_cache));
    let (rt, kernels, gemm) = gpu.refs();

    let mut all_res = Mistral5Model::open(
        &rt,
        Arc::clone(&kernels),
        Arc::clone(&gemm),
        &basalt_path,
        Mistral5LoadOptions {
            nvrtc_cache_dir: Some(nvrtc_cache.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    let p0 = [1u32, 3, 5, 7, 9, 11, 13, 15];
    let p1 = [2u32, 4, 6, 8, 10, 12, 14, 16, 18];

    let (t0, _) = all_res.prefill_seq_greedy_with_mtp(0, &p0).unwrap();
    let ref_b1 = all_res.draft_mtp(0, t0, 3).unwrap().draft_tokens;

    all_res.reset_state().unwrap();
    let (t0b, _) = all_res.prefill_seq_greedy_with_mtp(0, &p0).unwrap();
    assert_eq!(t0, t0b);
    let caps_before = all_res.graph_capture_count();
    let chain_b1 = all_res.draft_mtp_greedy(0, t0b, 3).unwrap();
    assert_eq!(chain_b1, ref_b1);
    assert_eq!(all_res.graph_capture_count(), caps_before + 1);

    all_res.reset_state().unwrap();
    let (t1, _) = all_res.prefill_seq_greedy_with_mtp(0, &p1).unwrap();
    let ref_p1 = all_res.draft_mtp(0, t1, 3).unwrap().draft_tokens;

    all_res.reset_state().unwrap();
    let (a0, _) = all_res.prefill_seq_greedy_with_mtp(0, &p0).unwrap();
    let (b0, _) = all_res.prefill_seq_greedy_with_mtp(1, &p1).unwrap();
    let chain_b2 = all_res
        .draft_mtp_batch_greedy(&[(0, a0), (1, b0)], 3)
        .unwrap();
    assert_eq!(chain_b2[0], ref_b1);
    assert_eq!(chain_b2[1], ref_p1);
    drop(all_res);

    let mut hybrid = Mistral5Model::open(
        rt,
        kernels,
        gemm,
        &basalt_path,
        Mistral5LoadOptions {
            expert_cache_slots: Some(8),
            nvrtc_cache_dir: Some(nvrtc_cache),
            ..Default::default()
        },
    )
    .unwrap();
    let n_moe = hybrid.mistral5_config().expert_layer_count;
    let top_k = hybrid.mistral5_config().expert_used_count;

    let (tok0, _) = hybrid.prefill_seq_greedy_with_mtp(0, &p0).unwrap();
    assert!(hybrid.expert_cache_prefill_telemetry().total_lookups > 0);
    assert_eq!(hybrid.expert_cache_decode_telemetry().total_lookups, 0);

    let mtp_before = hybrid.mtp_pos(0);
    let drafts = hybrid.draft_mtp_greedy(0, tok0, 3).unwrap();
    let ver = [tok0, drafts[0], drafts[1], drafts[2]];
    let backup = hybrid.verify_backup_ptr();
    let snap = hybrid.snapshot_seq_state(0, backup).unwrap();
    let _ = hybrid.verify_seq_tokens_greedy(0, &ver).unwrap();
    assert_eq!(hybrid.expert_cache_decode_telemetry().total_lookups, 0);

    assert!(hybrid.replay_gdp_only(0, backup, snap, 2).unwrap());
    let expected_after_reject = (2 * n_moe * top_k) as u64;
    assert_eq!(
        hybrid.expert_cache_decode_telemetry().total_lookups,
        expected_after_reject
    );
    assert_eq!(
        hybrid.expert_cache_telemetry().total_lookups,
        expected_after_reject
    );
    assert!(
        hybrid
            .commit_mtp_from_verify_gpu(0, mtp_before + 2, mtp_before, &ver)
            .unwrap()
    );
    assert_eq!(
        hybrid.expert_cache_decode_telemetry().total_lookups,
        expected_after_reject
    );

    let mtp_before2 = hybrid.mtp_pos(0);
    let drafts2 = hybrid.draft_mtp_greedy(0, drafts[1], 3).unwrap();
    let ver2 = [drafts[1], drafts2[0], drafts2[1], drafts2[2]];
    let _ = hybrid.verify_seq_tokens_greedy(0, &ver2).unwrap();
    assert!(
        hybrid
            .commit_mtp_from_verify_gpu(0, mtp_before2 + 4, mtp_before2, &ver2)
            .unwrap()
    );
    let expected_after_full = (6 * n_moe * top_k) as u64;
    assert_eq!(
        hybrid.expert_cache_decode_telemetry().total_lookups,
        expected_after_full
    );
}

#[test]
fn synthetic_mistral5_nvml_shrink_storm_cow_restore_and_mtp_batch_parity() {
    use caldera_models::common::adapters::compute_adapter_identity_hash;

    let dir = TempDir::new("m5_shrink_storm_cow");
    let basalt_path = build_synthetic_mistral5_basalt(&dir.path);
    let nvrtc_cache = shared_nvrtc_cache_dir();
    let gpu = GpuCtx::new(Some(&nvrtc_cache));
    let (rt, kernels, gemm) = gpu.refs();

    for (name, _regs, local, _smem) in kernels.kernel_resource_stats() {
        assert_eq!(local, 0, "CUDA kernel {name} spilled {local}B local memory");
    }

    let cfg = {
        let bf = BasaltFile::open(&basalt_path).unwrap();
        Mistral5Config::from_basalt(&bf).unwrap()
    };
    let abl = Abl4File {
        path: None,
        header: Abl4Header {
            hidden_size: cfg.hidden_size,
            num_layers: 2,
            max_rank: 1,
        },
        layers: (0..2)
            .map(|layer_index| Abl4Layer {
                layer_index,
                rank: 1,
                hidden_size: cfg.hidden_size,
                max_rank: 1,
                attn_matrix: vec![0.25],
                mlp_matrix: vec![0.125],
                basis: {
                    let mut b = vec![0.0f32; cfg.hidden_size];
                    b[0] = 1.0;
                    b
                },
            })
            .collect(),
    };
    let lora = make_synthetic_lora(&cfg, 0.75);

    let prompt_a: Vec<u32> = (0..384).map(|i| ((i * 7 + 3) % 128) as u32).collect();
    let prompt_b: Vec<u32> = (0..396).map(|i| ((i * 11 + 5) % 128) as u32).collect();
    let step_toks = [17u32, 29, 41, 53, 67];

    let mut tap = EagerDebugTap::disabled();

    let ref_after_storm = {
        let mut ref_m = Mistral5Model::open(
            &rt,
            Arc::clone(&kernels),
            Arc::clone(&gemm),
            &basalt_path,
            Mistral5LoadOptions {
                nvrtc_cache_dir: Some(nvrtc_cache.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        let _ = ref_m.prefill_seq_greedy(0, &prompt_b).unwrap();
        for &t in &step_toks[..3] {
            let _ = ref_m.decode_batch_greedy(&[(0, t)]).unwrap();
        }
        let _ = ref_m.prefill_seq_greedy(0, &prompt_a[..200]).unwrap();
        let mut storm_ref_toks = Vec::new();
        for &t in &step_toks[3..] {
            storm_ref_toks.push(ref_m.decode_batch_greedy(&[(0, t)]).unwrap()[0].0);
        }
        storm_ref_toks
    };

    let mut model = Mistral5Model::open(
        rt,
        kernels,
        gemm,
        &basalt_path,
        Mistral5LoadOptions {
            expert_cache_slots: Some(8),
            nvrtc_cache_dir: Some(nvrtc_cache.clone()),
            ..Default::default()
        },
    )
    .unwrap();

    model.swap_abl4(Some(&abl), 0.5).unwrap();
    model.swap_lora(Some(&lora), 1.25).unwrap();
    assert_eq!(
        model.adapter_identity_hash(),
        compute_adapter_identity_hash(Some(&abl), 0.5, Some(&lora), 1.25)
    );
    model.swap_abl4(None, 0.0).unwrap();
    assert_eq!(
        model.adapter_identity_hash(),
        compute_adapter_identity_hash(None, 0.0, Some(&lora), 1.25)
    );
    model.swap_lora(None, 0.0).unwrap();
    assert_eq!(
        model.adapter_identity_hash(),
        compute_adapter_identity_hash(None, 0.0, None, 0.0)
    );

    let _ = model.prefill_seq_greedy(0, &prompt_b).unwrap();
    let _ = model.decode_batch_greedy(&[(0, step_toks[0])]).unwrap();
    let _ = model.shrink_vram_vmm(512 << 20).unwrap();
    let _ = model.shrink_host_vmm(32 << 20).unwrap();
    let _ = model.decode_batch_greedy(&[(0, step_toks[1])]).unwrap();
    let _ = model.regrow_host_vmm(32 << 20).unwrap();
    let _ = model.decode_batch_greedy(&[(0, step_toks[2])]).unwrap();
    let _ = model.shrink_vram_vmm(512 << 20).unwrap();
    let _ = model.prefill_seq_greedy(0, &prompt_a[..200]).unwrap();
    let _ = model.regrow_vram_vmm(512 << 20).unwrap();
    let mut storm_got_toks = Vec::new();
    for &t in &step_toks[3..] {
        let g = model.decode_batch_greedy(&[(0, t)]).unwrap()[0];
        assert!(g.1.is_finite() && g.1 > 0.0 && g.1 <= 1.0);
        storm_got_toks.push(g.0);
    }
    assert_eq!(storm_got_toks, ref_after_storm);

    model.reset_state().unwrap();
    let _ = model.prefill_seq_greedy(0, &prompt_a[..200]).unwrap();
    let bak_mid = model.verify_backup_ptr_for(0);
    let snap_mid = model.snapshot_seq_state(0, bak_mid).unwrap();
    assert_eq!(snap_mid, 200);
    let _ = model.prefill_seq_greedy(0, &prompt_a[200..]).unwrap();
    assert!(model.clone_seq_prefix_from_slot(1, 0, 384).unwrap());

    let _ = model
        .verify_batch_greedy(&[(0, &[11u32, 12]), (1, &[21u32, 22])])
        .unwrap();
    let bak_1 = model.verify_backup_ptr_for(1);
    model.restore_seq_state(0, bak_mid, snap_mid).unwrap();
    model.restore_seq_state(1, bak_1, 384).unwrap();

    for step_i in 0..16u32 {
        let _ = model.decode_batch_greedy(&[(0, 100 + step_i)]).unwrap();
    }
    model.reset_seq(1).unwrap();
    assert!(!model.clone_seq_prefix_from_slot(1, 0, 0).unwrap());

    model.reset_state().unwrap();
    let _ = model.prefill_seq_greedy(0, &prompt_a[..200]).unwrap();
    let _ = model.prefill_seq_greedy(0, &prompt_a[200..]).unwrap();
    assert!(model.clone_seq_prefix_from_slot(1, 0, 384).unwrap());
    let ref_slot1_clean = model.decode_batch(&[(1, 99u32)], &mut tap).unwrap()[0]
        .logits
        .clone();

    model.reset_state().unwrap();
    let _ = model.prefill_seq_greedy(0, &prompt_a[..200]).unwrap();
    let snap_mid2 = model.snapshot_seq_state(0, bak_mid).unwrap();
    let _ = model.prefill_seq_greedy(0, &prompt_a[200..]).unwrap();
    assert!(model.clone_seq_prefix_from_slot(1, 0, 384).unwrap());
    model.restore_seq_state(0, bak_mid, snap_mid2).unwrap();
    for step_i in 0..12u32 {
        let _ = model
            .decode_batch_greedy(&[(0, 77 + (step_i % 30))])
            .unwrap();
    }
    let slot1_got = model.decode_batch(&[(1, 99u32)], &mut tap).unwrap();
    let cow_cos = cosine_similarity(&slot1_got[0].logits, &ref_slot1_clean);
    assert!(
        cow_cos >= 0.999999,
        "CoW partial tail restore corrupted shared page on slot 1: cos={cow_cos}"
    );

    model.reset_state().unwrap();
    let short_p = [3u32, 9, 15, 27, 33, 45];
    let ver_t = [51u32, 63, 75, 87];
    let _ = model.prefill_seq_greedy_with_mtp(0, &short_p).unwrap();
    let bak_m = model.verify_backup_ptr_for(0);
    let snap_m = model.snapshot_seq_state(0, bak_m).unwrap();
    let mtp_s = model.mtp_pos(0);
    assert_eq!(mtp_s, short_p.len() - 1);
    let _ = model.draft_mtp(0, ver_t[0], 1).unwrap();
    let ref_v = model.verify_seq_tokens(0, &ver_t, &mut tap).unwrap();
    let pairs: Vec<(u32, &[f32])> = (1..=3)
        .map(|r| (ver_t[r], ref_v[r - 1].h_final.as_slice()))
        .collect();
    model.commit_mtp_synced(0, mtp_s + 4, &pairs).unwrap();
    let ref_d = model.draft_mtp_greedy(0, ver_t[3], 3).unwrap();
    assert_eq!(model.mtp_pos(0), mtp_s + 7);

    model.restore_seq_state(0, bak_m, snap_m).unwrap();
    assert_eq!(model.mtp_pos(0), snap_m);
    assert!(model.draft_mtp_greedy(0, ver_t[0], 1).is_err());
    model.commit_mtp(0, mtp_s + 1);
    assert_eq!(model.mtp_pos(0), mtp_s + 1);

    let _ = model.verify_seq_tokens_greedy(0, &ver_t).unwrap();
    assert!(
        model
            .commit_mtp_from_verify_gpu(0, mtp_s + 4, mtp_s, &ver_t)
            .unwrap()
    );
    let got_d = model.draft_mtp_greedy(0, ver_t[3], 3).unwrap();
    assert_eq!(got_d, ref_d);
}

#[test]
fn mx_vhead_soundness_and_unskewed_pmax_across_diverse_hidden_states() {
    use caldera_cuda::{MxHeadProxyPackParams, MxVheadParams};

    fn pow2_e8m0(amax: f32) -> (u8, f32) {
        if amax <= 0.0 || !amax.is_finite() {
            return (127, 1.0);
        }
        let need = amax / 448.0;
        let mut exp = -126i32;
        while exp < 127 {
            let scale = f32::from_bits(((exp + 127) as u32) << 23);
            if scale >= need {
                return ((exp + 127) as u8, scale);
            }
            exp += 1;
        }
        (254, f32::from_bits(254u32 << 23))
    }

    fn fp8_e4m3_encode_decode(val: f32) -> (u8, f32) {
        let sign = if val.is_sign_negative() { 0x80u8 } else { 0u8 };
        let a = val.abs();
        if a == 0.0 {
            return (sign, 0.0);
        }
        let mut best_c = 0u8;
        let mut best_v = 0.0f32;
        let mut best_e = f32::INFINITY;
        for c in 0u8..0x7f {
            let e = ((c >> 3) & 0x0f) as i32;
            let m = (c & 0x07) as f32;
            let cand = if e == 0 {
                (m / 8.0) * 2.0f32.powi(-6)
            } else {
                (1.0 + m / 8.0) * 2.0f32.powi(e - 7)
            };
            let err = (a - cand).abs();
            if err < best_e {
                best_e = err;
                best_c = c;
                best_v = cand;
            }
        }
        let signed_v = if sign != 0 { -best_v } else { best_v };
        (sign | best_c, signed_v)
    }

    let nvrtc_cache = shared_nvrtc_cache_dir();
    let gpu = GpuCtx::new(Some(&nvrtc_cache));
    let (rt, kernels, _) = gpu.refs();
    if !rt.info.is_sm120() {
        return;
    }

    let vocab = 8192usize;
    let k = 512usize;
    let n_chunks = k / 128;
    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    let mut next_f = || -> f32 {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((rng >> 40) as f32 / 16777216.0) * 2.0 - 1.0
    };

    let mut w_raw = Vec::with_capacity(vocab * n_chunks * 132);
    let mut w_deq = vec![0.0f32; vocab * k];
    for r in 0..vocab {
        for ch in 0..n_chunks {
            let mut raw_sub = [0.0f32; 128];
            for (i, slot) in raw_sub.iter_mut().enumerate() {
                let mut v = next_f() * 0.04;
                if r == 4321 && ch == 2 && i < 32 {
                    v = if i == 0 { 2.4 } else { 0.45 * next_f() };
                }
                *slot = v;
            }
            let mut scales = [127u8; 4];
            let mut codes = [0u8; 128];
            for g in 0..4 {
                let sub = &raw_sub[g * 32..(g + 1) * 32];
                let amax = sub.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                let (e8, sc) = pow2_e8m0(amax);
                scales[g] = e8;
                for j in 0..32 {
                    let (code, dq) = fp8_e4m3_encode_decode(sub[j] / sc);
                    codes[g * 32 + j] = code;
                    w_deq[r * k + ch * 128 + g * 32 + j] = dq * sc;
                }
            }
            w_raw.extend_from_slice(&scales);
            w_raw.extend_from_slice(&codes);
        }
    }

    let m = 6usize;
    let mut x_host = vec![0.0f32; m * k];
    for i in 0..k {
        x_host[i] = next_f() * 0.4 + 14.0 * w_deq[123 * k + i];
        x_host[k + i] = next_f() * 0.15 + 7.0 * w_deq[500 * k + i] + 6.98 * w_deq[6100 * k + i];
        x_host[2 * k + i] = next_f() * 0.08;
        x_host[4 * k + i] = next_f() * 1.2 + 55.0 * w_deq[7777 * k + i];
        x_host[5 * k + i] = next_f() * 0.3 - 9.0 * w_deq[999 * k + i];
    }
    for i in (2 * 128)..(2 * 128 + 32) {
        x_host[3 * k + i] = next_f() * 3.5;
    }

    let d_w = GpuBuffer::alloc(&rt, w_raw.len()).unwrap();
    rt.copy_htod_sync(d_w.dev_ptr(), &w_raw).unwrap();
    let proxy_bytes = caldera_cuda::mx_head_proxy_bytes(vocab as u32, k as u32);
    let d_proxy = GpuBuffer::alloc(&rt, proxy_bytes).unwrap();
    kernels
        .mx_head_proxy_pack(
            rt.compute_stream,
            MxHeadProxyPackParams {
                head_mxfp8: d_w.dev_ptr(),
                proxy_buf: d_proxy.dev_ptr(),
                vocab: vocab as u32,
                k: k as u32,
                enable_pdl: false,
            },
        )
        .unwrap();

    let d_x = GpuBuffer::alloc(&rt, x_host.len() * 4).unwrap();
    rt.copy_htod_sync(d_x.dev_ptr(), &x_host).unwrap();
    let d_y = GpuBuffer::alloc(&rt, m * vocab * 4).unwrap();
    let scratch_bytes = KernelLibrary::mx_vhead_scratch_bytes(m as u32, k as u32);
    let d_scratch = GpuBuffer::alloc(&rt, scratch_bytes).unwrap();
    let d_ids = GpuBuffer::alloc(&rt, m * 4).unwrap();

    kernels
        .mx_vhead(
            rt.compute_stream,
            MxVheadParams {
                w_mxfp8: d_w.dev_ptr(),
                proxy_buf: d_proxy.dev_ptr(),
                x: d_x.dev_ptr(),
                y: d_y.dev_ptr(),
                ld_y: vocab as u64,
                scratch: d_scratch.dev_ptr(),
                scratch_bytes,
                out_token_ids: d_ids.dev_ptr(),
                m: m as u32,
                vocab: vocab as u32,
                k: k as u32,
                enable_pdl: true,
            },
        )
        .unwrap();
    rt.blocking_sync_compute().unwrap();

    let mut got_ids = vec![0u32; m];
    let mut got_y = vec![0.0f32; m * vocab];
    rt.copy_dtoh_sync(&mut got_ids, d_ids.dev_ptr()).unwrap();
    rt.copy_dtoh_sync(&mut got_y, d_y.dev_ptr()).unwrap();

    drop(d_ids);
    drop(d_scratch);
    drop(d_y);
    drop(d_x);
    drop(d_proxy);
    drop(d_w);

    for c in 0..m {
        let xc = &x_host[c * k..(c + 1) * k];
        let mut ref_logits = vec![0.0f32; vocab];
        let mut best_val = f32::NEG_INFINITY;
        let mut best_id = 0u32;
        for r in 0..vocab {
            let wr = &w_deq[r * k..(r + 1) * k];
            let mut dot = 0.0f64;
            for i in 0..k {
                dot += (wr[i] as f64) * (xc[i] as f64);
            }
            let v = dot as f32;
            ref_logits[r] = v;
            if v > best_val {
                best_val = v;
                best_id = r as u32;
            }
        }
        assert_eq!(
            got_ids[c], best_id,
            "mx_vhead col={c} argmax mismatch: got={} ref={best_id}",
            got_ids[c]
        );

        let yc = &got_y[c * vocab..(c + 1) * vocab];
        let y_max = yc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let got_denom: f64 = yc
            .iter()
            .filter(|&&v| v - y_max > -20.0)
            .map(|&v| ((v - y_max) as f64).exp())
            .sum();
        let ref_denom: f64 = ref_logits
            .iter()
            .filter(|&&v| v - best_val > -20.0)
            .map(|&v| ((v - best_val) as f64).exp())
            .sum();
        let got_pmax = (1.0 / got_denom) as f32;
        let ref_pmax = (1.0 / ref_denom) as f32;
        assert!(
            (got_pmax - ref_pmax).abs() < 5e-3,
            "mx_vhead col={c} pmax skewed: got={got_pmax} ref={ref_pmax}"
        );
    }
}

#[test]
fn synthetic_mistral5_backend_traits_park_shrink_and_warm_ram_standby() {
    let dir = TempDir::new("m5_backend_traits_standby");
    let basalt_path = build_synthetic_mistral5_basalt(&dir.path);
    let nvrtc_cache = shared_nvrtc_cache_dir();
    let gpu = GpuCtx::new(Some(&nvrtc_cache));
    let (rt, kernels, gemm) = gpu.refs();

    let vram_broker = VramBroker::with_budget(&rt, 768 << 20, 0).unwrap();
    let caps = HardwareCaps::detect();
    let shared_bell = SharedMoeBell::from_topology(&caps.cpu).unwrap();
    let shared_uring = SharedUringDiskFallback::new_arc().unwrap();
    let host_broker = HostMemoryBroker::new(HostMemoryBrokerConfig::manual());

    let mut model = Mistral5Model::load_basalt(
        &rt,
        kernels,
        gemm,
        &basalt_path,
        Mistral5LoadOptions {
            expert_cache_slots: Some(6),
            max_vram_arena_bytes: Some(512 << 20),
            nvrtc_cache_dir: Some(nvrtc_cache),
            vram_broker: Some(Arc::clone(&vram_broker)),
            shared_bell: Some(Arc::clone(&shared_bell)),
            shared_uring: Some(Arc::clone(&shared_uring)),
            host_memory_broker: Some(Arc::clone(&host_broker)),
            ..Default::default()
        },
    )
    .unwrap();

    assert_eq!(shared_bell.active_source_count(), 1);
    assert_eq!(vram_broker.snapshot().total_leased_slabs(), 2);
    assert!(host_broker.snapshot().total_tracked_bytes() > 0);

    let topo = ModelBackend::topology(&model);
    assert_eq!(topo.pos_encoding, PosEncodingKind::Linear1D);
    assert_eq!(topo.max_batch_slots, 2);
    assert_eq!(topo.kv_slots.len(), 3);
    assert_eq!(
        topo.running_state.total_bytes().unwrap(),
        model.ckpt_bytes()
    );
    assert!(topo.expert_layout.is_some());

    let short_prompt = [1u32, 5, 9, 13, 17];
    let baseline = ModelBackend::prefill_chunk(&mut model, 0, &short_prompt, &[]).unwrap();
    let baseline_logits = baseline.logits_f32.unwrap();
    ModelBackend::reset_seq(&mut model, 0).unwrap();

    let page_prompt: Vec<u32> = (0..384).map(|i| ((i * 7 + 3) % 64) as u32).collect();
    let pre_step = ModelBackend::prefill_chunk(&mut model, 0, &page_prompt, &[]).unwrap();
    assert_eq!(ModelBackend::seq_len(&model, 0), 384);
    assert!(ModelBackend::clone_seq_prefix(&mut model, 0, 1, 384).unwrap());
    assert_eq!(ModelBackend::seq_len(&model, 1), 384);

    let page0 = PrefixParkable::export_kv_page(&mut model, 0, 0).unwrap();
    let state0 = PrefixParkable::export_running_state(&mut model, 0).unwrap();
    assert_eq!(PrefixParkable::park_page_tokens(&model), 384);
    assert_eq!(
        PrefixParkable::park_schema_hash(&model),
        model.topology().v3_schema_hash()
    );

    let expected_next = ModelBackend::decode_one(&mut model, 0, 19, true).unwrap();
    ModelBackend::reset_seq(&mut model, 0).unwrap();
    ModelBackend::reset_seq(&mut model, 1).unwrap();
    assert_eq!(ModelBackend::seq_len(&model, 0), 0);

    let restored_len =
        PrefixParkable::restore_kv_pages_and_state(&mut model, 0, 0, &[&page0], &state0).unwrap();
    assert_eq!(restored_len, 384);
    let actual_next = ModelBackend::decode_one(&mut model, 0, 19, true).unwrap();
    assert_logits_parity(
        expected_next.logits_f32.as_ref().unwrap(),
        actual_next.logits_f32.as_ref().unwrap(),
        "prefix_parkable_restore_parity",
    );

    let proposal =
        SpeculativeBackend::draft_proposal(&mut model, 0, actual_next.argmax_token, 3).unwrap();
    assert!(matches!(proposal, DraftProposal::Chain { .. }));
    assert_eq!(proposal.len(), 3);
    let outcome =
        SpeculativeBackend::verify_proposal(&mut model, 0, &proposal, 0.0, 1.0, &[]).unwrap();
    assert!(outcome.accepted_tokens.len() <= 3);
    assert_eq!(
        outcome.p_max_values.len(),
        outcome.accepted_tokens.len() + 1
    );

    ModelBackend::reset_seq(&mut model, 0).unwrap();
    assert_eq!(VramShrinkable::vram_elastic_bytes(&model), 256 << 20);
    let shrunk = VramShrinkable::shrink_vram_bytes(&mut model, 256 << 20).unwrap();
    assert_eq!(shrunk, 256 << 20);
    assert_eq!(vram_broker.snapshot().total_leased_slabs(), 1);
    let regrown = VramShrinkable::regrow_vram_bytes(&mut model, 256 << 20).unwrap();
    assert_eq!(regrown, 256 << 20);
    assert_eq!(vram_broker.snapshot().total_leased_slabs(), 2);

    let baseline_tok = pre_step.argmax_token;
    assert!(baseline_tok < model.mistral5_config().vocab_size as u32);

    let demoted_bytes = WarmRamStandby::demote_to_warm_ram(&mut model).unwrap();
    assert!(demoted_bytes > 0);
    assert!(WarmRamStandby::is_demoted(&model));
    assert_eq!(ModelBackend::vram_used_bytes(&model), 0);
    assert_eq!(vram_broker.snapshot().total_leased_slabs(), 0);

    let promoted_bytes = WarmRamStandby::promote_from_warm_ram(&mut model).unwrap();
    assert!(promoted_bytes > 0);
    assert!(!WarmRamStandby::is_demoted(&model));
    assert!(vram_broker.snapshot().total_leased_slabs() >= 1);

    let _ = WarmRamStandby::demote_to_warm_ram(&mut model).unwrap();
    assert!(model.warm_ram_bundle().skipped_demote_count() >= 1);
    let _ = WarmRamStandby::promote_from_warm_ram(&mut model).unwrap();

    let after_standby = ModelBackend::prefill_chunk(&mut model, 0, &short_prompt, &[]).unwrap();
    assert_eq!(after_standby.argmax_token, baseline.argmax_token);
    assert_logits_parity(
        &baseline_logits,
        after_standby.logits_f32.as_ref().unwrap(),
        "warm_ram_standby_roundtrip",
    );

    drop(model);
    assert_eq!(shared_bell.active_source_count(), 0);
    assert_eq!(vram_broker.snapshot().total_leased_slabs(), 0);
}

#[test]
fn mistral5_kv_growth_migrates_expert_slab_after_nvml_shrink() {
    let dir = TempDir::new("m5_kv_self_donor_after_shrink");
    let basalt_path = build_synthetic_mistral5_basalt_with_ctx(&dir.path, 16_384);
    let nvrtc_cache = shared_nvrtc_cache_dir();
    let gpu = GpuCtx::new(Some(&nvrtc_cache));
    let (rt, kernels, gemm) = gpu.refs();

    let slab_bytes = caldera_models::common::SUPERBLOCK_BYTES;
    let vram_broker = VramBroker::new(
        &rt,
        VramBrokerConfig {
            budget_bytes: Some(3 * slab_bytes),
            headroom_bytes: 0,
            slab_bytes,
            enforce_live_headroom: false,
        },
    )
    .unwrap();
    let caps = HardwareCaps::detect();
    let shared_bell = SharedMoeBell::from_topology(&caps.cpu).unwrap();
    let shared_uring = SharedUringDiskFallback::new_arc().unwrap();
    let host_broker = HostMemoryBroker::new(HostMemoryBrokerConfig::manual());

    let mut model = Mistral5Model::load_basalt(
        &rt,
        kernels,
        gemm,
        &basalt_path,
        Mistral5LoadOptions {
            expert_cache_slots: Some(8),
            max_vram_arena_bytes: Some(3 * slab_bytes),
            nvrtc_cache_dir: Some(nvrtc_cache),
            vram_broker: Some(Arc::clone(&vram_broker)),
            shared_bell: Some(Arc::clone(&shared_bell)),
            shared_uring: Some(Arc::clone(&shared_uring)),
            host_memory_broker: Some(Arc::clone(&host_broker)),
            ..Default::default()
        },
    )
    .unwrap();

    assert_eq!(vram_broker.snapshot().total_leased_slabs(), 3);
    let probe_prompt: Vec<u32> = (0..16).map(|i| ((i * 5 + 1) % 64) as u32).collect();
    let baseline = ModelBackend::prefill_chunk(&mut model, 0, &probe_prompt, &[]).unwrap();
    let baseline_logits = baseline.logits_f32.clone().unwrap();
    ModelBackend::reset_seq(&mut model, 0).unwrap();

    let shrunk = VramShrinkable::shrink_vram_bytes(&mut model, slab_bytes).unwrap();
    assert_eq!(shrunk, slab_bytes);
    vram_broker.release_all_free_slabs().unwrap();
    assert_eq!(vram_broker.snapshot().total_leased_slabs(), 2);
    assert_eq!(vram_broker.snapshot().free_physical_slabs, 0);

    let blocker = vram_broker.borrow_transient(1).unwrap();
    let snap_before = vram_broker.snapshot();
    assert_eq!(snap_before.total_physical_slabs, vram_broker.max_slabs());
    assert_eq!(snap_before.free_physical_slabs, 0);

    for slot in 0..2 {
        for ch in 0..16usize {
            let chunk: Vec<u32> = (0..512)
                .map(|i| ((slot * 37 + ch * 19 + i * 7 + 1) % 64) as u32)
                .collect();
            let step = ModelBackend::prefill_chunk(&mut model, slot, &chunk, &[]).unwrap();
            assert!(step.argmax_token < model.mistral5_config().vocab_size as u32);
        }
        assert_eq!(ModelBackend::seq_len(&model, slot), 8192);
    }

    let snap_after = vram_broker.snapshot();
    assert_eq!(snap_after.total_leased_slabs(), 2);
    assert_eq!(
        snap_after.total_physical_slabs,
        snap_before.total_physical_slabs
    );

    ModelBackend::reset_seq(&mut model, 0).unwrap();
    ModelBackend::reset_seq(&mut model, 1).unwrap();
    let after_shrink = ModelBackend::prefill_chunk(&mut model, 0, &probe_prompt, &[]).unwrap();
    assert_eq!(after_shrink.argmax_token, baseline.argmax_token);
    assert_logits_parity(
        &baseline_logits,
        after_shrink.logits_f32.as_ref().unwrap(),
        "kv_self_donor_prefill",
    );

    drop(blocker);
    drop(model);
    assert_eq!(vram_broker.snapshot().total_leased_slabs(), 0);
}

#[test]
fn synthetic_mistral5_adaptive_mtp_fused2_and_vmm_regrow_refill() {
    let dir = TempDir::new("m5_adaptive_mtp_fused2");
    let basalt_path = build_synthetic_mistral5_basalt_with_ctx(&dir.path, 16_384);
    let nvrtc_cache = shared_nvrtc_cache_dir();
    let gpu = GpuCtx::new(Some(&nvrtc_cache));
    let (rt, kernels, gemm) = gpu.refs();

    let slab_bytes = caldera_models::common::SUPERBLOCK_BYTES;
    let vram_broker = VramBroker::new(
        &rt,
        VramBrokerConfig {
            budget_bytes: Some(3 * slab_bytes),
            headroom_bytes: 0,
            slab_bytes,
            enforce_live_headroom: false,
        },
    )
    .unwrap();
    let caps = HardwareCaps::detect();
    let shared_bell = SharedMoeBell::from_topology(&caps.cpu).unwrap();
    let shared_uring = SharedUringDiskFallback::new_arc().unwrap();
    let host_broker = HostMemoryBroker::new(HostMemoryBrokerConfig::manual());

    let mut model = Mistral5Model::load_basalt(
        &rt,
        kernels,
        gemm,
        &basalt_path,
        Mistral5LoadOptions {
            expert_cache_slots: Some(8),
            max_vram_arena_bytes: Some(3 * slab_bytes),
            nvrtc_cache_dir: Some(nvrtc_cache),
            vram_broker: Some(Arc::clone(&vram_broker)),
            shared_bell: Some(Arc::clone(&shared_bell)),
            shared_uring: Some(Arc::clone(&shared_uring)),
            host_memory_broker: Some(Arc::clone(&host_broker)),
            ..Default::default()
        },
    )
    .unwrap();

    let prompt: Vec<u32> = (0..32).map(|i| ((i * 7 + 3) % 64) as u32).collect();
    let (tok0, _) = model.prefill_seq_greedy_with_mtp(0, &prompt).unwrap();

    let mut seq_pairs = model.draft_mtp_greedy_with_conf(0, tok0, 1).unwrap();
    let p1 = model
        .draft_mtp_continue_greedy_with_conf(0, seq_pairs[0].0)
        .unwrap();
    seq_pairs.push(p1);
    let p2 = model
        .draft_mtp_continue_greedy_with_conf(0, seq_pairs[1].0)
        .unwrap();
    seq_pairs.push(p2);

    model.reset_state().unwrap();
    let (tok0_b, _) = model.prefill_seq_greedy_with_mtp(0, &prompt).unwrap();
    assert_eq!(tok0_b, tok0);
    let (adap_pairs, step_ms) = model
        .draft_mtp_adaptive_greedy_with_conf(0, tok0_b, 2, 3, |pairs| pairs.len() < 3)
        .unwrap();
    assert!(step_ms.is_some());
    assert_eq!(adap_pairs.len(), 3);
    for i in 0..3 {
        assert_eq!(
            adap_pairs[i].0, seq_pairs[i].0,
            "token mismatch at step {i}"
        );
        assert_eq!(
            adap_pairs[i].1.to_bits(),
            seq_pairs[i].1.to_bits(),
            "prob bits mismatch at step {i}: {} vs {}",
            adap_pairs[i].1,
            seq_pairs[i].1
        );
    }

    model.reset_state().unwrap();
    let baseline = ModelBackend::prefill_chunk(&mut model, 0, &prompt, &[]).unwrap();
    let baseline_logits = baseline.logits_f32.clone().unwrap();
    ModelBackend::reset_seq(&mut model, 0).unwrap();

    let shrunk = VramShrinkable::shrink_vram_bytes(&mut model, slab_bytes).unwrap();
    assert_eq!(shrunk, slab_bytes);
    let regrown = VramShrinkable::regrow_vram_bytes(&mut model, slab_bytes).unwrap();
    assert_eq!(regrown, slab_bytes);

    let after = ModelBackend::prefill_chunk(&mut model, 0, &prompt, &[]).unwrap();
    assert_eq!(after.argmax_token, baseline.argmax_token);
    assert_logits_parity(
        &baseline_logits,
        after.logits_f32.as_ref().unwrap(),
        "regrow_refill_parity",
    );

    drop(model);
    assert_eq!(vram_broker.snapshot().total_leased_slabs(), 0);
}

#[test]
fn synthetic_mistral5_profile_timestamps_vhead_expert_map_and_roofline() {
    let dir = TempDir::new("m5_profile_timestamps");
    let basalt_path = build_synthetic_mistral5_basalt_with_ctx_and_vocab(&dir.path, 4096, 33_024);
    let nvrtc_cache = shared_nvrtc_cache_dir();
    let gpu = GpuCtx::new(Some(&nvrtc_cache));
    let (rt, kernels, gemm) = gpu.refs();

    let slab_bytes = caldera_models::common::SUPERBLOCK_BYTES;
    let vram_broker = VramBroker::new(
        &rt,
        VramBrokerConfig {
            budget_bytes: Some(3 * slab_bytes),
            headroom_bytes: 0,
            slab_bytes,
            enforce_live_headroom: false,
        },
    )
    .unwrap();
    let caps = HardwareCaps::detect();
    let shared_bell = SharedMoeBell::from_topology(&caps.cpu).unwrap();
    let shared_uring = SharedUringDiskFallback::new_arc().unwrap();

    let mut model = Mistral5Model::load_basalt(
        &rt,
        kernels,
        gemm,
        &basalt_path,
        Mistral5LoadOptions {
            max_ram_bytes: Some(0),
            expert_cache_slots: Some(3),
            max_vram_arena_bytes: Some(3 * slab_bytes),
            nvrtc_cache_dir: Some(nvrtc_cache),
            vram_broker: Some(Arc::clone(&vram_broker)),
            shared_bell: Some(Arc::clone(&shared_bell)),
            shared_uring: Some(Arc::clone(&shared_uring)),
            ..Default::default()
        },
    )
    .unwrap();

    assert!(!model.profile_timestamps_enabled());
    let prompt: Vec<u32> = (0..24).map(|i| ((i * 5 + 1) % 64) as u32).collect();
    let sample_spec = GpuSampleSpec {
        temperature: 0.7,
        top_p: 0.9,
        top_k: 16,
        min_p: 0.0,
        seed: 42,
        base_step: 1,
    };

    let (tok0_base, _) = model.prefill_seq_greedy_with_mtp(0, &prompt).unwrap();
    let dec1_base = model.decode_batch_greedy(&[(0, tok0_base)]).unwrap()[0].0;
    let dec2_base = ModelBackend::decode_one_sampled(&mut model, 0, dec1_base, sample_spec, &[])
        .unwrap()
        .argmax_token;
    let drafts_base = model.draft_mtp_greedy_with_conf(0, dec2_base, 3).unwrap();
    assert_eq!(drafts_base.len(), 3);
    let verify_toks_base = [dec2_base, drafts_base[0].0, drafts_base[1].0];
    let ver_base = model
        .verify_batch_greedy(&[(0, &verify_toks_base)])
        .unwrap();

    let detail_off = model.profile_detail();
    assert!(!detail_off.profile_timestamps_enabled);
    assert_eq!(detail_off.gpu_phases.decode_k1_steps, 0);
    assert_eq!(detail_off.gpu_phases.verify_steps, 0);
    if rt.info.is_sm120() {
        assert_eq!(detail_off.vhead.vhead_steps, 3);
        assert_eq!(detail_off.vhead.vhead_cols, 5);
    }
    assert!(detail_off.roofline.avg_gpu_bytes_per_step > 0);
    assert!(detail_off.decode_wall_ns > 0);

    model.reset_state().unwrap();
    model.reset_profile();
    let cleared = model.profile_detail();
    assert_eq!(cleared.vhead.vhead_steps, 0);
    assert_eq!(cleared.roofline.total_gpu_bytes, 0);
    assert_eq!(cleared.decode_wall_ns, 0);

    model.set_profile_timestamps(true);
    assert!(model.profile_timestamps_enabled());

    let (tok0_ts, _) = model.prefill_seq_greedy_with_mtp(0, &prompt).unwrap();
    assert_eq!(tok0_ts, tok0_base);
    let dec1_ts = model.decode_batch_greedy(&[(0, tok0_ts)]).unwrap()[0].0;
    assert_eq!(dec1_ts, dec1_base);
    let dec2_ts = ModelBackend::decode_one_sampled(&mut model, 0, dec1_ts, sample_spec, &[])
        .unwrap()
        .argmax_token;
    assert_eq!(dec2_ts, dec2_base);
    let drafts_ts = model.draft_mtp_greedy_with_conf(0, dec2_ts, 3).unwrap();
    assert_eq!(drafts_ts.len(), 3);
    for i in 0..3 {
        assert_eq!(drafts_ts[i].0, drafts_base[i].0);
    }
    let verify_toks_ts = [dec2_ts, drafts_ts[0].0, drafts_ts[1].0];
    let ver_ts = model.verify_batch_greedy(&[(0, &verify_toks_ts)]).unwrap();
    assert_eq!(ver_ts.len(), ver_base.len());
    for i in 0..verify_toks_ts.len() {
        assert_eq!(ver_ts[0][i].0, ver_base[0][i].0);
    }

    let detail = model.profile_detail();
    assert!(detail.profile_timestamps_enabled);
    assert_eq!(detail.gpu_phases.decode_k1_steps, 2);
    assert_eq!(detail.gpu_phases.verify_steps, 1);
    assert_eq!(detail.gpu_phases.draft_steps, 3);
    assert!(detail.gpu_phases.step_gpu_total_us > 0.0);
    assert!(detail.gpu_phases.gdp_linear_us > 0.0);
    assert!(detail.gpu_phases.gdp_scan_us > 0.0);
    assert!(detail.gpu_phases.sdsa_us > 0.0);
    assert!(detail.gpu_phases.lm_head_us > 0.0);
    assert!(detail.gpu_phases.sampler_us > 0.0);
    assert!(detail.gpu_phases.draft_backbone_us > 0.0);
    assert!(detail.gpu_phases.draft_head_us > 0.0);

    assert_eq!(detail.raw_timestamps.decode_k1.steps, 2);
    assert_eq!(detail.raw_timestamps.verify.steps, 1);
    assert!(!detail.layers.is_empty());
    for layer in &detail.layers {
        assert_eq!(layer.calls, 3);
        assert!(layer.total_us > 0.0);
        assert!(layer.max_total_us + 1e-6 >= layer.total_us);
    }

    assert!(!detail.expert_map.is_empty());
    let total_disk_misses: u64 = detail.expert_map.iter().map(|e| e.total_disk_misses).sum();
    assert!(total_disk_misses > 0);
    assert!(detail.expert_map.iter().any(|e| e.role == "backbone"));
    assert!(detail.expert_map.iter().any(|e| e.role == "mtp"));

    if rt.info.mem_clock_khz > 0 && rt.info.mem_bus_width_bits > 0 {
        assert!(detail.roofline.vram_roofline_gb_s > 0.0);
        assert!(detail.roofline.vram_roofline_util_pct > 0.0);
    }
    assert!(detail.roofline.achieved_vram_gb_s_gpu_active > 0.0);
    assert!(detail.roofline.achieved_vram_gb_s_wall > 0.0);
    assert!(detail.roofline.avg_gpu_bytes_per_step > 0);
    if rt.info.is_sm120() {
        assert_eq!(detail.vhead.vhead_steps, 3);
        assert_eq!(detail.vhead.vhead_cols, 5);
    }

    model.reset_profile();
    let after_reset = model.profile_detail();
    assert_eq!(after_reset.gpu_phases.decode_k1_steps, 0);
    assert_eq!(after_reset.gpu_phases.verify_steps, 0);
    assert_eq!(after_reset.gpu_phases.draft_steps, 0);
    assert_eq!(after_reset.vhead.vhead_steps, 0);
    assert_eq!(after_reset.roofline.total_gpu_bytes, 0);
    assert_eq!(
        after_reset
            .expert_map
            .iter()
            .map(|e| e.total_disk_misses)
            .sum::<u64>(),
        0
    );

    drop(model);
    assert_eq!(vram_broker.snapshot().total_leased_slabs(), 0);
}

#[test]
fn synthetic_mistral5_demand_lru_graphed_mtp_matches_pinned_exact() {
    #[derive(Debug, PartialEq, Eq)]
    struct RoundTraceB1 {
        drafted: Vec<(u32, u32)>,
        accepted: Vec<u32>,
        bonus: u32,
        p_max_bits: Vec<u32>,
    }

    #[derive(Debug, PartialEq, Eq)]
    struct RoundTraceB2 {
        drafted0: Vec<(u32, u32)>,
        drafted1: Vec<(u32, u32)>,
        verify0: Vec<(u32, u32)>,
        verify1: Vec<(u32, u32)>,
        next0: u32,
        next1: u32,
    }

    #[derive(Debug, PartialEq, Eq)]
    struct ModeTrace {
        pre_b1: (u32, u32),
        rounds_b1: Vec<RoundTraceB1>,
        gen_b1: Vec<u32>,
        pre_b2_0: (u32, u32),
        pre_b2_1: (u32, u32),
        rounds_b2: Vec<RoundTraceB2>,
        gen_b2_0: Vec<u32>,
        gen_b2_1: Vec<u32>,
    }

    let dir = TempDir::new("m5_demand_lru_graphed_mtp");
    let basalt_path = build_synthetic_mistral5_basalt_with_ctx_and_vocab(&dir.path, 4096, 34_048);
    let nvrtc_cache = shared_nvrtc_cache_dir();
    let gpu = GpuCtx::new(Some(&nvrtc_cache));
    let (rt, kernels, gemm) = gpu.refs();

    let slab_bytes = caldera_models::common::SUPERBLOCK_BYTES;
    let caps = HardwareCaps::detect();
    let shared_bell = SharedMoeBell::from_topology(&caps.cpu).unwrap();
    let shared_uring = SharedUringDiskFallback::new_arc().unwrap();

    let prompt_a = [
        1u32, 7, 19, 43, 127, 511, 2049, 8191, 16_385, 33_801, 33_911, 34_001,
    ];
    let prompt_b = [
        2u32, 11, 29, 61, 251, 1021, 4093, 12_289, 24_577, 33_809, 33_955, 34_029, 5, 17,
    ];

    let run_scenario = |demand_lru: bool, cold_bell: bool| -> ModeTrace {
        let vram_broker = VramBroker::new(
            &rt,
            VramBrokerConfig {
                budget_bytes: Some(2 * slab_bytes),
                headroom_bytes: 0,
                slab_bytes,
                enforce_live_headroom: false,
            },
        )
        .unwrap();
        let mut model = Mistral5Model::load_basalt(
            &rt,
            Arc::clone(&kernels),
            Arc::clone(&gemm),
            &basalt_path,
            Mistral5LoadOptions {
                max_ram_bytes: if cold_bell { Some(0) } else { None },
                expert_cache_slots: if cold_bell { Some(2) } else { None },
                max_vram_arena_bytes: Some(2 * slab_bytes),
                nvrtc_cache_dir: Some(nvrtc_cache.clone()),
                vram_broker: Some(Arc::clone(&vram_broker)),
                shared_bell: Some(Arc::clone(&shared_bell)),
                shared_uring: Some(Arc::clone(&shared_uring)),
                ..Default::default()
            },
        )
        .unwrap();

        if demand_lru {
            model.switch_token_embd_to_demand_lru(8).unwrap();
            assert!(model.is_token_embd_demand_paged());
        } else {
            assert!(!model.is_token_embd_demand_paged());
        }
        assert_eq!(model.draft_chain_graph_count(), 0);
        assert_eq!(model.draft_chain_scratch_graph_count(), 0);
        assert_eq!(model.draft_chain_scratch_launch_count(), 0);

        let (tok0, p0) = model.prefill_seq_greedy_with_mtp(0, &prompt_a).unwrap();
        if cold_bell {
            model.sync_promotions().unwrap();
        }
        let pre_b1 = (tok0, p0.to_bits());
        let mut cur_tok = tok0;
        let mut gen_b1 = vec![cur_tok];
        let mut rounds_b1 = Vec::with_capacity(3);
        let bell_tasks_before_b1 = model
            .bell_stats()
            .map(|s| s.executed_cpu_tasks)
            .unwrap_or_default();

        for _ in 0..3 {
            let proposal = SpeculativeBackend::draft_proposal(&mut model, 0, cur_tok, 4).unwrap();
            if cold_bell {
                model.sync_promotions().unwrap();
            }
            let (d_toks, d_probs) = match &proposal {
                DraftProposal::Chain {
                    tokens,
                    proposal_probs,
                } => (
                    tokens.clone(),
                    proposal_probs.clone().expect("expected proposal_probs"),
                ),
                DraftProposal::Tree { .. } => panic!("expected chain proposal"),
            };
            assert_eq!(d_toks.len(), 4);
            assert_eq!(d_probs.len(), 4);
            let drafted: Vec<(u32, u32)> = d_toks
                .iter()
                .copied()
                .zip(d_probs.iter().map(|p| p.to_bits()))
                .collect();

            let outcome =
                SpeculativeBackend::verify_proposal(&mut model, 0, &proposal, 0.0, 1.0, &[])
                    .unwrap();
            if cold_bell {
                model.sync_promotions().unwrap();
            }
            gen_b1.extend_from_slice(&outcome.accepted_tokens);
            gen_b1.push(outcome.bonus_token);
            cur_tok = outcome.bonus_token;
            rounds_b1.push(RoundTraceB1 {
                drafted,
                accepted: outcome.accepted_tokens,
                bonus: outcome.bonus_token,
                p_max_bits: outcome.p_max_values.iter().map(|p| p.to_bits()).collect(),
            });
        }

        if cold_bell {
            let bell_tasks_after_b1 = model
                .bell_stats()
                .map(|s| s.executed_cpu_tasks)
                .unwrap_or_default();
            assert!(
                bell_tasks_after_b1 > bell_tasks_before_b1,
                "expected cold CPU bell tasks during MTP draft + verify"
            );
        }

        if demand_lru {
            assert!(model.draft_chain_scratch_graph_count() >= 1);
            assert_eq!(
                model.draft_chain_graph_count(),
                model.draft_chain_scratch_graph_count()
            );
            assert_eq!(model.draft_chain_scratch_launch_count(), 12);
        } else {
            assert!(model.draft_chain_graph_count() >= 1);
            assert_eq!(model.draft_chain_scratch_graph_count(), 0);
            assert_eq!(model.draft_chain_scratch_launch_count(), 0);
        }

        model.reset_state().unwrap();
        if cold_bell {
            model.sync_promotions().unwrap();
        }
        let (a0, ap0) = model.prefill_seq_greedy_with_mtp(0, &prompt_a).unwrap();
        if cold_bell {
            model.sync_promotions().unwrap();
        }
        let (b0, bp0) = model.prefill_seq_greedy_with_mtp(1, &prompt_b).unwrap();
        if cold_bell {
            model.sync_promotions().unwrap();
        }
        let pre_b2_0 = (a0, ap0.to_bits());
        let pre_b2_1 = (b0, bp0.to_bits());
        let mut cur0 = a0;
        let mut cur1 = b0;
        let mut gen_b2_0 = vec![cur0];
        let mut gen_b2_1 = vec![cur1];
        let mut rounds_b2 = Vec::with_capacity(2);

        for _ in 0..2 {
            let mtp_before0 = model.mtp_pos(0);
            let mtp_before1 = model.mtp_pos(1);
            let batch_drafts = model
                .draft_mtp_batch_greedy_with_conf(&[(0, cur0), (1, cur1)], 3)
                .unwrap();
            if cold_bell {
                model.sync_promotions().unwrap();
            }
            assert_eq!(batch_drafts.len(), 2);
            assert_eq!(batch_drafts[0].len(), 3);
            assert_eq!(batch_drafts[1].len(), 3);

            let v0 = [
                cur0,
                batch_drafts[0][0].0,
                batch_drafts[0][1].0,
                batch_drafts[0][2].0,
            ];
            let v1 = [
                cur1,
                batch_drafts[1][0].0,
                batch_drafts[1][1].0,
                batch_drafts[1][2].0,
            ];
            let bak0 = model.verify_backup_ptr_for(0);
            let snap0 = model.snapshot_seq_state(0, bak0).unwrap();
            let bak1 = model.verify_backup_ptr_for(1);
            let snap1 = model.snapshot_seq_state(1, bak1).unwrap();
            let ver = model
                .verify_batch_greedy(&[(0, &v0[..]), (1, &v1[..])])
                .unwrap();
            if cold_bell {
                model.sync_promotions().unwrap();
            }

            let settle_slot = |m: &mut Mistral5Model,
                               slot: usize,
                               bak: u64,
                               snap: usize,
                               mtp_before: usize,
                               v_toks: &[u32; 4],
                               d_pairs: &[(u32, f32)],
                               v_out: &[(u32, f32)],
                               gen_out: &mut Vec<u32>|
             -> u32 {
                let mut acc = 0usize;
                let mut bonus = v_out[3].0;
                for i in 0..3 {
                    if v_out[i].0 == d_pairs[i].0 {
                        acc += 1;
                        gen_out.push(d_pairs[i].0);
                    } else {
                        bonus = v_out[i].0;
                        break;
                    }
                }
                gen_out.push(bonus);
                let chain_len = 1 + acc;
                if chain_len < 4 {
                    assert!(m.replay_gdp_only(slot, bak, snap, chain_len).unwrap());
                }
                assert!(
                    m.commit_mtp_from_verify_gpu(slot, mtp_before + chain_len, mtp_before, v_toks,)
                        .unwrap()
                );
                bonus
            };

            cur0 = settle_slot(
                &mut model,
                0,
                bak0,
                snap0,
                mtp_before0,
                &v0,
                &batch_drafts[0],
                &ver[0],
                &mut gen_b2_0,
            );
            cur1 = settle_slot(
                &mut model,
                1,
                bak1,
                snap1,
                mtp_before1,
                &v1,
                &batch_drafts[1],
                &ver[1],
                &mut gen_b2_1,
            );
            if cold_bell {
                model.sync_promotions().unwrap();
            }

            rounds_b2.push(RoundTraceB2 {
                drafted0: batch_drafts[0]
                    .iter()
                    .map(|&(t, p)| (t, p.to_bits()))
                    .collect(),
                drafted1: batch_drafts[1]
                    .iter()
                    .map(|&(t, p)| (t, p.to_bits()))
                    .collect(),
                verify0: ver[0].iter().map(|&(t, p)| (t, p.to_bits())).collect(),
                verify1: ver[1].iter().map(|&(t, p)| (t, p.to_bits())).collect(),
                next0: cur0,
                next1: cur1,
            });
        }

        if demand_lru {
            assert!(model.draft_chain_scratch_graph_count() >= 2);
            assert_eq!(
                model.draft_chain_graph_count(),
                model.draft_chain_scratch_graph_count()
            );
            assert_eq!(model.draft_chain_scratch_launch_count(), 18);
        } else {
            assert!(model.draft_chain_graph_count() >= 2);
            assert_eq!(model.draft_chain_scratch_graph_count(), 0);
            assert_eq!(model.draft_chain_scratch_launch_count(), 0);
        }

        drop(model);
        assert_eq!(vram_broker.snapshot().total_leased_slabs(), 0);

        ModeTrace {
            pre_b1,
            rounds_b1,
            gen_b1,
            pre_b2_0,
            pre_b2_1,
            rounds_b2,
            gen_b2_0,
            gen_b2_1,
        }
    };

    let pinned_all_on_card = run_scenario(false, false);
    let demand_all_on_card = run_scenario(true, false);
    assert_eq!(demand_all_on_card, pinned_all_on_card);

    let pinned_cold_bell = run_scenario(false, true);
    let demand_cold_bell = run_scenario(true, true);
    assert_eq!(demand_cold_bell, pinned_cold_bell);
}
