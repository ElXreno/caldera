#![forbid(unsafe_code)]

use caldera_cli::commands::{inspect_gguf, load_chat_codec};
use caldera_cli::{EngineService, ModelRegistryService, ServeConfig};
use caldera_codec::{
    ChatDialect, ChatMessage, DS41_ASSISTANT, DS41_BOS, DS41_DSML_TOKEN, DS41_EOS,
    DS41_IMAGE_PLACEHOLDER, DS41_PAD, DS41_SYSTEM, DS41_THINK_CLOSE, DS41_THINK_OPEN, DS41_USER,
    ImageAttachment, LoopBreakerMode,
};
use caldera_core::{
    CalderaEngine, DaemonRuntime, DaemonRuntimeConfig, DeepSeekV4Sidecars, EngineError,
    PolicyConfig, RequestPriority, SamplingParams, TokenStepDecision,
    capture_cpu_golden_trace_with_sidecars, resolved_kv_dtype_for_policy,
};
use caldera_cpu::{f32_to_bf16, f32_to_f16};
use caldera_cuda::CudaRuntime;
use caldera_formats::{
    DSPARK_EXL3_ENTRY_BYTES, DSPARK_EXL3_MAGIC, DSPARK_EXL3_VERSION, DSPARK_MARKOV_DIM,
    DSparkExl3Entry, EXL3_CODEBOOK_MUL1, EXL3_MIRROR_ENTRY_BYTES, EXL3_MIRROR_HEADER_BYTES,
    EXL3_MIRROR_MAGIC, EXL3_PACK_ENTRY_BYTES, EXL3_PACK_FLAG_K2, EXL3_PACK_MAGIC,
    EXL3_PACK_VERSION, EXL3_RECORD_MAGIC, Exl3PackEntry, Exl3PackFile, GgufValueType,
    exl3_expert_layout, exl3_record_bytes, exl3_trellis_bytes_k2,
};
use caldera_hal::DType;
use caldera_models::ModelError;
use caldera_server::{GenerationEvent, GenerationRequest, InferenceService, ToolChoice};
use serde_json::{Map, Value, json};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

static NEXT_DIR_ID: AtomicU64 = AtomicU64::new(1);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = NEXT_DIR_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "caldera_ds41_cli_e2e_{}_{}_{}",
            tag,
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

struct DetRng {
    state: u64,
}

impl DetRng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9e37_79b9_7f4a_7c15,
        }
    }

    fn next_u32(&mut self) -> u32 {
        self.state = self
            .state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.state >> 32) as u32
    }

    fn next_f32(&mut self, scale: f32) -> f32 {
        let u = (self.next_u32() as f32) / (u32::MAX as f32);
        (u * 2.0 - 1.0) * scale
    }
}

fn rand_vec(rng: &mut DetRng, n: usize, scale: f32) -> Vec<f32> {
    (0..n).map(|_| rng.next_f32(scale)).collect()
}

fn norm_vec(rng: &mut DetRng, n: usize) -> Vec<f32> {
    (0..n).map(|_| 0.85 + rng.next_f32(0.15)).collect()
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn argmax_idx(vals: &[f32]) -> usize {
    vals.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i)
}

fn quantize_q8_0_bytes(vals: &[f32]) -> Vec<u8> {
    assert!(vals.len().is_multiple_of(32));
    let n_blocks = vals.len() / 32;
    let mut out = Vec::with_capacity(n_blocks * 34);
    for b in 0..n_blocks {
        let blk = &vals[b * 32..(b + 1) * 32];
        let amax = blk.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let d = amax / 127.0;
        let d_f16 = f32_to_f16(d);
        let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&d_f16.to_le_bytes());
        for &v in blk {
            let q = (v * inv_d).round().clamp(-127.0, 127.0) as i8;
            out.push(q as u8);
        }
    }
    out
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
        out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
    }
    out
}

fn encode_f16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
    }
    out
}

fn gguf_push_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn gguf_kv_str(s: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + s.len());
    gguf_push_str(&mut out, s);
    out
}

fn gguf_kv_str_arr(vals: &[String]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(GgufValueType::String as u32).to_le_bytes());
    out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for s in vals {
        gguf_push_str(&mut out, s);
    }
    out
}

fn gguf_kv_i32_arr(vals: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + vals.len() * 4);
    out.extend_from_slice(&(GgufValueType::I32 as u32).to_le_bytes());
    out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn gguf_kv_u32_arr(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + vals.len() * 4);
    out.extend_from_slice(&(GgufValueType::U32 as u32).to_le_bytes());
    out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn gguf_kv_u64_arr(vals: &[u64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + vals.len() * 8);
    out.extend_from_slice(&(GgufValueType::U64 as u32).to_le_bytes());
    out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn gguf_kv_i64_arr(vals: &[i64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + vals.len() * 8);
    out.extend_from_slice(&(GgufValueType::I64 as u32).to_le_bytes());
    out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

struct GgufTensorPayload {
    name: String,
    dims: Vec<u64>,
    ggml_type: u32,
    bytes: Vec<u8>,
}

fn write_gguf_file(
    path: &Path,
    kvs: &[(&str, GgufValueType, Vec<u8>)],
    tensors: &[GgufTensorPayload],
) {
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&(kvs.len() as u64).to_le_bytes());

    for (key, vtype, payload) in kvs {
        gguf_push_str(&mut hdr, key);
        hdr.extend_from_slice(&(*vtype as u32).to_le_bytes());
        hdr.extend_from_slice(payload);
    }

    let mut offsets = Vec::with_capacity(tensors.len());
    let mut rel_off = 0u64;
    for t in tensors {
        offsets.push(rel_off);
        rel_off = (rel_off + (t.bytes.len() as u64) + 31) & !31;
    }

    for (t, &off) in tensors.iter().zip(offsets.iter()) {
        gguf_push_str(&mut hdr, &t.name);
        hdr.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for &d in &t.dims {
            hdr.extend_from_slice(&d.to_le_bytes());
        }
        hdr.extend_from_slice(&t.ggml_type.to_le_bytes());
        hdr.extend_from_slice(&off.to_le_bytes());
    }

    let data_base = (hdr.len() + 31) & !31;
    let mut full = vec![0u8; data_base + (rel_off as usize)];
    full[..hdr.len()].copy_from_slice(&hdr);
    for (t, &off) in tensors.iter().zip(offsets.iter()) {
        let dst = data_base + (off as usize);
        full[dst..dst + t.bytes.len()].copy_from_slice(&t.bytes);
    }
    fs::write(path, full).expect("write GGUF file");
}

fn build_synthetic_vocab() -> (Vec<String>, Vec<i32>, u32) {
    let specials = [
        DS41_BOS,
        DS41_EOS,
        DS41_PAD,
        DS41_SYSTEM,
        DS41_USER,
        DS41_ASSISTANT,
        DS41_THINK_OPEN,
        DS41_THINK_CLOSE,
        DS41_DSML_TOKEN,
        DS41_IMAGE_PLACEHOLDER,
    ];
    let mut tokens = Vec::with_capacity(128);
    let mut types = Vec::with_capacity(128);
    for s in specials {
        tokens.push(s.to_string());
        types.push(3i32);
    }
    let image_id = 9u32;
    tokens.push("\u{010a}".to_string());
    types.push(1);
    tokens.push("\u{010d}".to_string());
    types.push(1);
    tokens.push("\u{0109}".to_string());
    types.push(1);
    for byte in 0x20u8..=0x7eu8 {
        let sym = if byte == b' ' {
            "\u{0120}".to_string()
        } else {
            (byte as char).to_string()
        };
        tokens.push(sym);
        types.push(1);
    }
    while tokens.len() < 128 {
        let idx = tokens.len();
        tokens.push(format!("<extra_{idx}>"));
        types.push(3);
    }
    (tokens, types, image_id)
}

fn write_xolotl_tokenizer_dir(dir: &Path, tokens: &[String], types: &[i32]) {
    fs::create_dir_all(dir).expect("create tokenizer dir");
    let mut vocab_map = Map::new();
    for (i, tok) in tokens.iter().enumerate() {
        vocab_map.insert(tok.clone(), json!(i));
    }
    fs::write(
        dir.join("vocab.json"),
        serde_json::to_string(&Value::Object(vocab_map)).unwrap(),
    )
    .expect("write vocab.json");
    fs::write(dir.join("merges.txt"), "#version: 0.2\n").expect("write merges.txt");
    fs::write(
        dir.join("token_type.json"),
        serde_json::to_string(types).unwrap(),
    )
    .expect("write token_type.json");
}

fn fill_aligned_exl3_expert(
    blob: &mut [u8],
    k2: [u16; 3],
    n_embd: usize,
    n_ff: usize,
    rng: &mut DetRng,
) {
    let layout = exl3_expert_layout(k2[0], k2[1], k2[2], n_embd, n_ff).expect("exl3 layout");
    let role_dims = [(n_embd, n_ff), (n_embd, n_ff), (n_ff, n_embd)];
    for role in 0..3 {
        let (k_dim, n_dim) = role_dims[role];
        let tr_bytes = exl3_trellis_bytes_k2(k_dim, n_dim, k2[role]).expect("trellis bytes");
        let tr_off = layout.trellis[role];
        for w in 0..(tr_bytes / 4) {
            let v = rng.next_u32();
            blob[tr_off + w * 4..tr_off + (w + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        let suh_off = layout.suh[role];
        for i in 0..k_dim {
            let s = if (rng.next_u32() & 1) == 0 {
                0.5f32
            } else {
                -0.5f32
            };
            blob[suh_off + i * 2..suh_off + (i + 1) * 2]
                .copy_from_slice(&f32_to_f16(s).to_le_bytes());
        }
        let svh_off = layout.svh[role];
        for i in 0..n_dim {
            let sgn = if (rng.next_u32() & 1) == 0 {
                1.0f32
            } else {
                -1.0f32
            };
            let mag = 0.012f32 * (1.0 + ((rng.next_u32() % 9) as f32) * 0.1);
            blob[svh_off + i * 2..svh_off + (i + 1) * 2]
                .copy_from_slice(&f32_to_f16(sgn * mag).to_le_bytes());
        }
    }
}

fn build_safetensors_bytes(entries: &[(&str, &str, &[usize], &[u8])]) -> Vec<u8> {
    let mut parts = Vec::with_capacity(entries.len());
    let mut payload = Vec::new();
    for &(name, dtype, shape, raw) in entries {
        let start = payload.len();
        payload.extend_from_slice(raw);
        let end = payload.len();
        let shape_str: Vec<String> = shape.iter().map(ToString::to_string).collect();
        parts.push(format!(
            "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{start},{end}]}}",
            shape_str.join(",")
        ));
    }
    let mut hdr = format!("{{{}}}", parts.join(",")).into_bytes();
    while !hdr.len().is_multiple_of(8) {
        hdr.push(b' ');
    }
    let mut out = Vec::with_capacity(8 + hdr.len() + payload.len());
    out.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    out.extend_from_slice(&hdr);
    out.extend_from_slice(&payload);
    out
}

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    let mut a = 1u32;
    let mut b = 0u32;
    for &x in data {
        a = (a + x as u32) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

fn png_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let crc = crc32_ieee(&out[start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

fn build_synthetic_png(width: u32, height: u32) -> Vec<u8> {
    let mut raw_scanlines = Vec::with_capacity((height as usize) * (1 + (width as usize) * 3));
    for y in 0..height {
        raw_scanlines.push(0u8);
        for x in 0..width {
            raw_scanlines.push(((x * 7 + y * 3) & 0xff) as u8);
            raw_scanlines.push(((x * 5 + y * 11) & 0xff) as u8);
            raw_scanlines.push(((x * 13 + y * 2) & 0xff) as u8);
        }
    }
    let mut zlib = Vec::new();
    zlib.push(0x78);
    zlib.push(0x01);
    let mut offset = 0usize;
    while offset < raw_scanlines.len() {
        let take = (raw_scanlines.len() - offset).min(65535);
        let is_final = if offset + take == raw_scanlines.len() {
            1u8
        } else {
            0u8
        };
        zlib.push(is_final);
        let len = take as u16;
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&(!len).to_le_bytes());
        zlib.extend_from_slice(&raw_scanlines[offset..offset + take]);
        offset += take;
    }
    zlib.extend_from_slice(&adler32(&raw_scanlines).to_be_bytes());

    let mut png = Vec::new();
    png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.push(8);
    ihdr.push(2);
    ihdr.push(0);
    ihdr.push(0);
    ihdr.push(0);
    png_chunk(&mut png, b"IHDR", &ihdr);
    png_chunk(&mut png, b"IDAT", &zlib);
    png_chunk(&mut png, b"IEND", &[]);
    png
}

struct SyntheticDs41Bundle {
    _dir: TempDir,
    gguf_path: PathBuf,
    gguf_no_tok_path: PathBuf,
    joyai_gguf_path: PathBuf,
    tokenizer_dir: PathBuf,
    exl3_path: PathBuf,
    mirror_path: PathBuf,
    rank_path: PathBuf,
    engram_dir: PathBuf,
    dspark_gguf_path: PathBuf,
    dspark_exl3_path: PathBuf,
    mmproj_path: PathBuf,
    lora_path: PathBuf,
    image_token_id: u32,
}

fn build_synthetic_ds41_bundle(tag: &str) -> SyntheticDs41Bundle {
    let dir = TempDir::new(tag);
    let mut rng = DetRng::new(0xD541_E2E0_2026);
    let (vocab_tokens, token_types, image_token_id) = build_synthetic_vocab();

    let d = 256usize;
    let nl = 4usize;
    let nh = 4usize;
    let dh = 512usize;
    let rq = 256usize;
    let og = 2usize;
    let ol = 128usize;
    let ogd = (nh * dh) / og;
    let swa = 16usize;
    let ne = 6usize;
    let nu = 2usize;
    let moe_ff = 256usize;
    let hc = 4usize;
    let mix = (2 + hc) * hc;
    let ih = 4usize;
    let id = 128usize;
    let vocab = vocab_tokens.len();
    let mask_token_id = 2u32;
    let eng_heads = 2usize;
    let eng_dim = 64usize;
    let eng_ngram = 3usize;
    let eng_cols = (eng_ngram - 1) * eng_heads;
    let eng_rows = 32usize;

    let cfg_json = format!(
        "{{\"image_token_id\":{image_token_id},\"text_config\":{{\"engram_n_heads\":{eng_heads},\"engram_head_dim\":{eng_dim},\"engram_max_ngram_size\":{eng_ngram},\"dspark_target_layer_ids\":[1,2,3],\"num_nextn_predict_layers\":3,\"num_key_value_heads\":1,\"rope_scaling\":{{\"beta_fast\":32.0,\"beta_slow\":1.0,\"factor\":16.0,\"original_max_position_embeddings\":65536}}}}}}"
    );

    let tok_map: Vec<u32> = (0..vocab as u32).map(|t| t % 32).collect();
    let base_kvs: Vec<(&str, GgufValueType, Vec<u8>)> = vec![
        (
            "general.architecture",
            GgufValueType::String,
            gguf_kv_str("deepseek41"),
        ),
        (
            "deepseek41.config",
            GgufValueType::String,
            gguf_kv_str(&cfg_json),
        ),
        (
            "deepseek41.hidden_size",
            GgufValueType::U32,
            (d as u32).to_le_bytes().to_vec(),
        ),
        (
            "deepseek41.num_hidden_layers",
            GgufValueType::U32,
            (nl as u32).to_le_bytes().to_vec(),
        ),
        (
            "deepseek41.num_attention_heads",
            GgufValueType::U32,
            (nh as u32).to_le_bytes().to_vec(),
        ),
        (
            "deepseek41.head_dim",
            GgufValueType::U32,
            (dh as u32).to_le_bytes().to_vec(),
        ),
        (
            "deepseek41.qk_rope_head_dim",
            GgufValueType::U32,
            64u32.to_le_bytes().to_vec(),
        ),
        (
            "deepseek41.q_lora_rank",
            GgufValueType::U32,
            (rq as u32).to_le_bytes().to_vec(),
        ),
        (
            "deepseek41.o_lora_rank",
            GgufValueType::U32,
            (ol as u32).to_le_bytes().to_vec(),
        ),
        (
            "deepseek41.o_groups",
            GgufValueType::U32,
            (og as u32).to_le_bytes().to_vec(),
        ),
        (
            "deepseek41.sliding_window",
            GgufValueType::U32,
            (swa as u32).to_le_bytes().to_vec(),
        ),
        (
            "deepseek41.n_routed_experts",
            GgufValueType::U32,
            (ne as u32).to_le_bytes().to_vec(),
        ),
        (
            "deepseek41.num_experts_per_tok",
            GgufValueType::U32,
            (nu as u32).to_le_bytes().to_vec(),
        ),
        (
            "deepseek41.moe_intermediate_size",
            GgufValueType::U32,
            (moe_ff as u32).to_le_bytes().to_vec(),
        ),
        (
            "deepseek41.n_shared_experts",
            GgufValueType::U32,
            1u32.to_le_bytes().to_vec(),
        ),
        (
            "deepseek41.routed_scaling_factor",
            GgufValueType::F32,
            1.5f32.to_le_bytes().to_vec(),
        ),
        ("deepseek41.norm_topk_prob", GgufValueType::Bool, vec![1u8]),
        (
            "deepseek41.scoring_func",
            GgufValueType::String,
            gguf_kv_str("sqrtsoftplus"),
        ),
        (
            "deepseek41.swiglu_limit",
            GgufValueType::F32,
            10.0f32.to_le_bytes().to_vec(),
        ),
        (
            "deepseek41.hc_mult",
            GgufValueType::U32,
            (hc as u32).to_le_bytes().to_vec(),
        ),
        (
            "deepseek41.hc_sinkhorn_iters",
            GgufValueType::U32,
            20u32.to_le_bytes().to_vec(),
        ),
        (
            "deepseek41.hc_eps",
            GgufValueType::F32,
            1.0e-6f32.to_le_bytes().to_vec(),
        ),
        (
            "deepseek41.rms_norm_eps",
            GgufValueType::F32,
            1.0e-20f32.to_le_bytes().to_vec(),
        ),
        (
            "deepseek41.attention.output_fp8",
            GgufValueType::U32,
            1u32.to_le_bytes().to_vec(),
        ),
        (
            "deepseek41.index_n_heads",
            GgufValueType::U32,
            (ih as u32).to_le_bytes().to_vec(),
        ),
        (
            "deepseek41.index_head_dim",
            GgufValueType::U32,
            (id as u32).to_le_bytes().to_vec(),
        ),
        (
            "deepseek41.index_topk",
            GgufValueType::U32,
            4u32.to_le_bytes().to_vec(),
        ),
        (
            "deepseek41.candidate_source_layer_id",
            GgufValueType::I32,
            2i32.to_le_bytes().to_vec(),
        ),
        (
            "deepseek41.candidate_topk_blocks",
            GgufValueType::U32,
            2u32.to_le_bytes().to_vec(),
        ),
        (
            "deepseek41.candidate_block_size",
            GgufValueType::U32,
            4u32.to_le_bytes().to_vec(),
        ),
        (
            "deepseek41.rope_theta",
            GgufValueType::F32,
            10_000.0f32.to_le_bytes().to_vec(),
        ),
        (
            "deepseek41.compress_rope_theta",
            GgufValueType::F32,
            160_000.0f32.to_le_bytes().to_vec(),
        ),
        (
            "deepseek41.vocab_size",
            GgufValueType::U32,
            (vocab as u32).to_le_bytes().to_vec(),
        ),
        (
            "deepseek41.max_position_embeddings",
            GgufValueType::U32,
            32_768u32.to_le_bytes().to_vec(),
        ),
        (
            "deepseek41.compress_ratios",
            GgufValueType::Array,
            gguf_kv_u32_arr(&[0, 2, 1, 1]),
        ),
        (
            "deepseek41.kv_source_layer_ids",
            GgufValueType::Array,
            gguf_kv_u32_arr(&[1, 2]),
        ),
        (
            "deepseek41.index_source_layer_ids",
            GgufValueType::Array,
            gguf_kv_u32_arr(&[1, 2, 3]),
        ),
        (
            "deepseek41.engram.layer_ids",
            GgufValueType::Array,
            gguf_kv_u32_arr(&[1, 2]),
        ),
        (
            "deepseek41.engram.rows",
            GgufValueType::Array,
            gguf_kv_u64_arr(&[eng_rows as u64, eng_rows as u64]),
        ),
        (
            "deepseek41.engram.pad_id",
            GgufValueType::U32,
            0u32.to_le_bytes().to_vec(),
        ),
        (
            "deepseek41.engram.compressed_vocab_size",
            GgufValueType::U32,
            32u32.to_le_bytes().to_vec(),
        ),
        (
            "deepseek41.engram.token_map",
            GgufValueType::Array,
            gguf_kv_u32_arr(&tok_map),
        ),
        (
            "deepseek41.engram.primes",
            GgufValueType::Array,
            gguf_kv_u64_arr(&[5, 11, 5, 11, 3, 13, 3, 13]),
        ),
        (
            "deepseek41.engram.multipliers",
            GgufValueType::Array,
            gguf_kv_i64_arr(&[101, 203, 307, 401, 503, 607]),
        ),
    ];

    let mut tok_kvs = base_kvs.clone();
    tok_kvs.push((
        "tokenizer.ggml.model",
        GgufValueType::String,
        gguf_kv_str("gpt2"),
    ));
    tok_kvs.push((
        "tokenizer.ggml.pre",
        GgufValueType::String,
        gguf_kv_str("joyai-llm"),
    ));
    tok_kvs.push((
        "tokenizer.ggml.tokens",
        GgufValueType::Array,
        gguf_kv_str_arr(&vocab_tokens),
    ));
    tok_kvs.push((
        "tokenizer.ggml.token_type",
        GgufValueType::Array,
        gguf_kv_i32_arr(&token_types),
    ));
    tok_kvs.push((
        "tokenizer.ggml.merges",
        GgufValueType::Array,
        gguf_kv_str_arr(&[]),
    ));
    tok_kvs.push((
        "tokenizer.ggml.bos_token_id",
        GgufValueType::U32,
        0u32.to_le_bytes().to_vec(),
    ));
    tok_kvs.push((
        "tokenizer.ggml.eos_token_id",
        GgufValueType::U32,
        1u32.to_le_bytes().to_vec(),
    ));

    let mut tensors = Vec::new();
    tensors.push(GgufTensorPayload {
        name: "token_embd.weight".into(),
        dims: vec![d as u64, vocab as u64],
        ggml_type: 1,
        bytes: encode_f16_bytes(&rand_vec(&mut rng, d * vocab, 0.35)),
    });
    tensors.push(GgufTensorPayload {
        name: "output_norm.weight".into(),
        dims: vec![d as u64],
        ggml_type: 0,
        bytes: encode_f32_bytes(&norm_vec(&mut rng, d)),
    });
    tensors.push(GgufTensorPayload {
        name: "output.weight".into(),
        dims: vec![d as u64, vocab as u64],
        ggml_type: 8,
        bytes: quantize_q8_0_bytes(&rand_vec(&mut rng, d * vocab, 0.12)),
    });

    let ratios = [0usize, 2, 1, 1];
    for (l, &ratio) in ratios.iter().enumerate() {
        let p = format!("blk.{l}");
        tensors.push(GgufTensorPayload {
            name: format!("{p}.hc_attn_fn.weight"),
            dims: vec![(hc * d) as u64, mix as u64],
            ggml_type: 30,
            bytes: encode_bf16_bytes(&rand_vec(&mut rng, hc * d * mix, 0.04)),
        });
        tensors.push(GgufTensorPayload {
            name: format!("{p}.hc_attn_base.weight"),
            dims: vec![mix as u64],
            ggml_type: 0,
            bytes: encode_f32_bytes(&rand_vec(&mut rng, mix, 0.2)),
        });
        tensors.push(GgufTensorPayload {
            name: format!("{p}.hc_attn_scale.weight"),
            dims: vec![3],
            ggml_type: 0,
            bytes: encode_f32_bytes(&[0.05, 0.05, 0.05]),
        });
        tensors.push(GgufTensorPayload {
            name: format!("{p}.hc_ffn_fn.weight"),
            dims: vec![(hc * d) as u64, mix as u64],
            ggml_type: 30,
            bytes: encode_bf16_bytes(&rand_vec(&mut rng, hc * d * mix, 0.04)),
        });
        tensors.push(GgufTensorPayload {
            name: format!("{p}.hc_ffn_base.weight"),
            dims: vec![mix as u64],
            ggml_type: 0,
            bytes: encode_f32_bytes(&rand_vec(&mut rng, mix, 0.2)),
        });
        tensors.push(GgufTensorPayload {
            name: format!("{p}.hc_ffn_scale.weight"),
            dims: vec![3],
            ggml_type: 0,
            bytes: encode_f32_bytes(&[0.05, 0.05, 0.05]),
        });
        tensors.push(GgufTensorPayload {
            name: format!("{p}.attn_norm.weight"),
            dims: vec![d as u64],
            ggml_type: 0,
            bytes: encode_f32_bytes(&norm_vec(&mut rng, d)),
        });
        tensors.push(GgufTensorPayload {
            name: format!("{p}.ffn_norm.weight"),
            dims: vec![d as u64],
            ggml_type: 0,
            bytes: encode_f32_bytes(&norm_vec(&mut rng, d)),
        });
        tensors.push(GgufTensorPayload {
            name: format!("{p}.attn_q_a.weight"),
            dims: vec![d as u64, rq as u64],
            ggml_type: 8,
            bytes: quantize_q8_0_bytes(&rand_vec(&mut rng, d * rq, 0.08)),
        });
        tensors.push(GgufTensorPayload {
            name: format!("{p}.attn_q_a_norm.weight"),
            dims: vec![rq as u64],
            ggml_type: 0,
            bytes: encode_f32_bytes(&norm_vec(&mut rng, rq)),
        });
        tensors.push(GgufTensorPayload {
            name: format!("{p}.attn_q_b.weight"),
            dims: vec![rq as u64, (nh * dh) as u64],
            ggml_type: 8,
            bytes: quantize_q8_0_bytes(&rand_vec(&mut rng, rq * nh * dh, 0.06)),
        });
        tensors.push(GgufTensorPayload {
            name: format!("{p}.attn_kv.weight"),
            dims: vec![d as u64, dh as u64],
            ggml_type: 8,
            bytes: quantize_q8_0_bytes(&rand_vec(&mut rng, d * dh, 0.08)),
        });
        tensors.push(GgufTensorPayload {
            name: format!("{p}.attn_kv_a_norm.weight"),
            dims: vec![dh as u64],
            ggml_type: 0,
            bytes: encode_f32_bytes(&norm_vec(&mut rng, dh)),
        });
        tensors.push(GgufTensorPayload {
            name: format!("{p}.attn_sinks.weight"),
            dims: vec![nh as u64],
            ggml_type: 0,
            bytes: encode_f32_bytes(&[-1.5, -1.0, -0.5, -2.0]),
        });
        let wo_a_dims = if l % 2 == 1 {
            vec![ogd as u64, ol as u64, og as u64]
        } else {
            vec![ogd as u64, (og * ol) as u64]
        };
        tensors.push(GgufTensorPayload {
            name: format!("{p}.attn_output_a.weight"),
            dims: wo_a_dims,
            ggml_type: 8,
            bytes: quantize_q8_0_bytes(&rand_vec(&mut rng, ogd * og * ol, 0.06)),
        });
        tensors.push(GgufTensorPayload {
            name: format!("{p}.attn_output_b.weight"),
            dims: vec![(og * ol) as u64, d as u64],
            ggml_type: 8,
            bytes: quantize_q8_0_bytes(&rand_vec(&mut rng, og * ol * d, 0.08)),
        });

        if l == 1 || l == 2 {
            tensors.push(GgufTensorPayload {
                name: format!("{p}.attn_compressor_kv.weight"),
                dims: vec![d as u64, dh as u64],
                ggml_type: 8,
                bytes: quantize_q8_0_bytes(&rand_vec(&mut rng, d * dh, 0.08)),
            });
            if ratio == 2 {
                tensors.push(GgufTensorPayload {
                    name: format!("{p}.attn_compressor_gate.weight"),
                    dims: vec![d as u64, dh as u64],
                    ggml_type: 8,
                    bytes: quantize_q8_0_bytes(&rand_vec(&mut rng, d * dh, 0.08)),
                });
            }
            tensors.push(GgufTensorPayload {
                name: format!("{p}.attn_compressor_norm.weight"),
                dims: vec![dh as u64],
                ggml_type: 0,
                bytes: encode_f32_bytes(&norm_vec(&mut rng, dh)),
            });
            tensors.push(GgufTensorPayload {
                name: format!("{p}.indexer.attn_k.weight"),
                dims: vec![dh as u64, id as u64],
                ggml_type: 8,
                bytes: quantize_q8_0_bytes(&rand_vec(&mut rng, dh * id, 0.07)),
            });
            tensors.push(GgufTensorPayload {
                name: format!("{p}.indexer.k_norm.weight"),
                dims: vec![id as u64],
                ggml_type: 0,
                bytes: encode_f32_bytes(&norm_vec(&mut rng, id)),
            });
        }

        if l == 1 || l == 2 || l == 3 {
            tensors.push(GgufTensorPayload {
                name: format!("{p}.indexer.attn_q_b.weight"),
                dims: vec![rq as u64, (ih * id) as u64],
                ggml_type: 8,
                bytes: quantize_q8_0_bytes(&rand_vec(&mut rng, rq * ih * id, 0.07)),
            });
            tensors.push(GgufTensorPayload {
                name: format!("{p}.indexer.proj.weight"),
                dims: vec![d as u64, ih as u64],
                ggml_type: 30,
                bytes: encode_bf16_bytes(&rand_vec(&mut rng, d * ih, 0.1)),
            });
        }

        tensors.push(GgufTensorPayload {
            name: format!("{p}.ffn_gate_inp.weight"),
            dims: vec![d as u64, ne as u64],
            ggml_type: 30,
            bytes: encode_bf16_bytes(&rand_vec(&mut rng, d * ne, 0.25)),
        });
        tensors.push(GgufTensorPayload {
            name: format!("{p}.exp_probs_b.bias"),
            dims: vec![ne as u64],
            ggml_type: 0,
            bytes: encode_f32_bytes(&[0.30, 0.20, 0.10, -0.05, -0.10, -0.15]),
        });
        tensors.push(GgufTensorPayload {
            name: format!("{p}.exp_probs_b_vl.bias"),
            dims: vec![ne as u64],
            ggml_type: 0,
            bytes: encode_f32_bytes(&[-1.50, -1.50, -1.50, -1.50, 2.50, 2.40]),
        });
        tensors.push(GgufTensorPayload {
            name: format!("{p}.ffn_gate_shexp.weight"),
            dims: vec![d as u64, moe_ff as u64],
            ggml_type: 8,
            bytes: quantize_q8_0_bytes(&rand_vec(&mut rng, d * moe_ff, 0.06)),
        });
        tensors.push(GgufTensorPayload {
            name: format!("{p}.ffn_up_shexp.weight"),
            dims: vec![d as u64, moe_ff as u64],
            ggml_type: 8,
            bytes: quantize_q8_0_bytes(&rand_vec(&mut rng, d * moe_ff, 0.06)),
        });
        tensors.push(GgufTensorPayload {
            name: format!("{p}.ffn_down_shexp.weight"),
            dims: vec![moe_ff as u64, d as u64],
            ggml_type: 8,
            bytes: quantize_q8_0_bytes(&rand_vec(&mut rng, moe_ff * d, 0.06)),
        });

        if l == 1 || l == 2 {
            tensors.push(GgufTensorPayload {
                name: format!("{p}.engram_kv.weight"),
                dims: vec![(eng_cols * eng_dim) as u64, ((hc + 1) * d) as u64],
                ggml_type: 8,
                bytes: quantize_q8_0_bytes(&rand_vec(
                    &mut rng,
                    eng_cols * eng_dim * (hc + 1) * d,
                    0.07,
                )),
            });
            if l == 1 {
                tensors.push(GgufTensorPayload {
                    name: format!("{p}.engram_q_norm.weight"),
                    dims: vec![(hc * d) as u64],
                    ggml_type: 0,
                    bytes: encode_f32_bytes(&norm_vec(&mut rng, hc * d)),
                });
                tensors.push(GgufTensorPayload {
                    name: format!("{p}.engram_k_norm.weight"),
                    dims: vec![(hc * d) as u64],
                    ggml_type: 0,
                    bytes: encode_f32_bytes(&norm_vec(&mut rng, hc * d)),
                });
            } else {
                tensors.push(GgufTensorPayload {
                    name: format!("{p}.engram_gate.weight"),
                    dims: vec![(hc * d) as u64],
                    ggml_type: 0,
                    bytes: encode_f32_bytes(&norm_vec(&mut rng, hc * d)),
                });
            }
        }
    }

    let gguf_path = dir.path.join("trunk.gguf");
    write_gguf_file(&gguf_path, &tok_kvs, &tensors);

    let gguf_no_tok_path = dir.path.join("trunk-notok.gguf");
    write_gguf_file(&gguf_no_tok_path, &base_kvs, &[]);

    let joyai_kvs = vec![
        (
            "general.architecture",
            GgufValueType::String,
            gguf_kv_str("custom_ds"),
        ),
        (
            "tokenizer.ggml.model",
            GgufValueType::String,
            gguf_kv_str("gpt2"),
        ),
        (
            "tokenizer.ggml.pre",
            GgufValueType::String,
            gguf_kv_str("joyai-llm"),
        ),
        (
            "tokenizer.ggml.tokens",
            GgufValueType::Array,
            gguf_kv_str_arr(&vocab_tokens),
        ),
        (
            "tokenizer.ggml.token_type",
            GgufValueType::Array,
            gguf_kv_i32_arr(&token_types),
        ),
        (
            "tokenizer.ggml.merges",
            GgufValueType::Array,
            gguf_kv_str_arr(&[]),
        ),
        (
            "tokenizer.ggml.bos_token_id",
            GgufValueType::U32,
            0u32.to_le_bytes().to_vec(),
        ),
        (
            "tokenizer.ggml.eos_token_id",
            GgufValueType::U32,
            1u32.to_le_bytes().to_vec(),
        ),
    ];
    let joyai_gguf_path = dir.path.join("joyai-pre.gguf");
    write_gguf_file(&joyai_gguf_path, &joyai_kvs, &[]);

    let tokenizer_dir = dir.path.join("tokenizer");
    write_xolotl_tokenizer_dir(&tokenizer_dir, &vocab_tokens, &token_types);

    let total_experts = nl * ne;
    let table_off = 4096u64;
    let table_bytes = (total_experts * EXL3_PACK_ENTRY_BYTES) as u64;
    let data_off = (table_off + table_bytes + 4095) & !4095;
    let mut pack_entries = Vec::with_capacity(total_experts);
    let mut cur_off = data_off;
    for l in 0..nl {
        for e in 0..ne {
            let k2 = if (l + e) % 2 == 0 {
                [6u16, 6, 6]
            } else {
                [5u16, 5, 5]
            };
            let el = exl3_expert_layout(k2[0], k2[1], k2[2], d, moe_ff).expect("layout");
            let is_half = (k2[0] & 1) != 0;
            pack_entries.push((
                k2,
                Exl3PackEntry {
                    off: cur_off,
                    bytes: el.bytes as u32,
                    k_gate: if is_half {
                        k2[0] as u8
                    } else {
                        (k2[0] / 2) as u8
                    },
                    k_up: if is_half {
                        k2[1] as u8
                    } else {
                        (k2[1] / 2) as u8
                    },
                    k_down: if is_half {
                        k2[2] as u8
                    } else {
                        (k2[2] / 2) as u8
                    },
                    flags: if is_half { EXL3_PACK_FLAG_K2 } else { 0 },
                },
            ));
            cur_off += ((el.bytes as u64) + 4095) & !4095;
        }
    }
    let mut pack_raw = vec![0u8; cur_off as usize];
    pack_raw[0..8].copy_from_slice(&EXL3_PACK_MAGIC);
    pack_raw[8..12].copy_from_slice(&EXL3_PACK_VERSION.to_le_bytes());
    pack_raw[12..16].copy_from_slice(&EXL3_CODEBOOK_MUL1.to_le_bytes());
    pack_raw[16..24].copy_from_slice(&(nl as i64).to_le_bytes());
    pack_raw[24..32].copy_from_slice(&(ne as i64).to_le_bytes());
    pack_raw[32..40].copy_from_slice(&(d as i64).to_le_bytes());
    pack_raw[40..48].copy_from_slice(&(moe_ff as i64).to_le_bytes());
    pack_raw[48..56].copy_from_slice(&(nu as i64).to_le_bytes());
    pack_raw[56..60].copy_from_slice(&10.0f32.to_le_bytes());
    pack_raw[60..64].copy_from_slice(&0u32.to_le_bytes());
    pack_raw[64..72].copy_from_slice(&table_off.to_le_bytes());
    pack_raw[72..80].copy_from_slice(&data_off.to_le_bytes());
    for (i, (k2, ent)) in pack_entries.iter().enumerate() {
        let base = table_off as usize + i * EXL3_PACK_ENTRY_BYTES;
        pack_raw[base..base + 8].copy_from_slice(&ent.off.to_le_bytes());
        pack_raw[base + 8..base + 12].copy_from_slice(&ent.bytes.to_le_bytes());
        pack_raw[base + 12] = ent.k_gate;
        pack_raw[base + 13] = ent.k_up;
        pack_raw[base + 14] = ent.k_down;
        pack_raw[base + 15] = ent.flags;
        let dst = &mut pack_raw[ent.off as usize..ent.off as usize + ent.bytes as usize];
        fill_aligned_exl3_expert(dst, *k2, d, moe_ff, &mut rng);
    }
    let exl3_path = dir.path.join("experts.exl3e");
    fs::write(&exl3_path, &pack_raw).expect("write experts.exl3e");

    let primary = Exl3PackFile::open(&exl3_path).expect("open primary exl3");
    let mirror_subset = [(0usize, 3usize), (1, 4), (2, 5), (3, 3)];
    let m_data_off = 4096u64;
    let mut m_cur = m_data_off;
    let mut m_ents = Vec::new();
    for &(ml, me) in &mirror_subset {
        let ent = primary.expert_entry(ml, me).expect("entry");
        m_ents.push((ml as i32, me as i32, m_cur, ent.bytes));
        m_cur += ((ent.bytes as u64) + 4095) & !4095;
    }
    let mut mirror_raw = vec![0u8; m_cur as usize];
    mirror_raw[0..8].copy_from_slice(&EXL3_MIRROR_MAGIC);
    mirror_raw[8..16].copy_from_slice(&primary.file_len.to_le_bytes());
    mirror_raw[16..24].copy_from_slice(&(mirror_subset.len() as u64).to_le_bytes());
    mirror_raw[24..32].copy_from_slice(&m_data_off.to_le_bytes());
    for (i, &(ml, me, moff, mbytes)) in m_ents.iter().enumerate() {
        let base = EXL3_MIRROR_HEADER_BYTES + i * EXL3_MIRROR_ENTRY_BYTES;
        mirror_raw[base..base + 4].copy_from_slice(&ml.to_le_bytes());
        mirror_raw[base + 4..base + 8].copy_from_slice(&me.to_le_bytes());
        mirror_raw[base + 8..base + 16].copy_from_slice(&moff.to_le_bytes());
        let blob = primary
            .read_expert_blob(ml as usize, me as usize)
            .expect("blob");
        mirror_raw[moff as usize..moff as usize + mbytes as usize].copy_from_slice(&blob);
    }
    let mirror_path = dir.path.join("experts.mirror");
    fs::write(&mirror_path, &mirror_raw).expect("write experts.mirror");

    let mut rank_raw = Vec::with_capacity(total_experts * 8);
    for e in 0..ne {
        for l in 0..nl {
            rank_raw.extend_from_slice(&(l as i32).to_le_bytes());
            rank_raw.extend_from_slice(&(e as i32).to_le_bytes());
        }
    }
    let rank_path = dir.path.join("rank.bin");
    fs::write(&rank_path, &rank_raw).expect("write rank.bin");

    let engram_dir = dir.path.join("engram");
    fs::create_dir_all(&engram_dir).expect("create engram dir");
    let eng_srow = eng_dim / 32;
    let mut eng_scales_1 = Vec::with_capacity(eng_rows * eng_srow);
    let mut eng_weights_1 = Vec::with_capacity(eng_rows * eng_dim);
    let mut eng_scales_2 = Vec::with_capacity(eng_rows * eng_srow);
    let mut eng_weights_2 = Vec::with_capacity(eng_rows * eng_dim);
    for r in 0..eng_rows {
        for q in 0..eng_srow {
            eng_scales_1.push(126u8 + (((r + q) % 3) as u8));
            eng_scales_2.push(125u8 + (((r + q + 1) % 3) as u8));
        }
        for c in 0..eng_dim {
            eng_weights_1.push(if (r + c) % 2 == 0 { 0x38 } else { 0xB8 });
            eng_weights_2.push(if (r * 3 + c) % 2 == 0 { 0x3C } else { 0xBC });
        }
    }
    let st_eng = build_safetensors_bytes(&[
        (
            "layers.1.engram.embed.scale",
            "F8_E8M0",
            &[eng_rows, eng_srow],
            &eng_scales_1,
        ),
        (
            "layers.1.engram.embed.weight",
            "F8_E4M3",
            &[eng_rows, eng_dim],
            &eng_weights_1,
        ),
        (
            "layers.2.engram.embed.scale",
            "F8_E8M0",
            &[eng_rows, eng_srow],
            &eng_scales_2,
        ),
        (
            "layers.2.engram.embed.weight",
            "F8_E4M3",
            &[eng_rows, eng_dim],
            &eng_weights_2,
        ),
    ]);
    fs::write(engram_dir.join("engram-all.safetensors"), &st_eng).expect("write engram st");
    let eng_idx = r#"{"weight_map":{"layers.1.engram.embed.scale":"engram-all.safetensors","layers.1.engram.embed.weight":"engram-all.safetensors","layers.2.engram.embed.scale":"engram-all.safetensors","layers.2.engram.embed.weight":"engram-all.safetensors"}}"#;
    fs::write(
        engram_dir.join("model.safetensors.index.json"),
        eng_idx.as_bytes(),
    )
    .expect("write engram index");

    let dsp_ne = 8usize;
    let mut dsp_tensors = vec![
        GgufTensorPayload {
            name: "mtp.0.main_proj.weight".into(),
            dims: vec![(3 * d) as u64, d as u64],
            ggml_type: 8,
            bytes: quantize_q8_0_bytes(&rand_vec(&mut rng, 3 * d * d, 0.06)),
        },
        GgufTensorPayload {
            name: "mtp.0.main_norm.weight".into(),
            dims: vec![d as u64],
            ggml_type: 0,
            bytes: encode_f32_bytes(&norm_vec(&mut rng, d)),
        },
        GgufTensorPayload {
            name: "mtp.2.norm.weight".into(),
            dims: vec![d as u64],
            ggml_type: 0,
            bytes: encode_f32_bytes(&norm_vec(&mut rng, d)),
        },
        GgufTensorPayload {
            name: "mtp.2.markov_head.embed.weight".into(),
            dims: vec![DSPARK_MARKOV_DIM as u64, vocab as u64],
            ggml_type: 0,
            bytes: encode_f32_bytes(&vec![0.15f32; DSPARK_MARKOV_DIM * vocab]),
        },
        GgufTensorPayload {
            name: "mtp.2.markov_head.head.weight".into(),
            dims: vec![DSPARK_MARKOV_DIM as u64, vocab as u64],
            ggml_type: 8,
            bytes: quantize_q8_0_bytes(&rand_vec(&mut rng, DSPARK_MARKOV_DIM * vocab, 0.05)),
        },
        GgufTensorPayload {
            name: "mtp.2.confidence_head.proj.weight".into(),
            dims: vec![(d + DSPARK_MARKOV_DIM) as u64, 1],
            ggml_type: 0,
            bytes: encode_f32_bytes(&{
                let mut v = vec![0.0f32; d + DSPARK_MARKOV_DIM];
                for x in &mut v[d..] {
                    *x = 0.06;
                }
                v
            }),
        },
    ];
    for s in 0..3 {
        let p = format!("mtp.{s}");
        dsp_tensors.push(GgufTensorPayload {
            name: format!("{p}.attn.attn_sink"),
            dims: vec![nh as u64],
            ggml_type: 0,
            bytes: encode_f32_bytes(&[-1.0, -1.0, -1.0, -1.0]),
        });
        dsp_tensors.push(GgufTensorPayload {
            name: format!("{p}.attn.kv_norm.weight"),
            dims: vec![dh as u64],
            ggml_type: 0,
            bytes: encode_f32_bytes(&norm_vec(&mut rng, dh)),
        });
        dsp_tensors.push(GgufTensorPayload {
            name: format!("{p}.attn.q_norm.weight"),
            dims: vec![rq as u64],
            ggml_type: 0,
            bytes: encode_f32_bytes(&norm_vec(&mut rng, rq)),
        });
        dsp_tensors.push(GgufTensorPayload {
            name: format!("{p}.attn.wkv.weight"),
            dims: vec![d as u64, dh as u64],
            ggml_type: 8,
            bytes: quantize_q8_0_bytes(&rand_vec(&mut rng, d * dh, 0.06)),
        });
        dsp_tensors.push(GgufTensorPayload {
            name: format!("{p}.attn.wo_a.weight"),
            dims: vec![ogd as u64, (og * ol) as u64],
            ggml_type: 8,
            bytes: quantize_q8_0_bytes(&rand_vec(&mut rng, ogd * og * ol, 0.05)),
        });
        dsp_tensors.push(GgufTensorPayload {
            name: format!("{p}.attn.wo_b.weight"),
            dims: vec![(og * ol) as u64, d as u64],
            ggml_type: 8,
            bytes: quantize_q8_0_bytes(&rand_vec(&mut rng, og * ol * d, 0.06)),
        });
        dsp_tensors.push(GgufTensorPayload {
            name: format!("{p}.attn.wq_a.weight"),
            dims: vec![d as u64, rq as u64],
            ggml_type: 8,
            bytes: quantize_q8_0_bytes(&rand_vec(&mut rng, d * rq, 0.06)),
        });
        dsp_tensors.push(GgufTensorPayload {
            name: format!("{p}.attn.wq_b.weight"),
            dims: vec![rq as u64, (nh * dh) as u64],
            ggml_type: 8,
            bytes: quantize_q8_0_bytes(&rand_vec(&mut rng, rq * nh * dh, 0.05)),
        });
        dsp_tensors.push(GgufTensorPayload {
            name: format!("{p}.attn_norm.weight"),
            dims: vec![d as u64],
            ggml_type: 0,
            bytes: encode_f32_bytes(&norm_vec(&mut rng, d)),
        });
        dsp_tensors.push(GgufTensorPayload {
            name: format!("{p}.ffn_norm.weight"),
            dims: vec![d as u64],
            ggml_type: 0,
            bytes: encode_f32_bytes(&norm_vec(&mut rng, d)),
        });
        dsp_tensors.push(GgufTensorPayload {
            name: format!("{p}.ffn.gate.bias"),
            dims: vec![dsp_ne as u64],
            ggml_type: 0,
            bytes: encode_f32_bytes(&vec![0.05f32; dsp_ne]),
        });
        dsp_tensors.push(GgufTensorPayload {
            name: format!("{p}.ffn.gate.weight"),
            dims: vec![d as u64, dsp_ne as u64],
            ggml_type: 8,
            bytes: quantize_q8_0_bytes(&rand_vec(&mut rng, d * dsp_ne, 0.15)),
        });
        dsp_tensors.push(GgufTensorPayload {
            name: format!("{p}.ffn.shared_experts.w1.weight"),
            dims: vec![d as u64, moe_ff as u64],
            ggml_type: 8,
            bytes: quantize_q8_0_bytes(&rand_vec(&mut rng, d * moe_ff, 0.05)),
        });
        dsp_tensors.push(GgufTensorPayload {
            name: format!("{p}.ffn.shared_experts.w2.weight"),
            dims: vec![moe_ff as u64, d as u64],
            ggml_type: 8,
            bytes: quantize_q8_0_bytes(&rand_vec(&mut rng, moe_ff * d, 0.05)),
        });
        dsp_tensors.push(GgufTensorPayload {
            name: format!("{p}.ffn.shared_experts.w3.weight"),
            dims: vec![d as u64, moe_ff as u64],
            ggml_type: 8,
            bytes: quantize_q8_0_bytes(&rand_vec(&mut rng, d * moe_ff, 0.05)),
        });
        dsp_tensors.push(GgufTensorPayload {
            name: format!("{p}.hc_attn_fn"),
            dims: vec![(hc * d) as u64, mix as u64],
            ggml_type: 0,
            bytes: encode_f32_bytes(&rand_vec(&mut rng, hc * d * mix, 0.03)),
        });
        dsp_tensors.push(GgufTensorPayload {
            name: format!("{p}.hc_attn_base"),
            dims: vec![mix as u64],
            ggml_type: 0,
            bytes: encode_f32_bytes(&rand_vec(&mut rng, mix, 0.1)),
        });
        dsp_tensors.push(GgufTensorPayload {
            name: format!("{p}.hc_attn_scale"),
            dims: vec![3],
            ggml_type: 0,
            bytes: encode_f32_bytes(&[0.05, 0.05, 0.05]),
        });
        dsp_tensors.push(GgufTensorPayload {
            name: format!("{p}.hc_ffn_fn"),
            dims: vec![(hc * d) as u64, mix as u64],
            ggml_type: 0,
            bytes: encode_f32_bytes(&rand_vec(&mut rng, hc * d * mix, 0.03)),
        });
        dsp_tensors.push(GgufTensorPayload {
            name: format!("{p}.hc_ffn_base"),
            dims: vec![mix as u64],
            ggml_type: 0,
            bytes: encode_f32_bytes(&rand_vec(&mut rng, mix, 0.1)),
        });
        dsp_tensors.push(GgufTensorPayload {
            name: format!("{p}.hc_ffn_scale"),
            dims: vec![3],
            ggml_type: 0,
            bytes: encode_f32_bytes(&[0.05, 0.05, 0.05]),
        });
    }
    let dsp_kvs = vec![
        (
            "general.architecture",
            GgufValueType::String,
            gguf_kv_str("deepseek41-sidecar"),
        ),
        (
            "deepseek41.sidecar.mtp_blocks",
            GgufValueType::Array,
            gguf_kv_u32_arr(&[0, 1, 2]),
        ),
        (
            "tokenizer.ggml.mask_token_id",
            GgufValueType::U32,
            mask_token_id.to_le_bytes().to_vec(),
        ),
    ];
    let dspark_gguf_path = dir.path.join("dspark-sidecar.gguf");
    write_gguf_file(&dspark_gguf_path, &dsp_kvs, &dsp_tensors);

    let dsp_total = 3 * dsp_ne;
    let gate_w_off = 256u64;
    let gate_w_bytes = (dsp_total * d * 2) as u64;
    let gate_b_off = (gate_w_off + gate_w_bytes + 255) & !255;
    let gate_b_bytes = (dsp_total * 4) as u64;
    let dsp_table_off = (gate_b_off + gate_b_bytes + 255) & !255;
    let dsp_table_bytes = (dsp_total * DSPARK_EXL3_ENTRY_BYTES) as u64;
    let dsp_data_off = (dsp_table_off + dsp_table_bytes + 4095) & !4095;
    let dsp_k2_cycle = [2u16, 4, 6];
    let mut dsp_entries = Vec::with_capacity(dsp_total);
    let mut dsp_payload = Vec::new();
    for idx in 0..dsp_total {
        let k2 = dsp_k2_cycle[idx % dsp_k2_cycle.len()];
        let rel_off = dsp_payload.len() as u64;
        let role_dims = [(d, moe_ff), (d, moe_ff), (moe_ff, d)];
        for &(rk, rn) in &role_dims {
            let rec_len = exl3_record_bytes(rk, rn, k2).expect("record bytes");
            let tr_len = exl3_trellis_bytes_k2(rk, rn, k2).expect("tr len");
            let start = dsp_payload.len();
            dsp_payload.resize(start + rec_len, 0);
            dsp_payload[start..start + 4].copy_from_slice(&EXL3_RECORD_MAGIC);
            dsp_payload[start + 4..start + 6].copy_from_slice(&k2.to_le_bytes());
            dsp_payload[start + 6..start + 8]
                .copy_from_slice(&(EXL3_CODEBOOK_MUL1 as u16).to_le_bytes());
            dsp_payload[start + 8..start + 12].copy_from_slice(&(rk as u32).to_le_bytes());
            dsp_payload[start + 12..start + 16].copy_from_slice(&(rn as u32).to_le_bytes());
            let suh_off = start + 16;
            for i in 0..rk {
                let s = if (rng.next_u32() & 1) == 0 {
                    0.5f32
                } else {
                    -0.5f32
                };
                dsp_payload[suh_off + i * 2..suh_off + (i + 1) * 2]
                    .copy_from_slice(&f32_to_f16(s).to_le_bytes());
            }
            let svh_off = suh_off + rk * 2;
            for i in 0..rn {
                let v = rng.next_f32(0.015);
                dsp_payload[svh_off + i * 2..svh_off + (i + 1) * 2]
                    .copy_from_slice(&f32_to_f16(v).to_le_bytes());
            }
            let tr_off = svh_off + rn * 2;
            for w in 0..(tr_len / 4) {
                let u = rng.next_u32();
                dsp_payload[tr_off + w * 4..tr_off + (w + 1) * 4].copy_from_slice(&u.to_le_bytes());
            }
        }
        let entry_bytes = (dsp_payload.len() as u64 - rel_off) as u32;
        dsp_entries.push(DSparkExl3Entry {
            rel_off,
            bytes: entry_bytes,
            k2_gate: k2,
            k2_up: k2,
            k2_down: k2,
            flags: 0,
            reserved: 0,
        });
    }
    let dsp_data_bytes = dsp_payload.len() as u64;
    let mut dsp_raw = vec![0u8; (dsp_data_off + dsp_data_bytes) as usize];
    dsp_raw[0..8].copy_from_slice(&DSPARK_EXL3_MAGIC);
    dsp_raw[8..12].copy_from_slice(&DSPARK_EXL3_VERSION.to_le_bytes());
    dsp_raw[12..16].copy_from_slice(&3u32.to_le_bytes());
    dsp_raw[16..20].copy_from_slice(&(dsp_ne as u32).to_le_bytes());
    dsp_raw[20..24].copy_from_slice(&(d as u32).to_le_bytes());
    dsp_raw[24..28].copy_from_slice(&(moe_ff as u32).to_le_bytes());
    dsp_raw[28..32].copy_from_slice(&7.0f32.to_le_bytes());
    dsp_raw[32..40].copy_from_slice(&gate_w_off.to_le_bytes());
    dsp_raw[40..48].copy_from_slice(&gate_b_off.to_le_bytes());
    dsp_raw[48..56].copy_from_slice(&dsp_table_off.to_le_bytes());
    dsp_raw[56..64].copy_from_slice(&dsp_data_off.to_le_bytes());
    dsp_raw[64..72].copy_from_slice(&dsp_data_bytes.to_le_bytes());
    for i in 0..(dsp_total * d) {
        let off = gate_w_off as usize + i * 2;
        dsp_raw[off..off + 2].copy_from_slice(&f32_to_f16(rng.next_f32(0.1)).to_le_bytes());
    }
    for i in 0..dsp_total {
        let off = gate_b_off as usize + i * 4;
        dsp_raw[off..off + 4].copy_from_slice(&((i as f32) * 0.02).to_le_bytes());
    }
    for (i, ent) in dsp_entries.iter().enumerate() {
        let off = dsp_table_off as usize + i * DSPARK_EXL3_ENTRY_BYTES;
        dsp_raw[off..off + 8].copy_from_slice(&ent.rel_off.to_le_bytes());
        dsp_raw[off + 8..off + 12].copy_from_slice(&ent.bytes.to_le_bytes());
        dsp_raw[off + 12..off + 14].copy_from_slice(&ent.k2_gate.to_le_bytes());
        dsp_raw[off + 14..off + 16].copy_from_slice(&ent.k2_up.to_le_bytes());
        dsp_raw[off + 16..off + 18].copy_from_slice(&ent.k2_down.to_le_bytes());
        dsp_raw[off + 18..off + 20].copy_from_slice(&ent.flags.to_le_bytes());
        dsp_raw[off + 20..off + 24].copy_from_slice(&ent.reserved.to_le_bytes());
    }
    dsp_raw[dsp_data_off as usize..dsp_data_off as usize + dsp_payload.len()]
        .copy_from_slice(&dsp_payload);
    let dspark_exl3_path = dir.path.join("dspark.exl3");
    fs::write(&dspark_exl3_path, &dsp_raw).expect("write dspark.exl3");

    let vw = 128usize;
    let vff = 256usize;
    let vnh = 2usize;
    let vpatch = 14usize;
    let vscale = 3usize;
    let vblocks = 2usize;
    let patch_dim = 3 * vpatch * vpatch;
    let in_mm1 = vw * vscale * vscale;
    let mmproj_kvs = vec![
        (
            "general.architecture",
            GgufValueType::String,
            gguf_kv_str("clip"),
        ),
        (
            "clip.projector_type",
            GgufValueType::String,
            gguf_kv_str("deepseek41v"),
        ),
        (
            "clip.vision.block_count",
            GgufValueType::U32,
            (vblocks as u32).to_le_bytes().to_vec(),
        ),
        (
            "clip.vision.embedding_length",
            GgufValueType::U32,
            (vw as u32).to_le_bytes().to_vec(),
        ),
        (
            "clip.vision.feed_forward_length",
            GgufValueType::U32,
            (vff as u32).to_le_bytes().to_vec(),
        ),
        (
            "clip.vision.attention.head_count",
            GgufValueType::U32,
            (vnh as u32).to_le_bytes().to_vec(),
        ),
        (
            "clip.vision.patch_size",
            GgufValueType::U32,
            (vpatch as u32).to_le_bytes().to_vec(),
        ),
        (
            "clip.vision.projector.scale_factor",
            GgufValueType::U32,
            (vscale as u32).to_le_bytes().to_vec(),
        ),
        (
            "clip.vision.image_size",
            GgufValueType::U32,
            84u32.to_le_bytes().to_vec(),
        ),
        (
            "clip.vision.image_min_pixels",
            GgufValueType::U32,
            7056u32.to_le_bytes().to_vec(),
        ),
        (
            "clip.vision.max_image_tokens",
            GgufValueType::U32,
            256u32.to_le_bytes().to_vec(),
        ),
        (
            "clip.vision.attention.layer_norm_epsilon",
            GgufValueType::F32,
            1.0e-6f32.to_le_bytes().to_vec(),
        ),
        (
            "clip.vision.rope.freq_base",
            GgufValueType::F32,
            10_000.0f32.to_le_bytes().to_vec(),
        ),
    ];
    let mut mm_tensors = vec![
        GgufTensorPayload {
            name: "v.patch_embd.weight".into(),
            dims: vec![patch_dim as u64, vw as u64],
            ggml_type: 30,
            bytes: encode_bf16_bytes(&rand_vec(&mut rng, patch_dim * vw, 0.08)),
        },
        GgufTensorPayload {
            name: "v.patch_embd.bias".into(),
            dims: vec![vw as u64],
            ggml_type: 0,
            bytes: encode_f32_bytes(&rand_vec(&mut rng, vw, 0.05)),
        },
        GgufTensorPayload {
            name: "v.post_ln.weight".into(),
            dims: vec![vw as u64],
            ggml_type: 0,
            bytes: encode_f32_bytes(&norm_vec(&mut rng, vw)),
        },
        GgufTensorPayload {
            name: "v.post_ln.bias".into(),
            dims: vec![vw as u64],
            ggml_type: 0,
            bytes: encode_f32_bytes(&rand_vec(&mut rng, vw, 0.02)),
        },
        GgufTensorPayload {
            name: "mm.1.weight".into(),
            dims: vec![in_mm1 as u64, d as u64],
            ggml_type: 30,
            bytes: encode_bf16_bytes(&rand_vec(&mut rng, in_mm1 * d, 0.05)),
        },
        GgufTensorPayload {
            name: "mm.1.bias".into(),
            dims: vec![d as u64],
            ggml_type: 0,
            bytes: encode_f32_bytes(&rand_vec(&mut rng, d, 0.03)),
        },
        GgufTensorPayload {
            name: "mm.2.weight".into(),
            dims: vec![d as u64, d as u64],
            ggml_type: 30,
            bytes: encode_bf16_bytes(&rand_vec(&mut rng, d * d, 0.05)),
        },
        GgufTensorPayload {
            name: "mm.2.bias".into(),
            dims: vec![d as u64],
            ggml_type: 0,
            bytes: encode_f32_bytes(&rand_vec(&mut rng, d, 0.03)),
        },
        GgufTensorPayload {
            name: "v.token_embd.img_start".into(),
            dims: vec![d as u64],
            ggml_type: 0,
            bytes: encode_f32_bytes(&rand_vec(&mut rng, d, 0.25)),
        },
        GgufTensorPayload {
            name: "v.token_embd.img_end".into(),
            dims: vec![d as u64],
            ggml_type: 0,
            bytes: encode_f32_bytes(&rand_vec(&mut rng, d, 0.25)),
        },
        GgufTensorPayload {
            name: "v.image_newline".into(),
            dims: vec![d as u64],
            ggml_type: 0,
            bytes: encode_f32_bytes(&rand_vec(&mut rng, d, 0.25)),
        },
    ];
    for b in 0..vblocks {
        mm_tensors.push(GgufTensorPayload {
            name: format!("v.blk.{b}.ln1.weight"),
            dims: vec![vw as u64],
            ggml_type: 0,
            bytes: encode_f32_bytes(&norm_vec(&mut rng, vw)),
        });
        mm_tensors.push(GgufTensorPayload {
            name: format!("v.blk.{b}.ln1.bias"),
            dims: vec![vw as u64],
            ggml_type: 0,
            bytes: encode_f32_bytes(&rand_vec(&mut rng, vw, 0.02)),
        });
        mm_tensors.push(GgufTensorPayload {
            name: format!("v.blk.{b}.attn_qkv.weight"),
            dims: vec![vw as u64, (3 * vw) as u64],
            ggml_type: 30,
            bytes: encode_bf16_bytes(&rand_vec(&mut rng, vw * 3 * vw, 0.08)),
        });
        mm_tensors.push(GgufTensorPayload {
            name: format!("v.blk.{b}.attn_qkv.bias"),
            dims: vec![(3 * vw) as u64],
            ggml_type: 0,
            bytes: encode_f32_bytes(&rand_vec(&mut rng, 3 * vw, 0.03)),
        });
        mm_tensors.push(GgufTensorPayload {
            name: format!("v.blk.{b}.attn_out.weight"),
            dims: vec![vw as u64, vw as u64],
            ggml_type: 30,
            bytes: encode_bf16_bytes(&rand_vec(&mut rng, vw * vw, 0.08)),
        });
        mm_tensors.push(GgufTensorPayload {
            name: format!("v.blk.{b}.attn_out.bias"),
            dims: vec![vw as u64],
            ggml_type: 0,
            bytes: encode_f32_bytes(&rand_vec(&mut rng, vw, 0.02)),
        });
        mm_tensors.push(GgufTensorPayload {
            name: format!("v.blk.{b}.ln2.weight"),
            dims: vec![vw as u64],
            ggml_type: 0,
            bytes: encode_f32_bytes(&norm_vec(&mut rng, vw)),
        });
        mm_tensors.push(GgufTensorPayload {
            name: format!("v.blk.{b}.ln2.bias"),
            dims: vec![vw as u64],
            ggml_type: 0,
            bytes: encode_f32_bytes(&rand_vec(&mut rng, vw, 0.02)),
        });
        mm_tensors.push(GgufTensorPayload {
            name: format!("v.blk.{b}.ffn_gate.weight"),
            dims: vec![vw as u64, vff as u64],
            ggml_type: 30,
            bytes: encode_bf16_bytes(&rand_vec(&mut rng, vw * vff, 0.07)),
        });
        mm_tensors.push(GgufTensorPayload {
            name: format!("v.blk.{b}.ffn_up.weight"),
            dims: vec![vw as u64, vff as u64],
            ggml_type: 30,
            bytes: encode_bf16_bytes(&rand_vec(&mut rng, vw * vff, 0.07)),
        });
        mm_tensors.push(GgufTensorPayload {
            name: format!("v.blk.{b}.ffn_down.weight"),
            dims: vec![vff as u64, vw as u64],
            ggml_type: 30,
            bytes: encode_bf16_bytes(&rand_vec(&mut rng, vff * vw, 0.07)),
        });
    }
    let mmproj_path = dir.path.join("mmproj-BF16.gguf");
    write_gguf_file(&mmproj_path, &mmproj_kvs, &mm_tensors);

    let lora_rank = 4usize;
    let lora_kvs = vec![
        (
            "general.architecture",
            GgufValueType::String,
            gguf_kv_str("llama"),
        ),
        (
            "general.type",
            GgufValueType::String,
            gguf_kv_str("adapter"),
        ),
        ("adapter.type", GgufValueType::String, gguf_kv_str("lora")),
        (
            "adapter.lora.alpha",
            GgufValueType::F32,
            8.0f32.to_le_bytes().to_vec(),
        ),
    ];
    let mut lora_tensors = Vec::new();
    let mut push_lora = |rng_ref: &mut DetRng, name_pfx: &str, in_f: usize, out_f: usize| {
        lora_tensors.push(GgufTensorPayload {
            name: format!("{name_pfx}.lora_a"),
            dims: vec![in_f as u64, lora_rank as u64],
            ggml_type: 0,
            bytes: encode_f32_bytes(&rand_vec(rng_ref, in_f * lora_rank, 0.15)),
        });
        lora_tensors.push(GgufTensorPayload {
            name: format!("{name_pfx}.lora_b"),
            dims: vec![lora_rank as u64, out_f as u64],
            ggml_type: 0,
            bytes: encode_f32_bytes(&rand_vec(rng_ref, lora_rank * out_f, 0.15)),
        });
    };
    push_lora(&mut rng, "blk.0.attn_q_a.weight", d, rq);
    push_lora(&mut rng, "blk.1.attn_output_b.weight", og * ol, d);
    push_lora(&mut rng, "blk.3.ffn_down_shexp.weight", moe_ff, d);
    let lora_path = dir.path.join("adapter-lora.gguf");
    write_gguf_file(&lora_path, &lora_kvs, &lora_tensors);

    SyntheticDs41Bundle {
        _dir: dir,
        gguf_path,
        gguf_no_tok_path,
        joyai_gguf_path,
        tokenizer_dir,
        exl3_path,
        mirror_path,
        rank_path,
        engram_dir,
        dspark_gguf_path,
        dspark_exl3_path,
        mmproj_path,
        lora_path,
        image_token_id,
    }
}

#[test]
fn deepseek_v4_registry_config_inspect_and_codec_autodetect() {
    let b = build_synthetic_ds41_bundle("cfg_codec");

    let inspected = inspect_gguf(&b.gguf_path).expect("inspect_gguf");
    assert_eq!(inspected["architecture"], "deepseek41");
    assert_eq!(inspected["deepseek41"]["num_layers"], 4);
    assert_eq!(inspected["deepseek41"]["hidden_size"], 256);
    assert_eq!(inspected["deepseek41"]["image_token_id"], b.image_token_id);

    let codec_dir = load_chat_codec(&b.gguf_path, Some(&b.tokenizer_dir)).expect("xolotl dir");
    assert_eq!(codec_dir.dialect(), ChatDialect::DeepSeekV41);

    let codec_gguf = load_chat_codec(&b.gguf_path, None).expect("embedded gguf");
    assert_eq!(codec_gguf.dialect(), ChatDialect::DeepSeekV41);

    let codec_joyai = load_chat_codec(&b.joyai_gguf_path, None).expect("joyai-llm pre");
    assert_eq!(codec_joyai.dialect(), ChatDialect::DeepSeekV41);

    let codec_sibling = load_chat_codec(&b.gguf_no_tok_path, None).expect("sibling tokenizer dir");
    assert_eq!(codec_sibling.dialect(), ChatDialect::DeepSeekV41);

    let cfg: ServeConfig = serde_json::from_value(json!({
        "default_model": "deepseek",
        "models": [{
            "id": "deepseek",
            "aliases": ["ds41"],
            "model": b.gguf_path.display().to_string(),
            "tokenizer": b.tokenizer_dir.display().to_string(),
            "exl3_experts": b.exl3_path.display().to_string(),
            "exl3_mirror": b.mirror_path.display().to_string(),
            "rank": b.rank_path.display().to_string(),
            "engram": [b.engram_dir.display().to_string()],
            "dspark": b.dspark_gguf_path.display().to_string(),
            "dspark_exl3": b.dspark_exl3_path.display().to_string(),
            "mmproj": b.mmproj_path.display().to_string(),
            "lora": b.lora_path.display().to_string(),
            "dense_requant": "q6_k",
            "route_bias": 0.05,
            "route_bias_file": 0.1
        }]
    }))
    .expect("parse ServeConfig");
    assert_eq!(cfg.models[0].engram.len(), 1);
    assert_eq!(cfg.models[0].dense_requant.as_deref(), Some("q6_k"));
    assert_eq!(cfg.models[0].route_bias, Some(0.05));
    assert_eq!(cfg.models[0].route_bias_file, Some(0.1));
    let reg = ModelRegistryService::from_config(&cfg, None).expect("registry from config");
    assert_eq!(reg.resolve_model_name("ds41").as_deref(), Some("deepseek"));

    let mut missing_policy = PolicyConfig::default_for(b.gguf_path.clone());
    missing_policy.ctx_size = 512;
    assert_eq!(resolved_kv_dtype_for_policy(&missing_policy), DType::NvFp4);
    assert_eq!(missing_policy.kv_dtype, DType::NvFp4);
    if CudaRuntime::new(0).is_ok() {
        let err = match CalderaEngine::load(missing_policy) {
            Ok(_) => panic!("expected InvalidConfig when exl3_experts missing"),
            Err(e) => e,
        };
        assert!(
            matches!(err, EngineError::Model(ModelError::InvalidConfig(_))),
            "expected InvalidConfig error, got {err}"
        );
    }
}

#[test]
fn deepseek_v4_engine_e2e_generation_oracle_lora_vision_and_standby() {
    if CudaRuntime::new(0).is_err() {
        return;
    }
    let b = build_synthetic_ds41_bundle("gpu_e2e");
    let sidecars = DeepSeekV4Sidecars {
        exl3_experts: Some(b.exl3_path.clone()),
        exl3_mirror: Some(b.mirror_path.clone()),
        rank: Some(b.rank_path.clone()),
        engram: vec![b.engram_dir.clone()],
        dspark: Some(b.dspark_gguf_path.clone()),
        dspark_exl3: Some(b.dspark_exl3_path.clone()),
        mmproj: Some(b.mmproj_path.clone()),
        dense_requant: None,
        route_bias: Some(0.0),
        route_bias_file: None,
    };

    let mut policy = PolicyConfig::default_for(b.gguf_path.clone());
    policy.ctx_size = 1024;
    policy.max_running = 2;
    policy.vram_headroom_mib = 0;
    policy.lora = Some(b.lora_path.clone());
    policy.deepseek_v4 = sidecars.clone();

    let mut dcfg = DaemonRuntimeConfig::from_policy(&policy);
    dcfg.spawn_nvml_watcher = false;
    dcfg.spawn_sleep_monitor = false;
    let daemon = DaemonRuntime::new(dcfg).expect("daemon runtime");
    let engine = Arc::new(
        CalderaEngine::load_with_daemon(policy.clone(), daemon).expect("load DeepSeekV4 engine"),
    );

    assert!(engine.is_deepseek_v4());
    assert!(engine.has_vision());
    assert_eq!(engine.vision_placeholder_token_id(), Some(b.image_token_id));
    assert!(engine.host_vmm_total_bytes() > 0);

    let prompt = vec![0u32, 4, 20, 21, 22, 23, 24, 25];
    let cpu_trace = capture_cpu_golden_trace_with_sidecars(
        &b.gguf_path,
        &prompt,
        None,
        Some(&b.lora_path),
        &sidecars,
    )
    .expect("CpuDeepSeekV4Ref trace");
    let gpu_trace = engine
        .capture_prefill_trace(&prompt)
        .expect("GPU prefill trace");
    assert_eq!(cpu_trace.layers.len(), gpu_trace.layers.len());
    for (cl, gl) in cpu_trace.layers.iter().zip(gpu_trace.layers.iter()) {
        let lc = cosine_similarity(&cl.hidden_state, &gl.hidden_state);
        assert!(
            lc >= 0.998,
            "layer {} hidden cosine {lc} < 0.998",
            cl.layer_idx
        );
    }
    let logit_cos = cosine_similarity(&cpu_trace.final_logits, &gpu_trace.final_logits);
    assert!(
        logit_cos >= 0.9995,
        "GPU vs CpuDeepSeekV4Ref logit cosine {logit_cos} < 0.9995"
    );
    assert_eq!(
        argmax_idx(&cpu_trace.final_logits),
        argmax_idx(&gpu_trace.final_logits)
    );

    let mut gen_with_lora = Vec::new();
    let run1 = engine
        .run_generation_unmasked(
            &prompt,
            6,
            SamplingParams::greedy(),
            RequestPriority::Interactive,
            false,
            |info| {
                gen_with_lora.push(info.token_id);
                Ok(true)
            },
        )
        .expect("run_generation_unmasked with LoRA + DSpark");
    assert_eq!(run1.generated_tokens.len(), 6);
    assert_eq!(run1.generated_tokens, gen_with_lora);

    let tel = engine.telemetry();
    assert!(tel.host_vmm_total_mib > 0 || engine.host_vmm_total_bytes() > 0);
    let snap = engine.ui_snapshot();
    assert_eq!(snap.kv_dtype, DType::NvFp4);

    engine.swap_lora(None, 1.0).expect("clear LoRA");
    let trace_no_lora = engine
        .capture_prefill_trace(&prompt)
        .expect("trace without LoRA");
    let diff_lora: f32 = gpu_trace
        .final_logits
        .iter()
        .zip(trace_no_lora.final_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        diff_lora > 1.0e-4,
        "expected LoRA swap to alter logits, max_diff={diff_lora}"
    );
    engine
        .swap_lora(Some(&b.lora_path), 1.0)
        .expect("reload LoRA");
    let trace_reloaded = engine
        .capture_prefill_trace(&prompt)
        .expect("trace reloaded LoRA");
    assert!(cosine_similarity(&gpu_trace.final_logits, &trace_reloaded.final_logits) >= 0.99999);

    let codec = load_chat_codec(&b.gguf_path, Some(&b.tokenizer_dir)).expect("load codec");
    let svc = EngineService::new(Arc::clone(&engine), codec, LoopBreakerMode::Observe);
    let png = build_synthetic_png(84, 84);
    let img = ImageAttachment {
        media_type: "image/png".to_string(),
        bytes: png,
    };
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("tokio rt");
    let req = GenerationRequest {
        model: "deepseek".to_string(),
        messages: vec![ChatMessage::user_with_images("hi", vec![img.clone()])],
        images: vec![img],
        tools: Vec::new(),
        prompt_tools: Vec::new(),
        tool_choice: ToolChoice::Auto,
        keep_tool_prefix: false,
        max_tokens: Some(4),
        temperature: Some(0.0),
        top_p: Some(1.0),
        min_p: None,
        top_k: None,
        seed: Some(1),
        presence_penalty: None,
        frequency_penalty: None,
        repetition_penalty: None,
        stop_sequences: Vec::new(),
        enable_thinking: true,
        reasoning_effort: Some("50".to_string()),
        json_schema: None,
        stream: false,
        cancel: Arc::new(AtomicBool::new(false)),
        request_id: "ds41-vis-1".to_string(),
    };
    let (saw_done, prompt_toks) = rt.block_on(async move {
        let mut rx = svc.generate(req).expect("vision generate");
        let mut done = false;
        let mut ptoks = 0u32;
        while let Some(ev) = rx.recv().await {
            match ev {
                GenerationEvent::PromptUsage { prompt_tokens, .. } => ptoks = prompt_tokens,
                GenerationEvent::Done(_) => done = true,
                GenerationEvent::Abort { reason, .. } => {
                    panic!("unexpected abort on DS4.1 vision generate: {reason:?}");
                }
                _ => {}
            }
        }
        (done, ptoks)
    });
    assert!(saw_done, "expected Done event on DS4.1 vision request");
    assert!(
        prompt_toks > 10,
        "expected expanded vision placeholder tokens in prompt_toks={prompt_toks}"
    );

    let freed = engine.demote_to_warm_ram().expect("demote_to_warm_ram");
    assert!(freed > 0);
    assert!(engine.is_demoted());
    let restored = engine
        .promote_from_warm_ram()
        .expect("promote_from_warm_ram");
    assert!(restored > 0);
    assert!(!engine.is_demoted());

    let run_after_promote = engine
        .run_generation_unmasked(
            &prompt,
            6,
            SamplingParams::greedy(),
            RequestPriority::Interactive,
            false,
            |_| Ok(true),
        )
        .expect("run after promote");
    assert_eq!(run_after_promote.generated_tokens, gen_with_lora);
}

#[test]
fn deepseek_v4_e2e_b2_concurrent_cancel_and_sigterm_park_reload() {
    if CudaRuntime::new(0).is_err() {
        return;
    }
    let b = build_synthetic_ds41_bundle("e2e_b2_park");
    let park_dir = TempDir::new("ds41_park");
    let sidecars = DeepSeekV4Sidecars {
        exl3_experts: Some(b.exl3_path.clone()),
        exl3_mirror: Some(b.mirror_path.clone()),
        rank: Some(b.rank_path.clone()),
        engram: vec![b.engram_dir.clone()],
        dspark: Some(b.dspark_gguf_path.clone()),
        dspark_exl3: Some(b.dspark_exl3_path.clone()),
        mmproj: None,
        dense_requant: None,
        route_bias: Some(0.0),
        route_bias_file: None,
    };

    let mut policy = PolicyConfig::default_for(b.gguf_path.clone());
    policy.ctx_size = 1024;
    policy.max_running = 2;
    policy.allow_bg_batch_2 = true;
    policy.vram_headroom_mib = 0;
    policy.park_dir = Some(park_dir.path.clone());
    policy.deepseek_v4 = sidecars;

    let prompt_a: Vec<u32> = (0..24).map(|i| ((i * 3 + 20) % 58) as u32).collect();
    let prompt_b: Vec<u32> = (0..32).map(|i| ((i * 5 + 21) % 58) as u32).collect();
    let park_prompt: Vec<u32> = (0..300).map(|i| ((i * 7 + 19) % 58) as u32).collect();

    let (solo_a, solo_b) = {
        let mut dcfg = DaemonRuntimeConfig::from_policy(&policy);
        dcfg.spawn_nvml_watcher = false;
        dcfg.spawn_sleep_monitor = false;
        let daemon = DaemonRuntime::new(dcfg).expect("daemon 1");
        let engine = Arc::new(
            CalderaEngine::load_with_daemon(policy.clone(), daemon).expect("load engine 1"),
        );

        let ra = engine
            .run_generation_unmasked(
                &prompt_a,
                16,
                SamplingParams::greedy(),
                RequestPriority::Interactive,
                false,
                |_| Ok(true),
            )
            .expect("solo A");
        let rb = engine
            .run_generation_unmasked(
                &prompt_b,
                16,
                SamplingParams::greedy(),
                RequestPriority::Interactive,
                false,
                |_| Ok(true),
            )
            .expect("solo B");

        let e_a = Arc::clone(&engine);
        let e_b = Arc::clone(&engine);
        let pa = prompt_a.clone();
        let pb = prompt_b.clone();
        let sync_bar_a = Arc::new(std::sync::Barrier::new(2));
        let sync_bar_b = Arc::clone(&sync_bar_a);
        let ha = std::thread::spawn(move || {
            let mut waited = false;
            e_a.run_generation_controlled(
                &pa,
                &[],
                16,
                SamplingParams::greedy(),
                RequestPriority::Interactive,
                false,
                &[],
                true,
                None,
                None,
                || false,
                |_| Ok(()),
                move |info| {
                    if !waited && info.step == 0 {
                        waited = true;
                        sync_bar_a.wait();
                    }
                    Ok(TokenStepDecision::Continue)
                },
            )
            .expect("concurrent A")
        });
        let hb = std::thread::spawn(move || {
            let mut waited = false;
            e_b.run_generation_controlled(
                &pb,
                &[],
                16,
                SamplingParams::greedy(),
                RequestPriority::Interactive,
                false,
                &[],
                true,
                None,
                None,
                || false,
                |_| Ok(()),
                move |info| {
                    if !waited && info.step == 0 {
                        waited = true;
                        sync_bar_b.wait();
                    }
                    Ok(TokenStepDecision::Continue)
                },
            )
            .expect("concurrent B")
        });
        let ca = ha.join().expect("join A");
        let cb = hb.join().expect("join B");
        assert_eq!(ca.generated_tokens, ra.generated_tokens);
        assert_eq!(cb.generated_tokens, rb.generated_tokens);
        assert!(
            ca.batch_size >= 2 || cb.batch_size >= 2,
            "expected concurrent B=2 batching, got batch sizes ({}, {})",
            ca.batch_size,
            cb.batch_size
        );

        let cancel_flag = Arc::new(AtomicBool::new(true));
        let cancelled = engine
            .run_generation_controlled(
                &park_prompt,
                &[],
                16,
                SamplingParams::greedy(),
                RequestPriority::Interactive,
                false,
                &[],
                true,
                Some(cancel_flag),
                None,
                || false,
                |_| Ok(()),
                |_| Ok(TokenStepDecision::Continue),
            )
            .expect("cancelled run returns Ok");
        assert!(cancelled.generated_tokens.is_empty());
        assert_eq!(engine.telemetry().active_requests, 0);

        let r_park = engine
            .run_generation_unmasked(
                &park_prompt,
                8,
                SamplingParams::greedy(),
                RequestPriority::Interactive,
                false,
                |_| Ok(true),
            )
            .expect("park prompt run before drop");
        assert_eq!(r_park.generated_tokens.len(), 8);

        (ra.generated_tokens, rb.generated_tokens)
    };

    assert_eq!(solo_a.len(), 16);
    assert_eq!(solo_b.len(), 16);

    let mut dcfg2 = DaemonRuntimeConfig::from_policy(&policy);
    dcfg2.spawn_nvml_watcher = false;
    dcfg2.spawn_sleep_monitor = false;
    let daemon2 = DaemonRuntime::new(dcfg2).expect("daemon 2");
    let engine2 = CalderaEngine::load_with_daemon(policy, daemon2).expect("reload engine 2");
    let r_reload = engine2
        .run_generation_unmasked(
            &park_prompt,
            8,
            SamplingParams::greedy(),
            RequestPriority::Interactive,
            false,
            |_| Ok(true),
        )
        .expect("reload run from parked prefix");
    assert!(
        r_reload.cached_tokens >= 256,
        "expected reload cached_tokens >= 256 from V3 disk park, got {}",
        r_reload.cached_tokens
    );
}
