#![forbid(unsafe_code)]

use caldera_cli::{AuxModelsHost, ModelRegistryService, ServeConfig};
use caldera_core::{BackendMode, DaemonRuntime, DaemonRuntimeConfig};
use caldera_cpu::{f16_to_f32, f32_to_bf16, f32_to_f16};
use serde_json::{Value, json};
use std::fs;
use std::net::{SocketAddr, TcpListener as StdTcpListener};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "caldera_{prefix}_{}_{nanos}_{seq}",
            std::process::id()
        ));
        fs::create_dir_all(&path).unwrap();
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

struct ChildKillGuard {
    child: Option<Child>,
}

impl Drop for ChildKillGuard {
    fn drop(&mut self) {
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

fn next_f32(seed: &mut u64, scale: f32) -> f32 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let u = ((*seed >> 32) as u32 as f32) / (u32::MAX as f32);
    (u * 2.0 - 1.0) * scale
}

fn gen_matrix_f32(seed: &mut u64, rows: usize, cols: usize, scale: f32) -> Vec<f32> {
    (0..rows * cols).map(|_| next_f32(seed, scale)).collect()
}

fn gen_norm_f32(seed: &mut u64, len: usize) -> Vec<f32> {
    (0..len).map(|_| 1.0 + next_f32(seed, 0.1)).collect()
}

fn encode_bf16(src: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() * 2);
    for &v in src {
        out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
    }
    out
}

fn encode_f32(src: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() * 4);
    for &v in src {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn encode_q8_0(src: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    assert!(cols.is_multiple_of(32));
    let nb = cols / 32;
    let mut out = Vec::with_capacity(rows * nb * 34);
    for r in 0..rows {
        let row = &src[r * cols..(r + 1) * cols];
        for b in 0..nb {
            let blk = &row[b * 32..(b + 1) * 32];
            let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let d = amax / 127.0;
            let d_bits = f32_to_f16(d);
            let d_real = f16_to_f32(d_bits);
            let id = if d_real != 0.0 { 1.0 / d_real } else { 0.0 };
            out.extend_from_slice(&d_bits.to_le_bytes());
            for &v in blk {
                let q = (v * id).round().clamp(-127.0, 127.0) as i8;
                out.push(q as u8);
            }
        }
    }
    out
}

fn gpt2_byte_vocab() -> Vec<String> {
    let mut bs: Vec<u8> = (b'!'..=b'~')
        .chain(0xa1u8..=0xacu8)
        .chain(0xaeu8..=0xffu8)
        .collect();
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut table = vec![String::new(); 256];
    for (b, c) in bs.into_iter().zip(cs) {
        table[b as usize] = char::from_u32(c).unwrap().to_string();
    }
    table
}

fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn push_kv_str(buf: &mut Vec<u8>, key: &str, val: &str) {
    push_gguf_str(buf, key);
    buf.extend_from_slice(&8u32.to_le_bytes());
    push_gguf_str(buf, val);
}

fn push_kv_u32(buf: &mut Vec<u8>, key: &str, val: u32) {
    push_gguf_str(buf, key);
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&val.to_le_bytes());
}

fn push_kv_f32(buf: &mut Vec<u8>, key: &str, val: f32) {
    push_gguf_str(buf, key);
    buf.extend_from_slice(&6u32.to_le_bytes());
    buf.extend_from_slice(&val.to_le_bytes());
}

fn push_kv_bool(buf: &mut Vec<u8>, key: &str, val: bool) {
    push_gguf_str(buf, key);
    buf.extend_from_slice(&7u32.to_le_bytes());
    buf.push(u8::from(val));
}

fn push_kv_str_arr(buf: &mut Vec<u8>, key: &str, vals: &[String]) {
    push_gguf_str(buf, key);
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());
    buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for s in vals {
        push_gguf_str(buf, s);
    }
}

fn push_kv_i32_arr(buf: &mut Vec<u8>, key: &str, vals: &[i32]) {
    push_gguf_str(buf, key);
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&5u32.to_le_bytes());
    buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for &v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
}

fn write_gguf_file(
    path: &Path,
    kv_count: u64,
    kv_buf: &[u8],
    tensors: &[(String, Vec<u64>, u32, Vec<u8>)],
) {
    let align = 32u64;
    let mut data_buf = Vec::new();
    let mut tensor_hdr = Vec::new();
    for (name, dims, tt, payload) in tensors {
        let pad = (align - (data_buf.len() as u64 % align)) % align;
        data_buf.resize(data_buf.len() + pad as usize, 0);
        let rel_off = data_buf.len() as u64;
        data_buf.extend_from_slice(payload);

        push_gguf_str(&mut tensor_hdr, name);
        tensor_hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            tensor_hdr.extend_from_slice(&d.to_le_bytes());
        }
        tensor_hdr.extend_from_slice(&tt.to_le_bytes());
        tensor_hdr.extend_from_slice(&rel_off.to_le_bytes());
    }

    let mut file_buf = Vec::new();
    file_buf.extend_from_slice(b"GGUF");
    file_buf.extend_from_slice(&3u32.to_le_bytes());
    file_buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    file_buf.extend_from_slice(&kv_count.to_le_bytes());
    file_buf.extend_from_slice(kv_buf);
    file_buf.extend_from_slice(&tensor_hdr);
    let pad = (align - (file_buf.len() as u64 % align)) % align;
    file_buf.resize(file_buf.len() + pad as usize, 0);
    file_buf.extend_from_slice(&data_buf);
    fs::write(path, file_buf).unwrap();
}

fn write_synthetic_dense_gguf(path: &Path) {
    let vocab_size = 320usize;
    let hidden = 128usize;
    let inter = 256usize;
    let num_layers = 2usize;
    let q_heads = 4usize;
    let kv_heads = 2usize;
    let head_dim = 32usize;
    let qd = q_heads * head_dim;
    let kvd = kv_heads * head_dim;

    let mut vocab = gpt2_byte_vocab();
    let mut token_types = vec![1i32; 256];
    let specials = [
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<tool_call>",
        "</tool_call>",
        "<think>",
        "</think>",
    ];
    let im_end_id = (vocab.len() + 1) as u32;
    for sp in specials {
        vocab.push(sp.to_string());
        token_types.push(3);
    }
    let merges = vec![
        "h e".to_string(),
        "l l".to_string(),
        "he ll".to_string(),
        "hell o".to_string(),
    ];
    for extra in ["he", "ll", "hell", "hello", "STOP", "DONE", "yes", "no"] {
        vocab.push(extra.to_string());
        token_types.push(1);
    }
    while vocab.len() < vocab_size {
        vocab.push(format!("tok_{}", vocab.len()));
        token_types.push(1);
    }

    let chat_template = "{% for message in messages %}<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
    let mut kv_buf = Vec::new();
    let mut kv_count = 0u64;
    push_kv_str(&mut kv_buf, "general.architecture", "qwen3");
    kv_count += 1;
    push_kv_str(&mut kv_buf, "general.name", "synth-cpu-qwen3");
    kv_count += 1;
    push_kv_u32(&mut kv_buf, "qwen3.block_count", num_layers as u32);
    kv_count += 1;
    push_kv_u32(&mut kv_buf, "qwen3.embedding_length", hidden as u32);
    kv_count += 1;
    push_kv_u32(&mut kv_buf, "qwen3.feed_forward_length", inter as u32);
    kv_count += 1;
    push_kv_u32(&mut kv_buf, "qwen3.attention.head_count", q_heads as u32);
    kv_count += 1;
    push_kv_u32(
        &mut kv_buf,
        "qwen3.attention.head_count_kv",
        kv_heads as u32,
    );
    kv_count += 1;
    push_kv_u32(&mut kv_buf, "qwen3.attention.key_length", head_dim as u32);
    kv_count += 1;
    push_kv_u32(&mut kv_buf, "qwen3.context_length", 1024);
    kv_count += 1;
    push_kv_f32(&mut kv_buf, "qwen3.attention.layer_norm_rms_epsilon", 1e-6);
    kv_count += 1;
    push_kv_f32(&mut kv_buf, "qwen3.rope.freq_base", 1_000_000.0);
    kv_count += 1;
    push_kv_str(&mut kv_buf, "tokenizer.ggml.model", "gpt2");
    kv_count += 1;
    push_kv_str(&mut kv_buf, "tokenizer.ggml.pre", "qwen2");
    kv_count += 1;
    push_kv_str_arr(&mut kv_buf, "tokenizer.ggml.tokens", &vocab);
    kv_count += 1;
    push_kv_i32_arr(&mut kv_buf, "tokenizer.ggml.token_type", &token_types);
    kv_count += 1;
    push_kv_str_arr(&mut kv_buf, "tokenizer.ggml.merges", &merges);
    kv_count += 1;
    push_kv_u32(&mut kv_buf, "tokenizer.ggml.eos_token_id", im_end_id);
    kv_count += 1;
    push_kv_bool(&mut kv_buf, "tokenizer.ggml.add_bos_token", false);
    kv_count += 1;
    push_kv_str(&mut kv_buf, "tokenizer.chat_template", chat_template);
    kv_count += 1;

    let mut seed = 0x1357_2468_abcd_ef01u64;
    let inv_h = 0.35 / (hidden as f32).sqrt();
    let inv_qd = 0.35 / (qd as f32).sqrt();
    let inv_i = 0.35 / (inter as f32).sqrt();

    let mut tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
    let emb = gen_matrix_f32(&mut seed, vocab_size, hidden, 0.25);
    tensors.push((
        "token_embd.weight".to_string(),
        vec![hidden as u64, vocab_size as u64],
        8,
        encode_q8_0(&emb, vocab_size, hidden),
    ));
    let out_norm = gen_norm_f32(&mut seed, hidden);
    tensors.push((
        "output_norm.weight".to_string(),
        vec![hidden as u64],
        0,
        encode_f32(&out_norm),
    ));
    let lm_head = gen_matrix_f32(&mut seed, vocab_size, hidden, inv_h);
    tensors.push((
        "output.weight".to_string(),
        vec![hidden as u64, vocab_size as u64],
        8,
        encode_q8_0(&lm_head, vocab_size, hidden),
    ));

    for l in 0..num_layers {
        let lp = format!("blk.{l}");
        let an = gen_norm_f32(&mut seed, hidden);
        let fn_w = gen_norm_f32(&mut seed, hidden);
        let qn = gen_norm_f32(&mut seed, head_dim);
        let kn = gen_norm_f32(&mut seed, head_dim);
        tensors.push((
            format!("{lp}.attn_norm.weight"),
            vec![hidden as u64],
            0,
            encode_f32(&an),
        ));
        tensors.push((
            format!("{lp}.ffn_norm.weight"),
            vec![hidden as u64],
            0,
            encode_f32(&fn_w),
        ));
        tensors.push((
            format!("{lp}.attn_q_norm.weight"),
            vec![head_dim as u64],
            0,
            encode_f32(&qn),
        ));
        tensors.push((
            format!("{lp}.attn_k_norm.weight"),
            vec![head_dim as u64],
            0,
            encode_f32(&kn),
        ));
        for (name, rows, cols, sc) in [
            ("attn_q.weight", qd, hidden, inv_h),
            ("attn_k.weight", kvd, hidden, inv_h),
            ("attn_v.weight", kvd, hidden, inv_h),
            ("attn_output.weight", hidden, qd, inv_qd),
            ("ffn_gate.weight", inter, hidden, inv_h),
            ("ffn_up.weight", inter, hidden, inv_h),
            ("ffn_down.weight", hidden, inter, inv_i),
        ] {
            let m = gen_matrix_f32(&mut seed, rows, cols, sc);
            tensors.push((
                format!("{lp}.{name}"),
                vec![cols as u64, rows as u64],
                8,
                encode_q8_0(&m, rows, cols),
            ));
        }
    }

    write_gguf_file(path, kv_count, &kv_buf, &tensors);
}

fn write_synthetic_aux_gguf(path: &Path, model_name: &str, with_cls_head: bool, seed_init: u64) {
    let hidden = 128usize;
    let inter = 256usize;
    let num_layers = 2usize;
    let q_heads = 4usize;
    let kv_heads = 2usize;
    let head_dim = 32usize;
    let qd = q_heads * head_dim;
    let kvd = kv_heads * head_dim;

    let mut vocab = gpt2_byte_vocab();
    let mut token_types = vec![1i32; 256];
    let eos_id = vocab.len() as u32;
    vocab.push("<|endoftext|>".to_string());
    token_types.push(3);
    vocab.push("<|im_start|>".to_string());
    token_types.push(3);
    vocab.push("<|im_end|>".to_string());
    token_types.push(3);
    for w in ["yes", "no", "rust", "nix", "flake", "cake"] {
        vocab.push(w.to_string());
        token_types.push(1);
    }
    let vocab_size = vocab.len();
    let merges = vec!["y e".to_string(), "n o".to_string()];

    let mut kv_buf = Vec::new();
    let mut kv_count = 0u64;
    push_kv_str(&mut kv_buf, "general.architecture", "qwen3");
    kv_count += 1;
    push_kv_str(&mut kv_buf, "general.name", model_name);
    kv_count += 1;
    push_kv_u32(&mut kv_buf, "qwen3.block_count", num_layers as u32);
    kv_count += 1;
    push_kv_u32(&mut kv_buf, "qwen3.embedding_length", hidden as u32);
    kv_count += 1;
    push_kv_u32(&mut kv_buf, "qwen3.feed_forward_length", inter as u32);
    kv_count += 1;
    push_kv_u32(&mut kv_buf, "qwen3.attention.head_count", q_heads as u32);
    kv_count += 1;
    push_kv_u32(
        &mut kv_buf,
        "qwen3.attention.head_count_kv",
        kv_heads as u32,
    );
    kv_count += 1;
    push_kv_u32(&mut kv_buf, "qwen3.attention.key_length", head_dim as u32);
    kv_count += 1;
    push_kv_u32(&mut kv_buf, "qwen3.context_length", 256);
    kv_count += 1;
    push_kv_f32(&mut kv_buf, "qwen3.attention.layer_norm_rms_epsilon", 1e-6);
    kv_count += 1;
    push_kv_f32(&mut kv_buf, "qwen3.rope.freq_base", 1_000_000.0);
    kv_count += 1;
    push_kv_str(&mut kv_buf, "tokenizer.ggml.model", "gpt2");
    kv_count += 1;
    push_kv_str(&mut kv_buf, "tokenizer.ggml.pre", "qwen2");
    kv_count += 1;
    push_kv_str_arr(&mut kv_buf, "tokenizer.ggml.tokens", &vocab);
    kv_count += 1;
    push_kv_i32_arr(&mut kv_buf, "tokenizer.ggml.token_type", &token_types);
    kv_count += 1;
    push_kv_str_arr(&mut kv_buf, "tokenizer.ggml.merges", &merges);
    kv_count += 1;
    push_kv_u32(&mut kv_buf, "tokenizer.ggml.eos_token_id", eos_id);
    kv_count += 1;
    push_kv_bool(&mut kv_buf, "tokenizer.ggml.add_bos_token", false);
    kv_count += 1;
    push_kv_bool(&mut kv_buf, "tokenizer.ggml.add_eos_token", false);
    kv_count += 1;
    if with_cls_head {
        push_kv_str(
            &mut kv_buf,
            "tokenizer.chat_template.rerank",
            "<|im_start|>user\n<Query>: {query}\n<Document>: {document}<|im_end|>\n",
        );
        kv_count += 1;
    }

    let mut seed = seed_init;
    let inv_h = 0.35 / (hidden as f32).sqrt();
    let inv_qd = 0.35 / (qd as f32).sqrt();
    let inv_i = 0.35 / (inter as f32).sqrt();

    let mut tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
    let emb = gen_matrix_f32(&mut seed, vocab_size, hidden, 0.25);
    tensors.push((
        "token_embd.weight".to_string(),
        vec![hidden as u64, vocab_size as u64],
        30,
        encode_bf16(&emb),
    ));
    let out_norm = gen_norm_f32(&mut seed, hidden);
    tensors.push((
        "output_norm.weight".to_string(),
        vec![hidden as u64],
        0,
        encode_f32(&out_norm),
    ));
    if with_cls_head {
        let cls = gen_matrix_f32(&mut seed, 2, hidden, 0.2);
        tensors.push((
            "cls.output.weight".to_string(),
            vec![hidden as u64, 2],
            30,
            encode_bf16(&cls),
        ));
    }
    for l in 0..num_layers {
        let lp = format!("blk.{l}");
        tensors.push((
            format!("{lp}.attn_norm.weight"),
            vec![hidden as u64],
            0,
            encode_f32(&gen_norm_f32(&mut seed, hidden)),
        ));
        tensors.push((
            format!("{lp}.ffn_norm.weight"),
            vec![hidden as u64],
            0,
            encode_f32(&gen_norm_f32(&mut seed, hidden)),
        ));
        tensors.push((
            format!("{lp}.attn_q_norm.weight"),
            vec![head_dim as u64],
            0,
            encode_f32(&gen_norm_f32(&mut seed, head_dim)),
        ));
        tensors.push((
            format!("{lp}.attn_k_norm.weight"),
            vec![head_dim as u64],
            0,
            encode_f32(&gen_norm_f32(&mut seed, head_dim)),
        ));
        for (name, rows, cols, sc) in [
            ("attn_q.weight", qd, hidden, inv_h),
            ("attn_k.weight", kvd, hidden, inv_h),
            ("attn_v.weight", kvd, hidden, inv_h),
            ("attn_output.weight", hidden, qd, inv_qd),
            ("ffn_gate.weight", inter, hidden, inv_h),
            ("ffn_up.weight", inter, hidden, inv_h),
            ("ffn_down.weight", hidden, inter, inv_i),
        ] {
            let m = gen_matrix_f32(&mut seed, rows, cols, sc);
            tensors.push((
                format!("{lp}.{name}"),
                vec![cols as u64, rows as u64],
                30,
                encode_bf16(&m),
            ));
        }
    }

    write_gguf_file(path, kv_count, &kv_buf, &tensors);
}

fn decode_chunked_body(raw: &str) -> String {
    let mut out = String::new();
    let mut rest = raw;
    while let Some((size_line, after)) = rest.split_once("\r\n") {
        let hex = size_line.split(';').next().unwrap_or("").trim();
        let Ok(n) = usize::from_str_radix(hex, 16) else {
            return raw.to_string();
        };
        if n == 0 {
            break;
        }
        if after.len() < n {
            out.push_str(after);
            break;
        }
        out.push_str(&after[..n]);
        rest = after[n..].strip_prefix("\r\n").unwrap_or(&after[n..]);
    }
    out
}

async fn http_raw(
    addr: SocketAddr,
    method: &str,
    path: &str,
    extra_headers: &[(&str, &str)],
    body: Option<&str>,
) -> (u16, String) {
    let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
    let payload = body.unwrap_or("");
    let mut req = format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n");
    for (k, v) in extra_headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    if body.is_some() {
        req.push_str(&format!(
            "Content-Type: application/json\r\nContent-Length: {}\r\n",
            payload.len()
        ));
    }
    req.push_str("Connection: close\r\n\r\n");
    req.push_str(payload);
    stream.write_all(req.as_bytes()).await.unwrap();
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await.unwrap();
    let text = String::from_utf8_lossy(&raw).into_owned();
    let (head, body_part) = text.split_once("\r\n\r\n").unwrap();
    let status: u16 = head
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    let is_chunked = head.lines().any(|l| {
        l.to_ascii_lowercase()
            .contains("transfer-encoding: chunked")
    });
    let decoded = if is_chunked {
        decode_chunked_body(body_part)
    } else {
        body_part.to_string()
    };
    (status, decoded)
}

async fn http_json(addr: SocketAddr, method: &str, path: &str, body: Option<&str>) -> (u16, Value) {
    let (st, text) = http_raw(addr, method, path, &[], body).await;
    let val = serde_json::from_str(&text).unwrap_or_else(|e| {
        panic!("failed to parse JSON for {method} {path} (status={st}): {e}\nraw={text}")
    });
    (st, val)
}

fn parse_openai_sse(raw: &str) -> (String, Value, bool) {
    let mut content = String::new();
    let mut usage = json!({});
    let mut saw_done = false;
    for line in raw.lines() {
        let line = line.trim();
        let Some(data) = line.strip_prefix("data:") else {
            continue;
        };
        let data = data.trim();
        if data == "[DONE]" {
            saw_done = true;
            break;
        }
        if let Ok(obj) = serde_json::from_str::<Value>(data) {
            if let Some(u) = obj.get("usage")
                && u.is_object()
            {
                usage = u.clone();
            }
            if let Some(t) = obj
                .get("choices")
                .and_then(|c| c.get(0))
                .and_then(|c0| c0.get("delta"))
                .and_then(|delta| delta.get("content"))
                .and_then(|v| v.as_str())
            {
                content.push_str(t);
            }
        }
    }
    (content, usage, saw_done)
}

#[tokio::test]
async fn cpu_backend_engine_and_http_server_e2e() {
    let tmp = TempDir::new("cpu_e2e_server");
    let llm_path = tmp.path.join("synth_cpu_qwen3.gguf");
    let emb_path = tmp.path.join("synth_cpu_embed.gguf");
    let rr_path = tmp.path.join("synth_cpu_rerank.gguf");
    write_synthetic_dense_gguf(&llm_path);
    write_synthetic_aux_gguf(&emb_path, "synth-cpu-embed", false, 0x1111_2222);
    write_synthetic_aux_gguf(&rr_path, "synth-cpu-rerank", true, 0x3333_4444);

    let cfg_val = json!({
        "backend": "cpu",
        "default_model": "synth-cpu",
        "preload": ["synth-cpu"],
        "embed_model": emb_path,
        "rerank_model": rr_path,
        "models": [
            {
                "id": "synth-cpu",
                "aliases": ["cpu-alias"],
                "model": llm_path,
                "ctx_size": 512
            }
        ]
    });
    let serve_cfg: ServeConfig = serde_json::from_value(cfg_val).unwrap();
    assert_eq!(serve_cfg.backend, BackendMode::Cpu);

    let dcfg = DaemonRuntimeConfig {
        spawn_sleep_monitor: false,
        ..ModelRegistryService::daemon_config_for(&serve_cfg)
    };
    let daemon = DaemonRuntime::new(dcfg).unwrap();
    assert!(daemon.is_cpu_only());
    assert!(!daemon.device().is_context_retained());

    let aux = Arc::new(
        AuxModelsHost::load_with_daemon(Arc::clone(&daemon), Some(&emb_path), Some(&rr_path))
            .unwrap(),
    );
    let registry = Arc::new(
        ModelRegistryService::from_config_with_daemon(
            &serve_cfg,
            Some(Arc::clone(&daemon)),
            Some(aux),
        )
        .unwrap(),
    );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let _ = caldera_server::serve_listener(listener, registry).await;
    });

    let (st, health) = http_json(addr, "GET", "/health", None).await;
    assert_eq!(st, 200);
    assert_eq!(health["loaded"], true);

    let (st, models) = http_json(addr, "GET", "/v1/models", None).await;
    assert_eq!(st, 200);
    let model_ids: Vec<&str> = models["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap())
        .collect();
    assert!(model_ids.contains(&"synth-cpu"));
    assert!(model_ids.contains(&"synth-cpu-embed"));
    assert!(model_ids.contains(&"synth-cpu-rerank"));

    let (st, tel) = http_json(addr, "GET", "/v1/control/telemetry", None).await;
    assert_eq!(st, 200);
    assert_eq!(tel["vram_used_mib"], 0);
    assert_eq!(tel["vram_free_mib"], 0);
    assert_eq!(tel["active_requests"], 0);
    assert_eq!(tel["models"][0]["id"], "synth-cpu");
    assert_eq!(tel["models"][0]["vram_mib"], 0);

    let req_greedy = json!({
        "model": "cpu-alias",
        "messages": [{"role": "user", "content": "hello world this is a deterministic CPU test prompt"}],
        "max_tokens": 10,
        "temperature": 0.0,
        "stream": true,
        "stream_options": {"include_usage": true}
    })
    .to_string();
    let (st, sse1) = http_raw(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Accept", "text/event-stream")],
        Some(&req_greedy),
    )
    .await;
    assert_eq!(st, 200);
    let (_txt1, usage1, done1) = parse_openai_sse(&sse1);
    assert!(done1, "missing [DONE] in OpenAI SSE: {sse1}");
    assert!(usage1["prompt_tokens"].as_u64().unwrap_or(0) > 0);
    assert!(usage1["completion_tokens"].as_u64().unwrap_or(0) > 0);

    let req_prefix = json!({
        "model": "synth-cpu",
        "messages": [
            {"role": "user", "content": "hello world this is a deterministic CPU test prompt"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "follow up"}
        ],
        "max_tokens": 6,
        "temperature": 0.7,
        "top_p": 0.95,
        "seed": 42,
        "stream": true,
        "stream_options": {"include_usage": true}
    })
    .to_string();
    let (st, sse2) = http_raw(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Accept", "text/event-stream")],
        Some(&req_prefix),
    )
    .await;
    assert_eq!(st, 200);
    let (_txt2, usage2, done2) = parse_openai_sse(&sse2);
    assert!(done2);
    let cached = usage2["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap_or(0);
    assert!(
        cached > 0,
        "expected CPU prefix cache hit > 0, usage={usage2}"
    );

    let req_schema = json!({
        "model": "synth-cpu",
        "messages": [{"role": "user", "content": "return json"}],
        "max_tokens": 48,
        "temperature": 0.0,
        "frequency_penalty": 2.0,
        "stream": false,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "ok_flag",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {"ok": {"type": "boolean"}},
                    "required": ["ok"],
                    "additionalProperties": false
                }
            }
        }
    })
    .to_string();
    let (st, schema_resp) =
        http_json(addr, "POST", "/v1/chat/completions", Some(&req_schema)).await;
    assert_eq!(st, 200);
    let schema_text = schema_resp["choices"][0]["message"]["content"]
        .as_str()
        .unwrap();
    let parsed_schema: Value = serde_json::from_str(schema_text).unwrap_or_else(|e| {
        panic!("json_schema grammar failed to produce valid JSON ({e}): {schema_text}")
    });
    assert!(parsed_schema["ok"].is_boolean());

    let req_tool = json!({
        "model": "synth-cpu",
        "messages": [{"role": "user", "content": "call ping"}],
        "max_tokens": 32,
        "temperature": 0.0,
        "stream": false,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "ping",
                    "description": "Ping host",
                    "parameters": {
                        "type": "object",
                        "properties": {"x": {"type": "integer"}},
                        "required": ["x"]
                    }
                }
            }
        ],
        "tool_choice": "required"
    })
    .to_string();
    let (st, tool_resp) = http_json(addr, "POST", "/v1/chat/completions", Some(&req_tool)).await;
    assert_eq!(st, 200);
    assert!(tool_resp["choices"][0].is_object());

    let req_stop = json!({
        "model": "synth-cpu",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 12,
        "temperature": 0.0,
        "stop": ["STOP"],
        "stream": false
    })
    .to_string();
    let (st, stop_resp) = http_json(addr, "POST", "/v1/chat/completions", Some(&req_stop)).await;
    assert_eq!(st, 200);
    let stop_content = stop_resp["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("");
    assert!(!stop_content.contains("STOP"));

    let req_anth = json!({
        "model": "synth-cpu",
        "max_tokens": 8,
        "temperature": 0.0,
        "stream": true,
        "messages": [{"role": "user", "content": "hello anthropic"}]
    })
    .to_string();
    let (st, anth_sse) = http_raw(
        addr,
        "POST",
        "/v1/messages",
        &[
            ("Accept", "text/event-stream"),
            ("anthropic-version", "2023-06-01"),
        ],
        Some(&req_anth),
    )
    .await;
    assert_eq!(st, 200);
    assert!(anth_sse.contains("event: message_start"));
    assert!(anth_sse.contains("event: message_stop"));

    {
        let mut raw_sock = tokio::net::TcpStream::connect(addr).await.unwrap();
        let long_body = json!({
            "model": "synth-cpu",
            "messages": [{"role": "user", "content": "hello ".repeat(64)}],
            "max_tokens": 128,
            "temperature": 0.0,
            "stream": true
        })
        .to_string();
        let req_str = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{long_body}",
            long_body.len()
        );
        raw_sock.write_all(req_str.as_bytes()).await.unwrap();
        tokio::time::sleep(Duration::from_millis(25)).await;
        drop(raw_sock);
    }
    let cancel_deadline = Instant::now() + Duration::from_secs(3);
    let mut cleared = false;
    while Instant::now() < cancel_deadline {
        let (st_c, tel_c) = http_json(addr, "GET", "/v1/control/telemetry", None).await;
        if st_c == 200 && tel_c["active_requests"].as_u64() == Some(0) {
            cleared = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(30)).await;
    }
    assert!(
        cleared,
        "CPU disconnect cancel did not clear active_requests"
    );

    let emb_body = json!({
        "model": "synth-cpu-embed",
        "input": ["rust inference engine", "nix flakes"],
        "dimensions": 64
    })
    .to_string();
    let (st, emb_resp) = http_json(addr, "POST", "/v1/embeddings", Some(&emb_body)).await;
    assert_eq!(st, 200);
    assert_eq!(emb_resp["data"].as_array().unwrap().len(), 2);
    assert_eq!(
        emb_resp["data"][0]["embedding"].as_array().unwrap().len(),
        64
    );

    let rr_body = json!({
        "model": "synth-cpu-rerank",
        "query": "rust nix",
        "documents": ["cake recipe", "nix flake build"],
        "top_n": 2
    })
    .to_string();
    for route in ["/v1/rerank", "/rerank"] {
        let (st, rr_resp) = http_json(addr, "POST", route, Some(&rr_body)).await;
        assert_eq!(st, 200);
        let results = rr_resp["results"].as_array().unwrap();
        assert_eq!(results.len(), 2);
        let s0 = results[0]["relevance_score"].as_f64().unwrap();
        let s1 = results[1]["relevance_score"].as_f64().unwrap();
        assert!(s0 >= s1 && (0.0..=1.0).contains(&s0) && (0.0..=1.0).contains(&s1));
    }

    let (st, rel_resp) = http_json(addr, "POST", "/v1/control/idle-release", Some("{}")).await;
    assert_eq!(st, 200);
    assert_eq!(rel_resp["released"], true);
    assert_eq!(rel_resp["vram_used_mib"], 0);
    assert!(!daemon.device().is_context_retained());

    let (st, after_rel) = http_json(addr, "POST", "/v1/chat/completions", Some(&req_stop)).await;
    assert_eq!(st, 200);
    assert!(after_rel["choices"][0].is_object());
    assert!(!daemon.device().is_context_retained());

    server.abort();
}

#[tokio::test]
async fn cpu_backend_binary_zero_cuda_dlopen_in_proc_maps() {
    let tmp = TempDir::new("cpu_dlopen_check");
    let llm_path = tmp.path.join("synth_cpu_qwen3.gguf");
    let emb_path = tmp.path.join("synth_cpu_embed.gguf");
    let rr_path = tmp.path.join("synth_cpu_rerank.gguf");
    write_synthetic_dense_gguf(&llm_path);
    write_synthetic_aux_gguf(&emb_path, "synth-cpu-embed", false, 0x5555_6666);
    write_synthetic_aux_gguf(&rr_path, "synth-cpu-rerank", true, 0x7777_8888);

    let cfg_path = tmp.path.join("caldera.json");
    let cfg_json = json!({
        "backend": "cpu",
        "default_model": "synth-cpu",
        "preload": ["synth-cpu"],
        "embed_model": emb_path,
        "rerank_model": rr_path,
        "models": [
            {
                "id": "synth-cpu",
                "model": llm_path,
                "ctx_size": 512
            }
        ]
    });
    fs::write(&cfg_path, serde_json::to_vec_pretty(&cfg_json).unwrap()).unwrap();

    let port = {
        let sock = StdTcpListener::bind("127.0.0.1:0").unwrap();
        sock.local_addr().unwrap().port()
    };
    let addr: SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();

    let bin = env!("CARGO_BIN_EXE_caldera");
    let child = Command::new(bin)
        .args([
            "serve",
            "--config",
            cfg_path.to_str().unwrap(),
            "--backend",
            "cpu",
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
        ])
        .env("LD_LIBRARY_PATH", "")
        .env("CALDERA_CUDA_LIB_DIR", "/nonexistent")
        .env("CALDERA_NVRTC_LIB_DIR", "/nonexistent")
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to spawn caldera binary");
    let pid = child.id();
    let mut guard = ChildKillGuard { child: Some(child) };

    let deadline = Instant::now() + Duration::from_secs(30);
    let mut ready = false;
    while Instant::now() < deadline {
        if let Some(status) = guard.child.as_mut().unwrap().try_wait().unwrap() {
            let mut err_buf = String::new();
            if let Some(mut se) = guard.child.as_mut().unwrap().stderr.take() {
                let _ = std::io::Read::read_to_string(&mut se, &mut err_buf);
            }
            panic!("caldera exited early ({status}): {err_buf}");
        }
        if let Ok(mut s) = tokio::net::TcpStream::connect(addr).await {
            let req = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
            if s.write_all(req.as_bytes()).await.is_ok() {
                let mut raw = Vec::new();
                if s.read_to_end(&mut raw).await.is_ok() {
                    let txt = String::from_utf8_lossy(&raw);
                    if txt.contains("\"loaded\":true") {
                        ready = true;
                        break;
                    }
                }
            }
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(ready, "caldera --backend cpu did not become ready in 30s");

    let (st, models) = http_json(addr, "GET", "/v1/models", None).await;
    assert_eq!(st, 200);
    assert_eq!(models["data"].as_array().unwrap().len(), 3);

    let chat_body = json!({
        "model": "synth-cpu",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 6,
        "temperature": 0.0,
        "stream": false
    })
    .to_string();
    let (st, chat_resp) = http_json(addr, "POST", "/v1/chat/completions", Some(&chat_body)).await;
    assert_eq!(st, 200);
    assert!(chat_resp["choices"][0].is_object());

    let anth_body = json!({
        "model": "synth-cpu",
        "max_tokens": 6,
        "temperature": 0.0,
        "stream": false,
        "messages": [{"role": "user", "content": "hello"}]
    })
    .to_string();
    let (st, anth_resp) = http_raw(
        addr,
        "POST",
        "/v1/messages",
        &[("anthropic-version", "2023-06-01")],
        Some(&anth_body),
    )
    .await;
    assert_eq!(st, 200);
    assert!(anth_resp.contains("\"type\":\"message\""));

    let emb_body = json!({
        "model": "synth-cpu-embed",
        "input": ["rust cpu backend"]
    })
    .to_string();
    let (st, emb_resp) = http_json(addr, "POST", "/v1/embeddings", Some(&emb_body)).await;
    assert_eq!(st, 200);
    assert_eq!(
        emb_resp["data"][0]["embedding"].as_array().unwrap().len(),
        128
    );

    let rr_body = json!({
        "model": "synth-cpu-rerank",
        "query": "rust",
        "documents": ["nix", "rust"]
    })
    .to_string();
    let (st, rr_resp) = http_json(addr, "POST", "/v1/rerank", Some(&rr_body)).await;
    assert_eq!(st, 200);
    assert_eq!(rr_resp["results"].as_array().unwrap().len(), 2);

    let (st, tel) = http_json(addr, "GET", "/v1/control/telemetry", None).await;
    assert_eq!(st, 200);
    assert_eq!(tel["vram_used_mib"], 0);

    let maps = fs::read_to_string(format!("/proc/{pid}/maps")).unwrap();
    let cuda_hits: Vec<&str> = maps.lines().filter(|l| l.contains("libcuda")).collect();
    let nvrtc_hits: Vec<&str> = maps.lines().filter(|l| l.contains("libnvrtc")).collect();
    let nvml_hits: Vec<&str> = maps
        .lines()
        .filter(|l| l.contains("libnvidia-ml"))
        .collect();
    eprintln!(
        "cpu_dlopen_check pid={pid}: libcuda={} libnvrtc={} libnvidia-ml={}",
        cuda_hits.len(),
        nvrtc_hits.len(),
        nvml_hits.len()
    );
    assert!(
        cuda_hits.is_empty(),
        "unexpected libcuda mapping in CPU mode: {cuda_hits:?}"
    );
    assert!(
        nvrtc_hits.is_empty(),
        "unexpected libnvrtc mapping in CPU mode: {nvrtc_hits:?}"
    );
    assert!(
        nvml_hits.is_empty(),
        "unexpected libnvidia-ml mapping in CPU mode: {nvml_hits:?}"
    );

    let _ = Command::new("kill")
        .args(["-TERM", &pid.to_string()])
        .status();
    let exit_status = guard.child.take().unwrap().wait().unwrap();
    assert!(
        exit_status.success(),
        "caldera --backend cpu did not exit cleanly on SIGTERM: {exit_status}"
    );
}
