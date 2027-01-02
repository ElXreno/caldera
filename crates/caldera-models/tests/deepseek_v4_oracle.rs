use caldera_cpu::{SharedMoeBell, f32_to_bf16, f32_to_f16};
use caldera_cuda::{
    CudaRuntime, DeepSeekV4Kernels, Ds41RouterTopkParams, EagerDebugTap, GpuBuffer,
    NvrtcGemmBackend, Sm89Kernels, VRAM_BROKER_SLAB_BYTES, VramBroker, VramBrokerConfig,
    ds41_cpu_router_sqrt_softplus_topk_f32,
};
use caldera_formats::{
    DSPARK_EXL3_ENTRY_BYTES, DSPARK_EXL3_MAGIC, DSPARK_EXL3_VERSION, DSPARK_MARKOV_DIM,
    DSparkExl3Entry, ENGRAM_HOT_MAGIC, EXL3_CODEBOOK_MUL1, EXL3_MIRROR_ENTRY_BYTES,
    EXL3_MIRROR_HEADER_BYTES, EXL3_MIRROR_MAGIC, EXL3_PACK_ENTRY_BYTES, EXL3_PACK_FLAG_K2,
    EXL3_PACK_MAGIC, EXL3_PACK_VERSION, EXL3_RECORD_MAGIC, Exl3PackEntry, Exl3PackFile,
    GgufValueType, exl3_expert_layout, exl3_record_bytes, exl3_trellis_bytes_k2,
};
use caldera_hal::{EvictionTier, HardwareCaps, HostMemoryBroker, HostMemoryBrokerConfig};
use caldera_io::SharedUringDiskFallback;
use caldera_kv::KvSlotKind;
use caldera_models::backend::{
    DraftProposal, EncodedMediaSpan, MediaInput, ModelBackend, PrefixParkable, SpeculativeBackend,
    StepBatchItem, VisionBackend, VramShrinkable, WarmRamStandby, compute_argmax_and_pmax,
};
use caldera_models::common::vision::decode_image_bytes;
use caldera_models::deepseek_v4::dspark::DSPARK_DEFAULT_NOISE_TOKEN_ID;
use caldera_models::deepseek_v4::vision::{
    Ds41CpuVisionRef, Ds41VisionConfig, Ds41VisionEncoder, plan_ds41_image, preprocess_ds41_patches,
};
use caldera_models::{CpuDeepSeekV4Ref, DeepSeekV4LoadOptions, DeepSeekV4Model, ModelError};
use image::{ImageFormat, RgbImage};
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

static NEXT_FIXTURE_ID: AtomicU64 = AtomicU64::new(1);

struct TempFixtureDir {
    path: PathBuf,
}

impl TempFixtureDir {
    fn new(tag: &str) -> Self {
        let id = NEXT_FIXTURE_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "caldera_ds41_oracle_{}_{}_{}",
            tag,
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp fixture dir");
        Self { path: dir }
    }
}

impl Drop for TempFixtureDir {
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

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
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

struct SyntheticDs41Bundle {
    _dir: TempFixtureDir,
    gguf_path: PathBuf,
    exl3_path: PathBuf,
    mirror_path: PathBuf,
    rank_path: PathBuf,
    engram_dir: PathBuf,
    engram_hot_path: PathBuf,
    dspark_gguf_path: PathBuf,
    dspark_exl3_path: PathBuf,
    mmproj_path: PathBuf,
    lora_path: PathBuf,
    image_token_id: u32,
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

fn build_synthetic_ds41_bundle(tag: &str) -> SyntheticDs41Bundle {
    let dir = TempFixtureDir::new(tag);
    let mut rng = DetRng::new(0xD541_2026_1228);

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
    let vocab = 64usize;
    let image_token_id = 60u32;
    let mask_token_id = 61u32;
    let eng_heads = 2usize;
    let eng_dim = 64usize;
    let eng_ngram = 3usize;
    let eng_cols = (eng_ngram - 1) * eng_heads;
    let eng_rows = 32usize;

    let cfg_json = format!(
        "{{\"image_token_id\":{image_token_id},\"text_config\":{{\"engram_n_heads\":{eng_heads},\"engram_head_dim\":{eng_dim},\"engram_max_ngram_size\":{eng_ngram},\"dspark_target_layer_ids\":[1,2,3],\"num_nextn_predict_layers\":3,\"num_key_value_heads\":1,\"rope_scaling\":{{\"beta_fast\":32.0,\"beta_slow\":1.0,\"factor\":16.0,\"original_max_position_embeddings\":65536}}}}}}"
    );

    let tok_map: Vec<u32> = (0..vocab as u32).map(|t| t % 32).collect();
    let kvs = vec![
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
    write_gguf_file(&gguf_path, &kvs, &tensors);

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

    let gguf_loaded = caldera_formats::GgufFile::open(&gguf_path).expect("open trunk gguf");
    let meta_loaded =
        caldera_formats::DeepSeek41GgufMeta::from_gguf(&gguf_loaded).expect("parse trunk meta");
    let fp = caldera_formats::engram_geometry_fingerprint(&meta_loaded);
    let mut hot_raw = Vec::new();
    hot_raw.extend_from_slice(&ENGRAM_HOT_MAGIC);
    hot_raw.extend_from_slice(&1u32.to_le_bytes());
    hot_raw.extend_from_slice(&2u32.to_le_bytes());
    hot_raw.extend_from_slice(&(eng_dim as u32).to_le_bytes());
    hot_raw.extend_from_slice(&(eng_srow as u32).to_le_bytes());
    hot_raw.extend_from_slice(&fp.to_le_bytes());
    let hot_rows = 4u64;
    hot_raw.extend_from_slice(&hot_rows.to_le_bytes());
    for slot_id in 0..2u64 {
        for row_id in 0..2u64 {
            let key = (slot_id << 32) | row_id;
            hot_raw.extend_from_slice(&key.to_le_bytes());
        }
    }
    for slot_id in 0..2usize {
        for row_id in 0..2usize {
            let wt = if slot_id == 0 {
                &eng_weights_1[row_id * eng_dim..(row_id + 1) * eng_dim]
            } else {
                &eng_weights_2[row_id * eng_dim..(row_id + 1) * eng_dim]
            };
            let sc = if slot_id == 0 {
                &eng_scales_1[row_id * eng_srow..(row_id + 1) * eng_srow]
            } else {
                &eng_scales_2[row_id * eng_srow..(row_id + 1) * eng_srow]
            };
            hot_raw.extend_from_slice(wt);
            hot_raw.extend_from_slice(sc);
        }
    }
    let engram_hot_path = dir.path.join("engram.hot");
    fs::write(&engram_hot_path, &hot_raw).expect("write engram.hot");

    let dsp_ne = 8usize;
    let mut conf_proj_vals = rand_vec(&mut rng, d + DSPARK_MARKOV_DIM, 0.02);
    conf_proj_vals[0] = 0.05;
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
            bytes: encode_f32_bytes(&rand_vec(rng_ref, in_f * lora_rank, 0.08)),
        });
        lora_tensors.push(GgufTensorPayload {
            name: format!("{name_pfx}.lora_b"),
            dims: vec![lora_rank as u64, out_f as u64],
            ggml_type: 0,
            bytes: encode_f32_bytes(&rand_vec(rng_ref, lora_rank * out_f, 0.08)),
        });
    };
    push_lora(&mut rng, "blk.0.attn_q_a.weight", d, rq);
    push_lora(&mut rng, "blk.0.attn_q_b.weight", rq, nh * dh);
    push_lora(&mut rng, "blk.1.attn_kv.weight", d, dh);
    push_lora(&mut rng, "blk.1.attn_output_b.weight", og * ol, d);
    push_lora(&mut rng, "blk.1.idx_q.weight", rq, ih * id);
    push_lora(&mut rng, "blk.1.idx_kw.weight", d, ih);
    push_lora(&mut rng, "blk.2.ffn_gate_shexp.weight", d, moe_ff);
    push_lora(&mut rng, "blk.2.ffn_up_shexp.weight", d, moe_ff);
    push_lora(&mut rng, "blk.3.ffn_down_shexp.weight", moe_ff, d);
    let lora_path = dir.path.join("adapter-lora.gguf");
    write_gguf_file(&lora_path, &lora_kvs, &lora_tensors);

    SyntheticDs41Bundle {
        _dir: dir,
        gguf_path,
        exl3_path,
        mirror_path,
        rank_path,
        engram_dir,
        engram_hot_path,
        dspark_gguf_path,
        dspark_exl3_path,
        mmproj_path,
        lora_path,
        image_token_id,
    }
}

fn build_synthetic_png(width: u32, height: u32) -> Vec<u8> {
    let mut rgb = Vec::with_capacity((width * height * 3) as usize);
    for y in 0..height {
        for x in 0..width {
            let r = ((x * 17 + y * 5) % 256) as u8;
            let g = ((x * 7 + y * 23 + 91) % 256) as u8;
            let b = ((x * 31 + y * 13 + 173) % 256) as u8;
            rgb.push(r);
            rgb.push(g);
            rgb.push(b);
        }
    }
    let img = RgbImage::from_raw(width, height, rgb).expect("rgb image");
    let mut png = Vec::new();
    img.write_to(&mut Cursor::new(&mut png), ImageFormat::Png)
        .expect("encode png");
    png
}

#[test]
fn oracle_prefill_chunked_multilayer_engram_lora_and_8step_decode_parity() {
    let bundle = build_synthetic_ds41_bundle("prefill_decode");
    let rt = CudaRuntime::new(0).expect("cuda runtime");
    let ds41_k = DeepSeekV4Kernels::load(&rt, None).expect("ds41 kernels");
    let sm89_k = Sm89Kernels::load(&rt, None).expect("sm89 kernels");
    let gemm = Arc::new(NvrtcGemmBackend::new(&rt, None).expect("nvrtc gemm"));
    let caps = HardwareCaps::detect();
    let shared_bell = SharedMoeBell::from_topology(&caps.cpu).expect("shared bell");
    let shared_uring = SharedUringDiskFallback::new_arc().expect("shared uring");

    let mut opts = DeepSeekV4LoadOptions::new(&bundle.gguf_path, &bundle.exl3_path);
    opts.exl3_mirror = Some(bundle.mirror_path.clone());
    opts.rank_path = Some(bundle.rank_path.clone());
    opts.engram_paths = vec![bundle.engram_dir.clone()];
    opts.engram_hot_path = Some(bundle.engram_hot_path.clone());
    opts.lora_path = Some(bundle.lora_path.clone());
    opts.lora_scale = 0.85;
    opts.dense_requant_q6k = true;
    opts.route_bias = 0.0;
    opts.expert_cache_slots = Some(12);
    opts.max_vram_arena_bytes = Some(2 * VRAM_BROKER_SLAB_BYTES);
    opts.max_context_len = 2048;
    opts.max_slots = 2;
    opts.shared_bell = Some(shared_bell);
    opts.shared_uring = Some(shared_uring);
    opts.ds41_kernels = Some(Arc::clone(&ds41_k));
    opts.sm89_kernels = Some(Arc::clone(&sm89_k));
    opts.gemm = Some(Arc::clone(&gemm));
    opts.runtime = Some(Arc::clone(&rt));

    let mut gpu_model = DeepSeekV4Model::load(opts).expect("load gpu model");
    assert_eq!(gpu_model.arena_superblock_bytes(), VRAM_BROKER_SLAB_BYTES);
    assert_eq!(VRAM_BROKER_SLAB_BYTES, 256 << 20);
    assert_eq!(gpu_model.topology().residual_streams, 4);
    assert!(
        gpu_model
            .topology()
            .side_tables
            .iter()
            .any(|s| s.name == "deepseek41_engram" && s.o_direct_async)
    );

    let mut cpu_ref = CpuDeepSeekV4Ref::load(
        &bundle.gguf_path,
        &bundle.exl3_path,
        Some(&bundle.mirror_path),
        std::slice::from_ref(&bundle.engram_dir),
        Some(&bundle.lora_path),
        0.85,
        true,
        0.0,
    )
    .expect("load cpu ref");

    let chunk_a: Vec<u32> = (0..19).map(|i| ((i * 3 + 5) % 58) as u32).collect();
    let chunk_b: Vec<u32> = (0..17).map(|i| ((i * 7 + 11) % 58) as u32).collect();
    let full_prompt: Vec<u32> = chunk_a.iter().chain(chunk_b.iter()).copied().collect();

    let _ = gpu_model
        .prefill_chunk(0, &chunk_a, &[])
        .expect("gpu prefill chunk_a");
    let gpu_pre = gpu_model
        .prefill_chunk(0, &chunk_b, &[])
        .expect("gpu prefill chunk_b");
    let gpu_pre_logits = gpu_pre.logits_f32.expect("prefill logits");

    let cpu_pre = cpu_ref
        .forward_tokens(&full_prompt, &[], false)
        .expect("cpu prefill");
    let n_pre = full_prompt.len();
    let v = gpu_model.meta().vocab_size;
    let cpu_last_logits = &cpu_pre.logits[(n_pre - 1) * v..n_pre * v];

    let pre_cos = cosine_similarity(&gpu_pre_logits, cpu_last_logits);
    assert!(
        pre_cos >= 0.9999,
        "prefill logit cosine similarity {pre_cos} < 0.9999"
    );
    let (gpu_top1, _) = compute_argmax_and_pmax(&gpu_pre_logits, &[]);
    let (cpu_top1, _) = compute_argmax_and_pmax(cpu_last_logits, &[]);
    assert_eq!(gpu_top1, cpu_top1, "prefill top-1 mismatch");

    let mut next_tok = gpu_top1.min(57);
    for step in 0..8 {
        let g_out = gpu_model
            .decode_one(0, next_tok, true)
            .expect("gpu decode step");
        let g_logits = g_out.logits_f32.expect("gpu decode logits");
        let c_out = cpu_ref
            .forward_tokens(&[next_tok], &[], true)
            .expect("cpu decode step");
        let cos = cosine_similarity(&g_logits, &c_out.logits);
        assert!(
            cos >= 0.9999,
            "decode step {step} cosine similarity {cos} < 0.9999"
        );
        let (gt1, _) = compute_argmax_and_pmax(&g_logits, &[]);
        let (ct1, _) = compute_argmax_and_pmax(&c_out.logits, &[]);
        assert_eq!(gt1, ct1, "decode step {step} top-1 mismatch");
        next_tok = gt1.min(57);
    }

    let trace_tokens: Vec<u32> = (0..12).map(|i| ((i * 5 + 2) % 58) as u32).collect();
    let gpu_trace = gpu_model
        .capture_oracle_trace(0, &trace_tokens)
        .expect("gpu oracle trace");
    let cpu_trace = cpu_ref
        .capture_trace("synth-ds41", &trace_tokens)
        .expect("cpu oracle trace");
    assert_eq!(gpu_trace.layers.len(), cpu_trace.layers.len());
    for (gl, cl) in gpu_trace.layers.iter().zip(cpu_trace.layers.iter()) {
        let lcos = cosine_similarity(&gl.hidden_state, &cl.hidden_state);
        assert!(
            lcos >= 0.9999,
            "layer {} hidden state cosine similarity {lcos} < 0.9999",
            gl.layer_idx
        );
    }
    let trace_cos = cosine_similarity(&gpu_trace.final_logits, &cpu_trace.final_logits);
    assert!(
        trace_cos >= 0.9999,
        "oracle trace final logits cosine similarity {trace_cos} < 0.9999"
    );

    gpu_model.swap_lora(None, 0.0).expect("swap lora off");
    gpu_model.reset_seq(0).expect("reset seq");
    let mut cpu_nolora = CpuDeepSeekV4Ref::load(
        &bundle.gguf_path,
        &bundle.exl3_path,
        Some(&bundle.mirror_path),
        std::slice::from_ref(&bundle.engram_dir),
        None,
        0.0,
        true,
        0.0,
    )
    .expect("load cpu nolora");
    let g_nl = gpu_model
        .prefill_chunk(0, &trace_tokens, &[])
        .expect("gpu nolora prefill")
        .logits_f32
        .expect("logits");
    let c_nl_all = cpu_nolora
        .forward_tokens(&trace_tokens, &[], false)
        .expect("cpu nolora")
        .logits;
    let c_nl = &c_nl_all[(trace_tokens.len() - 1) * v..trace_tokens.len() * v];
    assert!(cosine_similarity(&g_nl, c_nl) >= 0.9999);
    assert!(max_abs_diff(&g_nl, &gpu_trace.final_logits) > 1.0e-4);

    let mut tap = EagerDebugTap::enabled(None);
    gpu_model.reset_seq(0).expect("reset before tap");
    let tapped = gpu_model
        .forward_with_tap(0, &trace_tokens[..6], &[], &mut tap)
        .expect("forward_with_tap");
    assert_eq!(tapped.layers.len(), 4);
    assert!(!tap.records().is_empty());

    gpu_model.reset_seq(0).expect("reset before long prefill");
    cpu_nolora.reset();
    let long_prompt: Vec<u32> = (0..520).map(|i| ((i * 11 + 3) % 58) as u32).collect();
    let g_long = gpu_model
        .prefill_chunk(0, &long_prompt, &[])
        .expect("gpu 520-token lookahead prefill")
        .logits_f32
        .expect("long prefill logits");
    let c_long_all = cpu_nolora
        .forward_tokens(&long_prompt, &[], false)
        .expect("cpu 520-token prefill")
        .logits;
    let c_long = &c_long_all[(long_prompt.len() - 1) * v..long_prompt.len() * v];
    let long_cos = cosine_similarity(&g_long, c_long);
    assert!(
        long_cos >= 0.9999,
        "520-token multi-subchunk Engram lookahead prefill cosine similarity {long_cos} < 0.9999"
    );
    let (gl_top, _) = compute_argmax_and_pmax(&g_long, &[]);
    let (cl_top, _) = compute_argmax_and_pmax(c_long, &[]);
    assert_eq!(gl_top, cl_top);
}

#[test]
fn oracle_dspark_draft_verify_greedy_lossless_and_rejection_rewind() {
    let bundle = build_synthetic_ds41_bundle("dspark");
    let rt = CudaRuntime::new(0).expect("cuda runtime");
    let ds41_k = DeepSeekV4Kernels::load(&rt, None).expect("ds41 kernels");
    let sm89_k = Sm89Kernels::load(&rt, None).expect("sm89 kernels");
    let gemm = Arc::new(NvrtcGemmBackend::new(&rt, None).expect("nvrtc gemm"));

    let make_opts = |with_dspark: bool| -> DeepSeekV4LoadOptions {
        let mut opts = DeepSeekV4LoadOptions::new(&bundle.gguf_path, &bundle.exl3_path);
        opts.rank_path = Some(bundle.rank_path.clone());
        opts.engram_paths = vec![bundle.engram_dir.clone()];
        if with_dspark {
            opts.dspark_gguf = Some(bundle.dspark_gguf_path.clone());
            opts.dspark_exl3 = Some(bundle.dspark_exl3_path.clone());
        }
        opts.max_vram_arena_bytes = Some(2 * VRAM_BROKER_SLAB_BYTES);
        opts.max_context_len = 1024;
        opts.max_slots = 2;
        opts.ds41_kernels = Some(Arc::clone(&ds41_k));
        opts.sm89_kernels = Some(Arc::clone(&sm89_k));
        opts.gemm = Some(Arc::clone(&gemm));
        opts.runtime = Some(Arc::clone(&rt));
        opts
    };

    let mut spec_model = DeepSeekV4Model::load(make_opts(true)).expect("load spec model");
    let mut base_model = DeepSeekV4Model::load(make_opts(false)).expect("load base model");

    assert_eq!(spec_model.max_draft_depth(), 5);
    assert!(spec_model.owns_kv_cache());
    assert!(spec_model.has_neural_drafter());
    assert_eq!(base_model.max_draft_depth(), 5);
    assert!(!base_model.has_neural_drafter());

    let prompt: Vec<u32> = (0..21).map(|i| ((i * 3 + 1) % 58) as u32).collect();
    let s_pre = spec_model
        .prefill_chunk(0, &prompt, &[])
        .expect("spec prefill");
    let b_pre = base_model
        .prefill_chunk(0, &prompt, &[])
        .expect("base prefill");
    assert_eq!(s_pre.argmax_token, b_pre.argmax_token);

    let mut spec_emitted = Vec::new();
    let mut cur_tok = s_pre.argmax_token;
    for _ in 0..3 {
        let proposal = spec_model
            .draft_proposal(0, cur_tok, 5)
            .expect("draft proposal");
        assert!(
            !proposal.tokens().is_empty() && proposal.tokens().len() <= 5,
            "expected DSpark to draft 1..=5 tokens, got {:?}",
            proposal.tokens()
        );
        let outcome = spec_model
            .verify_proposal(0, &proposal, 0.0, 1.0, &[])
            .expect("verify proposal");
        spec_emitted.push(cur_tok);
        spec_emitted.extend_from_slice(&outcome.accepted_tokens);
        cur_tok = outcome.bonus_token;
    }

    let mut base_cur = b_pre.argmax_token;
    let mut base_emitted = Vec::with_capacity(spec_emitted.len());
    for &expected_in in &spec_emitted {
        assert_eq!(
            base_cur, expected_in,
            "greedy DSpark diverged from --no-mtp"
        );
        base_emitted.push(base_cur);
        let out = base_model
            .decode_one(0, base_cur, false)
            .expect("base decode");
        base_cur = out.argmax_token;
    }
    assert_eq!(
        cur_tok, base_cur,
        "bonus token after DSpark verify mismatch"
    );

    let base_peek0 = base_model
        .decode_one(0, base_cur, true)
        .expect("base peek0");
    let true_t0 = base_peek0.argmax_token;
    let base_peek1 = base_model.decode_one(0, true_t0, true).expect("base peek1");
    let true_t1 = base_peek1.argmax_token;

    let wrong_t1 = (true_t1 + 1) % 58;
    let _ = spec_model
        .draft_proposal(0, cur_tok, 5)
        .expect("prime pending last_token");
    let forced = DraftProposal::Chain {
        tokens: vec![true_t0, wrong_t1, 7, 8, 9],
        proposal_probs: Some(vec![0.95; 5]),
    };
    let pre_verify_len = spec_model.seq_len(0);
    let forced_out = spec_model
        .verify_proposal(0, &forced, 0.0, 1.0, &[])
        .expect("forced rejection verify");
    assert_eq!(forced_out.accepted_tokens, vec![true_t0]);
    assert_eq!(forced_out.bonus_token, true_t1);
    assert_eq!(spec_model.seq_len(0), pre_verify_len + 2);
    assert_eq!(spec_model.seq_len(0), base_model.seq_len(0));

    let mut s_next = forced_out.bonus_token;
    let mut b_next = true_t1;
    for step in 0..4 {
        let sg = spec_model
            .decode_one(0, s_next, true)
            .expect("spec post-rewind decode");
        let bg = base_model
            .decode_one(0, b_next, true)
            .expect("base post-rewind decode");
        let cos = cosine_similarity(
            sg.logits_f32.as_ref().expect("sg logits"),
            bg.logits_f32.as_ref().expect("bg logits"),
        );
        assert!(
            cos >= 0.99999,
            "post-rewind step {step} cosine similarity {cos} < 0.99999"
        );
        assert_eq!(sg.argmax_token, bg.argmax_token);
        s_next = sg.argmax_token;
        b_next = bg.argmax_token;
    }
}

#[test]
fn oracle_vision_plan_encode_cpu_parity_vl_routing_engram_dead_and_zero_idle_vram() {
    let real_cfg = Ds41VisionConfig {
        num_layers: 24,
        hidden_size: 1024,
        ffn_size: 4096,
        num_heads: 16,
        head_dim: 64,
        patch_size: 14,
        scale_factor: 3,
        image_size: 672,
        min_pixels: 295_936,
        max_image_tokens: 1024,
        rope_theta: 10_000.0,
        norm_eps: 1.0e-6,
        llm_hidden_size: 5120,
        image_token_id: 129_264,
    };
    let plan_real = plan_ds41_image(200, 200, &real_cfg).expect("plan real 200x200");
    assert!(plan_real.target_width * plan_real.target_height >= 295_936);
    assert_eq!(
        plan_real.span_tokens,
        plan_real.n_llm_h * (plan_real.n_llm_w + 1) + 2
    );

    let bundle = build_synthetic_ds41_bundle("vision");
    let rt = CudaRuntime::new(0).expect("cuda runtime");
    let broker = VramBroker::new(
        &rt,
        VramBrokerConfig {
            budget_bytes: Some(4 * VRAM_BROKER_SLAB_BYTES),
            headroom_bytes: 0,
            slab_bytes: VRAM_BROKER_SLAB_BYTES,
            enforce_live_headroom: false,
        },
    )
    .expect("vram broker");

    let mut opts = DeepSeekV4LoadOptions::new(&bundle.gguf_path, &bundle.exl3_path);
    opts.engram_paths = vec![bundle.engram_dir.clone()];
    opts.mmproj_path = Some(bundle.mmproj_path.clone());
    opts.vram_broker = Some(Arc::clone(&broker));
    opts.max_vram_arena_bytes = Some(2 * VRAM_BROKER_SLAB_BYTES);
    opts.max_context_len = 1024;
    opts.max_slots = 2;
    opts.runtime = Some(Arc::clone(&rt));

    let mut model = DeepSeekV4Model::load(opts).expect("load vision model");
    assert_eq!(model.placeholder_token_id(), bundle.image_token_id);
    assert_eq!(broker.snapshot().transient_slabs, 0);

    let png = build_synthetic_png(84, 84);
    let media_in = MediaInput::Image {
        bytes: png.clone(),
        media_type: "image/png".to_string(),
    };
    let planned = model.plan_media(&media_in).expect("plan media");
    assert_eq!(planned.grid_thw, [1, 2, 2]);
    assert_eq!(planned.token_count, 2 * (2 + 1) + 2);
    assert_eq!(
        planned.expanded_placeholder_tokens,
        vec![bundle.image_token_id; 8]
    );

    let encoded = model.encode_media(&media_in).expect("encode media");
    assert_eq!(encoded.token_count, 8);
    assert_eq!(encoded.hidden_size, 256);
    assert_eq!(broker.snapshot().transient_slabs, 0);

    let enc_ref = model.vision_encoder().expect("vision encoder");
    let decoded_img = decode_image_bytes(&png).expect("decode png");
    let grid_plan =
        plan_ds41_image(decoded_img.width, decoded_img.height, &enc_ref.cfg).expect("grid plan");
    let patches = preprocess_ds41_patches(&decoded_img, grid_plan, enc_ref.cfg.patch_size);
    let cpu_vis_ref = Ds41CpuVisionRef::load(&bundle.mmproj_path, 256, bundle.image_token_id, None)
        .expect("load cpu vision ref");
    let cpu_vis = cpu_vis_ref.forward_patches(&patches, grid_plan);
    let vis_cos = cosine_similarity(&encoded.embeddings_f32, &cpu_vis);
    assert!(
        vis_cos >= 0.9999,
        "GPU vs CPU ViT cosine similarity {vis_cos} < 0.9999"
    );

    let encoded_cached = model.encode_media(&media_in).expect("encode cached");
    assert_eq!(encoded_cached.embeddings_f32, encoded.embeddings_f32);
    assert_eq!(broker.snapshot().transient_slabs, 0);

    let mut mm_tokens = vec![3u32, 4u32];
    let img_start_off = mm_tokens.len();
    mm_tokens.extend_from_slice(&planned.expanded_placeholder_tokens);
    let img_end_off = mm_tokens.len();
    mm_tokens.extend_from_slice(&[9u32, 11u32, 13u32]);
    let span = EncodedMediaSpan {
        token_start: img_start_off,
        token_end: img_end_off,
        media: encoded,
    };

    let mut tap = EagerDebugTap::disabled();
    let gpu_mm = model
        .forward_with_tap(0, &mm_tokens, std::slice::from_ref(&span), &mut tap)
        .expect("gpu multimodal forward");

    let mut cpu_ref = CpuDeepSeekV4Ref::load(
        &bundle.gguf_path,
        &bundle.exl3_path,
        None,
        std::slice::from_ref(&bundle.engram_dir),
        None,
        1.0,
        false,
        0.0,
    )
    .expect("load cpu ref for vision");
    let cpu_mm = cpu_ref
        .forward_tokens(&mm_tokens, std::slice::from_ref(&span), false)
        .expect("cpu multimodal forward");

    let l0_topk = cpu_mm.layers[0].topk_ids.as_ref().expect("l0 topk");
    let img_tok_eids = &l0_topk[img_start_off * 2..(img_start_off + 1) * 2];
    assert!(
        img_tok_eids.contains(&4) && img_tok_eids.contains(&5),
        "expected exp_probs_b_vl to route image token to experts 4 and 5, got {img_tok_eids:?}"
    );

    let v = model.meta().vocab_size;
    let last_off = (mm_tokens.len() - 1) * v;
    let mm_cos = cosine_similarity(
        &gpu_mm.logits[last_off..last_off + v],
        &cpu_mm.logits[last_off..last_off + v],
    );
    assert!(
        mm_cos >= 0.9999,
        "multimodal trunk+Engram DEAD logit cosine similarity {mm_cos} < 0.9999"
    );
    let (g_top, _) = compute_argmax_and_pmax(&gpu_mm.logits[last_off..last_off + v], &[]);
    let (c_top, _) = compute_argmax_and_pmax(&cpu_mm.logits[last_off..last_off + v], &[]);
    assert_eq!(g_top, c_top);
}

#[test]
fn deepseek_v4_vision_on_demand_matches_eager_bit_for_bit() {
    let bundle = build_synthetic_ds41_bundle("vision_on_demand");
    let rt = CudaRuntime::new(0).expect("cuda runtime");
    let ds41 = DeepSeekV4Kernels::load(&rt, None).expect("ds41 kernels");
    let sm89 = Sm89Kernels::load(&rt, None).expect("sm89 kernels");
    let gemm = NvrtcGemmBackend::new(&rt, None).expect("gemm");
    let broker = VramBroker::new(
        &rt,
        VramBrokerConfig {
            budget_bytes: Some(4 * VRAM_BROKER_SLAB_BYTES),
            headroom_bytes: 0,
            slab_bytes: VRAM_BROKER_SLAB_BYTES,
            enforce_live_headroom: false,
        },
    )
    .expect("vram broker");

    let eager = Ds41VisionEncoder::load(&bundle.mmproj_path, 256, bundle.image_token_id, None)
        .expect("load eager ds41 vision");
    let on_demand =
        Ds41VisionEncoder::open_on_demand(&bundle.mmproj_path, 256, bundle.image_token_id, None)
            .expect("open on-demand ds41 vision");

    assert!(!eager.is_on_demand());
    assert!(eager.host_bytes() > 0);
    assert!(on_demand.is_on_demand());
    assert_eq!(on_demand.host_bytes(), 0);
    assert_eq!(on_demand.cfg, eager.cfg);

    let png = build_synthetic_png(84, 84);
    let decoded = decode_image_bytes(&png).expect("decode png");
    let plan = plan_ds41_image(decoded.width, decoded.height, &eager.cfg).expect("plan");
    assert_eq!(
        on_demand.required_transient_bytes(plan),
        eager.required_transient_bytes(plan)
    );
    let patches = preprocess_ds41_patches(&decoded, plan, eager.cfg.patch_size);

    let out_eager = eager
        .encode_patches_with_broker(&rt, &ds41, &sm89, &gemm, &broker, &patches, plan)
        .expect("eager encode");
    let out_on_demand = on_demand
        .encode_patches_with_broker(&rt, &ds41, &sm89, &gemm, &broker, &patches, plan)
        .expect("on-demand encode");

    assert_eq!(on_demand.host_bytes(), 0);
    assert_eq!(broker.snapshot().transient_slabs, 0);
    assert_eq!(out_on_demand.len(), out_eager.len());
    for (i, (&a, &b)) in out_on_demand.iter().zip(out_eager.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "bit mismatch at index {i}: on_demand={a} eager={b}"
        );
    }
}

#[test]
fn oracle_prefix_park_v3_export_reset_restore_and_cow_clone_parity() {
    let bundle = build_synthetic_ds41_bundle("prefix_park");
    let rt = CudaRuntime::new(0).expect("cuda runtime");

    let mut opts = DeepSeekV4LoadOptions::new(&bundle.gguf_path, &bundle.exl3_path);
    opts.engram_paths = vec![bundle.engram_dir.clone()];
    opts.dspark_gguf = Some(bundle.dspark_gguf_path.clone());
    opts.dspark_exl3 = Some(bundle.dspark_exl3_path.clone());
    opts.max_vram_arena_bytes = Some(2 * VRAM_BROKER_SLAB_BYTES);
    opts.max_context_len = 2048;
    opts.max_slots = 3;
    opts.runtime = Some(Arc::clone(&rt));

    let mut model = DeepSeekV4Model::load(opts).expect("load model");
    assert_eq!(model.park_page_tokens(), 256);
    let topo = model.topology();
    assert_eq!(topo.kv_slots.len(), 4);
    assert_eq!(
        topo.kv_slots
            .iter()
            .filter(
                |s| matches!(s.kind, KvSlotKind::CompressedLatent { .. }) && s.page_tokens == 256
            )
            .count(),
        2
    );
    assert_eq!(
        topo.kv_slots
            .iter()
            .filter(|s| matches!(s.kind, KvSlotKind::SparseIndexer { .. })
                && (s.page_tokens == 128 || s.page_tokens == 256))
            .count(),
        2
    );
    let expected_page_bytes: usize = topo
        .kv_slots
        .iter()
        .map(|s| s.page_bytes().expect("slot page_bytes"))
        .sum();
    assert_eq!(topo.running_state.regions.len(), 4);

    let prefix_tokens: Vec<u32> = (0..275).map(|i| ((i * 5 + 3) % 58) as u32).collect();
    let pre_out = model
        .prefill_chunk(0, &prefix_tokens, &[])
        .expect("prefill 275 tokens");
    let first_tok = pre_out.argmax_token;

    assert!(model.clone_seq_prefix(0, 1, 275).expect("clone_seq_prefix"));
    assert_eq!(model.seq_len(1), 275);

    let page0 = model.export_kv_page(0, 0).expect("export page 0");
    let page1 = model.export_kv_page(0, 1).expect("export page 1");
    assert_eq!(page0.len(), expected_page_bytes);
    assert_eq!(page1.len(), expected_page_bytes);
    let running = model.export_running_state(0).expect("export running state");
    assert_eq!(running.token_count, 275);

    let mut ref_logits = Vec::new();
    let mut ref_toks = Vec::new();
    let mut cur_ref = first_tok;
    for _ in 0..4 {
        let out = model.decode_one(1, cur_ref, true).expect("decode slot 1");
        cur_ref = out.argmax_token;
        ref_toks.push(cur_ref);
        ref_logits.push(out.logits_f32.expect("logits"));
    }

    let ref_draft = model.draft_proposal(1, cur_ref, 5).expect("slot 1 draft");

    model.reset_seq(0).expect("reset slot 0");
    assert_eq!(model.seq_len(0), 0);

    let page_refs: [&[u8]; 2] = [&page0, &page1];
    let restored_len = model
        .restore_kv_pages_and_state(0, 0, &page_refs, &running)
        .expect("restore slot 0");
    assert_eq!(restored_len, 275);
    assert_eq!(model.seq_len(0), 275);

    let mut cur_restored = first_tok;
    for step in 0..4 {
        let out = model
            .decode_one(0, cur_restored, true)
            .expect("decode restored slot 0");
        cur_restored = out.argmax_token;
        assert_eq!(
            cur_restored, ref_toks[step],
            "restored token mismatch at step {step}"
        );
        let diff = max_abs_diff(out.logits_f32.as_ref().expect("logits"), &ref_logits[step]);
        assert!(
            diff < 1.0e-5,
            "restored logit max_abs_diff {diff} >= 1e-5 at step {step}"
        );
    }

    let restored_draft = model
        .draft_proposal(0, cur_restored, 5)
        .expect("restored slot 0 draft");
    assert_eq!(restored_draft.tokens(), ref_draft.tokens());
}

#[test]
fn oracle_vram_shrinkable_saturated_broker_and_warm_ram_standby_roundtrip() {
    let bundle = build_synthetic_ds41_bundle("shrink_warm");
    let rt = CudaRuntime::new(0).expect("cuda runtime");
    let slab_bytes = VRAM_BROKER_SLAB_BYTES;
    let broker = VramBroker::new(
        &rt,
        VramBrokerConfig {
            budget_bytes: Some(4 * slab_bytes),
            headroom_bytes: 0,
            slab_bytes,
            enforce_live_headroom: false,
        },
    )
    .expect("vram broker");

    let hmb_cfg = HostMemoryBrokerConfig {
        spawn_watcher: false,
        ..HostMemoryBrokerConfig::default()
    };
    let host_broker = HostMemoryBroker::new(hmb_cfg);

    let mut opts = DeepSeekV4LoadOptions::new(&bundle.gguf_path, &bundle.exl3_path);
    opts.rank_path = Some(bundle.rank_path.clone());
    opts.engram_paths = vec![bundle.engram_dir.clone()];
    opts.dspark_gguf = Some(bundle.dspark_gguf_path.clone());
    opts.dspark_exl3 = Some(bundle.dspark_exl3_path.clone());
    opts.vram_broker = Some(Arc::clone(&broker));
    opts.host_broker = Some(Arc::clone(&host_broker));
    opts.max_vram_arena_bytes = Some(3 * slab_bytes);
    opts.max_context_len = 2048;
    opts.max_slots = 2;
    opts.runtime = Some(Arc::clone(&rt));

    let mut model = DeepSeekV4Model::load(opts).expect("load model");
    assert!(model.vram_min_resident_bytes() >= slab_bytes);
    assert!(model.vram_elastic_bytes() >= slab_bytes);

    let ext_owner = broker.register_owner("external_saturator");
    let mut ext_arena = broker
        .create_arena(ext_owner, 8 * slab_bytes)
        .expect("ext arena");
    let mut ext_mapped = 0usize;
    let free_before = broker.snapshot().free_physical_slabs;
    for _ in 0..free_before {
        ext_arena.map_slab(ext_mapped).expect("map ext slab");
        ext_mapped += 1;
    }
    assert_eq!(broker.snapshot().free_physical_slabs, 0);

    let elastic = model.vram_elastic_bytes();
    let freed = model
        .shrink_vram_bytes(elastic)
        .expect("shrink all elastic");
    assert!(
        freed >= slab_bytes,
        "expected shrink_vram_bytes to free >= 1 slab, got {freed}"
    );
    assert!(model.has_unmapped_elastic_vram());

    let newly_free = broker.snapshot().free_physical_slabs;
    for _ in 0..newly_free {
        ext_arena
            .map_slab(ext_mapped)
            .expect("map newly freed slab");
        ext_mapped += 1;
    }
    assert_eq!(broker.snapshot().free_physical_slabs, 0);

    let prompt: Vec<u32> = (0..35).map(|i| ((i * 3 + 7) % 58) as u32).collect();
    let sat_pre = model
        .prefill_chunk(0, &prompt, &[])
        .expect("prefill under saturated VramBroker");
    let sat_t0 = sat_pre.argmax_token;
    let sat_d1 = model
        .decode_one(0, sat_t0, true)
        .expect("decode under saturated VramBroker");
    let sat_t1 = sat_d1.argmax_token;

    drop(ext_arena);
    broker.unregister_owner(ext_owner);
    assert!(broker.snapshot().free_physical_slabs > 0);

    let grown = model
        .regrow_vram_bytes(3 * slab_bytes)
        .expect("regrow_vram_bytes");
    assert!(
        grown >= slab_bytes,
        "expected regrow_vram_bytes to reclaim >= 1 slab"
    );
    assert!(
        model.dspark_drafter().expect("dspark").is_resident(),
        "expected DSpark to reload on regrow_vram_bytes"
    );

    assert!(
        model
            .clone_seq_prefix(0, 1, model.seq_len(0))
            .expect("clone before demote")
    );
    let mut ref_tok = sat_t1;
    let mut ref_cont_toks = Vec::new();
    let mut ref_cont_logits = Vec::new();
    for _ in 0..3 {
        let out = model.decode_one(1, ref_tok, true).expect("ref decode");
        ref_tok = out.argmax_token;
        ref_cont_toks.push(ref_tok);
        ref_cont_logits.push(out.logits_f32.expect("ref logits"));
    }
    model.reset_seq(1).expect("reset slot 1 before demote");

    let demoted_shadow = model.demote_to_warm_ram().expect("demote_to_warm_ram");
    assert!(demoted_shadow > 0);
    assert!(model.is_demoted());
    assert_eq!(model.vram_used_bytes(), 0);
    assert!(
        host_broker.snapshot().tier_bytes[EvictionTier::WarmRamStandby.as_index()] > 0,
        "expected HostMemoryBroker WarmRamStandby tier to track demoted shadow"
    );

    let promoted_vram = model
        .promote_from_warm_ram()
        .expect("promote_from_warm_ram");
    assert!(promoted_vram > 0);
    assert!(!model.is_demoted());
    assert_eq!(model.seq_len(0), prompt.len() + 1);

    let mut post_tok = sat_t1;
    for step in 0..3 {
        let out = model
            .decode_one(0, post_tok, true)
            .expect("decode after promote");
        post_tok = out.argmax_token;
        assert_eq!(
            post_tok, ref_cont_toks[step],
            "post-promote token mismatch at step {step}"
        );
        let cos = cosine_similarity(
            out.logits_f32.as_ref().expect("post logits"),
            &ref_cont_logits[step],
        );
        assert!(
            cos >= 0.99999,
            "post-promote step {step} cosine similarity {cos} < 0.99999"
        );
    }
}

#[test]
fn oracle_four_lane_fileg_prefill_decode_dspark_q6k_and_r2_rewind() {
    let bundle = build_synthetic_ds41_bundle("four_lane_fileg");
    let rt = CudaRuntime::new(0).expect("cuda runtime");
    let ds41_k = DeepSeekV4Kernels::load(&rt, None).expect("ds41 kernels");
    let sm89_k = Sm89Kernels::load(&rt, None).expect("sm89 kernels");
    let gemm = Arc::new(NvrtcGemmBackend::new(&rt, None).expect("nvrtc gemm"));
    let caps = HardwareCaps::detect();
    let shared_bell = SharedMoeBell::from_topology(&caps.cpu).expect("shared bell");

    let mut disk_opts = DeepSeekV4LoadOptions::new(&bundle.gguf_path, &bundle.exl3_path);
    disk_opts.exl3_mirror = Some(bundle.mirror_path.clone());
    disk_opts.rank_path = Some(bundle.rank_path.clone());
    disk_opts.engram_paths = vec![bundle.engram_dir.clone()];
    disk_opts.dspark_gguf = Some(bundle.dspark_gguf_path.clone());
    disk_opts.dspark_exl3 = Some(bundle.dspark_exl3_path.clone());
    disk_opts.dense_requant_q6k = true;
    disk_opts.expert_cache_slots = Some(8);
    disk_opts.max_ram_bytes = Some(1);
    disk_opts.max_vram_arena_bytes = Some(2 * VRAM_BROKER_SLAB_BYTES);
    disk_opts.max_context_len = 1024;
    disk_opts.max_slots = 2;
    disk_opts.shared_bell = Some(Arc::clone(&shared_bell));
    disk_opts.ds41_kernels = Some(Arc::clone(&ds41_k));
    disk_opts.sm89_kernels = Some(Arc::clone(&sm89_k));
    disk_opts.gemm = Some(Arc::clone(&gemm));
    disk_opts.runtime = Some(Arc::clone(&rt));

    let mut disk_model = DeepSeekV4Model::load(disk_opts).expect("load disk-only fileg model");
    assert_eq!(disk_model.host_vmm_mapped_bytes(), 0);
    assert_eq!(disk_model.phase_profile().vram_expert_slots, 8);
    assert!(disk_model.has_neural_drafter());

    let mut cpu_ref = CpuDeepSeekV4Ref::load(
        &bundle.gguf_path,
        &bundle.exl3_path,
        Some(&bundle.mirror_path),
        std::slice::from_ref(&bundle.engram_dir),
        None,
        1.0,
        true,
        0.0,
    )
    .expect("load cpu ref");

    let prompt: Vec<u32> = (0..24).map(|i| ((i * 5 + 3) % 58) as u32).collect();
    let v = disk_model.meta().vocab_size;

    let d_pre = disk_model
        .prefill_chunk(0, &prompt, &[])
        .expect("fileg prefill");
    let c_pre = cpu_ref
        .forward_tokens(&prompt, &[], false)
        .expect("cpu prefill");
    let c_last = &c_pre.logits[(prompt.len() - 1) * v..prompt.len() * v];
    let pre_cos = cosine_similarity(d_pre.logits_f32.as_ref().expect("logits"), c_last);
    assert!(
        pre_cos >= 0.9999,
        "disk-only FILEG prefill cosine {pre_cos} < 0.9999"
    );
    let (c_top1, _) = compute_argmax_and_pmax(c_last, &[]);
    assert_eq!(d_pre.argmax_token, c_top1);

    let mut cur_tok = d_pre.argmax_token.min(57);
    for step in 0..6 {
        let g_out = disk_model
            .decode_one(0, cur_tok, true)
            .expect("fileg decode");
        let c_out = cpu_ref
            .forward_tokens(&[cur_tok], &[], true)
            .expect("cpu decode");
        let cos = cosine_similarity(g_out.logits_f32.as_ref().expect("logits"), &c_out.logits);
        assert!(
            cos >= 0.9999,
            "disk-only FILEG decode step {step} cosine {cos} < 0.9999"
        );
        let (ct, _) = compute_argmax_and_pmax(&c_out.logits, &[]);
        assert_eq!(g_out.argmax_token, ct);
        cur_tok = ct.min(57);
    }

    let proposal = disk_model
        .draft_proposal(0, cur_tok, 5)
        .expect("q6k dspark draft");
    assert!(
        !proposal.tokens().is_empty() && proposal.tokens().len() <= 5,
        "expected Q6K DSpark to draft 1..=5 tokens"
    );
    let outcome = disk_model
        .verify_proposal(0, &proposal, 0.0, 1.0, &[])
        .expect("fileg verify");
    let mut verify_check = Vec::with_capacity(1 + outcome.accepted_tokens.len());
    verify_check.push(cur_tok);
    verify_check.extend_from_slice(&outcome.accepted_tokens);
    let mut c_cur = cur_tok;
    for &t in &verify_check {
        assert_eq!(t, c_cur);
        let co = cpu_ref
            .forward_tokens(&[c_cur], &[], true)
            .expect("cpu verify check");
        c_cur = compute_argmax_and_pmax(&co.logits, &[]).0;
    }
    assert_eq!(outcome.bonus_token, c_cur);
    let (disk_hits, disk_misses) = disk_model.expert_cache_stats();
    assert!(disk_hits > 0 && disk_misses > 0);
    let (fb_reads, fb_ns) = disk_model.disk_fallback_stats();
    assert!(fb_reads > 0 && fb_ns > 0);
    let disk_prof = disk_model.phase_profile();
    assert!(disk_prof.decode_hit_experts > 0);
    assert!(disk_prof.decode_fileg_experts > 0);
    assert!(disk_prof.dspark_calls >= 1);
    assert!(disk_prof.dspark_drafted_tokens >= 1);
    assert!(disk_prof.dspark_draft_ns > 0);

    disk_model.reset_seq(0).expect("reset slot 0 for r2 rewind");
    disk_model.reset_seq(1).expect("reset slot 1 for r2 rewind");
    let short_seq = [4u32, 9, 14, 19, 24];
    let _ = disk_model
        .prefill_chunk(0, &short_seq, &[])
        .expect("prefill 5 tokens");
    assert!(
        disk_model
            .rewind_seq(0, 1)
            .expect("rewind from 5 to 1 (target_len < 2)")
    );
    assert_eq!(disk_model.seq_len(0), 1);
    let _ = disk_model
        .prefill_chunk(1, &short_seq[..1], &[])
        .expect("prefill 1 token ref");
    let mut t_rw = 17u32;
    for step in 0..4 {
        let g0 = disk_model
            .decode_one(0, t_rw, true)
            .expect("post-rewind-to-1 decode");
        let g1 = disk_model
            .decode_one(1, t_rw, true)
            .expect("ref 1-token decode");
        assert_eq!(g0.argmax_token, g1.argmax_token);
        let diff = max_abs_diff(
            g0.logits_f32.as_ref().expect("g0 logits"),
            g1.logits_f32.as_ref().expect("g1 logits"),
        );
        assert!(
            diff < 1.0e-5,
            "rewind-to-1 step {step} max_abs_diff {diff} >= 1e-5"
        );
        t_rw = g0.argmax_token.min(57);
    }

    let hmb_cfg = HostMemoryBrokerConfig {
        spawn_watcher: false,
        ..HostMemoryBrokerConfig::default()
    };
    let host_broker = HostMemoryBroker::new(hmb_cfg);
    let mut mixed_opts = DeepSeekV4LoadOptions::new(&bundle.gguf_path, &bundle.exl3_path);
    mixed_opts.exl3_mirror = Some(bundle.mirror_path.clone());
    mixed_opts.rank_path = Some(bundle.rank_path.clone());
    mixed_opts.engram_paths = vec![bundle.engram_dir.clone()];
    mixed_opts.dense_requant_q6k = true;
    mixed_opts.expert_cache_slots = Some(6);
    mixed_opts.max_vram_arena_bytes = Some(2 * VRAM_BROKER_SLAB_BYTES);
    mixed_opts.max_context_len = 1024;
    mixed_opts.max_slots = 2;
    mixed_opts.host_broker = Some(Arc::clone(&host_broker));
    mixed_opts.shared_bell = Some(shared_bell);
    mixed_opts.ds41_kernels = Some(ds41_k);
    mixed_opts.sm89_kernels = Some(sm89_k);
    mixed_opts.gemm = Some(gemm);
    mixed_opts.runtime = Some(rt);

    let mut mixed_model = DeepSeekV4Model::load(mixed_opts).expect("load 4-lane mixed model");
    assert_eq!(mixed_model.phase_profile().vram_expert_slots, 6);
    let mapped_before = mixed_model.host_vmm_mapped_bytes();
    assert!(mapped_before > 0);
    let evicted = host_broker.evict_tier_bytes(EvictionTier::HostExpertVmm, mapped_before / 2);
    assert!(evicted > 0);
    let mapped_after = mixed_model.host_vmm_mapped_bytes();
    assert!(mapped_after > 0 && mapped_after < mapped_before);

    cpu_ref.reset();
    let m_pre = mixed_model
        .prefill_chunk(0, &prompt, &[])
        .expect("4-lane prefill");
    let c_pre2 = cpu_ref
        .forward_tokens(&prompt, &[], false)
        .expect("cpu prefill 2");
    let c_last2 = &c_pre2.logits[(prompt.len() - 1) * v..prompt.len() * v];
    assert!(cosine_similarity(m_pre.logits_f32.as_ref().expect("logits"), c_last2) >= 0.9999);
    assert_eq!(m_pre.argmax_token, compute_argmax_and_pmax(c_last2, &[]).0);

    let verify_batch = [5u32, 11, 17, 23, 29, 35];
    let mut no_tap = EagerDebugTap::disabled();
    let m_ver = mixed_model
        .forward_with_tap(0, &verify_batch, &[], &mut no_tap)
        .expect("4-lane verify 6 tokens");
    let c_ver = cpu_ref
        .forward_tokens(&verify_batch, &[], true)
        .expect("cpu verify 6 tokens");
    for r in 0..verify_batch.len() {
        let g_row = &m_ver.logits[r * v..(r + 1) * v];
        let c_row = &c_ver.logits[r * v..(r + 1) * v];
        let cos = cosine_similarity(g_row, c_row);
        assert!(cos >= 0.9999, "4-lane verify row {r} cosine {cos} < 0.9999");
        assert_eq!(
            compute_argmax_and_pmax(g_row, &[]).0,
            compute_argmax_and_pmax(c_row, &[]).0
        );
    }

    let mut m_tok = m_ver.argmax_token.min(57);
    for step in 0..4 {
        let mo = mixed_model
            .decode_one(0, m_tok, true)
            .expect("4-lane decode");
        let co = cpu_ref
            .forward_tokens(&[m_tok], &[], true)
            .expect("cpu 4-lane decode");
        let cos = cosine_similarity(mo.logits_f32.as_ref().expect("logits"), &co.logits);
        assert!(
            cos >= 0.9999,
            "4-lane decode step {step} cosine {cos} < 0.9999"
        );
        let (ct, _) = compute_argmax_and_pmax(&co.logits, &[]);
        assert_eq!(mo.argmax_token, ct);
        m_tok = ct.min(57);
    }
    let (mixed_hits, mixed_misses) = mixed_model.expert_cache_stats();
    assert!(mixed_hits > 0 && mixed_misses > 0);
    let mixed_prof = mixed_model.phase_profile();
    assert!(mixed_prof.decode_hit_experts > 0);
    assert!(mixed_prof.decode_pcie_experts + mixed_prof.decode_cpu_experts > 0);
    assert!(mixed_prof.decode_fileg_experts > 0);
}

#[test]
fn oracle_tier_aware_route_bias_vram_ram_disk_and_unbiased_weights() {
    assert_eq!(DSPARK_DEFAULT_NOISE_TOKEN_ID, 128_799);

    let bundle = build_synthetic_ds41_bundle("tier_route_bias");
    let rt = CudaRuntime::new(0).expect("cuda runtime");
    let ds41_k = DeepSeekV4Kernels::load(&rt, None).expect("ds41 kernels");
    let sm89_k = Sm89Kernels::load(&rt, None).expect("sm89 kernels");
    let gemm = Arc::new(NvrtcGemmBackend::new(&rt, None).expect("nvrtc gemm"));

    let mut hmb_cfg = HostMemoryBrokerConfig::manual();
    hmb_cfg.max_ram_override = Some(512 << 20);
    let host_broker = HostMemoryBroker::new(hmb_cfg);
    host_broker.record_accounted_bytes(EvictionTier::AccountedPinned, 128 << 20);

    let mut opts = DeepSeekV4LoadOptions::new(&bundle.gguf_path, &bundle.exl3_path);
    opts.rank_path = Some(bundle.rank_path.clone());
    opts.engram_paths = vec![bundle.engram_dir.clone()];
    opts.route_bias = 0.5;
    opts.route_bias_file = 0.3;
    opts.expert_cache_slots = Some(12);
    opts.max_ram_bytes = Some(512 << 20);
    opts.max_vram_arena_bytes = Some(2 * VRAM_BROKER_SLAB_BYTES);
    opts.max_context_len = 1024;
    opts.max_slots = 2;
    opts.host_broker = Some(Arc::clone(&host_broker));
    opts.ds41_kernels = Some(Arc::clone(&ds41_k));
    opts.sm89_kernels = Some(Arc::clone(&sm89_k));
    opts.gemm = Some(Arc::clone(&gemm));
    opts.runtime = Some(Arc::clone(&rt));

    let mut model = DeepSeekV4Model::load(opts).expect("load route_bias model");
    assert!(
        host_broker.snapshot().total_tracked_bytes() <= (512 << 20),
        "broker tracked bytes exceeded max_ram_override at load"
    );

    let mapped_before = model.host_vmm_mapped_bytes();
    assert!(mapped_before > 0);
    let evicted = host_broker.evict_tier_bytes(EvictionTier::HostExpertVmm, mapped_before / 2);
    assert!(evicted > 0);

    let table = model
        .route_bias_table_snapshot()
        .expect("route_bias_table_snapshot")
        .expect("route_bias_gpu allocated");
    let (in_vram, in_ram) = model.expert_tier_snapshot();
    let nl = model.meta().num_layers;
    let ne = model.meta().num_experts;
    assert_eq!(table.len(), nl * ne);
    let mut n_vram = 0usize;
    let mut n_ram = 0usize;
    let mut n_disk = 0usize;
    for flat in 0..(nl * ne) {
        if in_vram[flat] {
            n_vram += 1;
            assert!((table[flat] - 0.5).abs() < 1e-6);
        } else if in_ram[flat] {
            n_ram += 1;
            assert!(table[flat].abs() < 1e-6);
        } else {
            n_disk += 1;
            assert!((table[flat] + 0.3).abs() < 1e-6);
        }
    }
    assert!(n_vram > 0 && n_ram > 0 && n_disk > 0);

    let mut cpu_ref = CpuDeepSeekV4Ref::load(
        &bundle.gguf_path,
        &bundle.exl3_path,
        None,
        std::slice::from_ref(&bundle.engram_dir),
        None,
        1.0,
        false,
        0.0,
    )
    .expect("load unbiased cpu ref");
    let prompt: Vec<u32> = (0..12).map(|i| ((i * 3 + 2) % 58) as u32).collect();
    let pre = model.prefill_chunk(0, &prompt, &[]).expect("prefill");
    let cpu_pre = cpu_ref
        .forward_tokens(&prompt, &[], false)
        .expect("cpu prefill");
    let v = model.meta().vocab_size;
    let cpu_last = &cpu_pre.logits[(prompt.len() - 1) * v..prompt.len() * v];
    assert!(
        cosine_similarity(pre.logits_f32.as_ref().expect("logits"), cpu_last) >= 0.9999,
        "prefill must not apply route_bias"
    );

    let mut strong_opts = DeepSeekV4LoadOptions::new(&bundle.gguf_path, &bundle.exl3_path);
    strong_opts.rank_path = Some(bundle.rank_path.clone());
    strong_opts.engram_paths = vec![bundle.engram_dir.clone()];
    strong_opts.route_bias = 50.0;
    strong_opts.route_bias_file = 50.0;
    strong_opts.expert_cache_slots = Some(12);
    strong_opts.max_vram_arena_bytes = Some(2 * VRAM_BROKER_SLAB_BYTES);
    strong_opts.max_context_len = 1024;
    strong_opts.max_slots = 1;
    strong_opts.ds41_kernels = Some(Arc::clone(&ds41_k));
    strong_opts.sm89_kernels = Some(Arc::clone(&sm89_k));
    strong_opts.gemm = Some(Arc::clone(&gemm));
    strong_opts.runtime = Some(Arc::clone(&rt));

    let mut strong_model = DeepSeekV4Model::load(strong_opts).expect("load strong route_bias");
    let (strong_vram, _) = strong_model.expert_tier_snapshot();
    let _ = strong_model
        .prefill_chunk(0, &prompt, &[])
        .expect("strong prefill");
    let mut tap = EagerDebugTap::enabled(None);
    let dec = strong_model
        .forward_with_tap(0, &[7u32], &[], &mut tap)
        .expect("strong decode");
    for ly in &dec.layers {
        let l = ly.layer_idx as usize;
        let vram_in_layer: usize = (0..ne).filter(|&e| strong_vram[l * ne + e]).count();
        if vram_in_layer >= strong_model.meta().num_experts_per_tok {
            let ids = ly.topk_ids.as_ref().expect("topk_ids");
            for &eid in ids {
                assert!(
                    strong_vram[l * ne + eid as usize],
                    "layer {l} decode picked non-VRAM expert {eid} despite +50.0 VRAM route_bias"
                );
            }
        }
    }

    let test_logits: Vec<f32> = (0..ne).map(|e| (e as f32) * 0.1 - 0.5).collect();
    let tier_bias: Vec<f32> = (0..ne)
        .map(|e| {
            if e < 3 {
                0.5
            } else if e < 10 {
                0.0
            } else {
                -0.3
            }
        })
        .collect();
    let nu = strong_model.meta().num_experts_per_tok;
    let w_scale = strong_model.meta().weights_scale as f32;
    let norm_topk = strong_model.meta().norm_topk_prob;
    let (cpu_ids, cpu_wts) = ds41_cpu_router_sqrt_softplus_topk_f32(
        &test_logits,
        None,
        None,
        None,
        Some(&tier_bias),
        1,
        ne,
        nu,
        norm_topk,
        w_scale,
    );
    let logits_gpu = GpuBuffer::alloc(&rt, (ne * 4).max(256)).expect("logits_gpu");
    let bias_gpu = GpuBuffer::alloc(&rt, (ne * 4).max(256)).expect("bias_gpu");
    let ids_gpu = GpuBuffer::alloc(&rt, (nu * 4).max(256)).expect("ids_gpu");
    let wts_gpu = GpuBuffer::alloc(&rt, (nu * 4).max(256)).expect("wts_gpu");
    logits_gpu
        .copy_from_slice_sync(0, &encode_f32_bytes(&test_logits))
        .expect("upload logits");
    bias_gpu
        .copy_from_slice_sync(0, &encode_f32_bytes(&tier_bias))
        .expect("upload bias");
    ds41_k
        .launch_router_sqrt_softplus_topk_f32(
            rt.compute_stream,
            Ds41RouterTopkParams {
                logits: logits_gpu.dev_ptr(),
                bias: None,
                vl_bias: None,
                is_img: None,
                route_bias: Some(bias_gpu.dev_ptr()),
                top_ids: ids_gpu.dev_ptr(),
                top_weights: Some(wts_gpu.dev_ptr()),
                num_tokens: 1,
                num_experts: ne as u32,
                top_k: nu as u32,
                norm_topk,
                weights_scale: w_scale,
            },
        )
        .expect("launch router");
    rt.blocking_sync_compute().expect("sync router");
    let mut gpu_ids = vec![0i32; nu];
    let mut gpu_wts = vec![0.0f32; nu];
    rt.copy_dtoh_sync(&mut gpu_ids, ids_gpu.dev_ptr())
        .expect("copy ids");
    rt.copy_dtoh_sync(&mut gpu_wts, wts_gpu.dev_ptr())
        .expect("copy wts");
    assert_eq!(gpu_ids, cpu_ids);
    let raw_scores: Vec<f32> = gpu_ids
        .iter()
        .map(|&id| {
            let xv = test_logits[id as usize];
            let sp = if xv > 20.0 { xv } else { xv.exp().ln_1p() };
            sp.sqrt()
        })
        .collect();
    let sum_raw: f32 = raw_scores.iter().sum();
    for j in 0..nu {
        let exp_w = if norm_topk {
            (raw_scores[j] / (sum_raw + 1e-20)) * w_scale
        } else {
            raw_scores[j] * w_scale
        };
        assert!((gpu_wts[j] - cpu_wts[j]).abs() < 1e-6);
        assert!(
            (gpu_wts[j] - exp_w).abs() < 1e-6,
            "router output weight {j} must remain unbiased: got {} expected {exp_w}",
            gpu_wts[j]
        );
    }
}

#[test]
fn oracle_warm_ram_unaligned_park_eviction_fallback_and_cancel() {
    let bundle = build_synthetic_ds41_bundle("warm_park_cancel");
    let rt = CudaRuntime::new(0).expect("cuda runtime");
    let ds41_k = DeepSeekV4Kernels::load(&rt, None).expect("ds41 kernels");
    let sm89_k = Sm89Kernels::load(&rt, None).expect("sm89 kernels");
    let gemm = Arc::new(NvrtcGemmBackend::new(&rt, None).expect("nvrtc gemm"));

    let mut hmb_cfg = HostMemoryBrokerConfig::manual();
    hmb_cfg.max_ram_override = Some(64 << 20);
    let host_broker = HostMemoryBroker::new(hmb_cfg);

    let mut opts = DeepSeekV4LoadOptions::new(&bundle.gguf_path, &bundle.exl3_path);
    opts.exl3_mirror = Some(bundle.mirror_path.clone());
    opts.rank_path = Some(bundle.rank_path.clone());
    opts.engram_paths = vec![bundle.engram_dir.clone()];
    opts.dspark_gguf = Some(bundle.dspark_gguf_path.clone());
    opts.dspark_exl3 = Some(bundle.dspark_exl3_path.clone());
    opts.route_bias = 0.5;
    opts.route_bias_file = 0.3;
    opts.expert_cache_slots = Some(10);
    opts.max_ram_bytes = Some(64 << 20);
    opts.max_vram_arena_bytes = Some(2 * VRAM_BROKER_SLAB_BYTES);
    opts.max_context_len = 1024;
    opts.max_slots = 2;
    opts.host_broker = Some(Arc::clone(&host_broker));
    opts.ds41_kernels = Some(Arc::clone(&ds41_k));
    opts.sm89_kernels = Some(Arc::clone(&sm89_k));
    opts.gemm = Some(Arc::clone(&gemm));
    opts.runtime = Some(Arc::clone(&rt));

    let mut model = DeepSeekV4Model::load(opts).expect("load ds41 model");

    let prompt_300: Vec<u32> = (0..300).map(|i| ((i * 7 + 5) % 58) as u32).collect();
    for ch in prompt_300[..256].chunks(64) {
        let _ = model.prefill_chunk(0, ch, &[]).expect("prefill 64 chunk");
    }
    assert_eq!(model.seq_len(0), 256);
    let p256 = model.export_kv_page(0, 0).expect("export page 0 @ 256");
    let st256 = model.export_running_state(0).expect("export state @ 256");

    let pre = model
        .prefill_chunk(0, &prompt_300[256..], &[])
        .expect("prefill tail 44 to 300 unaligned tokens");
    assert_eq!(model.seq_len(0), 300);
    let page0 = model.export_kv_page(0, 0).expect("export page 0");
    let page1 = model.export_kv_page(0, 1).expect("export page 1");
    let state300 = model
        .export_running_state(0)
        .expect("export running state 300");
    assert_eq!(state300.token_count, 300);

    let t0 = pre.argmax_token.min(57);
    let d1 = model.decode_one(0, t0, true).expect("decode step 0");
    assert_eq!(model.seq_len(0), 301);
    let t1 = d1.argmax_token.min(57);

    let (dh, dm) = model.expert_cache_decode_stats().expect("decode stats");
    assert!(dh + dm > 0);
    let exp_dec_pct = (dh as f64 / (dh + dm) as f64 * 100.0) as f32;
    assert!(
        (model.expert_hit_pct() - exp_dec_pct).abs() < 1e-4,
        "expert_hit_pct {} should match decode hit pct {exp_dec_pct}",
        model.expert_hit_pct()
    );

    assert!(
        model
            .clone_seq_prefix(0, 1, model.seq_len(0))
            .expect("clone 301 tokens to slot 1")
    );
    let ref_out = model.decode_one(1, t1, true).expect("ref decode");
    let ref_tok = ref_out.argmax_token;
    let ref_logits = ref_out.logits_f32.expect("ref logits");
    model.reset_seq(1).expect("reset slot 1");

    let freed = model.demote_to_warm_ram().expect("demote_to_warm_ram");
    assert!(freed > 0);
    assert!(model.is_demoted());
    assert!(
        host_broker.snapshot().tier_bytes[EvictionTier::WarmRamStandby.as_index()] > 0,
        "warm shadow must remain allocated inside tight RAM cap"
    );

    let restored = model
        .promote_from_warm_ram()
        .expect("promote_from_warm_ram");
    assert!(restored > 0);
    assert!(!model.is_demoted());
    assert_eq!(model.seq_len(0), 301);

    let rb_table = model
        .route_bias_table_snapshot()
        .expect("route_bias_table_snapshot after promote")
        .expect("route_bias_gpu reallocated on promote");
    let (in_vram, in_ram) = model.expert_tier_snapshot();
    for flat in 0..rb_table.len() {
        if in_vram[flat] {
            assert!((rb_table[flat] - 0.5).abs() < 1e-6);
        } else if in_ram[flat] {
            assert!(rb_table[flat].abs() < 1e-6);
        } else {
            assert!((rb_table[flat] + 0.3).abs() < 1e-6);
        }
    }

    let post_out = model.decode_one(0, t1, true).expect("post-promote decode");
    assert_eq!(post_out.argmax_token, ref_tok);
    let post_cos = cosine_similarity(
        post_out.logits_f32.as_ref().expect("post logits"),
        &ref_logits,
    );
    assert!(
        post_cos >= 0.99999,
        "post-promote unaligned cosine {post_cos} < 0.99999"
    );

    assert!(
        model
            .rewind_seq(0, 301)
            .expect("rewind slot 0 to 301 before eviction test")
    );
    let _ = model.demote_to_warm_ram().expect("second demote");
    let evicted_warm = host_broker.evict_tier_bytes(EvictionTier::WarmRamStandby, usize::MAX);
    assert!(evicted_warm > 0, "expected WarmRamStandby shadow eviction");
    let promoted_disk = model
        .promote_from_warm_ram()
        .expect("promote with disk fallback after warm shadow eviction");
    assert!(promoted_disk > 0);
    assert!(!model.is_demoted());
    assert_eq!(model.seq_len(0), 301);

    let fb_out = model
        .decode_one(0, t1, true)
        .expect("post-disk-fallback decode");
    assert_eq!(fb_out.argmax_token, ref_tok);
    let fb_cos = cosine_similarity(fb_out.logits_f32.as_ref().expect("fb logits"), &ref_logits);
    assert!(
        fb_cos >= 0.99999,
        "post-disk-fallback cosine {fb_cos} < 0.99999"
    );

    model.reset_seq(0).expect("reset before restore 300");
    assert_eq!(model.seq_len(0), 0);
    let restored_len = model
        .restore_kv_pages_and_state(0, 0, &[page0.as_slice(), page1.as_slice()], &state300)
        .expect("restore 300 tokens");
    assert_eq!(restored_len, 300);
    assert_eq!(model.seq_len(0), 300);
    let after_restore = model
        .decode_one(0, t0, true)
        .expect("decode after restore 300");
    assert_eq!(after_restore.argmax_token, d1.argmax_token);
    let r_cos = cosine_similarity(
        after_restore.logits_f32.as_ref().expect("restored logits"),
        d1.logits_f32.as_ref().expect("d1 logits"),
    );
    assert!(
        r_cos >= 0.99999,
        "restored 300-token decode cosine {r_cos} < 0.99999"
    );

    model
        .reset_seq(0)
        .expect("reset for aligned restore+rewind");
    let r256 = model
        .restore_kv_pages_and_state(0, 0, &[p256.as_slice()], &st256)
        .expect("restore 256");
    assert_eq!(r256, 256);
    let _ = model
        .prefill_chunk(0, &prompt_300[256..276], &[])
        .expect("prefill tail 20 tokens");
    assert_eq!(model.seq_len(0), 276);
    assert!(
        model
            .rewind_seq(0, 256)
            .expect("rewind back to restored page boundary 256"),
        "expected rewind_seq(0, 256) to succeed via preserved restored checkpoint"
    );
    assert_eq!(model.seq_len(0), 256);

    let short_ref = model
        .prefill_chunk(1, &prompt_300[..8], &[])
        .expect("short ref prefill");
    model.reset_seq(0).expect("reset before cancel test");
    let cancel_flag = Arc::new(AtomicBool::new(true));
    model.set_cancel_flag(Some(Arc::clone(&cancel_flag)));
    let cancel_res = model.prefill_chunk(0, &prompt_300, &[]);
    model.set_cancel_flag(None);
    assert!(
        matches!(cancel_res, Err(ModelError::Cancelled)),
        "expected Err(ModelError::Cancelled), got {cancel_res:?}"
    );
    model.reset_seq(0).expect("reset slot 0 after cancel");
    let clean_after_cancel = model
        .prefill_chunk(0, &prompt_300[..8], &[])
        .expect("clean prefill after cancel");
    assert_eq!(clean_after_cancel.argmax_token, short_ref.argmax_token);
    let c_cos = cosine_similarity(
        clean_after_cancel
            .logits_f32
            .as_ref()
            .expect("clean logits"),
        short_ref.logits_f32.as_ref().expect("short ref logits"),
    );
    assert!(
        c_cos >= 0.99999,
        "post-cancel reuse cosine {c_cos} < 0.99999"
    );
}

#[test]
fn oracle_batched_b2_decode_and_paired_dspark_spec_parity() {
    let bundle = build_synthetic_ds41_bundle("b2_decode_spec");
    let rt = CudaRuntime::new(0).expect("cuda runtime");
    let ds41_k = DeepSeekV4Kernels::load(&rt, None).expect("ds41 kernels");
    let sm89_k = Sm89Kernels::load(&rt, None).expect("sm89 kernels");
    let gemm = Arc::new(NvrtcGemmBackend::new(&rt, None).expect("nvrtc gemm"));

    let mut opts = DeepSeekV4LoadOptions::new(&bundle.gguf_path, &bundle.exl3_path);
    opts.exl3_mirror = Some(bundle.mirror_path.clone());
    opts.rank_path = Some(bundle.rank_path.clone());
    opts.engram_paths = vec![bundle.engram_dir.clone()];
    opts.dspark_gguf = Some(bundle.dspark_gguf_path.clone());
    opts.dspark_exl3 = Some(bundle.dspark_exl3_path.clone());
    opts.lora_path = Some(bundle.lora_path.clone());
    opts.expert_cache_slots = Some(12);
    opts.max_vram_arena_bytes = Some(2 * VRAM_BROKER_SLAB_BYTES);
    opts.max_context_len = 1024;
    opts.max_slots = 4;
    opts.ds41_kernels = Some(Arc::clone(&ds41_k));
    opts.sm89_kernels = Some(Arc::clone(&sm89_k));
    opts.gemm = Some(Arc::clone(&gemm));
    opts.runtime = Some(Arc::clone(&rt));

    let mut model = DeepSeekV4Model::load(opts).expect("load B=2 model");
    assert!(model.has_neural_drafter());

    let prompt_a: Vec<u32> = (0..13).map(|i| ((i * 5 + 3) % 58) as u32).collect();
    let prompt_b: Vec<u32> = (0..27).map(|i| ((i * 11 + 7) % 58) as u32).collect();

    let pre_a = model.prefill_chunk(0, &prompt_a, &[]).expect("prefill A");
    let pre_b = model.prefill_chunk(2, &prompt_b, &[]).expect("prefill B");
    assert!(
        model
            .clone_seq_prefix(0, 1, prompt_a.len())
            .expect("clone A -> slot 1")
    );
    assert!(
        model
            .clone_seq_prefix(2, 3, prompt_b.len())
            .expect("clone B -> slot 3")
    );

    let mut seq_toks_a = vec![pre_a.argmax_token];
    let mut seq_logits_a = Vec::new();
    let mut cur_a = pre_a.argmax_token;
    for _ in 0..4 {
        let out = model.decode_one(1, cur_a, true).expect("ref decode A");
        cur_a = out.argmax_token;
        seq_toks_a.push(cur_a);
        seq_logits_a.push(out.logits_f32.expect("ref logits A"));
    }

    let mut seq_toks_b = vec![pre_b.argmax_token];
    let mut seq_logits_b = Vec::new();
    let mut cur_b = pre_b.argmax_token;
    for _ in 0..4 {
        let out = model.decode_one(3, cur_b, true).expect("ref decode B");
        cur_b = out.argmax_token;
        seq_toks_b.push(cur_b);
        seq_logits_b.push(out.logits_f32.expect("ref logits B"));
    }

    let mut ba = pre_a.argmax_token;
    let mut bb = pre_b.argmax_token;
    for step in 0..2 {
        let outs = model
            .decode_batch(
                &[
                    StepBatchItem {
                        seq_slot: 0,
                        token: ba,
                        banned_tokens: &[],
                    },
                    StepBatchItem {
                        seq_slot: 2,
                        token: bb,
                        banned_tokens: &[],
                    },
                ],
                true,
            )
            .expect("decode_batch B=2");
        assert_eq!(outs.len(), 2);
        assert_eq!(
            outs[0].argmax_token,
            seq_toks_a[step + 1],
            "decode_batch slot 0 mismatch at step {step}"
        );
        assert_eq!(
            outs[1].argmax_token,
            seq_toks_b[step + 1],
            "decode_batch slot 2 mismatch at step {step}"
        );
        let cos_a = cosine_similarity(
            outs[0].logits_f32.as_ref().expect("batch logits A"),
            &seq_logits_a[step],
        );
        let cos_b = cosine_similarity(
            outs[1].logits_f32.as_ref().expect("batch logits B"),
            &seq_logits_b[step],
        );
        assert!(
            cos_a >= 0.99999 && cos_b >= 0.99999,
            "decode_batch step {step} cosine ({cos_a}, {cos_b}) < 0.99999"
        );
        ba = outs[0].argmax_token;
        bb = outs[1].argmax_token;
    }

    assert!(
        model
            .rewind_seq(0, prompt_a.len())
            .expect("rewind slot 0 before paired spec")
    );
    assert!(
        model
            .rewind_seq(2, prompt_b.len())
            .expect("rewind slot 2 before paired spec")
    );
    let mut spec_gen_a = vec![pre_a.argmax_token];
    let mut spec_gen_b = vec![pre_b.argmax_token];
    let mut anchor_a = pre_a.argmax_token;
    let mut anchor_b = pre_b.argmax_token;
    let mut total_drafted = 0usize;

    while spec_gen_a.len() < seq_toks_a.len() && spec_gen_b.len() < seq_toks_b.len() {
        let rem_a = seq_toks_a.len() - spec_gen_a.len();
        let rem_b = seq_toks_b.len() - spec_gen_b.len();
        let (ra, rb) = model
            .speculative_pair_b2_greedy_with_stops(
                0,
                anchor_a,
                rem_a.min(4),
                &[],
                &[],
                2,
                anchor_b,
                rem_b.min(4),
                &[],
                &[],
            )
            .expect("speculative_pair_b2_greedy_with_stops");
        total_drafted += ra.drafted_count + rb.drafted_count;
        spec_gen_a.extend_from_slice(&ra.emitted_tokens);
        spec_gen_b.extend_from_slice(&rb.emitted_tokens);
        anchor_a = ra.next_anchor;
        anchor_b = rb.next_anchor;
    }
    assert!(
        total_drafted > 0,
        "expected DSpark to draft tokens during B=2 paired speculative decode"
    );
    let cmp_a = spec_gen_a.len().min(seq_toks_a.len());
    let cmp_b = spec_gen_b.len().min(seq_toks_b.len());
    assert_eq!(
        &spec_gen_a[..cmp_a],
        &seq_toks_a[..cmp_a],
        "B=2 paired spec slot 0 tokens diverged from sequential single-slot"
    );
    assert_eq!(
        &spec_gen_b[..cmp_b],
        &seq_toks_b[..cmp_b],
        "B=2 paired spec slot 2 tokens diverged from sequential single-slot"
    );
}

#[test]
fn synthetic_deepseek_v4_profile_timestamps_expert_map_and_roofline() {
    let bundle = build_synthetic_ds41_bundle("profile_timestamps");
    let rt = CudaRuntime::new(0).expect("cuda runtime");
    let ds41_k = DeepSeekV4Kernels::load(&rt, None).expect("ds41 kernels");
    let sm89_k = Sm89Kernels::load(&rt, None).expect("sm89 kernels");
    let gemm = Arc::new(NvrtcGemmBackend::new(&rt, None).expect("nvrtc gemm"));

    let mut opts = DeepSeekV4LoadOptions::new(&bundle.gguf_path, &bundle.exl3_path);
    opts.exl3_mirror = Some(bundle.mirror_path.clone());
    opts.rank_path = Some(bundle.rank_path.clone());
    opts.engram_paths = vec![bundle.engram_dir.clone()];
    opts.dspark_gguf = Some(bundle.dspark_gguf_path.clone());
    opts.dspark_exl3 = Some(bundle.dspark_exl3_path.clone());
    opts.lora_path = Some(bundle.lora_path.clone());
    opts.expert_cache_slots = Some(8);
    opts.max_vram_arena_bytes = Some(2 * VRAM_BROKER_SLAB_BYTES);
    opts.max_context_len = 512;
    opts.max_slots = 2;
    opts.ds41_kernels = Some(Arc::clone(&ds41_k));
    opts.sm89_kernels = Some(Arc::clone(&sm89_k));
    opts.gemm = Some(Arc::clone(&gemm));
    opts.runtime = Some(Arc::clone(&rt));

    let mut model = DeepSeekV4Model::load(opts).expect("load profile_timestamps model");
    assert!(!ModelBackend::profile_timestamps_enabled(&model));

    let prompt: Vec<u32> = (0..16).map(|i| ((i * 7 + 3) % 58) as u32).collect();
    let pre_off = model.prefill_chunk(0, &prompt, &[]).expect("prefill off");
    let d1_off = model
        .decode_one(0, pre_off.argmax_token, true)
        .expect("decode1 off");
    let d2_off = model
        .decode_one(0, d1_off.argmax_token, true)
        .expect("decode2 off");
    let prop_off = model
        .draft_proposal(0, d2_off.argmax_token, 3)
        .expect("draft off");
    let ver_off = model
        .verify_proposal(0, &prop_off, 0.0, 1.0, &[])
        .expect("verify off");

    let detail_off = ModelBackend::profile_detail(&model).expect("profile_detail off");
    assert!(!detail_off.profile_timestamps_enabled);
    assert_eq!(detail_off.gpu_phases.decode_k1_steps, 0);
    assert_eq!(detail_off.gpu_phases.verify_steps, 0);
    assert!(detail_off.decode_wall_ns > 0);
    assert!(detail_off.roofline.avg_gpu_bytes_per_step > 0);
    assert!(detail_off.roofline.achieved_vram_gb_s_wall > 0.0);
    assert_eq!(detail_off.expert_map.len(), model.meta().num_layers);
    assert!(
        detail_off
            .expert_map
            .iter()
            .any(|e| e.decode_vram_hits > 0 || e.decode_ram_hits > 0 || e.decode_disk_misses > 0)
    );

    model.reset_seq(0).expect("reset seq 0");
    ModelBackend::reset_profile_detail(&mut model);
    let cleared = ModelBackend::profile_detail(&model).expect("cleared detail");
    assert_eq!(cleared.decode_wall_ns, 0);
    assert_eq!(cleared.roofline.total_gpu_bytes, 0);
    assert_eq!(cleared.gpu_phases.decode_k1_steps, 0);

    assert!(ModelBackend::set_profile_timestamps(&mut model, true));
    assert!(ModelBackend::profile_timestamps_enabled(&model));

    let pre_on = model.prefill_chunk(0, &prompt, &[]).expect("prefill on");
    assert_eq!(pre_on.argmax_token, pre_off.argmax_token);
    let d1_on = model
        .decode_one(0, pre_on.argmax_token, true)
        .expect("decode1 on");
    assert_eq!(d1_on.argmax_token, d1_off.argmax_token);
    let d2_on = model
        .decode_one(0, d1_on.argmax_token, true)
        .expect("decode2 on");
    assert_eq!(d2_on.argmax_token, d2_off.argmax_token);
    let prop_on = model
        .draft_proposal(0, d2_on.argmax_token, 3)
        .expect("draft on");
    assert_eq!(prop_on.tokens(), prop_off.tokens());
    let ver_on = model
        .verify_proposal(0, &prop_on, 0.0, 1.0, &[])
        .expect("verify on");
    assert_eq!(ver_on.accepted_tokens, ver_off.accepted_tokens);
    assert_eq!(ver_on.bonus_token, ver_off.bonus_token);

    let detail = ModelBackend::profile_detail(&model).expect("profile_detail on");
    assert!(detail.profile_timestamps_enabled);
    assert_eq!(detail.gpu_phases.decode_k1_steps, 2);
    assert_eq!(detail.gpu_phases.verify_steps, 1);
    assert!(detail.gpu_phases.step_gpu_total_us > 0.0);
    assert!(detail.gpu_phases.sdsa_us > 0.0);
    assert!(detail.gpu_phases.mlp_us > 0.0);
    assert!(detail.gpu_phases.moe_router_us > 0.0);
    assert!(detail.gpu_phases.shexp_us > 0.0);
    assert!(detail.gpu_phases.moe_gpu_us > 0.0);
    assert!(detail.gpu_phases.moe_finish_us > 0.0);
    assert!(detail.gpu_phases.lm_head_us > 0.0);
    assert_eq!(detail.gpu_phases.draft_steps, 1);
    assert!(detail.gpu_phases.draft_backbone_us > 0.0);
    assert!(detail.gpu_phases.draft_head_us > 0.0);
    assert_eq!(detail.gpu_phases.draft_head_mode, "dspark_markov_conf");

    assert_eq!(detail.layers.len(), model.meta().num_layers);
    for ly in &detail.layers {
        assert_eq!(ly.calls, 3);
        assert!(ly.total_us > 0.0);
        assert!(ly.sdsa_us > 0.0);
        assert!(ly.mlp_us > 0.0);
        assert!(ly.max_total_us + 1e-6 >= ly.total_us);
    }

    assert_eq!(detail.expert_map.len(), model.meta().num_layers);
    for em in &detail.expert_map {
        assert_eq!(em.role, "backbone");
        assert_eq!(em.total_experts, model.meta().num_experts);
    }

    assert!(detail.roofline.avg_gpu_bytes_per_step > 0);
    assert!(detail.roofline.achieved_vram_gb_s_gpu_active > 0.0);
    assert!(detail.roofline.achieved_vram_gb_s_wall > 0.0);
    if rt.info.mem_clock_khz > 0 && rt.info.mem_bus_width_bits > 0 {
        assert!(detail.roofline.vram_roofline_gb_s > 0.0);
        assert!(detail.roofline.vram_roofline_util_pct > 0.0);
    }

    ModelBackend::reset_profile_detail(&mut model);
    let after_reset = ModelBackend::profile_detail(&model).expect("after_reset");
    assert_eq!(after_reset.gpu_phases.decode_k1_steps, 0);
    assert_eq!(after_reset.gpu_phases.verify_steps, 0);
    assert_eq!(after_reset.gpu_phases.draft_steps, 0);
    assert_eq!(after_reset.roofline.total_gpu_bytes, 0);
    assert_eq!(after_reset.decode_wall_ns, 0);
    for ly in &after_reset.layers {
        assert_eq!(ly.calls, 0);
    }
}

#[test]
fn oracle_cuda_graph_vs_eager_trunk_dspark_parity_and_invalidation() {
    let bundle = build_synthetic_ds41_bundle("graph_vs_eager");
    let rt = CudaRuntime::new(0).expect("cuda runtime");
    let ds41_k = DeepSeekV4Kernels::load(&rt, None).expect("ds41 kernels");
    let sm89_k = Sm89Kernels::load(&rt, None).expect("sm89 kernels");
    let gemm = Arc::new(NvrtcGemmBackend::new(&rt, None).expect("nvrtc gemm"));
    let caps = HardwareCaps::detect();
    let shared_bell = SharedMoeBell::from_topology(&caps.cpu).expect("shared bell");

    let make_opts = || -> DeepSeekV4LoadOptions {
        let mut opts = DeepSeekV4LoadOptions::new(&bundle.gguf_path, &bundle.exl3_path);
        opts.exl3_mirror = Some(bundle.mirror_path.clone());
        opts.rank_path = Some(bundle.rank_path.clone());
        opts.engram_paths = vec![bundle.engram_dir.clone()];
        opts.dspark_gguf = Some(bundle.dspark_gguf_path.clone());
        opts.dspark_exl3 = Some(bundle.dspark_exl3_path.clone());
        opts.lora_path = Some(bundle.lora_path.clone());
        opts.lora_scale = 0.75;
        opts.dense_requant_q6k = true;
        opts.route_bias = 0.5;
        opts.route_bias_file = 0.3;
        opts.expert_cache_slots = Some(8);
        opts.max_vram_arena_bytes = Some(3 * VRAM_BROKER_SLAB_BYTES);
        opts.max_context_len = 1024;
        opts.max_slots = 2;
        opts.shared_bell = Some(Arc::clone(&shared_bell));
        opts.ds41_kernels = Some(Arc::clone(&ds41_k));
        opts.sm89_kernels = Some(Arc::clone(&sm89_k));
        opts.gemm = Some(Arc::clone(&gemm));
        opts.runtime = Some(Arc::clone(&rt));
        opts
    };

    let mut graph_model = DeepSeekV4Model::load(make_opts()).expect("load graph model");
    let mut eager_model = DeepSeekV4Model::load(make_opts()).expect("load eager model");
    assert!(graph_model.cuda_graphs_enabled());
    eager_model.set_cuda_graphs_enabled(false);
    assert!(!eager_model.cuda_graphs_enabled());

    let prompt: Vec<u32> = (0..254).map(|i| ((i * 5 + 3) % 58) as u32).collect();
    let g_pre = graph_model
        .prefill_chunk(0, &prompt, &[])
        .expect("graph prefill");
    let e_pre = eager_model
        .prefill_chunk(0, &prompt, &[])
        .expect("eager prefill");
    assert_eq!(g_pre.argmax_token, e_pre.argmax_token);

    let mut tok = g_pre.argmax_token.min(57);
    for step in 0..6 {
        let g_out = graph_model.decode_one(0, tok, true).expect("graph decode");
        let e_out = eager_model.decode_one(0, tok, true).expect("eager decode");
        assert_eq!(g_out.argmax_token, e_out.argmax_token, "decode step {step}");
        let g_logits = g_out.logits_f32.as_ref().expect("g logits");
        let e_logits = e_out.logits_f32.as_ref().expect("e logits");
        let cos = cosine_similarity(g_logits, e_logits);
        let diff = max_abs_diff(g_logits, e_logits);
        assert!(
            cos >= 0.99999 && diff < 5.0e-4,
            "graph vs eager decode step {step} cos={cos} max_abs_diff={diff}"
        );
        tok = g_out.argmax_token.min(57);
    }

    let (hits_after_m1, misses_after_m1, _) = graph_model.cuda_graph_stats();
    assert!(
        hits_after_m1 > 0 && misses_after_m1 > 0,
        "expected trunk graph hits and misses > 0, got ({hits_after_m1}, {misses_after_m1})"
    );
    assert_eq!(eager_model.cuda_graph_stats(), (0, 0, 0));

    for round in 0..3 {
        let g_prop = graph_model
            .draft_proposal(0, tok, 5)
            .expect("graph draft_proposal");
        let e_prop = eager_model
            .draft_proposal(0, tok, 5)
            .expect("eager draft_proposal");
        assert_eq!(
            g_prop.tokens(),
            e_prop.tokens(),
            "DSpark draft mismatch at round {round}"
        );
        let g_ver = graph_model
            .verify_proposal(0, &g_prop, 0.0, 1.0, &[])
            .expect("graph verify");
        let e_ver = eager_model
            .verify_proposal(0, &e_prop, 0.0, 1.0, &[])
            .expect("eager verify");
        assert_eq!(g_ver.accepted_tokens, e_ver.accepted_tokens);
        assert_eq!(g_ver.bonus_token, e_ver.bonus_token);
        tok = g_ver.bonus_token.min(57);
    }

    let (dsp_hits, dsp_misses, _) = graph_model
        .dspark_drafter()
        .expect("dspark")
        .cuda_graph_stats();
    assert!(
        dsp_hits >= 2 && dsp_misses == 1,
        "expected DSpark graph hits>=2 and misses==1, got ({dsp_hits}, {dsp_misses})"
    );

    let _ = graph_model
        .draft_proposal(0, tok, 5)
        .expect("prime graph reject");
    let _ = eager_model
        .draft_proposal(0, tok, 5)
        .expect("prime eager reject");
    let bad_chain = DraftProposal::Chain {
        tokens: vec![57, 56, 55, 54],
        proposal_probs: Some(vec![0.95; 4]),
    };
    let g_rej = graph_model
        .verify_proposal(0, &bad_chain, 0.0, 1.0, &[])
        .expect("graph forced reject");
    let e_rej = eager_model
        .verify_proposal(0, &bad_chain, 0.0, 1.0, &[])
        .expect("eager forced reject");
    assert_eq!(g_rej.accepted_tokens, e_rej.accepted_tokens);
    assert_eq!(g_rej.bonus_token, e_rej.bonus_token);
    tok = g_rej.bonus_token.min(57);

    graph_model
        .swap_lora(None, 0.0)
        .expect("graph swap_lora off");
    eager_model
        .swap_lora(None, 0.0)
        .expect("eager swap_lora off");
    let (_, _, inv_after_lora) = graph_model.cuda_graph_stats();
    assert!(inv_after_lora >= 1);

    let _ = graph_model
        .shrink_vram_bytes(VRAM_BROKER_SLAB_BYTES)
        .expect("graph shrink");
    let _ = graph_model
        .regrow_vram_bytes(2 * VRAM_BROKER_SLAB_BYTES)
        .expect("graph regrow");
    let _ = graph_model.demote_to_warm_ram().expect("graph demote");
    let _ = graph_model.promote_from_warm_ram().expect("graph promote");
    let _ = eager_model
        .shrink_vram_bytes(VRAM_BROKER_SLAB_BYTES)
        .expect("eager shrink");
    let _ = eager_model
        .regrow_vram_bytes(2 * VRAM_BROKER_SLAB_BYTES)
        .expect("eager regrow");
    let _ = eager_model.demote_to_warm_ram().expect("eager demote");
    let _ = eager_model.promote_from_warm_ram().expect("eager promote");
    assert!(graph_model.cuda_graphs_enabled());
    assert!(!eager_model.cuda_graphs_enabled());

    for step in 0..3 {
        let g_out = graph_model
            .decode_one(0, tok, true)
            .expect("graph post-promote decode");
        let e_out = eager_model
            .decode_one(0, tok, true)
            .expect("eager post-promote decode");
        assert_eq!(
            g_out.argmax_token, e_out.argmax_token,
            "post-promote step {step}"
        );
        let cos = cosine_similarity(
            g_out.logits_f32.as_ref().expect("g logits"),
            e_out.logits_f32.as_ref().expect("e logits"),
        );
        assert!(
            cos >= 0.99999,
            "post-promote step {step} cosine {cos} < 0.99999"
        );
        tok = g_out.argmax_token.min(57);
    }
    let (hits_post, _, _) = graph_model.cuda_graph_stats();
    assert!(hits_post > 0);
}
