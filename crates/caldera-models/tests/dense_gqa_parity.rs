#![forbid(unsafe_code)]

use caldera_cpu::f32_to_bf16;
use caldera_cuda::{
    CudaError, CudaRuntime, KernelLibrary, NvrtcGemmBackend, VramBroker, VramBrokerConfig,
};
use caldera_formats::GgufFile;
use caldera_hal::DType;
use caldera_models::{
    CpuDenseGqaBackend, DenseGqaModel, ModelBackend, ModelError, PrefixParkable, WarmRamStandby,
    cosine_similarity_f32,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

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

fn next_f32(seed: &mut u64, scale: f32) -> f32 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let u = ((*seed >> 32) as u32 as f32) / (u32::MAX as f32);
    (u * 2.0 - 1.0) * scale
}

fn align_up(v: usize, align: usize) -> usize {
    let rem = v % align;
    if rem == 0 { v } else { v + (align - rem) }
}

fn write_gguf_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn write_gguf_str_kv(out: &mut Vec<u8>, k: &str, v: &str) {
    write_gguf_str(out, k);
    out.extend_from_slice(&8u32.to_le_bytes());
    write_gguf_str(out, v);
}

fn write_gguf_u32_kv(out: &mut Vec<u8>, k: &str, v: u32) {
    write_gguf_str(out, k);
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&v.to_le_bytes());
}

fn write_gguf_f32_kv(out: &mut Vec<u8>, k: &str, v: f32) {
    write_gguf_str(out, k);
    out.extend_from_slice(&6u32.to_le_bytes());
    out.extend_from_slice(&v.to_le_bytes());
}

#[derive(Clone, Copy)]
struct SynthDenseCfg {
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_layers: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    context_length: usize,
    sliding_window: Option<usize>,
    qk_norm: bool,
    seed: u64,
}

fn write_synthetic_dense_gqa_gguf(path: &Path, cfg: SynthDenseCfg) {
    struct TensorSpec {
        name: String,
        dims: Vec<u64>,
        ggml_type: u32,
        data: Vec<u8>,
    }

    let mut seed = cfg.seed;
    let mk_bf16 = |s: &mut u64, name: String, rows: usize, cols: usize, scale: f32| -> TensorSpec {
        let mut data = Vec::with_capacity(rows * cols * 2);
        for _ in 0..(rows * cols) {
            data.extend_from_slice(&f32_to_bf16(next_f32(s, scale)).to_le_bytes());
        }
        TensorSpec {
            name,
            dims: vec![cols as u64, rows as u64],
            ggml_type: 30,
            data,
        }
    };
    let mk_norm = |s: &mut u64, name: String, len: usize| -> TensorSpec {
        let mut data = Vec::with_capacity(len * 4);
        for _ in 0..len {
            let v = 1.0 + next_f32(s, 0.15);
            data.extend_from_slice(&v.to_le_bytes());
        }
        TensorSpec {
            name,
            dims: vec![len as u64],
            ggml_type: 0,
            data,
        }
    };

    let h = cfg.hidden_size;
    let qd = cfg.num_q_heads * cfg.head_dim;
    let kvd = cfg.num_kv_heads * cfg.head_dim;
    let inter = cfg.intermediate_size;
    let v = cfg.vocab_size;

    let mut tensors = vec![
        mk_bf16(&mut seed, "token_embd.weight".into(), v, h, 0.25),
        mk_norm(&mut seed, "output_norm.weight".into(), h),
        mk_bf16(&mut seed, "output.weight".into(), v, h, 0.12),
    ];
    for l in 0..cfg.num_layers {
        let pfx = format!("blk.{l}");
        tensors.push(mk_norm(&mut seed, format!("{pfx}.attn_norm.weight"), h));
        tensors.push(mk_norm(&mut seed, format!("{pfx}.ffn_norm.weight"), h));
        tensors.push(mk_bf16(
            &mut seed,
            format!("{pfx}.attn_q.weight"),
            qd,
            h,
            0.15,
        ));
        tensors.push(mk_bf16(
            &mut seed,
            format!("{pfx}.attn_k.weight"),
            kvd,
            h,
            0.15,
        ));
        tensors.push(mk_bf16(
            &mut seed,
            format!("{pfx}.attn_v.weight"),
            kvd,
            h,
            0.15,
        ));
        tensors.push(mk_bf16(
            &mut seed,
            format!("{pfx}.attn_output.weight"),
            h,
            qd,
            0.12,
        ));
        if cfg.qk_norm {
            tensors.push(mk_norm(
                &mut seed,
                format!("{pfx}.attn_q_norm.weight"),
                cfg.head_dim,
            ));
            tensors.push(mk_norm(
                &mut seed,
                format!("{pfx}.attn_k_norm.weight"),
                cfg.head_dim,
            ));
        }
        tensors.push(mk_bf16(
            &mut seed,
            format!("{pfx}.ffn_gate.weight"),
            inter,
            h,
            0.12,
        ));
        tensors.push(mk_bf16(
            &mut seed,
            format!("{pfx}.ffn_up.weight"),
            inter,
            h,
            0.12,
        ));
        tensors.push(mk_bf16(
            &mut seed,
            format!("{pfx}.ffn_down.weight"),
            h,
            inter,
            0.12,
        ));
    }

    let kv_count: u64 = 12 + u64::from(cfg.sliding_window.is_some());
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&kv_count.to_le_bytes());

    write_gguf_str_kv(&mut out, "general.architecture", "qwen3");
    write_gguf_str_kv(&mut out, "general.name", "synth-dense-gqa");
    write_gguf_u32_kv(&mut out, "qwen3.vocab_size", v as u32);
    write_gguf_u32_kv(&mut out, "qwen3.embedding_length", h as u32);
    write_gguf_u32_kv(&mut out, "qwen3.feed_forward_length", inter as u32);
    write_gguf_u32_kv(&mut out, "qwen3.block_count", cfg.num_layers as u32);
    write_gguf_u32_kv(
        &mut out,
        "qwen3.attention.head_count",
        cfg.num_q_heads as u32,
    );
    write_gguf_u32_kv(
        &mut out,
        "qwen3.attention.head_count_kv",
        cfg.num_kv_heads as u32,
    );
    write_gguf_u32_kv(&mut out, "qwen3.attention.key_length", cfg.head_dim as u32);
    write_gguf_u32_kv(&mut out, "qwen3.context_length", cfg.context_length as u32);
    write_gguf_f32_kv(&mut out, "qwen3.attention.layer_norm_rms_epsilon", 1e-6);
    write_gguf_f32_kv(&mut out, "qwen3.rope.freq_base", 1_000_000.0);
    if let Some(w) = cfg.sliding_window {
        write_gguf_u32_kv(&mut out, "qwen3.attention.sliding_window", w as u32);
    }

    let mut data_off = 0u64;
    let mut offsets = Vec::with_capacity(tensors.len());
    for t in &tensors {
        data_off = align_up(data_off as usize, 32) as u64;
        offsets.push(data_off);
        data_off += t.data.len() as u64;
    }
    for (t, &off) in tensors.iter().zip(offsets.iter()) {
        write_gguf_str(&mut out, &t.name);
        out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for &d in &t.dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&t.ggml_type.to_le_bytes());
        out.extend_from_slice(&off.to_le_bytes());
    }
    let header_end = align_up(out.len(), 32);
    out.resize(header_end, 0);
    for (t, &off) in tensors.iter().zip(offsets.iter()) {
        let target = header_end + off as usize;
        if out.len() < target {
            out.resize(target, 0);
        }
        out.extend_from_slice(&t.data);
    }
    fs::write(path, out).unwrap();
}

#[test]
fn dense_gqa_prefix_parkable_v3_roundtrip_sm120_and_sm89() {
    let Ok(rt) = CudaRuntime::new(0) else {
        eprintln!("skipping dense_gqa prefix park test: no CUDA GPU");
        return;
    };
    let kl = Arc::new(KernelLibrary::load(&rt, None).unwrap());
    let gemm = Arc::new(NvrtcGemmBackend::new(&rt, None).unwrap());

    let dir = TempDir::new("dense_gqa_park");
    let gguf_path = dir.path.join("synth_park.gguf");
    write_synthetic_dense_gqa_gguf(
        &gguf_path,
        SynthDenseCfg {
            vocab_size: 256,
            hidden_size: 512,
            intermediate_size: 512,
            num_layers: 2,
            num_q_heads: 8,
            num_kv_heads: 4,
            head_dim: 128,
            context_length: 512,
            sliding_window: None,
            qk_norm: true,
            seed: 0x0102_0304_0506_0708,
        },
    );
    let gguf = GgufFile::open(&gguf_path).unwrap();

    for mode in ["sm120", "sm89_ptx"] {
        let broker = VramBroker::new(
            &rt,
            VramBrokerConfig {
                budget_bytes: Some(128 << 20),
                headroom_bytes: 0,
                slab_bytes: 16 << 20,
                enforce_live_headroom: false,
            },
        )
        .unwrap();
        let mut model = if mode == "sm120" {
            DenseGqaModel::open_backend_gguf(
                &rt,
                Arc::clone(&kl),
                Arc::clone(&gemm),
                Some(&broker),
                &gguf,
                512,
                2,
                Some(32 << 20),
            )
            .unwrap()
        } else {
            DenseGqaModel::open_backend_gguf_sm89_ptx(
                &rt,
                Some(&broker),
                &gguf,
                512,
                2,
                Some(32 << 20),
            )
            .unwrap()
        };

        assert!(model.as_prefix_parkable().is_some());
        let page_tokens = PrefixParkable::park_page_tokens(&model);
        assert_eq!(page_tokens, 64);
        assert_eq!(
            PrefixParkable::park_schema_hash(&model),
            model.topology().v3_schema_hash()
        );

        let prompt_len = page_tokens + 17;
        let prompt: Vec<u32> = (0..prompt_len as u32).map(|i| 1 + (i * 19) % 240).collect();
        let _ = model.prefill_chunk(0, &prompt, &[]).unwrap();
        assert_eq!(model.seq_len(0), prompt_len);

        let p0 = PrefixParkable::export_kv_page(&mut model, 0, 0).unwrap();
        let p1 = PrefixParkable::export_kv_page(&mut model, 0, 1).unwrap();
        let state = PrefixParkable::export_running_state(&mut model, 0).unwrap();
        assert_eq!(state.token_count, prompt_len);
        assert!(PrefixParkable::export_kv_page(&mut model, 0, 2).is_err());

        let ref_dec1 = model.decode_one(0, 77, true).unwrap();
        let ref_dec2 = model.decode_one(0, ref_dec1.argmax_token, true).unwrap();

        let restored_full =
            PrefixParkable::restore_kv_pages_and_state(&mut model, 1, 0, &[&p0, &p1], &state)
                .unwrap();
        assert_eq!(restored_full, prompt_len);
        assert_eq!(model.seq_len(1), prompt_len);
        let got_full1 = model.decode_one(1, 77, true).unwrap();
        let got_full2 = model.decode_one(1, got_full1.argmax_token, true).unwrap();
        let cos_full1 = cosine_similarity_f32(
            ref_dec1.logits_f32.as_ref().unwrap(),
            got_full1.logits_f32.as_ref().unwrap(),
        );
        let cos_full2 = cosine_similarity_f32(
            ref_dec2.logits_f32.as_ref().unwrap(),
            got_full2.logits_f32.as_ref().unwrap(),
        );
        eprintln!(
            "dense_gqa prefix_park ({mode}) full restore: cos1={cos_full1:.7} cos2={cos_full2:.7}"
        );
        assert_eq!(got_full1.argmax_token, ref_dec1.argmax_token);
        assert_eq!(got_full2.argmax_token, ref_dec2.argmax_token);
        assert!(cos_full1 >= 0.999999, "{mode} full cos1={cos_full1}");
        assert!(cos_full2 >= 0.999999, "{mode} full cos2={cos_full2}");

        let restored_partial =
            PrefixParkable::restore_kv_pages_and_state(&mut model, 0, 1, &[&p1], &state).unwrap();
        assert_eq!(restored_partial, prompt_len);
        let got_part1 = model.decode_one(0, 77, true).unwrap();
        let cos_part1 = cosine_similarity_f32(
            ref_dec1.logits_f32.as_ref().unwrap(),
            got_part1.logits_f32.as_ref().unwrap(),
        );
        eprintln!("dense_gqa prefix_park ({mode}) keep_pages=1 restore: cos1={cos_part1:.7}");
        assert_eq!(got_part1.argmax_token, ref_dec1.argmax_token);
        assert!(cos_part1 >= 0.999999, "{mode} partial cos1={cos_part1}");

        let mut bad_state = state.clone();
        bad_state.running_state_bytes[10] ^= 0xff;
        assert!(
            PrefixParkable::restore_kv_pages_and_state(&mut model, 1, 0, &[&p0, &p1], &bad_state)
                .is_err()
        );
        assert!(
            PrefixParkable::restore_kv_pages_and_state(&mut model, 1, 0, &[&p0], &state).is_err()
        );
        assert!(
            PrefixParkable::restore_kv_pages_and_state(
                &mut model,
                1,
                0,
                &[&p0[..p0.len() - 4], &p1],
                &state
            )
            .is_err()
        );

        model.reset_seq(0).unwrap();
        model.reset_seq(1).unwrap();
        drop(model);
        assert_eq!(broker.snapshot().total_leased_slabs(), 0);
        let _ = broker.release_all_free_slabs().unwrap();
    }
}

#[test]
fn dense_gqa_warm_ram_standby_and_oom_zero_leak() {
    let Ok(rt) = CudaRuntime::new(0) else {
        eprintln!("skipping dense_gqa warm_ram test: no CUDA GPU");
        return;
    };
    let kl = Arc::new(KernelLibrary::load(&rt, None).unwrap());
    let gemm = Arc::new(NvrtcGemmBackend::new(&rt, None).unwrap());

    let dir = TempDir::new("dense_gqa_warm");
    let gguf_path = dir.path.join("synth_warm.gguf");
    write_synthetic_dense_gqa_gguf(
        &gguf_path,
        SynthDenseCfg {
            vocab_size: 256,
            hidden_size: 256,
            intermediate_size: 512,
            num_layers: 2,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 64,
            context_length: 256,
            sliding_window: None,
            qk_norm: true,
            seed: 0x1122_3344_5566_7788,
        },
    );
    let gguf = GgufFile::open(&gguf_path).unwrap();

    for mode in ["sm120", "sm89_ptx"] {
        let broker = VramBroker::new(
            &rt,
            VramBrokerConfig {
                budget_bytes: Some(32 << 20),
                headroom_bytes: 0,
                slab_bytes: 16 << 20,
                enforce_live_headroom: false,
            },
        )
        .unwrap();
        let mut model = if mode == "sm120" {
            DenseGqaModel::open_backend_gguf(
                &rt,
                Arc::clone(&kl),
                Arc::clone(&gemm),
                Some(&broker),
                &gguf,
                256,
                2,
                Some(32 << 20),
            )
            .unwrap()
        } else {
            DenseGqaModel::open_backend_gguf_sm89_ptx(
                &rt,
                Some(&broker),
                &gguf,
                256,
                2,
                Some(32 << 20),
            )
            .unwrap()
        };

        assert!(model.as_warm_ram_standby().is_some());
        assert!(!WarmRamStandby::is_demoted(&model));
        assert_eq!(broker.snapshot().total_leased_slabs(), 2);
        let initial_vram = model.vram_used_bytes();
        assert!(initial_vram > 0);
        assert_eq!(
            WarmRamStandby::warm_ram_demote_extra_bytes(&model),
            model.weights_bytes() as usize
        );

        let prompt = [3u32, 11, 29, 41, 59, 73, 89, 101];
        let base_pre = model.prefill_chunk(0, &prompt, &[]).unwrap();
        let base_dec = model.decode_one(0, base_pre.argmax_token, true).unwrap();

        let freed = WarmRamStandby::demote_to_warm_ram(&mut model).unwrap();
        assert_eq!(freed, initial_vram);
        assert!(WarmRamStandby::is_demoted(&model));
        assert_eq!(model.vram_used_bytes(), 0);
        assert_eq!(broker.snapshot().total_leased_slabs(), 0);
        assert!(model.warm_ram_bundle().shadow_bytes() >= model.weights_bytes() as usize);
        assert_eq!(WarmRamStandby::demote_to_warm_ram(&mut model).unwrap(), 0);
        assert!(model.prefill_chunk(0, &prompt, &[]).is_err());

        let competitor_owner = broker.register_owner("oom_competitor");
        let mut competitor_arena = broker.create_arena(competitor_owner, 16 << 20).unwrap();
        competitor_arena.map_slab(0).unwrap();
        assert_eq!(broker.snapshot().total_leased_slabs(), 1);

        let oom_err = WarmRamStandby::promote_from_warm_ram(&mut model).unwrap_err();
        assert!(
            matches!(oom_err, ModelError::Cuda(CudaError::OutOfArena)),
            "{mode} expected OutOfArena, got {oom_err:?}"
        );
        assert!(WarmRamStandby::is_demoted(&model));
        assert_eq!(model.vram_used_bytes(), 0);
        assert_eq!(broker.snapshot().total_leased_slabs(), 1);

        competitor_arena.unmap_all().unwrap();
        drop(competitor_arena);
        broker.unregister_owner(competitor_owner);
        assert_eq!(broker.snapshot().total_leased_slabs(), 0);

        let promoted = WarmRamStandby::promote_from_warm_ram(&mut model).unwrap();
        assert_eq!(promoted, initial_vram);
        assert!(!WarmRamStandby::is_demoted(&model));
        assert_eq!(broker.snapshot().total_leased_slabs(), 2);
        assert_eq!(WarmRamStandby::warm_ram_demote_extra_bytes(&model), 0);

        let after_pre = model.prefill_chunk(0, &prompt, &[]).unwrap();
        let after_dec = model.decode_one(0, after_pre.argmax_token, true).unwrap();
        let cos_pre = cosine_similarity_f32(
            base_pre.logits_f32.as_ref().unwrap(),
            after_pre.logits_f32.as_ref().unwrap(),
        );
        let cos_dec = cosine_similarity_f32(
            base_dec.logits_f32.as_ref().unwrap(),
            after_dec.logits_f32.as_ref().unwrap(),
        );
        eprintln!("dense_gqa warm_ram ({mode}): cos_pre={cos_pre:.7} cos_dec={cos_dec:.7}");
        assert_eq!(after_pre.argmax_token, base_pre.argmax_token);
        assert_eq!(after_dec.argmax_token, base_dec.argmax_token);
        assert!(cos_pre >= 0.999999, "{mode} cos_pre={cos_pre}");
        assert!(cos_dec >= 0.999999, "{mode} cos_dec={cos_dec}");

        let _ = WarmRamStandby::demote_to_warm_ram(&mut model).unwrap();
        assert_eq!(model.warm_ram_bundle().skipped_demote_count(), 1);
        assert_eq!(broker.snapshot().total_leased_slabs(), 0);

        let _ = WarmRamStandby::promote_from_warm_ram(&mut model).unwrap();
        assert_eq!(broker.snapshot().total_leased_slabs(), 2);
        drop(model);
        assert_eq!(broker.snapshot().total_leased_slabs(), 0);
        let _ = broker.release_all_free_slabs().unwrap();
    }
}

#[test]
fn dense_gqa_gpu_sliding_window_parity_vs_cpu() {
    let Ok(rt) = CudaRuntime::new(0) else {
        eprintln!("skipping dense_gqa sliding_window test: no CUDA GPU");
        return;
    };
    let kl = Arc::new(KernelLibrary::load(&rt, None).unwrap());
    let gemm = Arc::new(NvrtcGemmBackend::new(&rt, None).unwrap());

    let dir = TempDir::new("dense_gqa_swa");
    let swa_path = dir.path.join("synth_swa5.gguf");
    let full_path = dir.path.join("synth_full.gguf");
    let base_cfg = SynthDenseCfg {
        vocab_size: 256,
        hidden_size: 128,
        intermediate_size: 256,
        num_layers: 2,
        num_q_heads: 4,
        num_kv_heads: 2,
        head_dim: 32,
        context_length: 256,
        sliding_window: Some(5),
        qk_norm: true,
        seed: 0x99aa_bbcc_ddee_ff01,
    };
    write_synthetic_dense_gqa_gguf(&swa_path, base_cfg);
    write_synthetic_dense_gqa_gguf(
        &full_path,
        SynthDenseCfg {
            sliding_window: None,
            ..base_cfg
        },
    );

    let prompt: Vec<u32> = (0..19u32).map(|i| 2 + (i * 11) % 240).collect();
    let decode_toks = [17u32, 43, 89, 131, 173, 211];

    let mut cpu_swa = CpuDenseGqaBackend::load_gguf(&swa_path, 256).unwrap();
    let mut cpu_full = CpuDenseGqaBackend::load_gguf(&full_path, 256).unwrap();
    let cpu_swa_pre = cpu_swa.prefill_chunk(0, &prompt, &[]).unwrap();
    let cpu_full_pre = cpu_full.prefill_chunk(0, &prompt, &[]).unwrap();
    let swa_vs_full_pre_cos = cosine_similarity_f32(
        cpu_swa_pre.logits_f32.as_ref().unwrap(),
        cpu_full_pre.logits_f32.as_ref().unwrap(),
    );
    assert!(
        swa_vs_full_pre_cos < 0.995,
        "expected prefill sliding_window=5 to diverge from full causal, got cos={swa_vs_full_pre_cos}"
    );
    let mut cpu_swa_decs = Vec::new();
    let mut cpu_full_decs = Vec::new();
    for &t in &decode_toks {
        cpu_swa_decs.push(cpu_swa.decode_one(0, t, true).unwrap());
        cpu_full_decs.push(cpu_full.decode_one(0, t, true).unwrap());
    }
    let swa_vs_full_cos = cosine_similarity_f32(
        cpu_swa_decs.last().unwrap().logits_f32.as_ref().unwrap(),
        cpu_full_decs.last().unwrap().logits_f32.as_ref().unwrap(),
    );
    assert!(
        swa_vs_full_cos < 0.995,
        "expected sliding_window=5 to diverge meaningfully from full causal, got cos={swa_vs_full_cos}"
    );

    let swa_gguf = GgufFile::open(&swa_path).unwrap();
    let modes: [(&str, bool, DType); 3] = [
        ("sm120_bf16", false, DType::Bf16),
        ("sm89_ptx_bf16_graph", true, DType::Bf16),
        ("sm89_ptx_fp8_graph", true, DType::Fp8E4m3),
    ];

    for (label, use_sm89, kv_dtype) in modes {
        let mut model = if use_sm89 {
            DenseGqaModel::open_backend_gguf_sm89_ptx_with_kv_dtype(
                &rt,
                None,
                &swa_gguf,
                256,
                2,
                Some(32 << 20),
                kv_dtype,
            )
            .unwrap()
        } else {
            DenseGqaModel::open_backend_gguf(
                &rt,
                Arc::clone(&kl),
                Arc::clone(&gemm),
                None,
                &swa_gguf,
                256,
                2,
                Some(32 << 20),
            )
            .unwrap()
        };
        assert_eq!(model.topology().kv_slots[0].sliding_window, Some(5));

        let gpu_pre = model.prefill_chunk(0, &prompt, &[]).unwrap();
        let pre_cos = cosine_similarity_f32(
            cpu_swa_pre.logits_f32.as_ref().unwrap(),
            gpu_pre.logits_f32.as_ref().unwrap(),
        );
        let min_cos = if kv_dtype == DType::Fp8E4m3 {
            0.995
        } else {
            0.9995
        };
        assert!(
            pre_cos >= min_cos,
            "{label} prefill sliding_window cos={pre_cos} < {min_cos}"
        );

        let mut min_dec_cos = 1.0f64;
        for (i, &t) in decode_toks.iter().enumerate() {
            let gpu_dec = model.decode_one(0, t, true).unwrap();
            let c = cosine_similarity_f32(
                cpu_swa_decs[i].logits_f32.as_ref().unwrap(),
                gpu_dec.logits_f32.as_ref().unwrap(),
            );
            min_dec_cos = min_dec_cos.min(c);
            assert!(
                c >= min_cos,
                "{label} decode step {i} sliding_window cos={c} < {min_cos}"
            );
        }
        if use_sm89 {
            let (_, launches) = model.decode_graph_stats();
            assert_eq!(launches, decode_toks.len() as u64);
        }
        eprintln!(
            "dense_gqa sliding_window=5 ({label}): prefill_cos={pre_cos:.7} min_decode_cos={min_dec_cos:.7} (vs_full={swa_vs_full_cos:.5})"
        );
    }
}
