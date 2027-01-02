#![allow(clippy::needless_range_loop)]

use caldera_cuda::{
    CudaRuntime, EagerDebugTap, GpuBuffer, KernelLibrary, NvFp4DecodeGemvParams, NvFp4Epilogue,
    NvrtcGemmBackend, OwnedCuEvent, VRAM_BROKER_SLAB_BYTES, VramBroker, nvfp4_planes_bytes,
};
use caldera_formats::{Abl4File, Abl4Header, Abl4Layer};
use caldera_hal::{DType, HostMemoryBroker, HostMemoryBrokerConfig};
use caldera_models::backend::{DraftProposal, ModelBackend, PosEncodingKind, StepBatchItem};
use caldera_models::common::adapters::load_abliteration_adapter;
use caldera_models::muse_glimmer::{
    CpuMuseGlimmerRef, MuseGlimmerLoadOptions, MuseGlimmerModel, make_synthetic_muse_glimmer,
    write_synthetic_muse_glimmer_basalt,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

fn glimmer_model_path_from_env() -> Option<PathBuf> {
    let p = PathBuf::from(std::env::var_os("CALDERA_TEST_GLIMMER_MODEL")?);
    p.exists().then_some(p)
}

fn glimmer_abl_path_from_env() -> Option<PathBuf> {
    let p = PathBuf::from(std::env::var_os("CALDERA_TEST_GLIMMER_ABL")?);
    p.exists().then_some(p)
}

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

    fn refs(
        &self,
    ) -> (
        &Arc<CudaRuntime>,
        &Arc<KernelLibrary>,
        &Arc<NvrtcGemmBackend>,
    ) {
        (&self.rt, &self.kernels, &self.gemm)
    }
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
    let denom = (na * nb).sqrt();
    if denom <= 1e-30 { 0.0 } else { dot / denom }
}

fn argmax(xs: &[f32]) -> u32 {
    let mut bi = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &v) in xs.iter().enumerate() {
        if v > bv {
            bv = v;
            bi = i;
        }
    }
    bi as u32
}

fn make_synthetic_abl4(num_layers: usize, hidden_size: usize) -> Abl4File {
    let rank = 2usize;
    let mut layers = Vec::with_capacity(num_layers);
    for l in 0..num_layers {
        let mut cols = [vec![0.0f64; hidden_size], vec![0.0f64; hidden_size]];
        for r in 0..rank {
            let mut norm2 = 0.0f64;
            for d in 0..hidden_size {
                let val = ((((l * 13 + r * 31 + d * 7) % 29) as f64) - 14.0) * 0.05;
                cols[r][d] = val;
                norm2 += val * val;
            }
            let inv = 1.0 / norm2.sqrt();
            for d in 0..hidden_size {
                cols[r][d] *= inv;
            }
        }
        let mut proj = 0.0f64;
        for d in 0..hidden_size {
            proj += cols[0][d] * cols[1][d];
        }
        let mut n2 = 0.0f64;
        for d in 0..hidden_size {
            cols[1][d] -= proj * cols[0][d];
            n2 += cols[1][d] * cols[1][d];
        }
        let inv2 = 1.0 / n2.sqrt();
        for d in 0..hidden_size {
            cols[1][d] *= inv2;
        }
        let mut basis = vec![0.0f32; hidden_size * rank];
        for d in 0..hidden_size {
            basis[d * rank] = cols[0][d] as f32;
            basis[d * rank + 1] = cols[1][d] as f32;
        }
        let attn_matrix = vec![0.85f32, 0.0f32, 0.0f32, 0.0f32];
        let mlp_matrix = vec![0.0f32, 0.0f32, 0.0f32, 0.75f32];
        layers.push(Abl4Layer {
            layer_index: l,
            rank,
            hidden_size,
            max_rank: rank,
            attn_matrix,
            mlp_matrix,
            basis,
        });
    }
    Abl4File {
        path: None,
        header: Abl4Header {
            num_layers,
            hidden_size,
            max_rank: rank,
        },
        layers,
    }
}

#[test]
fn synthetic_muse_glimmer_oracle_parity_and_sanitizer() {
    let dir = TempDir::new("muse_glimmer_synth");
    let (cfg, synth) = make_synthetic_muse_glimmer(8, true);
    let basalt_path = write_synthetic_muse_glimmer_basalt(&dir.path, &cfg, &synth).unwrap();

    let nvrtc_cache = shared_nvrtc_cache_dir();
    let gpu = GpuCtx::new(Some(&nvrtc_cache));
    let (rt, kernels, gemm) = gpu.refs();

    let mut model = MuseGlimmerModel::open(
        rt,
        kernels,
        gemm,
        &basalt_path,
        MuseGlimmerLoadOptions {
            ctx_size: 256,
            near_kv_cells: Some(48),
            farkv_chunk_cells: Some(16),
            nvrtc_cache_dir: Some(nvrtc_cache.clone()),
            abl4: None,
            kv_dtype: DType::NvFp4,
            ..Default::default()
        },
    )
    .unwrap();

    for (name, _regs, local_bytes, _smem) in kernels.kernel_resource_stats() {
        assert_eq!(local_bytes, 0, "caldera-cuda kernel {name} spilled local");
    }
    for (name, _regs, local_bytes, _smem) in gemm.kernel_resource_stats() {
        assert_eq!(local_bytes, 0, "nvrtc gemm kernel {name} spilled local");
    }
    for (name, regs, local_bytes, smem) in model.glimmer_kernels().kernel_resource_usage() {
        println!("glimmer_kernel_stats name={name} regs={regs} local={local_bytes} smem={smem}");
        assert_eq!(local_bytes, 0, "glimmer kernel {name} spilled local");
    }

    let cpu = CpuMuseGlimmerRef::open(&basalt_path).unwrap();
    let prompt: Vec<u32> = (0..24).map(|i| ((i * 11 + 3) % 480) as u32).collect();
    let decode_steps = [19u32, 37, 83];

    let cpu_pf = cpu.forward_tokens(&prompt).unwrap();
    let tap = EagerDebugTap::disabled();
    let gpu_pf = model
        .prefill_tokens(0, &prompt, &[], &[], true, &tap)
        .unwrap();
    let gpu_pf_logits = gpu_pf.logits.as_ref().unwrap();
    let pf_cos = cosine_similarity(&cpu_pf.last_logits, gpu_pf_logits);
    println!("synthetic_nvfp4_prefill_cos_sim={pf_cos:.7}");
    assert!(pf_cos >= 0.9998, "synthetic prefill cos_sim={pf_cos}");
    assert_eq!(gpu_pf.greedy_token, argmax(gpu_pf_logits));

    let mut dec_prefix: Vec<u32> = Vec::new();
    for (si, &dtok) in decode_steps.iter().enumerate() {
        dec_prefix.push(dtok);
        let cpu_step = cpu
            .forward_prefill_and_decode(&prompt, &dec_prefix)
            .unwrap();
        let gpu_logits = model.decode_one_logits(0, dtok).unwrap();
        let d_cos = cosine_similarity(&cpu_step.last_logits, &gpu_logits);
        println!("synthetic_nvfp4_decode_step_{si}_cos_sim={d_cos:.7}");
        assert!(
            d_cos >= 0.9998,
            "synthetic decode step {si} cos_sim={d_cos}"
        );
    }

    let cpu_df_ctx = cpu
        .forward_prefill_and_decode(&prompt, &decode_steps)
        .unwrap();
    let cpu_draft = cpu
        .forward_dflash2_block(cpu_df_ctx.dflash_context_dacc.as_deref().unwrap(), 42, 7)
        .unwrap();
    let gpu_e2e_draft = model.draft_dflash2_slot(0, 42, 7).unwrap();
    let gpu_e2e_raw = model.copy_last_dflash_raw_logits(7).unwrap();
    let synth_e2e_df_cos = cosine_similarity(&cpu_draft.raw_logits, &gpu_e2e_raw);
    println!("synthetic_dflash2_e2e_raw_logits_cos_sim={synth_e2e_df_cos:.7}");
    assert!(
        synth_e2e_df_cos >= 0.999,
        "synthetic e2e DFlash-2 raw logits cos_sim={synth_e2e_df_cos} < 0.999"
    );
    assert_eq!(gpu_e2e_draft.len(), 7);
    let gpu_e2e_ids: Vec<u32> = gpu_e2e_draft.iter().map(|&(t, _)| t).collect();
    assert_eq!(
        gpu_e2e_ids, cpu_draft.draft_tokens,
        "e2e DFlash-2 draft tokens diverged from CPU reference"
    );

    model
        .commit_dflash_context_host(0, 0, cpu_df_ctx.dflash_context_dacc.as_deref().unwrap())
        .unwrap();
    let gpu_draft = model.draft_dflash2_slot(0, 42, 7).unwrap();
    let gpu_df_raw = model.copy_last_dflash_raw_logits(7).unwrap();
    let synth_df_cos = cosine_similarity(&cpu_draft.raw_logits, &gpu_df_raw);
    println!("synthetic_dflash2_isolated_raw_logits_cos_sim={synth_df_cos:.7}");
    assert!(
        synth_df_cos >= 0.9999,
        "synthetic isolated DFlash-2 raw logits cos_sim={synth_df_cos} < 0.9999"
    );
    assert_eq!(gpu_draft.len(), 7);
    let gpu_draft_ids: Vec<u32> = gpu_draft.iter().map(|&(t, _)| t).collect();
    assert_eq!(
        gpu_draft_ids, cpu_draft.draft_tokens,
        "DFlash-2 draft tokens diverged from CPU reference"
    );
    for i in 0..7 {
        let diff = (gpu_draft[i].1 - cpu_draft.confidences[i]).abs();
        assert!(
            diff < 2e-2,
            "DFlash-2 confidence[{i}] gpu={} cpu={}",
            gpu_draft[i].1,
            cpu_draft.confidences[i]
        );
    }

    model.reset_seq(0).unwrap();
    let _ = model
        .prefill_tokens(0, &prompt, &[], &[], false, &tap)
        .unwrap();
    let ver_seg = [19u32, 37, 99, 101];
    let seg_out = model
        .forward_decode_segments(&[(0, &ver_seg)], &[], true, false)
        .unwrap();
    model.commit_verified_segment(0, 0, 2).unwrap();
    assert_eq!(model.seq_len(0), prompt.len() + 2);
    let post_reject = model.decode_one_logits(0, 83).unwrap();
    let cpu_expected = cpu
        .forward_prefill_and_decode(&prompt, &decode_steps)
        .unwrap();
    let spec_cos = cosine_similarity(&cpu_expected.last_logits, &post_reject);
    println!("synthetic_spec_reject_cos_sim={spec_cos:.7}");
    assert!(spec_cos >= 0.9998, "post-spec-reject cos_sim={spec_cos}");
    assert_eq!(seg_out[0].greedy_tokens.len(), 4);

    model.reset_seq(0).unwrap();
    let _ = model
        .prefill_tokens(0, &prompt, &[], &[], false, &tap)
        .unwrap();
    let seg20: Vec<u32> = (0..20).map(|i| ((i * 13 + 21) % 480) as u32).collect();
    let seg20_out = model
        .forward_decode_segments(&[(0, &seg20)], &[], true, true)
        .unwrap();
    let cpu_seg20 = cpu.forward_prefill_and_decode(&prompt, &seg20).unwrap();
    let vs20 = cfg.vocab_size;
    let gpu_seg20_last = &seg20_out[0].full_logits.as_ref().unwrap()[19 * vs20..20 * vs20];
    let seg20_cos = cosine_similarity(&cpu_seg20.last_logits, gpu_seg20_last);
    println!("synthetic_nt3_20row_decode_cos_sim={seg20_cos:.7}");
    assert!(
        seg20_cos >= 0.9998,
        "20-row NT3 decode cos_sim={seg20_cos} < 0.9998"
    );

    model.reset_seq(0).unwrap();
    let _ = model
        .prefill_tokens(0, &prompt, &[], &[], false, &tap)
        .unwrap();
    let seg32: Vec<u32> = (0..32).map(|i| ((i * 17 + 9) % 480) as u32).collect();
    let seg32_out = model
        .forward_decode_segments(&[(0, &seg32)], &[], true, true)
        .unwrap();
    let cpu_seg32 = cpu.forward_prefill_and_decode(&prompt, &seg32).unwrap();
    let gpu_seg32_last = &seg32_out[0].full_logits.as_ref().unwrap()[31 * vs20..32 * vs20];
    let seg32_cos = cosine_similarity(&cpu_seg32.last_logits, gpu_seg32_last);
    println!("synthetic_nt4_32row_decode_cos_sim={seg32_cos:.7}");
    assert!(
        seg32_cos >= 0.9998,
        "32-row NT4 decode cos_sim={seg32_cos} < 0.9998"
    );

    let abl = make_synthetic_abl4(cfg.block_count, cfg.hidden_size);
    let mut cpu_abl = CpuMuseGlimmerRef::from_synthetic(cfg.clone(), synth);
    cpu_abl.set_abl4(Some(abl.clone()), 1.0);
    model.swap_abl4(Some(&abl), 1.0).unwrap();
    model.reset_seq(0).unwrap();
    let cpu_abl_pf = cpu_abl.forward_tokens(&prompt).unwrap();
    let gpu_abl_pf = model
        .prefill_tokens(0, &prompt, &[], &[], true, &tap)
        .unwrap();
    let abl_pf_cos =
        cosine_similarity(&cpu_abl_pf.last_logits, gpu_abl_pf.logits.as_ref().unwrap());
    println!("synthetic_abl4_prefill_cos_sim={abl_pf_cos:.7}");
    assert!(abl_pf_cos >= 0.9998, "abl4 prefill cos_sim={abl_pf_cos}");
    let cpu_abl_dec = cpu_abl.forward_prefill_and_decode(&prompt, &[29]).unwrap();
    let gpu_abl_dec = model.decode_one_logits(0, 29).unwrap();
    let abl_dec_cos = cosine_similarity(&cpu_abl_dec.last_logits, &gpu_abl_dec);
    println!("synthetic_abl4_decode_cos_sim={abl_dec_cos:.7}");
    assert!(abl_dec_cos >= 0.9998, "abl4 decode cos_sim={abl_dec_cos}");
    model.swap_abl4(None, 0.0).unwrap();

    model.reset_seq(0).unwrap();
    let long_prompt: Vec<u32> = (0..52).map(|i| ((i * 7 + 5) % 480) as u32).collect();
    let _ = model
        .prefill_tokens(0, &long_prompt, &[], &[], true, &tap)
        .unwrap();
    assert!(
        model.far_kv_chunk_count(0) >= 1,
        "expected FarKv spill chunks > 0"
    );
    let far_dec_toks = [13u32, 27, 41, 55, 69, 83];
    let mut last_far_gpu = Vec::new();
    for &step_t in &far_dec_toks {
        last_far_gpu = model.decode_one_logits(0, step_t).unwrap();
    }
    let cpu_far = cpu
        .forward_prefill_and_decode(&long_prompt, &far_dec_toks)
        .unwrap();
    let far_cos = cosine_similarity(&cpu_far.last_logits, &last_far_gpu);
    println!(
        "synthetic_farkv_spill_chunks={} cos_sim={far_cos:.7}",
        model.far_kv_chunk_count(0)
    );
    assert!(far_cos >= 0.9998, "FarKv spill decode cos_sim={far_cos}");

    model.reset_seq(0).unwrap();
    model.reset_seq(1).unwrap();
    let shared_p = [4u32, 9, 14, 19, 24, 29];
    let _ = model
        .prefill_tokens(0, &shared_p, &[], &[], false, &tap)
        .unwrap();
    let _ = model.decode_one_greedy(0, 33, &[]).unwrap();
    model.copy_seq_prefix(0, 1, shared_p.len()).unwrap();
    assert_eq!(model.seq_len(1), shared_p.len());

    let paired = model
        .forward_decode_segments(&[(0, &[44u32, 45]), (1, &[51u32, 52])], &[], true, true)
        .unwrap();

    model.reset_seq(0).unwrap();
    let mut solo1 = shared_p.to_vec();
    solo1.push(51);
    let _ = model
        .prefill_tokens(0, &solo1, &[], &[], false, &tap)
        .unwrap();
    let solo1_last = model.decode_one_logits(0, 52).unwrap();
    let vs = cfg.vocab_size;
    let paired_slot1_last = &paired[1].full_logits.as_ref().unwrap()[vs..2 * vs];
    let b2_cos = cosine_similarity(&solo1_last, paired_slot1_last);
    println!("synthetic_b2_and_copy_prefix_cos_sim={b2_cos:.7}");
    assert!(b2_cos >= 0.9999, "B=2 + copy_seq_prefix cos_sim={b2_cos}");

    model.swap_abl4(Some(&abl), 1.0).unwrap();
    {
        let eq_prompt: Vec<u32> = (0..42).map(|i| ((i * 9 + 7) % 480) as u32).collect();
        let gen_target = 6usize;

        model.reset_seq(0).unwrap();
        let pf_ref = model
            .prefill_tokens(0, &eq_prompt, &[], &[], false, &tap)
            .unwrap();
        let mut ref_toks = vec![pf_ref.greedy_token];
        while ref_toks.len() < gen_target {
            let cur = *ref_toks.last().unwrap();
            let (nxt, _) = model.decode_one_greedy(0, cur, &[]).unwrap();
            ref_toks.push(nxt);
        }

        model.reset_seq(0).unwrap();
        let pf_sp = model
            .prefill_tokens(0, &eq_prompt, &[], &[], false, &tap)
            .unwrap();
        let mut sp_toks = vec![pf_sp.greedy_token];
        let mut cur_tok = pf_sp.greedy_token;
        while sp_toks.len() < gen_target {
            let rem = gen_target - sp_toks.len();
            let dp = model.draft_dflash2_slot(0, cur_tok, 7.min(rem)).unwrap();
            let drafts: Vec<u32> = dp.iter().map(|&(t, _)| t).collect();
            let mut vtoks = Vec::with_capacity(1 + drafts.len());
            vtoks.push(cur_tok);
            vtoks.extend_from_slice(&drafts);
            let outs = model
                .forward_decode_segments(&[(0, vtoks.as_slice())], &[], false, false)
                .unwrap();
            let mut acc = 0usize;
            for (idx, &dt) in drafts.iter().enumerate() {
                if outs[0].greedy_tokens[idx] == dt {
                    acc += 1;
                    if sp_toks.len() < gen_target {
                        sp_toks.push(dt);
                    }
                } else {
                    break;
                }
            }
            let nxt = outs[0].greedy_tokens[acc];
            if sp_toks.len() < gen_target {
                sp_toks.push(nxt);
            }
            model.commit_verified_segment(0, 0, 1 + acc).unwrap();
            cur_tok = nxt;
        }
        assert!(
            model.far_kv_chunk_count(0) >= 1,
            "expected FarKv spill during synthetic UBTree greedy equivalence"
        );
        assert_eq!(
            sp_toks, ref_toks,
            "synthetic UBTree + abl4 + FarKv greedy equivalence failed"
        );
    }
    model.swap_abl4(None, 0.0).unwrap();

    let b2_target = 5usize;
    let p_a = [3u32, 8, 15, 22, 31, 44, 57];
    let p_b = [6u32, 11, 19, 27, 38, 49];
    model.reset_seq(0).unwrap();
    let pfa_ref = model
        .prefill_tokens(0, &p_a, &[], &[], false, &tap)
        .unwrap();
    let mut ref_a = vec![pfa_ref.greedy_token];
    while ref_a.len() < b2_target {
        let (nxt, _) = model
            .decode_one_greedy(0, *ref_a.last().unwrap(), &[])
            .unwrap();
        ref_a.push(nxt);
    }
    model.reset_seq(0).unwrap();
    let pfb_ref = model
        .prefill_tokens(0, &p_b, &[], &[], false, &tap)
        .unwrap();
    let mut ref_b = vec![pfb_ref.greedy_token];
    while ref_b.len() < b2_target {
        let (nxt, _) = model
            .decode_one_greedy(0, *ref_b.last().unwrap(), &[])
            .unwrap();
        ref_b.push(nxt);
    }

    model.reset_seq(0).unwrap();
    model.reset_seq(1).unwrap();
    let pfa = model
        .prefill_tokens(0, &p_a, &[], &[], false, &tap)
        .unwrap();
    let pfb = model
        .prefill_tokens(1, &p_b, &[], &[], false, &tap)
        .unwrap();
    let mut got_a = vec![pfa.greedy_token];
    let mut got_b = vec![pfb.greedy_token];
    let mut cur_a = pfa.greedy_token;
    let mut cur_b = pfb.greedy_token;
    while got_a.len() < b2_target || got_b.len() < b2_target {
        let dpa = model.draft_dflash2_slot(0, cur_a, 7).unwrap();
        let dpb = model.draft_dflash2_slot(1, cur_b, 7).unwrap();
        let da: Vec<u32> = dpa.iter().map(|&(t, _)| t).collect();
        let db: Vec<u32> = dpb.iter().map(|&(t, _)| t).collect();
        let mut va = vec![cur_a];
        va.extend_from_slice(&da);
        let mut vb = vec![cur_b];
        vb.extend_from_slice(&db);
        let outs = model
            .forward_decode_segments(&[(0, va.as_slice()), (1, vb.as_slice())], &[], false, false)
            .unwrap();
        let mut acc_a = 0usize;
        for (i, &dt) in da.iter().enumerate() {
            if outs[0].greedy_tokens[i] == dt {
                acc_a += 1;
                if got_a.len() < b2_target {
                    got_a.push(dt);
                }
            } else {
                break;
            }
        }
        let nxt_a = outs[0].greedy_tokens[acc_a];
        if got_a.len() < b2_target {
            got_a.push(nxt_a);
        }
        let mut acc_b = 0usize;
        for (i, &dt) in db.iter().enumerate() {
            if outs[1].greedy_tokens[i] == dt {
                acc_b += 1;
                if got_b.len() < b2_target {
                    got_b.push(dt);
                }
            } else {
                break;
            }
        }
        let nxt_b = outs[1].greedy_tokens[acc_b];
        if got_b.len() < b2_target {
            got_b.push(nxt_b);
        }
        model.commit_verified_segment(0, 0, 1 + acc_a).unwrap();
        model
            .commit_verified_segment(1, va.len(), 1 + acc_b)
            .unwrap();
        cur_a = nxt_a;
        cur_b = nxt_b;
    }
    assert_eq!(got_a, ref_a, "synthetic B=2 UBTree slot 0 diverged");
    assert_eq!(got_b, ref_b, "synthetic B=2 UBTree slot 1 diverged");

    model.reset_seq(0).unwrap();
    model.reset_seq(1).unwrap();
    let p0 = model
        .prefill_tokens(0, &p_a, &[], &[], false, &tap)
        .unwrap();
    let p1 = model
        .prefill_tokens(1, &p_b, &[], &[], false, &tap)
        .unwrap();
    let unbanned_pair = model
        .forward_decode_segments_per_slot(
            &[(0, &[p0.greedy_token]), (1, &[p1.greedy_token])],
            [&[], &[]],
            false,
            false,
        )
        .unwrap();
    let top0 = unbanned_pair[0].greedy_tokens[0];
    let top1 = unbanned_pair[1].greedy_tokens[0];
    model.reset_seq(0).unwrap();
    model.reset_seq(1).unwrap();
    let _ = model
        .prefill_tokens(0, &p_a, &[], &[], false, &tap)
        .unwrap();
    let _ = model
        .prefill_tokens(1, &p_b, &[], &[], false, &tap)
        .unwrap();
    let per_slot_banned = model
        .forward_decode_segments_per_slot(
            &[(0, &[p0.greedy_token]), (1, &[p1.greedy_token])],
            [&[top0], &[]],
            false,
            false,
        )
        .unwrap();
    assert_ne!(per_slot_banned[0].greedy_tokens[0], top0);
    assert_eq!(per_slot_banned[1].greedy_tokens[0], top1);
}

#[test]
fn real_muse_glimmer_basalt_oracle_if_present() {
    let Some(pack_buf) = glimmer_model_path_from_env() else {
        println!(
            "skipping real_muse_glimmer_basalt_oracle_if_present: CALDERA_TEST_GLIMMER_MODEL unset or missing"
        );
        return;
    };
    let pack_path = pack_buf.as_path();
    let abl_opt = if let Some(abl_path) = glimmer_abl_path_from_env() {
        let loaded = load_abliteration_adapter(&abl_path, None).unwrap();
        Some((loaded.abl4, 1.0f32))
    } else {
        None
    };

    let has_abl = abl_opt.is_some();
    let prompt = [2u32, 1041, 2295, 518, 9912, 334, 1782, 42];
    let next_tok = 777u32;

    let mut cpu = CpuMuseGlimmerRef::open(pack_path).unwrap();
    if let Some((ref af, sc)) = abl_opt {
        cpu.set_abl4(Some(af.clone()), sc);
    }
    let cpu_pf = cpu.forward_tokens(&prompt).unwrap();
    let cpu_dec = cpu
        .forward_prefill_and_decode(&prompt, &[next_tok])
        .unwrap();

    let nvrtc_cache = shared_nvrtc_cache_dir();
    let gpu = GpuCtx::new(Some(&nvrtc_cache));
    let (rt, kernels, gemm) = gpu.refs();
    let mut model = MuseGlimmerModel::open(
        rt,
        kernels,
        gemm,
        pack_path,
        MuseGlimmerLoadOptions {
            ctx_size: 4096,
            near_kv_cells: Some(4096),
            farkv_chunk_cells: Some(1024),
            nvrtc_cache_dir: Some(nvrtc_cache),
            abl4: abl_opt,
            kv_dtype: DType::NvFp4,
            ..Default::default()
        },
    )
    .unwrap();

    let tap = EagerDebugTap::disabled();
    let gpu_pf = model
        .prefill_tokens(0, &prompt, &[], &[], true, &tap)
        .unwrap();
    let gpu_pf_logits = gpu_pf.logits.as_ref().unwrap();
    let pf_cos = cosine_similarity(&cpu_pf.last_logits, gpu_pf_logits);

    let gpu_dec_logits = model.decode_one_logits(0, next_tok).unwrap();
    let dec_cos = cosine_similarity(&cpu_dec.last_logits, &gpu_dec_logits);

    let dec_anchor = argmax(&gpu_dec_logits);
    let df_draft = model.draft_dflash2_slot(0, dec_anchor, 15).unwrap();
    let gpu_e2e_df_raw = model.copy_last_dflash_raw_logits(15).unwrap();
    assert_eq!(df_draft.len(), 15);
    let cpu_df = cpu
        .forward_dflash2_block(
            cpu_dec.dflash_context_dacc.as_deref().unwrap(),
            dec_anchor,
            15,
        )
        .unwrap();
    let real_e2e_df_cos = cosine_similarity(&cpu_df.raw_logits, &gpu_e2e_df_raw);

    model
        .commit_dflash_context_host(0, 0, cpu_dec.dflash_context_dacc.as_deref().unwrap())
        .unwrap();
    let gpu_iso_draft = model.draft_dflash2_slot(0, dec_anchor, 15).unwrap();
    let gpu_iso_df_raw = model.copy_last_dflash_raw_logits(15).unwrap();
    let real_iso_df_cos = cosine_similarity(&cpu_df.raw_logits, &gpu_iso_df_raw);
    let gpu_iso_ids: Vec<u32> = gpu_iso_draft.iter().map(|&(t, _)| t).collect();

    println!(
        "real_muse_glimmer_52L_nvfp4 prefill_cos_sim={pf_cos:.7} decode_cos_sim={dec_cos:.7} dflash_e2e_cos={real_e2e_df_cos:.7} dflash_iso_cos={real_iso_df_cos:.7} prefill_argmax=({},{}) decode_argmax=({},{}) dflash_draft_0={}",
        argmax(&cpu_pf.last_logits),
        gpu_pf.greedy_token,
        argmax(&cpu_dec.last_logits),
        dec_anchor,
        df_draft[0].0,
    );
    let cos_thresh = if has_abl { 0.9998 } else { 0.9996 };
    assert!(
        pf_cos >= cos_thresh,
        "real 52-layer Muse-Glimmer prefill cos_sim={pf_cos} < {cos_thresh}"
    );
    assert!(
        dec_cos >= cos_thresh,
        "real 52-layer Muse-Glimmer decode cos_sim={dec_cos} < {cos_thresh}"
    );
    assert_eq!(
        argmax(&cpu_pf.last_logits),
        gpu_pf.greedy_token,
        "real 52-layer prefill top-1 mismatch"
    );
    assert_eq!(
        argmax(&cpu_dec.last_logits),
        dec_anchor,
        "real 52-layer decode top-1 mismatch"
    );
    assert!(
        real_e2e_df_cos >= 0.9999,
        "real 52-layer e2e DFlash-2 raw logits cos_sim={real_e2e_df_cos} < 0.9999"
    );
    assert!(
        real_iso_df_cos >= 0.9999,
        "real 52-layer isolated DFlash-2 raw logits cos_sim={real_iso_df_cos} < 0.9999"
    );
    assert_eq!(
        gpu_iso_ids, cpu_df.draft_tokens,
        "real 52-layer isolated DFlash-2 draft tokens diverged from CPU reference"
    );

    let golden_prompt = [954u32, 7963, 323, 11698, 373];

    let eq_target = 64usize;
    model.reset_seq(0).unwrap();
    let pf_m1 = model
        .prefill_tokens(0, &golden_prompt, &[], &[], false, &tap)
        .unwrap();
    let _ = model.decode_one_greedy(0, pf_m1.greedy_token, &[]).unwrap();
    model.reset_seq(0).unwrap();
    let pf_m1 = model
        .prefill_tokens(0, &golden_prompt, &[], &[], false, &tap)
        .unwrap();
    let mut m1_tokens = vec![pf_m1.greedy_token];
    let t_m1 = std::time::Instant::now();
    while m1_tokens.len() < eq_target {
        let last = *m1_tokens.last().unwrap();
        let (nxt, _) = model.decode_one_greedy(0, last, &[]).unwrap();
        m1_tokens.push(nxt);
    }
    let m1_ms = t_m1.elapsed().as_secs_f64() * 1000.0 / ((eq_target - 1) as f64);

    model.reset_seq(0).unwrap();
    let pf_sp = model
        .prefill_tokens(0, &golden_prompt, &[], &[], false, &tap)
        .unwrap();
    let mut spec_tokens = vec![pf_sp.greedy_token];
    let mut cur_tok = pf_sp.greedy_token;
    let mut steps = 0usize;
    let mut total_acc = 0usize;
    let mut sum_draft_ms = 0.0f64;
    let mut sum_ver_ms = 0.0f64;
    let mut sum_com_ms = 0.0f64;

    while spec_tokens.len() < eq_target {
        let rem = eq_target - spec_tokens.len();
        let td = std::time::Instant::now();
        let dp = model.draft_dflash2_slot(0, cur_tok, 15.min(rem)).unwrap();
        let d_ms = td.elapsed().as_secs_f64() * 1000.0;
        let drafts: Vec<u32> = dp.iter().map(|&(t, _)| t).collect();
        let mut vtoks = Vec::with_capacity(1 + drafts.len());
        vtoks.push(cur_tok);
        vtoks.extend_from_slice(&drafts);

        let tv = std::time::Instant::now();
        let outs = model
            .forward_decode_segments(&[(0, vtoks.as_slice())], &[], false, false)
            .unwrap();
        let v_ms = tv.elapsed().as_secs_f64() * 1000.0;

        let mut acc = 0usize;
        for (idx, &dt) in drafts.iter().enumerate() {
            if outs[0].greedy_tokens[idx] == dt {
                acc += 1;
                if spec_tokens.len() < eq_target {
                    spec_tokens.push(dt);
                }
            } else {
                break;
            }
        }
        let next_tok = outs[0].greedy_tokens[acc];
        if spec_tokens.len() < eq_target {
            spec_tokens.push(next_tok);
        }
        let tc = std::time::Instant::now();
        model.commit_verified_segment(0, 0, 1 + acc).unwrap();
        let c_ms = tc.elapsed().as_secs_f64() * 1000.0;

        if steps > 0 {
            sum_draft_ms += d_ms;
            sum_ver_ms += v_ms;
            sum_com_ms += c_ms;
        }
        cur_tok = next_tok;
        total_acc += acc;
        steps += 1;
    }

    let warm_steps = steps.saturating_sub(1).max(1) as f64;
    let avg_step_ms = (sum_draft_ms + sum_ver_ms + sum_com_ms) / warm_steps;
    let emit_per_step = ((eq_target - 1) as f64) / (steps.max(1) as f64);
    println!(
        "real_52L_ubtree_greedy_eq exact_match={} steps={steps} total_acc={total_acc} emit_per_step={emit_per_step:.2} m1_ms={m1_ms:.2} draft_ms={:.2} ver_ms={:.2} com_ms={:.2} step_ms={avg_step_ms:.2}",
        spec_tokens == m1_tokens,
        sum_draft_ms / warm_steps,
        sum_ver_ms / warm_steps,
        sum_com_ms / warm_steps,
    );
    assert_eq!(
        spec_tokens, m1_tokens,
        "real 52-layer speculative DFlash-2 + UBTree diverged from M=1 greedy decode"
    );
}

#[test]
#[ignore]
fn bench_muse_glimmer_sm120_roofline() {
    let dir = TempDir::new("muse_glimmer_bench");
    let (cfg, synth) = make_synthetic_muse_glimmer(2, true);
    let basalt_path = write_synthetic_muse_glimmer_basalt(&dir.path, &cfg, &synth).unwrap();

    let nvrtc_cache = shared_nvrtc_cache_dir();
    let gpu = GpuCtx::new(Some(&nvrtc_cache));
    let (rt, kernels, gemm) = gpu.refs();
    let model = MuseGlimmerModel::open(
        rt,
        kernels,
        gemm,
        &basalt_path,
        MuseGlimmerLoadOptions {
            ctx_size: 128,
            near_kv_cells: Some(64),
            farkv_chunk_cells: Some(16),
            nvrtc_cache_dir: Some(nvrtc_cache),
            abl4: None,
            kv_dtype: DType::NvFp4,
            ..Default::default()
        },
    )
    .unwrap();
    let gl = model.glimmer_kernels();

    println!("sm_count={}", rt.info.sm_count);
    let shapes: &[(&str, u32, u32, u32, bool)] = &[
        ("gl_wgemm_nvfp4 M1  qgkv 10240x3840", 1, 10240, 3840, false),
        ("gl_wgemm_nvfp4 M16 qgkv 10240x3840", 16, 10240, 3840, false),
        ("gl_wgemm_nvfp4 M32 qgkv 10240x3840", 32, 10240, 3840, false),
        ("gl_wgemm_swiglu M1  15360x3840", 1, 15360, 3840, true),
        ("gl_wgemm_swiglu M16 15360x3840", 16, 15360, 3840, true),
        ("gl_wgemm_swiglu M32 15360x3840", 32, 15360, 3840, true),
        (
            "gl_wgemm_nvfp4 M1  head 200192x3840",
            1,
            200192,
            3840,
            false,
        ),
        (
            "gl_wgemm_nvfp4 M16 head 200192x3840",
            16,
            200192,
            3840,
            false,
        ),
        ("gl30b M16 qgkv  8704x6656", 16, 8704, 6656, false),
        ("gl30b M16 out   6656x4096", 16, 6656, 4096, false),
        ("gl30b M16 swig  19968x6656", 16, 19968, 6656, true),
        ("gl30b M16 down  6656x19968", 16, 6656, 19968, false),
        ("gl30b M16 fc    6656x6656", 16, 6656, 6656, false),
        ("gl30b M16 head  202112x6656", 16, 202112, 6656, false),
    ];

    let scratch_bytes = 64usize << 20;
    let scratch_buf = GpuBuffer::alloc(rt, scratch_bytes).unwrap();
    let d_scratch = scratch_buf.dev_ptr();
    rt.memset_async(d_scratch, 0, scratch_bytes, rt.compute_stream)
        .unwrap();

    for &(label, m, n, k, is_swiglu) in shapes {
        let w_bytes = nvfp4_planes_bytes(n, k);
        let pair_mult = if is_swiglu { 2usize } else { 1usize };
        let copies = ((160usize << 20) / (w_bytes * pair_mult).max(1)).clamp(1, 12);
        let w_buf = GpuBuffer::alloc(rt, copies * pair_mult * w_bytes).unwrap();
        let d_w = w_buf.dev_ptr();
        rt.memset_async(d_w, 0x34, copies * pair_mult * w_bytes, rt.compute_stream)
            .unwrap();
        let x_buf = GpuBuffer::alloc(rt, (m as usize) * (k as usize) * 2).unwrap();
        let d_x = x_buf.dev_ptr();
        rt.memset_async(
            d_x,
            0x3c,
            (m as usize) * (k as usize) * 2,
            rt.compute_stream,
        )
        .unwrap();
        let y_buf = GpuBuffer::alloc(rt, (m as usize) * (n as usize) * 4).unwrap();
        let d_y = y_buf.dev_ptr();

        let iters = if n >= 100_000 { 24usize } else { 80usize };
        for wi in 0..6usize {
            let base = d_w + ((wi % copies) * pair_mult * w_bytes) as u64;
            let epi = if is_swiglu {
                NvFp4Epilogue::SwiGlu {
                    w_up: base + w_bytes as u64,
                    w_up_scale_ptr: 0,
                    w_up_scale: 0.05,
                }
            } else {
                NvFp4Epilogue::Plain
            };
            gl.nvfp4_decode_gemv(
                kernels,
                rt.compute_stream,
                NvFp4DecodeGemvParams {
                    x: d_x,
                    x_dtype: DType::Bf16,
                    w: base,
                    w_scale_ptr: 0,
                    w_scale: 0.05,
                    y: d_y,
                    y_dtype: if is_swiglu { DType::Bf16 } else { DType::F32 },
                    scratch: d_scratch,
                    scratch_bytes,
                    m,
                    n,
                    k,
                    epilogue: epi,
                    enable_pdl: false,
                },
            )
            .unwrap();
        }
        rt.blocking_sync_compute().unwrap();

        let ev0 = OwnedCuEvent::new_timing(rt).unwrap();
        let ev1 = OwnedCuEvent::new_timing(rt).unwrap();
        ev0.record(rt.compute_stream).unwrap();
        for it in 0..iters {
            let base = d_w + ((it % copies) * pair_mult * w_bytes) as u64;
            let epi = if is_swiglu {
                NvFp4Epilogue::SwiGlu {
                    w_up: base + w_bytes as u64,
                    w_up_scale_ptr: 0,
                    w_up_scale: 0.05,
                }
            } else {
                NvFp4Epilogue::Plain
            };
            gl.nvfp4_decode_gemv(
                kernels,
                rt.compute_stream,
                NvFp4DecodeGemvParams {
                    x: d_x,
                    x_dtype: DType::Bf16,
                    w: base,
                    w_scale_ptr: 0,
                    w_scale: 0.05,
                    y: d_y,
                    y_dtype: if is_swiglu { DType::Bf16 } else { DType::F32 },
                    scratch: d_scratch,
                    scratch_bytes,
                    m,
                    n,
                    k,
                    epilogue: epi,
                    enable_pdl: false,
                },
            )
            .unwrap();
        }
        ev1.record(rt.compute_stream).unwrap();
        ev1.synchronize().unwrap();
        let ms = ev1.elapsed_ms_since(&ev0).unwrap() as f64;
        drop(y_buf);
        drop(x_buf);
        drop(w_buf);

        let us = (ms * 1000.0) / (iters as f64);
        let y_elem = if is_swiglu { 2usize } else { 4usize };
        let total_bytes = (pair_mult * w_bytes
            + (m as usize) * (k as usize) * 2
            + (m as usize) * (n as usize) * y_elem) as f64;
        let gbs = total_bytes / (us * 1e3);
        let tflops = (2.0 * (pair_mult as f64) * (m as f64) * (n as f64) * (k as f64)) / (us * 1e6);
        println!("{label:<38} {us:8.2} us | {gbs:7.1} GB/s | {tflops:6.2} TFLOPS");
        if m <= 16 {
            assert!(
                gbs >= 0.65 * 896.0,
                "{label} bandwidth {gbs:.1} GB/s < 65% of 896 GB/s (582.4 GB/s)"
            );
        } else {
            assert!(
                tflops >= 0.50 * 95.0,
                "{label} compute {tflops:.2} TFLOPS < 50% of SM120 BF16 W4A16 peak"
            );
        }
    }
    drop(scratch_buf);

    if let Some(pack_buf) = glimmer_model_path_from_env() {
        let pack_path = pack_buf.as_path();
        let abl_opt = if let Some(abl_path) = glimmer_abl_path_from_env() {
            let loaded = load_abliteration_adapter(&abl_path, None).unwrap();
            Some((loaded.abl4, 1.0f32))
        } else {
            None
        };
        let mut real_m = MuseGlimmerModel::open(
            rt,
            kernels,
            gemm,
            pack_path,
            MuseGlimmerLoadOptions {
                ctx_size: 4096,
                near_kv_cells: Some(4096),
                farkv_chunk_cells: Some(1024),
                nvrtc_cache_dir: Some(shared_nvrtc_cache_dir()),
                abl4: abl_opt,
                kv_dtype: DType::NvFp4,
                ..Default::default()
            },
        )
        .unwrap();
        let tap = EagerDebugTap::disabled();
        let prompt: Vec<u32> = (0..256)
            .map(|i| ((i * 7 + 11) % 5000 + 10) as u32)
            .collect();
        let pf = real_m
            .prefill_tokens(0, &prompt, &[], &[], false, &tap)
            .unwrap();
        let mut cur = pf.greedy_token;
        for _ in 0..3 {
            let dp = real_m.draft_dflash2_slot(0, cur, 15).unwrap();
            let mut vt = vec![cur];
            vt.extend(dp.iter().map(|&(t, _)| t));
            let outs = real_m
                .forward_decode_segments(&[(0, vt.as_slice())], &[], false, false)
                .unwrap();
            cur = outs[0].greedy_tokens[0];
            real_m.commit_verified_segment(0, 0, 1).unwrap();
        }
        let lin16 = [cur; 16];
        let _ = real_m
            .forward_decode_segments(&[(0, &lin16)], &[], false, false)
            .unwrap();
        let ev0 = OwnedCuEvent::new_timing(rt).unwrap();
        let ev1 = OwnedCuEvent::new_timing(rt).unwrap();
        ev0.record(rt.compute_stream).unwrap();
        for _ in 0..20 {
            let _ = real_m
                .forward_decode_segments(&[(0, &lin16)], &[], false, false)
                .unwrap();
        }
        ev1.record(rt.compute_stream).unwrap();
        ev1.synchronize().unwrap();
        let lin16_ms = (ev1.elapsed_ms_since(&ev0).unwrap() as f64) / 20.0;

        ev0.record(rt.compute_stream).unwrap();
        for _ in 0..20 {
            let _ = real_m.draft_dflash2_slot(0, cur, 15).unwrap();
        }
        ev1.record(rt.compute_stream).unwrap();
        ev1.synchronize().unwrap();
        let df15_ms = (ev1.elapsed_ms_since(&ev0).unwrap() as f64) / 20.0;
        println!("real_52L_pos260 lin16_ms={lin16_ms:.3} df15_ms={df15_ms:.3}");
    }
}

fn png_crc32(chunk_type: &[u8; 4], data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in chunk_type.iter().chain(data.iter()) {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320u32 & mask);
        }
    }
    !crc
}

fn push_png_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(chunk_type);
    out.extend_from_slice(data);
    out.extend_from_slice(&png_crc32(chunk_type, data).to_be_bytes());
}

fn make_deterministic_png(w: usize, h: usize, seed: u64) -> Vec<u8> {
    let row_bytes = 1 + w * 3;
    let mut raw = Vec::with_capacity(h * row_bytes);
    let mut s = seed;
    let w_f = w.max(1) as u32;
    let h_f = h.max(1) as u32;
    for y in 0..h {
        raw.push(0u8);
        let yu = y as u32;
        let in_header = yu < h_f / 12;
        let in_card_y = yu >= h_f / 6 && yu < (h_f * 5) / 6;
        for x in 0..w {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let xu = x as u32;
            let dither = ((s >> 61) as i32) - 3;
            let in_sidebar = xu < w_f / 5;
            let in_card_x = xu >= w_f / 4 && xu < (w_f * 7) / 8;
            let grid_line = xu.is_multiple_of(64) || yu.is_multiple_of(48);
            let text_bar = in_card_x && in_card_y && ((yu % 24) < 6) && ((xu % 96) < 72);
            let (mut r, mut g, mut b) = if in_header {
                (38i32, 46i32, 62i32)
            } else if in_sidebar {
                (28i32, 32i32, 42i32)
            } else if text_bar {
                (220i32, 228i32, 240i32)
            } else if grid_line {
                (80i32, 96i32, 120i32)
            } else if in_card_x && in_card_y {
                let gx = ((xu * 140) / w_f) as i32;
                let gy = ((yu * 120) / h_f) as i32;
                (50 + gx, 70 + gy, 110 + ((gx + gy) / 2))
            } else {
                let gx = ((xu * 90) / w_f) as i32;
                let gy = ((yu * 90) / h_f) as i32;
                (18 + gx, 24 + gy, 34 + gx)
            };
            let seed_tint = ((seed & 0x1f) as i32) - 15;
            r = (r + dither + seed_tint).clamp(0, 255);
            g = (g + dither - seed_tint / 2).clamp(0, 255);
            b = (b + dither + seed_tint / 2).clamp(0, 255);
            raw.extend_from_slice(&[r as u8, g as u8, b as u8]);
        }
    }
    let mut z = Vec::with_capacity(raw.len() + (raw.len() / 65535 + 2) * 5 + 6);
    z.extend_from_slice(&[0x78, 0x01]);
    let mut a = 1u32;
    let mut b = 0u32;
    for &byte in &raw {
        a = (a + byte as u32) % 65521;
        b = (b + a) % 65521;
    }
    let mut off = 0usize;
    while off < raw.len() {
        let take = (raw.len() - off).min(65535);
        let is_last = off + take == raw.len();
        z.push(u8::from(is_last));
        let len16 = take as u16;
        z.extend_from_slice(&len16.to_le_bytes());
        z.extend_from_slice(&(!len16).to_le_bytes());
        z.extend_from_slice(&raw[off..off + take]);
        off += take;
    }
    let adler = (b << 16) | a;
    z.extend_from_slice(&adler.to_be_bytes());

    let mut png = Vec::with_capacity(z.len() + 64);
    png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&(w as u32).to_be_bytes());
    ihdr[4..8].copy_from_slice(&(h as u32).to_be_bytes());
    ihdr[8] = 8;
    ihdr[9] = 2;
    push_png_chunk(&mut png, b"IHDR", &ihdr);
    push_png_chunk(&mut png, b"IDAT", &z);
    push_png_chunk(&mut png, b"IEND", &[]);
    png
}

#[test]
fn real_muse_glimmer_vision_720p_1440p_bench_and_parity() {
    let Some(pack_buf) = glimmer_model_path_from_env() else {
        println!(
            "skipping real_muse_glimmer_vision_720p_1440p_bench_and_parity: CALDERA_TEST_GLIMMER_MODEL unset or missing"
        );
        return;
    };
    let nvrtc_cache = shared_nvrtc_cache_dir();
    let gpu = GpuCtx::new(Some(&nvrtc_cache));
    let (rt, kernels, gemm) = gpu.refs();
    let mut model = MuseGlimmerModel::open(
        rt,
        kernels,
        gemm,
        pack_buf.as_path(),
        MuseGlimmerLoadOptions {
            ctx_size: 8192,
            near_kv_cells: Some(8192),
            farkv_chunk_cells: Some(1024),
            nvrtc_cache_dir: Some(nvrtc_cache),
            abl4: None,
            kv_dtype: DType::NvFp4,
            ..Default::default()
        },
    )
    .unwrap();
    if !model.has_vision() {
        println!(
            "skipping real_muse_glimmer_vision_720p_1440p_bench_and_parity: model pack has no vision weights"
        );
        return;
    }

    let png_720_warm = make_deterministic_png(1280, 720, 0x7200_0001);
    let png_720 = make_deterministic_png(1280, 720, 0x7200_0002);
    let png_1440 = make_deterministic_png(2560, 1440, 0x1440_0003);

    let (free_idle_before, vram_total) = rt.free_vram().unwrap();
    let t_cold = std::time::Instant::now();
    let warm_out = model
        .encode_images_dynamic(&[png_720_warm.as_slice()])
        .unwrap();
    let cold_720_ms = t_cold.elapsed().as_secs_f64() * 1000.0;
    assert!(!warm_out[0].is_empty() && warm_out[0].iter().all(|v| v.is_finite()));

    let t_720 = std::time::Instant::now();
    let out_720 = model.encode_images_dynamic(&[png_720.as_slice()]).unwrap();
    let warm_720_ms = t_720.elapsed().as_secs_f64() * 1000.0;

    let t_1440 = std::time::Instant::now();
    let out_1440 = model.encode_images_dynamic(&[png_1440.as_slice()]).unwrap();
    let warm_1440_ms = t_1440.elapsed().as_secs_f64() * 1000.0;
    let (free_idle_after, _) = rt.free_vram().unwrap();

    let ref_720 = model
        .encode_images_basalt_ref_unbuffered(&[png_720.as_slice()])
        .unwrap();
    let ref_1440 = model
        .encode_images_basalt_ref_unbuffered(&[png_1440.as_slice()])
        .unwrap();

    let t_old_720 = std::time::Instant::now();
    let (old_720, old_720_arena) = model
        .encode_images_legacy_unbuffered(&[png_720.as_slice()])
        .unwrap();
    let old_720_ms = t_old_720.elapsed().as_secs_f64() * 1000.0;

    let t_old_1440 = std::time::Instant::now();
    let (old_1440, old_1440_arena) = model
        .encode_images_legacy_unbuffered(&[png_1440.as_slice()])
        .unwrap();
    let old_1440_ms = t_old_1440.elapsed().as_secs_f64() * 1000.0;

    let e = model.glimmer_config().hidden_size;
    let toks_720 = out_720[0].len() / e;
    let toks_1440 = out_1440[0].len() / e;
    let new_720_arena = model.vision_arena_bytes_for_patches(toks_720 * 4).unwrap();
    let new_1440_arena = model.vision_arena_bytes_for_patches(toks_1440 * 4).unwrap();
    let cos_basalt_720 = cosine_similarity(&ref_720[0], &out_720[0]);
    let cos_basalt_1440 = cosine_similarity(&ref_1440[0], &out_1440[0]);
    let cos_fp32_720 = cosine_similarity(&old_720[0], &out_720[0]);
    let cos_fp32_1440 = cosine_similarity(&old_1440[0], &out_1440[0]);
    let used_idle_mib = (vram_total - free_idle_after) / (1 << 20);
    let retained_delta_mib = free_idle_before.saturating_sub(free_idle_after) / (1 << 20);

    println!(
        "real_glimmer_vision_720p toks={toks_720} before_ms={old_720_ms:.2} before_arena_mib={:.1} after_ms={warm_720_ms:.2} (cold_stage_ms={cold_720_ms:.2}) after_arena_mib={:.1} cos_basalt_ref={cos_basalt_720:.7} cos_fp32_legacy={cos_fp32_720:.7}",
        (old_720_arena as f64) / (1048576.0),
        (new_720_arena as f64) / (1048576.0),
    );
    println!(
        "real_glimmer_vision_1440p toks={toks_1440} before_ms={old_1440_ms:.2} before_arena_mib={:.1} after_ms={warm_1440_ms:.2} after_arena_mib={:.1} cos_basalt_ref={cos_basalt_1440:.7} cos_fp32_legacy={cos_fp32_1440:.7} idle_vram_mib={used_idle_mib} retained_delta_mib={retained_delta_mib}",
        (old_1440_arena as f64) / (1048576.0),
        (new_1440_arena as f64) / (1048576.0),
    );

    assert!(
        cos_basalt_720 >= 0.9999,
        "720p cos_basalt_ref={cos_basalt_720} < 0.9999"
    );
    assert!(
        cos_basalt_1440 >= 0.9999,
        "1440p cos_basalt_ref={cos_basalt_1440} < 0.9999"
    );
    assert!(
        cos_fp32_720 >= 0.955,
        "720p cos_fp32_legacy={cos_fp32_720} < 0.955"
    );
    assert!(
        cos_fp32_1440 >= 0.955,
        "1440p cos_fp32_legacy={cos_fp32_1440} < 0.955"
    );
    assert!(
        warm_720_ms < 200.0,
        "720p vision {warm_720_ms:.2}ms >= 200ms target"
    );
    assert!(
        warm_1440_ms < 1000.0,
        "1440p vision {warm_1440_ms:.2}ms >= 1000ms target"
    );
    assert!(
        new_1440_arena < (1usize << 30),
        "1440p arena {} >= 1 GiB",
        new_1440_arena
    );
    assert!(
        retained_delta_mib <= 4,
        "vision retained_delta_mib={retained_delta_mib} > 4 MiB"
    );
}

#[test]
fn real_muse_glimmer_vision_sanitizer_and_prefill_span() {
    let Some(pack_buf) = glimmer_model_path_from_env() else {
        println!(
            "skipping real_muse_glimmer_vision_sanitizer_and_prefill_span: CALDERA_TEST_GLIMMER_MODEL unset or missing"
        );
        return;
    };
    let nvrtc_cache = shared_nvrtc_cache_dir();
    let gpu = GpuCtx::new(Some(&nvrtc_cache));
    let (rt, kernels, gemm) = gpu.refs();
    let mut model = MuseGlimmerModel::open(
        rt,
        kernels,
        gemm,
        pack_buf.as_path(),
        MuseGlimmerLoadOptions {
            ctx_size: 512,
            near_kv_cells: Some(512),
            farkv_chunk_cells: Some(128),
            nvrtc_cache_dir: Some(nvrtc_cache),
            abl4: None,
            kv_dtype: DType::NvFp4,
            ..Default::default()
        },
    )
    .unwrap();
    if !model.has_vision() {
        return;
    }
    let png_tiny = make_deterministic_png(120, 80, 0x0080_0120);
    let cached = model.encode_images_cached(&[png_tiny.as_slice()]).unwrap();
    let n_vis = cached[0].plan.rows * cached[0].plan.cols;
    let ref_tiny = model
        .encode_images_basalt_ref_unbuffered(&[png_tiny.as_slice()])
        .unwrap();
    let cos_tiny = cosine_similarity(&ref_tiny[0], &cached[0].rows_f32);
    assert!(cos_tiny >= 0.9999, "tiny vision cos={cos_tiny}");
    let patch_tok = model.glimmer_config().patch_token_id;
    let mut mm_prompt = vec![2u32, 1041];
    mm_prompt.extend(std::iter::repeat_n(patch_tok, n_vis));
    mm_prompt.extend_from_slice(&[334, 42]);
    let tap = EagerDebugTap::disabled();
    let pf = model
        .prefill_tokens(0, &mm_prompt, &[png_tiny.as_slice()], &[], true, &tap)
        .unwrap();
    assert!(pf.logits.as_ref().unwrap().iter().all(|v| v.is_finite()));
}

#[test]
fn synthetic_muse_glimmer_backend_traits_elastic_park_warm_spec() {
    let dir = TempDir::new("muse_glimmer_backend_traits");
    let (cfg, synth) = make_synthetic_muse_glimmer(8, true);
    let basalt_path = write_synthetic_muse_glimmer_basalt(&dir.path, &cfg, &synth).unwrap();

    let nvrtc_cache = shared_nvrtc_cache_dir();
    let gpu = GpuCtx::new(Some(&nvrtc_cache));
    let (rt, kernels, gemm) = gpu.refs();

    let broker = VramBroker::with_budget(rt, 4 * VRAM_BROKER_SLAB_BYTES, 64 << 20).unwrap();
    let host_broker = HostMemoryBroker::new(HostMemoryBrokerConfig::manual());

    let mut model = MuseGlimmerModel::load_basalt(
        rt,
        kernels,
        gemm,
        &basalt_path,
        MuseGlimmerLoadOptions {
            ctx_size: 256,
            near_kv_cells: Some(64),
            farkv_chunk_cells: Some(32),
            nvrtc_cache_dir: Some(nvrtc_cache),
            abl4: None,
            kv_dtype: DType::NvFp4,
            vram_broker: Some(Arc::clone(&broker)),
            shared_uring: None,
            host_memory_broker: Some(Arc::clone(&host_broker)),
            elastic_kv_initial_slabs: Some(2),
        },
    )
    .unwrap();

    assert_eq!(model.topology().max_batch_slots, 2);
    assert_eq!(model.topology().pos_encoding, PosEncodingKind::Linear1D);
    assert_eq!(model.topology().kv_slots.len(), 3);
    assert_eq!(model.topology().running_state.regions.len(), 2);
    assert!(model.as_speculative().is_some());
    assert!(model.as_vision().is_none());
    assert!(model.as_prefix_parkable().is_some());
    assert!(model.as_vram_shrinkable().is_some());
    assert!(model.as_warm_ram_standby().is_some());

    assert_eq!(broker.snapshot().total_leased_slabs(), 2);
    let vram_initial = model.vram_used_bytes();
    let elastic_initial = model.as_vram_shrinkable().unwrap().vram_elastic_bytes();
    assert_eq!(elastic_initial, VRAM_BROKER_SLAB_BYTES);

    let prompt: Vec<u32> = (0..24).map(|i| ((i * 13 + 7) % 480) as u32).collect();
    let pf_base = ModelBackend::prefill_chunk(&mut model, 0, &prompt, &[]).unwrap();
    assert!(pf_base.logits_f32.is_some());
    let dec_base = ModelBackend::decode_one(&mut model, 0, 31, true).unwrap();

    ModelBackend::reset_seq(&mut model, 0).unwrap();
    let _ = ModelBackend::prefill_chunk(&mut model, 0, &prompt, &[]).unwrap();
    let shrunk_bytes = model
        .as_vram_shrinkable()
        .unwrap()
        .shrink_vram_bytes(VRAM_BROKER_SLAB_BYTES)
        .unwrap();
    assert_eq!(shrunk_bytes, VRAM_BROKER_SLAB_BYTES);
    assert_eq!(broker.snapshot().total_leased_slabs(), 1);
    assert!(broker.snapshot().free_physical_slabs >= 1);
    assert_eq!(
        model.vram_used_bytes(),
        vram_initial - VRAM_BROKER_SLAB_BYTES
    );
    assert_eq!(model.as_vram_shrinkable().unwrap().vram_elastic_bytes(), 0);

    let dec_shrunk = ModelBackend::decode_one(&mut model, 0, 31, true).unwrap();
    assert_eq!(dec_shrunk.argmax_token, dec_base.argmax_token);
    assert_eq!(dec_shrunk.logits_f32, dec_base.logits_f32);

    let regrown_bytes = model
        .as_vram_shrinkable()
        .unwrap()
        .regrow_vram_bytes(VRAM_BROKER_SLAB_BYTES)
        .unwrap();
    assert_eq!(regrown_bytes, VRAM_BROKER_SLAB_BYTES);
    assert_eq!(broker.snapshot().total_leased_slabs(), 2);
    assert_eq!(model.vram_used_bytes(), vram_initial);

    ModelBackend::reset_seq(&mut model, 0).unwrap();
    ModelBackend::reset_seq(&mut model, 1).unwrap();
    let page_toks = model.as_prefix_parkable().unwrap().park_page_tokens();
    assert_eq!(page_toks, 32);
    let expected_schema_hash = model.topology().v3_schema_hash();
    assert_eq!(
        model.as_prefix_parkable().unwrap().park_schema_hash(),
        expected_schema_hash
    );

    let long_len = 2 * page_toks + 9;
    let long_prompt: Vec<u32> = (0..long_len).map(|i| ((i * 17 + 5) % 480) as u32).collect();
    let _ = ModelBackend::prefill_chunk(&mut model, 0, &long_prompt, &[]).unwrap();
    assert!(model.far_kv_chunk_count(0) >= 1);

    let page0 = model
        .as_prefix_parkable()
        .unwrap()
        .export_kv_page(0, 0)
        .unwrap();
    let page1 = model
        .as_prefix_parkable()
        .unwrap()
        .export_kv_page(0, 1)
        .unwrap();
    let parked_state = model
        .as_prefix_parkable()
        .unwrap()
        .export_running_state(0)
        .unwrap();
    assert_eq!(parked_state.token_count, long_len);

    let dec_after_long = ModelBackend::decode_one(&mut model, 0, 77, true).unwrap();

    let restored_full = model
        .as_prefix_parkable()
        .unwrap()
        .restore_kv_pages_and_state(1, 0, &[&page0, &page1], &parked_state)
        .unwrap();
    assert_eq!(restored_full, long_len);
    let dec_restored_full = ModelBackend::decode_one(&mut model, 1, 77, true).unwrap();
    assert_eq!(dec_restored_full.argmax_token, dec_after_long.argmax_token);
    let full_restore_cos = cosine_similarity(
        dec_restored_full.logits_f32.as_ref().unwrap(),
        dec_after_long.logits_f32.as_ref().unwrap(),
    );
    assert!(
        full_restore_cos >= 0.999999,
        "full PrefixParkable restore cos={full_restore_cos}"
    );

    let restored_partial = model
        .as_prefix_parkable()
        .unwrap()
        .restore_kv_pages_and_state(0, 1, &[&page1], &parked_state)
        .unwrap();
    assert_eq!(restored_partial, long_len);
    let dec_restored_partial = ModelBackend::decode_one(&mut model, 0, 77, true).unwrap();
    assert_eq!(
        dec_restored_partial.argmax_token,
        dec_after_long.argmax_token
    );
    let partial_restore_cos = cosine_similarity(
        dec_restored_partial.logits_f32.as_ref().unwrap(),
        dec_after_long.logits_f32.as_ref().unwrap(),
    );
    assert!(
        partial_restore_cos >= 0.999999,
        "partial PrefixParkable restore cos={partial_restore_cos}"
    );

    let batch_outs = ModelBackend::decode_batch(
        &mut model,
        &[
            StepBatchItem {
                seq_slot: 0,
                token: dec_after_long.argmax_token,
                banned_tokens: &[dec_after_long.argmax_token],
            },
            StepBatchItem {
                seq_slot: 1,
                token: dec_after_long.argmax_token,
                banned_tokens: &[],
            },
        ],
        false,
    )
    .unwrap();
    assert_eq!(batch_outs.len(), 2);
    assert_ne!(batch_outs[0].argmax_token, dec_after_long.argmax_token);

    let abl = make_synthetic_abl4(cfg.block_count, cfg.hidden_size);
    model.swap_abl4(Some(&abl), 1.0).unwrap();
    ModelBackend::reset_seq(&mut model, 0).unwrap();
    ModelBackend::reset_seq(&mut model, 1).unwrap();
    let pf_pre_warm = ModelBackend::prefill_chunk(&mut model, 0, &prompt, &[]).unwrap();
    let dec_pre_warm = ModelBackend::decode_one(&mut model, 0, 29, true).unwrap();

    let vram_before_demote = model.vram_used_bytes();
    assert!(vram_before_demote > 0);
    let freed_demote1 = model
        .as_warm_ram_standby()
        .unwrap()
        .demote_to_warm_ram()
        .unwrap();
    assert_eq!(freed_demote1, vram_before_demote);
    assert!(model.as_warm_ram_standby().unwrap().is_demoted());
    assert_eq!(model.vram_used_bytes(), 0);
    assert_eq!(broker.snapshot().total_leased_slabs(), 0);
    assert!(ModelBackend::prefill_chunk(&mut model, 0, &prompt, &[]).is_err());

    let restored_promote1 = model
        .as_warm_ram_standby()
        .unwrap()
        .promote_from_warm_ram()
        .unwrap();
    assert_eq!(restored_promote1, vram_before_demote);
    assert!(!model.as_warm_ram_standby().unwrap().is_demoted());
    assert_eq!(broker.snapshot().total_leased_slabs(), 2);

    let freed_demote2 = model
        .as_warm_ram_standby()
        .unwrap()
        .demote_to_warm_ram()
        .unwrap();
    assert_eq!(freed_demote2, vram_before_demote);
    let restored_promote2 = model
        .as_warm_ram_standby()
        .unwrap()
        .promote_from_warm_ram()
        .unwrap();
    assert_eq!(restored_promote2, vram_before_demote);

    let pf_post_warm = ModelBackend::prefill_chunk(&mut model, 0, &prompt, &[]).unwrap();
    let dec_post_warm = ModelBackend::decode_one(&mut model, 0, 29, true).unwrap();
    assert_eq!(pf_post_warm.argmax_token, pf_pre_warm.argmax_token);
    assert_eq!(pf_post_warm.logits_f32, pf_pre_warm.logits_f32);
    assert_eq!(dec_post_warm.argmax_token, dec_pre_warm.argmax_token);
    assert_eq!(dec_post_warm.logits_f32, dec_pre_warm.logits_f32);
    model.swap_abl4(None, 0.0).unwrap();

    ModelBackend::reset_seq(&mut model, 0).unwrap();
    let pf_ref = ModelBackend::prefill_chunk(&mut model, 0, &prompt, &[]).unwrap();
    let mut ref_gen = vec![pf_ref.argmax_token];
    while ref_gen.len() < 6 {
        let last = *ref_gen.last().unwrap();
        let step = ModelBackend::decode_one(&mut model, 0, last, false).unwrap();
        ref_gen.push(step.argmax_token);
    }

    ModelBackend::reset_seq(&mut model, 0).unwrap();
    let pf_spec = ModelBackend::prefill_chunk(&mut model, 0, &prompt, &[]).unwrap();
    let mut spec_gen = vec![pf_spec.argmax_token];
    let mut cur_tok = pf_spec.argmax_token;
    {
        let spec = model.as_speculative().unwrap();
        assert_eq!(spec.max_draft_depth(), 15);
        assert!(spec.owns_kv_cache());
    }
    let mut saw_tree_proposal = false;
    while spec_gen.len() < 6 {
        let rem = 6 - spec_gen.len();
        let prop = model
            .as_speculative()
            .unwrap()
            .draft_proposal(0, cur_tok, 7.min(rem))
            .unwrap();
        if matches!(prop, DraftProposal::Tree { .. }) {
            saw_tree_proposal = true;
        }
        let ver = model
            .as_speculative()
            .unwrap()
            .verify_proposal(0, &prop, 0.0, 1.0, &[])
            .unwrap();
        for &at in &ver.accepted_tokens {
            if spec_gen.len() < 6 {
                spec_gen.push(at);
            }
        }
        if spec_gen.len() < 6 {
            spec_gen.push(ver.bonus_token);
        }
        cur_tok = ver.bonus_token;
    }
    assert!(saw_tree_proposal, "expected UBTree DraftProposal::Tree");
    assert_eq!(spec_gen, ref_gen);

    let len_before_chain = ModelBackend::seq_len(&model, 0);
    let _ = model
        .as_speculative()
        .unwrap()
        .draft_proposal(0, cur_tok, 4)
        .unwrap();
    let chain_prop = DraftProposal::Chain {
        tokens: vec![11, 22, 33, 44],
        proposal_probs: Some(vec![0.5, 0.5, 0.5, 0.5]),
    };
    let chain_ver = model
        .as_speculative()
        .unwrap()
        .verify_proposal(0, &chain_prop, 0.8, 0.9, &[0])
        .unwrap();
    assert_ne!(chain_ver.bonus_token, 0);
    assert_eq!(
        chain_ver.p_max_values.len(),
        1 + chain_ver.accepted_tokens.len()
    );
    assert_eq!(
        ModelBackend::seq_len(&model, 0),
        len_before_chain + 1 + chain_ver.accepted_tokens.len()
    );

    let prof = ModelBackend::profile_detail(&model).expect("MuseGlimmerModel profile_detail");
    assert!(prof.expert_map.is_empty());
    assert!(prof.gpu_phases.decode_k1_steps > 0);
    assert!(prof.gpu_phases.verify_steps > 0);
    assert!(prof.gpu_phases.step_gpu_total_us > 0.0);
    assert!(prof.gpu_phases.draft_backbone_us > 0.0);
    assert!(prof.roofline.avg_gpu_bytes_per_step > 0);
    assert!(prof.roofline.achieved_vram_gb_s_wall > 0.0);
    ModelBackend::reset_profile_detail(&mut model);
    let prof_reset = ModelBackend::profile_detail(&model).expect("reset profile_detail");
    assert_eq!(prof_reset.gpu_phases.decode_k1_steps, 0);
    assert_eq!(prof_reset.gpu_phases.verify_steps, 0);
}
