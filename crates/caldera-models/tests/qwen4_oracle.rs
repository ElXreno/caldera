use caldera_cuda::{CudaRuntime, KernelLibrary, NvrtcGemmBackend, VramBroker, VramBrokerConfig};
use caldera_hal::{HostMemoryBroker, HostMemoryBrokerConfig};
use caldera_io::SharedUringDiskFallback;
use caldera_kv::KvSlotKind;
use caldera_models::common::adapters::load_abliteration_adapter;
use caldera_models::{
    CpuQwen4Ref, DraftProposal, ModelBackend, ModelError, PosEncodingKind, PrefixParkable,
    Qwen4Config, Qwen4ImageEmbedSpan, Qwen4LoadOptions, Qwen4Model, SpeculativeBackend,
    VramShrinkable, WarmRamStandby, cosine_similarity_f32, write_synthetic_qwen4_abl2,
    write_synthetic_qwen4_basalt,
};
use std::fs;
use std::path::Path;
use std::sync::Arc;

fn softmax_pmax(xs: &[f32]) -> f32 {
    let mut mx = f32::NEG_INFINITY;
    for &v in xs {
        if v > mx {
            mx = v;
        }
    }
    let mut sum = 0.0f64;
    for &v in xs {
        sum += ((v - mx) as f64).exp();
    }
    (1.0 / sum) as f32
}

fn argmax_f32(xs: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in xs.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn qwen4_synthetic_prefill_decode_dflash2_b2_and_abl2_parity() {
    let Ok(rt) = CudaRuntime::new(0) else {
        eprintln!("skipping qwen4 synthetic oracle: no CUDA runtime");
        return;
    };
    if rt.info.cc_major != 12 {
        eprintln!(
            "skipping qwen4 synthetic oracle: requires SM120, found {}.{}",
            rt.info.cc_major, rt.info.cc_minor
        );
        return;
    }

    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("caldera_qwen4_synth_{pid}"));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    let basalt_path = dir.join("qwen4_tiny.basalt");
    let abl2_path = dir.join("qwen4_tiny.abl2");

    let cfg = Qwen4Config::synthetic_tiny();
    write_synthetic_qwen4_basalt(&basalt_path, &cfg, 0x5177_656e_3400_0001)
        .expect("write synthetic basalt");
    write_synthetic_qwen4_abl2(&abl2_path, &cfg, 0x4162_6c32_0000_0002)
        .expect("write synthetic abl2");

    {
        let cpu_ref = CpuQwen4Ref::open(&basalt_path).expect("open cpu ref");
        let opts = Qwen4LoadOptions {
            verify_section_checksums: true,
            max_context_len: 1024,
            ..Default::default()
        };
        let mut model = Qwen4Model::open(&rt, &basalt_path, opts).expect("open Qwen4Model");

        for (kname, regs, smem, local) in model.kernel_library().qwen4_kernel_resource_stats() {
            assert_eq!(
                local, 0,
                "kernel {kname} spilled local={local}B (regs={regs} smem={smem})"
            );
        }

        let prompt: Vec<u32> = vec![
            1, 7, 13, 29, 41, 53, 67, 89, 101, 113, 127, 131, 149, 163, 179, 191, 199, 211, 223,
        ];
        let cpu_out = cpu_ref.forward_tokens(&prompt).expect("cpu prefill");
        let gpu_logits = model.prefill(0, &prompt).expect("gpu prefill");
        let prefill_cos = cosine_similarity_f32(&cpu_out.logits, &gpu_logits);
        let prefill_mad = max_abs_diff(&cpu_out.logits, &gpu_logits);
        eprintln!(
            "qwen4 synthetic prefill (19 tok): cos_sim={prefill_cos:.7} max_abs_diff={prefill_mad:.6}"
        );
        assert!(
            prefill_cos >= 0.9995,
            "synthetic prefill cos_sim {prefill_cos} < 0.9995"
        );
        assert_eq!(argmax_f32(&cpu_out.logits), argmax_f32(&gpu_logits));

        let mut full_seq = prompt.clone();
        let mut cur_tok = argmax_f32(&gpu_logits);
        let mut t1_tokens = Vec::new();
        for step in 0..5 {
            full_seq.push(cur_tok);
            let logits = model
                .decode_one_logits(0, cur_tok)
                .expect("gpu decode_one_logits");
            let next_tok = argmax_f32(&logits);
            t1_tokens.push(next_tok);
            if step == 4 {
                let cpu_dec = cpu_ref.forward_tokens(&full_seq).expect("cpu full decode");
                let dec_cos = cosine_similarity_f32(&cpu_dec.logits, &logits);
                let dec_mad = max_abs_diff(&cpu_dec.logits, &logits);
                eprintln!(
                    "qwen4 synthetic 5-step decode: cos_sim={dec_cos:.7} max_abs_diff={dec_mad:.6}"
                );
                assert!(
                    dec_cos >= 0.9995,
                    "synthetic multi-step decode cos_sim {dec_cos} < 0.9995"
                );
            }
            cur_tok = next_tok;
        }

        model.reset_slot(0).expect("reset slot 0");
        let g0 = model.prefill(0, &prompt).expect("re-prefill slot 0");
        let mut anchor = argmax_f32(&g0);
        let first_logits = model
            .decode_one_logits(0, anchor)
            .expect("ref logits for pmax");
        let expected_first_pmax = softmax_pmax(&first_logits);

        model.reset_slot(0).expect("reset slot 0 again");
        let _ = model.prefill(0, &prompt).expect("re-prefill slot 0 again");
        let mut spec_tokens = Vec::new();
        let mut checked_first_pmax = false;
        while spec_tokens.len() < 5 {
            let rem = 5 - spec_tokens.len();
            let step = model
                .speculative_step_greedy(0, anchor, rem, &[])
                .expect("speculative_step_greedy");
            assert_eq!(step.emitted_tokens.len(), step.emitted_pmax.len());
            for &pm in &step.emitted_pmax {
                assert!(
                    pm > 0.0 && pm < 1.0,
                    "expected real softmax p_max, got {pm}"
                );
            }
            if !checked_first_pmax {
                assert!(
                    (step.emitted_pmax[0] - expected_first_pmax).abs() < 1e-4,
                    "p_max {} != expected {}",
                    step.emitted_pmax[0],
                    expected_first_pmax
                );
                checked_first_pmax = true;
            }
            anchor = step.next_anchor;
            spec_tokens.extend_from_slice(&step.emitted_tokens);
        }
        spec_tokens.truncate(5);
        assert_eq!(
            spec_tokens, t1_tokens,
            "DFlash-2 speculative greedy sequence diverged from T=1 decode"
        );

        let prompt_b0: Vec<u32> = vec![1, 11, 22, 33, 44, 55, 66, 77, 88];
        let prompt_b1: Vec<u32> = vec![1, 90, 81, 72, 63, 54, 45, 36, 27, 18, 9];
        model.reset_slot(0).expect("reset slot 0 for b2");
        model.reset_slot(1).expect("reset slot 1 for b2");
        let p0_logits = model.prefill(0, &prompt_b0).expect("prefill b0");
        let p1_logits = model.prefill(1, &prompt_b1).expect("prefill b1");
        let tok_b0 = argmax_f32(&p0_logits);
        let tok_b1 = argmax_f32(&p1_logits);
        let (b2_l0, b2_l1) = model
            .decode_pair_b2_logits(tok_b0, tok_b1)
            .expect("decode_pair_b2_logits");
        let mut seq_b0 = prompt_b0.clone();
        seq_b0.push(tok_b0);
        let mut seq_b1 = prompt_b1.clone();
        seq_b1.push(tok_b1);
        let cpu_b0 = cpu_ref.forward_tokens(&seq_b0).expect("cpu b0");
        let cpu_b1 = cpu_ref.forward_tokens(&seq_b1).expect("cpu b1");
        let cos_b0 = cosine_similarity_f32(&cpu_b0.logits, &b2_l0);
        let cos_b1 = cosine_similarity_f32(&cpu_b1.logits, &b2_l1);
        eprintln!("qwen4 synthetic B=2 decode: cos_b0={cos_b0:.7} cos_b1={cos_b1:.7}");
        assert!(cos_b0 >= 0.9995, "B=2 slot 0 cos_sim {cos_b0} < 0.9995");
        assert!(cos_b1 >= 0.9995, "B=2 slot 1 cos_sim {cos_b1} < 0.9995");

        let mut ref_b0 = vec![argmax_f32(&b2_l0)];
        let mut c0 = ref_b0[0];
        for _ in 0..5 {
            c0 = model.decode_one_greedy(0, c0).expect("t1 ref b0");
            ref_b0.push(c0);
        }
        let mut ref_b1 = vec![argmax_f32(&b2_l1)];
        let mut c1 = ref_b1[0];
        for _ in 0..5 {
            c1 = model.decode_one_greedy(1, c1).expect("t1 ref b1");
            ref_b1.push(c1);
        }
        model.reset_slot(0).expect("reset slot 0 for b2 spec");
        model.reset_slot(1).expect("reset slot 1 for b2 spec");
        let p0_s = model.prefill(0, &prompt_b0).expect("prefill b0 spec");
        let p1_s = model.prefill(1, &prompt_b1).expect("prefill b1 spec");
        let mut a0 = argmax_f32(&p0_s);
        let mut a1 = argmax_f32(&p1_s);
        let mut got_b0 = Vec::new();
        let mut got_b1 = Vec::new();
        while got_b0.len() < 6 && got_b1.len() < 6 {
            let (s0, s1) = model
                .speculative_pair_b2_greedy(a0, a1, 6 - got_b0.len(), 6 - got_b1.len())
                .expect("speculative_pair_b2_greedy");
            a0 = s0.next_anchor;
            a1 = s1.next_anchor;
            got_b0.extend_from_slice(&s0.emitted_tokens);
            got_b1.extend_from_slice(&s1.emitted_tokens);
        }
        while got_b0.len() < 6 {
            let s0 = model
                .speculative_step_greedy(0, a0, 6 - got_b0.len(), &[])
                .expect("tail b0");
            a0 = s0.next_anchor;
            got_b0.extend_from_slice(&s0.emitted_tokens);
        }
        while got_b1.len() < 6 {
            let s1 = model
                .speculative_step_greedy(1, a1, 6 - got_b1.len(), &[])
                .expect("tail b1");
            a1 = s1.next_anchor;
            got_b1.extend_from_slice(&s1.emitted_tokens);
        }
        assert_eq!(got_b0, ref_b0, "B=2 DFlash-2 slot 0 greedy mismatch");
        assert_eq!(got_b1, ref_b1, "B=2 DFlash-2 slot 1 greedy mismatch");

        let loaded_abl = load_abliteration_adapter(&abl2_path, None).expect("load abl2");
        let mut cpu_abl = CpuQwen4Ref::open(&basalt_path).expect("open cpu ref for abl2");
        cpu_abl.set_abl4(Some(loaded_abl.abl4.clone()), 1.0);
        model
            .swap_abl4(Some(&loaded_abl.abl4), 1.0)
            .expect("swap abl2");
        model.reset_slot(0).expect("reset slot 0 for abl2");
        let gpu_abl_logits = model.prefill(0, &prompt).expect("gpu prefill with abl2");
        let cpu_abl_out = cpu_abl
            .forward_tokens(&prompt)
            .expect("cpu prefill with abl2");
        let abl_cos = cosine_similarity_f32(&cpu_abl_out.logits, &gpu_abl_logits);
        let unabl_vs_abl = cosine_similarity_f32(&gpu_logits, &gpu_abl_logits);
        eprintln!(
            "qwen4 synthetic ABL2 parity: cos_sim={abl_cos:.7} (unabl_vs_abl={unabl_vs_abl:.5})"
        );
        assert!(abl_cos >= 0.9995, "ABL2 parity cos_sim {abl_cos} < 0.9995");
        assert!(
            unabl_vs_abl < 0.9999,
            "ABL2 projection had no effect on logits"
        );

        let mut bad_abl = loaded_abl.abl4.clone();
        bad_abl.header.max_rank = 65;
        assert!(matches!(
            model.swap_abl4(Some(&bad_abl), 1.0),
            Err(ModelError::InvalidConfig(_))
        ));
        model.swap_abl4(None, 1.0).expect("clear abl4");

        let img_span = Qwen4ImageEmbedSpan {
            token_start: 2,
            cols: 2,
            rows: 2,
            embeddings_f32: (0..(4 * cfg.hidden_size))
                .map(|i| ((i % 17) as f32 - 8.0) * 0.03)
                .collect(),
        };
        let mm_prompt: Vec<u32> = vec![1, 5, 9, 9, 9, 9, 21, 34, 55];
        let txt_prompt: Vec<u32> = vec![1, 90, 81, 72, 63, 54, 45];

        model.reset_slot(0).expect("reset slot 0 mm ref");
        let mm_pf_ref = model
            .prefill_with_images(0, &mm_prompt, std::slice::from_ref(&img_span))
            .expect("prefill_with_images ref");
        let mm_tok0 = argmax_f32(&mm_pf_ref);
        let mm_dec1_ref = model
            .decode_one_logits(0, mm_tok0)
            .expect("mm single-slot decode 1");
        let mut mm_ref_seq = vec![argmax_f32(&mm_dec1_ref)];
        let mut mm_cur = mm_ref_seq[0];
        for _ in 0..3 {
            mm_cur = model
                .decode_one_greedy(0, mm_cur)
                .expect("mm single-slot t1");
            mm_ref_seq.push(mm_cur);
        }

        model.reset_slot(0).expect("reset slot 0 mm b2");
        model.reset_slot(1).expect("reset slot 1 txt b2");
        let mm_pf_b2 = model
            .prefill_with_images(0, &mm_prompt, &[img_span])
            .expect("prefill_with_images b2");
        let txt_pf_b2 = model.prefill(1, &txt_prompt).expect("prefill txt b2");
        assert!(cosine_similarity_f32(&mm_pf_ref, &mm_pf_b2) >= 0.999999);
        let (b2_mm_l0, _b2_txt_l1) = model
            .decode_pair_b2_logits(argmax_f32(&mm_pf_b2), argmax_f32(&txt_pf_b2))
            .expect("B=2 multimodal+text decode_pair_b2_logits");
        let mm_b2_cos = cosine_similarity_f32(&mm_dec1_ref, &b2_mm_l0);
        assert!(
            mm_b2_cos >= 0.9999,
            "B=2 multimodal+text slot 0 cos_sim {mm_b2_cos} < 0.9999"
        );

        let stop_tok0 = mm_ref_seq[1];
        let (sp0, _sp1) = model
            .speculative_pair_b2_greedy_with_stops(mm_ref_seq[0], 1, 4, 4, &[stop_tok0], &[])
            .expect("speculative_pair_b2_greedy_with_stops");
        assert_eq!(sp0.emitted_tokens, vec![stop_tok0]);
        assert_eq!(model.slot_seq_len(0), mm_prompt.len() + 2);

        let shared_kl = Arc::new(KernelLibrary::load(&rt, None).expect("shared kl"));
        let shared_gemm = Arc::new(NvrtcGemmBackend::new(&rt, None).expect("shared gemm"));
        let mut shared_model = Qwen4Model::open_with_shared(
            &rt,
            shared_kl,
            shared_gemm,
            &basalt_path,
            Qwen4LoadOptions {
                max_context_len: 512,
                ..Default::default()
            },
        )
        .expect("open_with_shared");
        let shared_logits = shared_model.prefill(0, &prompt).expect("shared prefill");
        assert!(cosine_similarity_f32(&gpu_logits, &shared_logits) >= 0.999999);
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn qwen4_synthetic_backend_prefix_park_shrink_and_warm_ram_standby() {
    let Ok(rt) = CudaRuntime::new(0) else {
        eprintln!("skipping qwen4 backend synthetic test: no CUDA runtime");
        return;
    };
    if rt.info.cc_major != 12 {
        eprintln!(
            "skipping qwen4 backend synthetic test: requires SM120, found {}.{}",
            rt.info.cc_major, rt.info.cc_minor
        );
        return;
    }

    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("caldera_qwen4_backend_{pid}"));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    let basalt_path = dir.join("qwen4_tiny_backend.basalt");

    let cfg = Qwen4Config::synthetic_tiny();
    write_synthetic_qwen4_basalt(&basalt_path, &cfg, 0x5177_656e_3400_0009)
        .expect("write synthetic basalt");

    let broker = VramBroker::new(
        &rt,
        VramBrokerConfig {
            budget_bytes: Some(128 << 20),
            headroom_bytes: 0,
            slab_bytes: 2 << 20,
            enforce_live_headroom: false,
        },
    )
    .expect("create VramBroker");
    let host_broker = HostMemoryBroker::new(HostMemoryBrokerConfig::manual());
    let shared_uring = SharedUringDiskFallback::new_arc().expect("create SharedUringDiskFallback");

    {
        let opts = Qwen4LoadOptions {
            max_context_len: 1024,
            vram_broker: Some(Arc::clone(&broker)),
            shared_uring: Some(shared_uring),
            host_memory_broker: Some(Arc::clone(&host_broker)),
            ..Default::default()
        };
        let mut model = Qwen4Model::open(&rt, &basalt_path, opts).expect("open Qwen4Model");

        let topo = model.topology().clone();
        assert_eq!(topo.pos_encoding, PosEncodingKind::MRoPE3D);
        assert_eq!(topo.max_batch_slots, 2);
        assert_eq!(topo.residual_streams, cfg.hc_count);
        assert!(
            topo.kv_slots
                .iter()
                .any(|s| matches!(s.kind, KvSlotKind::SeparateKv { .. }))
        );
        assert!(
            topo.kv_slots
                .iter()
                .any(|s| matches!(s.kind, KvSlotKind::SparseIndexer { .. }))
        );
        assert!(
            topo.kv_slots
                .iter()
                .any(|s| matches!(s.kind, KvSlotKind::DrafterKv { .. }))
        );
        assert!(topo.running_state.region("gdn_conv").is_some());
        assert!(topo.running_state.region("gdn_state").is_some());
        assert_eq!(model.park_schema_hash(), topo.v3_schema_hash());
        assert!(model.as_speculative().is_some());
        assert!(model.as_prefix_parkable().is_some());
        assert!(model.as_vram_shrinkable().is_some());
        assert!(model.as_warm_ram_standby().is_some());
        assert!(model.as_vision().is_none());
        assert_eq!(model.max_draft_depth(), 15);
        assert!(model.owns_kv_cache());

        let prompt_a: Vec<u32> = vec![
            1, 7, 13, 29, 41, 53, 67, 89, 101, 113, 127, 131, 149, 163, 179, 191, 199, 211, 223,
        ];
        let pf_a = model
            .prefill_chunk(0, &prompt_a, &[])
            .expect("prefill_chunk prompt_a");
        assert_eq!(model.seq_len(0), prompt_a.len());
        let proposal = model
            .draft_proposal(0, pf_a.argmax_token, 3)
            .expect("draft_proposal");
        assert!(matches!(proposal, DraftProposal::Chain { .. }));
        let outcome = model
            .verify_proposal(0, &proposal, 0.0, 1.0, &[])
            .expect("verify_proposal");
        assert_eq!(
            outcome.p_max_values.len(),
            outcome.accepted_tokens.len() + 1
        );
        let mut verified_seq = outcome.accepted_tokens.clone();
        verified_seq.push(outcome.bonus_token);

        let pf_ref = model
            .prefill_chunk(1, &prompt_a, &[])
            .expect("prefill_chunk ref slot 1");
        let mut cur = pf_ref.argmax_token;
        let mut t1_seq = Vec::with_capacity(verified_seq.len());
        for _ in 0..verified_seq.len() {
            let step = model.decode_one(1, cur, false).expect("decode_one ref");
            t1_seq.push(step.argmax_token);
            cur = step.argmax_token;
        }
        assert_eq!(
            verified_seq, t1_seq,
            "SpeculativeBackend chain verify diverged from T=1 decode"
        );

        model.reset_seq(0).expect("reset slot 0");
        model.reset_seq(1).expect("reset slot 1");
        let _ = model
            .prefill_chunk(0, &prompt_a, &[])
            .expect("prefill_chunk prompt_a for park");
        let page0 = model.export_kv_page(0, 0).expect("export_kv_page 0");
        let state_a = model
            .export_running_state(0)
            .expect("export_running_state prompt_a");
        assert_eq!(state_a.token_count, prompt_a.len());

        let branch_1: Vec<u32> = vec![31, 37, 43, 47, 53];
        let branch_2: Vec<u32> = vec![101, 103, 107, 109, 113, 127];
        let out_b1 = model
            .prefill_chunk(0, &branch_1, &[])
            .expect("prefill branch 1");
        let dec_b1 = model
            .decode_one(0, out_b1.argmax_token, true)
            .expect("decode branch 1");

        assert!(
            model
                .rewind_seq(0, prompt_a.len())
                .expect("rewind_seq to prompt_a")
        );
        assert_eq!(model.seq_len(0), prompt_a.len());
        let out_b2_rewound = model
            .prefill_chunk(0, &branch_2, &[])
            .expect("prefill branch 2 after rewind");

        let _ = model
            .prefill_chunk(1, &prompt_a, &[])
            .expect("prefill prompt_a on slot 1");
        let out_b2_split_ref = model
            .prefill_chunk(1, &branch_2, &[])
            .expect("prefill branch 2 on slot 1");
        let rewind_exact_cos = cosine_similarity_f32(
            out_b2_rewound.logits_f32.as_ref().unwrap(),
            out_b2_split_ref.logits_f32.as_ref().unwrap(),
        );
        assert!(
            rewind_exact_cos >= 0.999999,
            "LCP rewind branch 2 split-exact cos_sim {rewind_exact_cos} < 0.999999"
        );
        assert_eq!(out_b2_rewound.argmax_token, out_b2_split_ref.argmax_token);

        model.reset_seq(1).expect("reset slot 1 for full prefill");
        let mut full_b2 = prompt_a.clone();
        full_b2.extend_from_slice(&branch_2);
        let out_b2_ref = model
            .prefill_chunk(1, &full_b2, &[])
            .expect("prefill full branch 2 on slot 1");
        let rewind_cos = cosine_similarity_f32(
            out_b2_rewound.logits_f32.as_ref().unwrap(),
            out_b2_ref.logits_f32.as_ref().unwrap(),
        );
        assert!(
            rewind_cos >= 0.9995,
            "LCP rewind branch 2 vs single-shot GEMM cos_sim {rewind_cos} < 0.9995"
        );
        assert_eq!(out_b2_rewound.argmax_token, out_b2_ref.argmax_token);

        model.reset_seq(0).expect("reset slot 0 before restore");
        let restored_len = model
            .restore_kv_pages_and_state(0, 0, &[page0.as_slice()], &state_a)
            .expect("restore_kv_pages_and_state");
        assert_eq!(restored_len, prompt_a.len());
        let out_b1_restored = model
            .prefill_chunk(0, &branch_1, &[])
            .expect("prefill branch 1 after parked restore");
        let dec_b1_restored = model
            .decode_one(0, out_b1_restored.argmax_token, true)
            .expect("decode branch 1 after parked restore");
        let park_pf_cos = cosine_similarity_f32(
            out_b1_restored.logits_f32.as_ref().unwrap(),
            out_b1.logits_f32.as_ref().unwrap(),
        );
        let park_dec_cos = cosine_similarity_f32(
            dec_b1_restored.logits_f32.as_ref().unwrap(),
            dec_b1.logits_f32.as_ref().unwrap(),
        );
        assert!(
            park_pf_cos >= 0.999999,
            "parked restore prefill cos_sim {park_pf_cos} < 0.999999"
        );
        assert!(
            park_dec_cos >= 0.999999,
            "parked restore decode cos_sim {park_dec_cos} < 0.999999"
        );
        assert_eq!(out_b1_restored.argmax_token, out_b1.argmax_token);
        assert_eq!(dec_b1_restored.argmax_token, dec_b1.argmax_token);

        assert!(
            model
                .clone_seq_prefix(0, 1, prompt_a.len())
                .expect("clone_seq_prefix")
        );
        assert_eq!(model.seq_len(1), prompt_a.len());
        let out_b2_cloned = model
            .prefill_chunk(1, &branch_2, &[])
            .expect("prefill branch 2 on cloned slot 1");
        let clone_exact_cos = cosine_similarity_f32(
            out_b2_cloned.logits_f32.as_ref().unwrap(),
            out_b2_split_ref.logits_f32.as_ref().unwrap(),
        );
        assert!(
            clone_exact_cos >= 0.999999,
            "clone_seq_prefix branch 2 split-exact cos_sim {clone_exact_cos} < 0.999999"
        );
        assert_eq!(out_b2_cloned.argmax_token, out_b2_split_ref.argmax_token);
        let clone_cos = cosine_similarity_f32(
            out_b2_cloned.logits_f32.as_ref().unwrap(),
            out_b2_ref.logits_f32.as_ref().unwrap(),
        );
        assert!(
            clone_cos >= 0.9995,
            "clone_seq_prefix branch 2 vs single-shot GEMM cos_sim {clone_cos} < 0.9995"
        );

        let long_prompt: Vec<u32> = (0..80u32).map(|i| 1 + (i * 13) % 240).collect();
        model.reset_seq(0).expect("reset slot 0 for 2-page park");
        let _ = model
            .prefill_chunk(0, &long_prompt, &[])
            .expect("prefill 80 tokens");
        let lp0 = model.export_kv_page(0, 0).expect("export page 0");
        let lp1 = model.export_kv_page(0, 1).expect("export page 1");
        let long_state = model.export_running_state(0).expect("export 80-tok state");
        let tail_tok = 77u32;
        let long_ref = model
            .decode_one(0, tail_tok, true)
            .expect("decode after 80 tokens");
        let restored_lcp = model
            .restore_kv_pages_and_state(0, 1, &[lp1.as_slice()], &long_state)
            .expect("restore with keep_pages=1");
        assert_eq!(restored_lcp, 80);
        let long_after_lcp = model
            .decode_one(0, tail_tok, true)
            .expect("decode after keep_pages=1 restore");
        assert!(
            cosine_similarity_f32(
                long_ref.logits_f32.as_ref().unwrap(),
                long_after_lcp.logits_f32.as_ref().unwrap(),
            ) >= 0.999999
        );
        model
            .reset_seq(0)
            .expect("reset slot 0 for full 2-page restore");
        let restored_full2 = model
            .restore_kv_pages_and_state(0, 0, &[lp0.as_slice(), lp1.as_slice()], &long_state)
            .expect("restore 2 pages from scratch");
        assert_eq!(restored_full2, 80);
        let long_after_full2 = model
            .decode_one(0, tail_tok, true)
            .expect("decode after 2-page restore");
        assert!(
            cosine_similarity_f32(
                long_ref.logits_f32.as_ref().unwrap(),
                long_after_full2.logits_f32.as_ref().unwrap(),
            ) >= 0.999999
        );

        model.reset_seq(1).expect("reset slot 1 for shrink");
        let elastic = model.vram_elastic_bytes();
        let min_res = model.vram_min_resident_bytes();
        assert!(elastic > 0, "expected positive elastic KV VRAM");
        assert!(min_res > 0, "expected positive min resident VRAM");
        assert_eq!(min_res + elastic, model.vram_used_bytes());
        let vram_before = model.vram_used_bytes();
        let leased_before = broker.snapshot().total_leased_slabs();
        let freed = model.shrink_vram_bytes(elastic).expect("shrink_vram_bytes");
        assert_eq!(freed, elastic);
        assert_eq!(model.vram_used_bytes(), vram_before - freed);
        assert!(broker.snapshot().total_leased_slabs() < leased_before);
        let regrown = model.regrow_vram_bytes(freed).expect("regrow_vram_bytes");
        assert_eq!(regrown, freed);
        assert_eq!(model.vram_used_bytes(), vram_before);

        model.reset_seq(0).expect("reset slot 0 for warm ram");
        let ref_warm_logits = model.prefill(0, &prompt_a).expect("prefill before demote");
        let leased_pre_demote = broker.snapshot().total_leased_slabs();
        assert!(!model.is_demoted());
        let freed_warm = model.demote_to_warm_ram().expect("demote_to_warm_ram");
        assert!(freed_warm > 0);
        assert!(model.is_demoted());
        assert!(broker.snapshot().total_leased_slabs() < leased_pre_demote);
        assert_eq!(broker.snapshot().total_leased_slabs(), 0);
        assert!(model.prefill(0, &prompt_a).is_err());

        let restored_warm = model
            .promote_from_warm_ram()
            .expect("promote_from_warm_ram");
        assert!(restored_warm > 0 && restored_warm <= freed_warm);
        assert!(!model.is_demoted());
        model.reset_seq(0).expect("reset slot 0 after promote");
        let post_warm_logits = model.prefill(0, &prompt_a).expect("prefill after promote");
        let warm_cos = cosine_similarity_f32(&ref_warm_logits, &post_warm_logits);
        assert!(
            warm_cos >= 0.999999,
            "warm RAM promote parity cos_sim {warm_cos} < 0.999999"
        );

        let t_demote2 = std::time::Instant::now();
        let freed_warm2 = model
            .demote_to_warm_ram()
            .expect("repeat demote_to_warm_ram");
        let demote2_ms = t_demote2.elapsed().as_secs_f64() * 1000.0;
        assert!(freed_warm2 >= restored_warm && freed_warm2 <= freed_warm);
        assert_eq!(broker.snapshot().total_leased_slabs(), 0);
        assert!(model.is_demoted());
        assert!(
            demote2_ms < 50.0,
            "repeat immutable demote took {demote2_ms:.2}ms"
        );
        let _ = model
            .promote_from_warm_ram()
            .expect("second promote_from_warm_ram");
        model.reset_seq(0).expect("reset slot 0 after 2nd promote");
        let post_warm_logits2 = model
            .prefill(0, &prompt_a)
            .expect("prefill after 2nd promote");
        assert!(cosine_similarity_f32(&ref_warm_logits, &post_warm_logits2) >= 0.999999);

        let prof = ModelBackend::profile_detail(&model).expect("Qwen4Model profile_detail");
        assert_eq!(prof.expert_map.len(), cfg.num_layers);
        assert!(prof.expert_map.iter().all(|e| e.all_resident));
        assert!(
            prof.expert_map
                .iter()
                .all(|e| e.vram_slots == cfg.num_experts)
        );
        assert!(prof.gpu_phases.decode_k1_steps > 0);
        assert!(prof.gpu_phases.step_gpu_total_us > 0.0);
        assert!(prof.roofline.avg_gpu_bytes_per_step > 0);
        assert!(prof.roofline.achieved_vram_gb_s_wall > 0.0);
        ModelBackend::reset_profile_detail(&mut model);
        let prof_reset = ModelBackend::profile_detail(&model).expect("reset profile_detail");
        assert_eq!(prof_reset.gpu_phases.decode_k1_steps, 0);
        assert_eq!(prof_reset.gpu_phases.verify_steps, 0);
    }

    let _ = broker
        .release_all_free_slabs()
        .expect("release_all_free_slabs");
    let final_snap = broker.snapshot();
    assert_eq!(final_snap.total_physical_slabs, 0);
    assert!(broker.is_idle());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn qwen4_real_basalt_35b_a3b_stq_and_abl2_oracle_parity() {
    let Ok(raw_basalt) = std::env::var("CALDERA_TEST_QWEN4_MODEL") else {
        eprintln!("skipping real Qwen4-35B-A3B-STQ oracle: CALDERA_TEST_QWEN4_MODEL unset");
        return;
    };
    let basalt_path = Path::new(&raw_basalt);
    if !basalt_path.is_file() {
        eprintln!(
            "skipping real Qwen4-35B-A3B-STQ oracle: {} not present",
            basalt_path.display()
        );
        return;
    }
    let Ok(rt) = CudaRuntime::new(0) else {
        eprintln!("skipping real Qwen4-35B-A3B-STQ oracle: no CUDA runtime");
        return;
    };
    if rt.info.cc_major != 12 {
        eprintln!("skipping real Qwen4-35B-A3B-STQ oracle: requires SM120");
        return;
    }

    let abl_opt = std::env::var("CALDERA_TEST_QWEN4_ABL")
        .ok()
        .and_then(|raw_abl| {
            let p = Path::new(&raw_abl);
            if p.is_file() {
                let a = load_abliteration_adapter(p, None).expect("load real .abl2");
                Some((a.abl4, 1.0f32))
            } else {
                None
            }
        });

    let prompt: Vec<u32> = vec![248045, 846, 198, 9419, 248046, 198, 248045, 74455];
    let mut cpu_ref = CpuQwen4Ref::open(basalt_path).expect("open real CpuQwen4Ref");
    if let Some((ref abl, sc)) = abl_opt {
        cpu_ref.set_abl4(Some(abl.clone()), sc);
    }
    let t_cpu = std::time::Instant::now();
    let cpu_out = cpu_ref
        .forward_tokens(&prompt)
        .expect("cpu 40-layer forward");
    let cpu_ms = t_cpu.elapsed().as_secs_f64() * 1000.0;

    let opts = Qwen4LoadOptions {
        abl4: abl_opt,
        max_context_len: 32_768,
        ..Default::default()
    };
    let mut model = Qwen4Model::open(&rt, basalt_path, opts).expect("open real Qwen4Model");
    let prof = model.phase_profile().clone();
    let (gpu_logits, gpu_layers) = model
        .prefill_traced(0, &prompt, &[])
        .expect("gpu 40-layer prefill_traced");

    let mut min_layer_cos = 1.0f64;
    let mut exact_topk_sets = 0usize;
    for (cl, gl) in cpu_out.layers.iter().zip(gpu_layers.iter()) {
        let lcos = cosine_similarity_f32(&cl.hidden_state, &gl.hidden_state);
        min_layer_cos = min_layer_cos.min(lcos);
        if let (Some(ct), Some(gt)) = (&cl.topk_ids, &gl.topk_ids) {
            let mut cs = ct.clone();
            let mut gs = gt.clone();
            cs.sort_unstable();
            gs.sort_unstable();
            if cs == gs {
                exact_topk_sets += 1;
            }
        }
    }

    let cos = cosine_similarity_f32(&cpu_out.logits, &gpu_logits);
    let mad = max_abs_diff(&cpu_out.logits, &gpu_logits);
    let cpu_top1 = argmax_f32(&cpu_out.logits);
    let gpu_top1 = argmax_f32(&gpu_logits);
    eprintln!(
        "REAL Qwen4-35B-A3B-STQ + ABL2 40-layer oracle: cos_sim={cos:.7} min_layer_cos={min_layer_cos:.7} exact_topk_sets={exact_topk_sets}/40 max_abs_diff={mad:.5} cpu_top1={cpu_top1} gpu_top1={gpu_top1} load={:.1}ms ({:.2} GB/s) cpu_ref={cpu_ms:.1}ms",
        prof.load_ms, prof.load_gb_s
    );
    assert!(
        cos >= 0.999,
        "real Qwen4-35B-A3B-STQ 40-layer oracle cos_sim {cos} < 0.999"
    );
    assert!(
        min_layer_cos >= 0.998,
        "real Qwen4-35B-A3B-STQ min_layer_cos {min_layer_cos} < 0.998"
    );
    assert_eq!(cpu_top1, gpu_top1, "real Qwen4 top-1 token mismatch");

    let mut prompt_plus_one = prompt.clone();
    prompt_plus_one.push(gpu_top1);
    let cpu_dec1 = cpu_ref
        .forward_tokens(&prompt_plus_one)
        .expect("cpu 40-layer decode step 1");
    let gpu_dec1_logits = model
        .decode_one_logits(0, gpu_top1)
        .expect("gpu decode_one_logits step 1");
    let gpu_pf11_logits = model
        .prefill(1, &prompt_plus_one)
        .expect("gpu 11-token prefill on slot 1");
    let dec1_vs_pf_cos = cosine_similarity_f32(&gpu_pf11_logits, &gpu_dec1_logits);
    let dec1_cos = cosine_similarity_f32(&cpu_dec1.logits, &gpu_dec1_logits);
    let dec1_cpu_top1 = argmax_f32(&cpu_dec1.logits);
    let dec1_gpu_top1 = argmax_f32(&gpu_dec1_logits);
    eprintln!(
        "REAL Qwen4-35B-A3B-STQ + ABL2 decode step 1: dec_vs_pf_cos={dec1_vs_pf_cos:.7} dec_vs_cpu_cos={dec1_cos:.7} cpu_top1={dec1_cpu_top1} gpu_top1={dec1_gpu_top1}"
    );
    assert!(
        dec1_vs_pf_cos >= 0.997,
        "real Qwen4 T=1 graph decode vs full prefill cos_sim {dec1_vs_pf_cos} < 0.997"
    );
    assert!(
        dec1_cos >= 0.995,
        "real Qwen4-35B-A3B-STQ decode step 1 vs CPU cos_sim {dec1_cos} < 0.995"
    );
    assert_eq!(
        dec1_cpu_top1, dec1_gpu_top1,
        "real Qwen4 decode step 1 top-1 mismatch"
    );
    model.reset_slot(1).expect("reset slot 1");

    let mut t1_seq = vec![dec1_gpu_top1];
    let mut cur = dec1_gpu_top1;
    for _ in 0..7 {
        let nxt = model
            .decode_one_greedy(0, cur)
            .expect("real decode_one_greedy");
        t1_seq.push(nxt);
        cur = nxt;
    }

    model.reset_slot(0).expect("reset real slot 0");
    let g2 = model.prefill(0, &prompt).expect("re-prefill real slot 0");
    let mut anchor = argmax_f32(&g2);
    let mut spec_seq = Vec::new();
    let mut total_accepted = 0usize;
    let mut total_drafted = 0usize;
    while spec_seq.len() < 8 {
        let rem = 8 - spec_seq.len();
        let step = model
            .speculative_step_greedy(0, anchor, rem, &[])
            .expect("real speculative_step_greedy");
        total_accepted += step.accepted_draft_count;
        total_drafted += step.drafted_count;
        anchor = step.next_anchor;
        spec_seq.extend_from_slice(&step.emitted_tokens);
    }
    spec_seq.truncate(8);
    eprintln!(
        "REAL Qwen4 DFlash-2 greedy parity: accepted={total_accepted}/{total_drafted} tokens={spec_seq:?}"
    );
    assert_eq!(
        spec_seq, t1_seq,
        "real Qwen4 DFlash-2 greedy sequence diverged from T=1 decode"
    );
}
