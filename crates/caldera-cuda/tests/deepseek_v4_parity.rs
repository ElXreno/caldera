use caldera_cuda::deepseek_v4::{
    Ds41AddBiasRowsParams, Ds41AddInplaceParams, Ds41F32ToBf16Params, Ds41GeluErfInplaceParams,
    Ds41SplitQkvParams, ds41_cpu_add_bias_rows_f32, ds41_cpu_add_inplace_f32,
    ds41_cpu_f32_to_bf16_vec, ds41_cpu_gelu_erf_inplace_f32, ds41_cpu_split_qkv_f32,
};
use caldera_cuda::{
    DEEPSEEK_V4_KERNEL_COUNT, DS41_MXFP4_ID128_ROW_BYTES, DS41_NVFP4_D512_ROW_BYTES,
    DeepSeekV4Kernels, DirectReadPool, Ds41CandBlockSelectParams, Ds41ClampedSwigluParams,
    Ds41CsaFlashAttnD512MixedParams, Ds41CsaFlashAttnD512Params, Ds41DSparkBuildGroupsParams,
    Ds41DSparkExl3MoeFusedParams, Ds41DSparkMarkovConfStepParams, Ds41DenseLoraAddParams,
    Ds41DenseWeightFormat, Ds41EngramGateAddParams, Ds41Exl3GroupedDownParams,
    Ds41Exl3GroupedGuSwigluParams, Ds41Exl3Mul1GemvParams, Ds41Exl3RateDesc,
    Ds41FakeQuantFp4Params, Ds41FakeQuantFp8Pow2Params, Ds41GroupedWoAParams, Ds41Had128MulParams,
    Ds41HcMixSinkhornParams, Ds41HcPostParams, Ds41HcPreParams, Ds41IndexerTopkSortedParams,
    Ds41KvCompressPool2Params, Ds41KvPackScatterParams, Ds41LightningIndexerScoresParams,
    Ds41RmsNormParams, Ds41RopeTail64Params, Ds41RouterTopkParams, Ds41SwaRingWriteBf16Params,
    Ds41Vision2dRopeParams, Ds41VisionDownsampleConcatParams, Ds41VisionFlashAttnHd64Params,
    Ds41VisionLayerNormParams, Ds41YarnConfig, GpuBuffer, HostExpertDiskFallback, KernelPackId,
    PinnedDirectSpan, PinnedHostMmap, SharedDeviceRuntime, VramBrokerConfig, ds41_bf16_to_f32,
    ds41_cpu_cand_block_select, ds41_cpu_clamped_swiglu_f32, ds41_cpu_csa_flash_attn_d512_f32,
    ds41_cpu_csa_flash_attn_d512_mixed, ds41_cpu_csa_flash_attn_d512_mixed_bidir,
    ds41_cpu_dense_lora_add_f32, ds41_cpu_dequantize_q6_k_row, ds41_cpu_dequantize_q8_0_row,
    ds41_cpu_dspark_markov_conf_step, ds41_cpu_engram_gate_add_f32, ds41_cpu_exl3_grouped_moe,
    ds41_cpu_exl3_mul1_gemv, ds41_cpu_fake_quant_fp4_e4m3_16_f32,
    ds41_cpu_fake_quant_fp4_pow2_32_f32, ds41_cpu_fake_quant_fp8_pow2_32_f32,
    ds41_cpu_grouped_wo_a_f32, ds41_cpu_had128_mul_f16, ds41_cpu_hc_mix_sinkhorn_f32,
    ds41_cpu_hc_post_f32, ds41_cpu_hc_pre_f32, ds41_cpu_idxk_pack_mxfp4_row,
    ds41_cpu_idxk_unpack_mxfp4_row, ds41_cpu_indexer_topk_sorted, ds41_cpu_kv_compress_pool2_f32,
    ds41_cpu_kv_pack_nvfp4_row, ds41_cpu_kv_unpack_nvfp4_row,
    ds41_cpu_lightning_indexer_scores_mxfp4, ds41_cpu_quantize_q6_k_row,
    ds41_cpu_quantize_q8_0_row, ds41_cpu_rms_norm_f32, ds41_cpu_rope_tail64_normal_f32,
    ds41_cpu_router_sqrt_softplus_topk_f32, ds41_cpu_swa_ring_write_bf16,
    ds41_cpu_vision_2d_rope_f32, ds41_cpu_vision_downsample_concat_f32,
    ds41_cpu_vision_flash_attn_hd64_f32, ds41_cpu_vision_layernorm_f32,
    ds41_csa_splitk_scratch_bytes, ds41_dspark_markov_scratch_bytes, ds41_dspark_moe_scratch_bytes,
    ds41_exl3_rate_desc_for_k2, ds41_f16_to_f32, ds41_f32_to_bf16, ds41_f32_to_f16,
};
use caldera_hal::DType;
use std::sync::Arc;

struct SimpleRng(u64);

impl SimpleRng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        (x >> 32) as u32
    }

    fn next_f32(&mut self, lo: f32, hi: f32) -> f32 {
        let u = (self.next_u32() as f32) / (u32::MAX as f32);
        lo + (hi - lo) * u
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| if x == y { 0.0 } else { (x - y).abs() })
        .fold(0.0f32, f32::max)
}

fn rel_l2_err(got: &[f32], reference: &[f32]) -> f32 {
    assert_eq!(got.len(), reference.len());
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&g, &r) in got.iter().zip(reference.iter()) {
        if g.is_infinite() && r.is_infinite() && g.is_sign_positive() == r.is_sign_positive() {
            continue;
        }
        let d = (g as f64) - (r as f64);
        num += d * d;
        den += (r as f64) * (r as f64);
    }
    if den == 0.0 {
        num.sqrt() as f32
    } else {
        (num / den).sqrt() as f32
    }
}

fn build_synthetic_exl3_expert_blob(
    rng: &mut SimpleRng,
    desc: Ds41Exl3RateDesc,
    n_embd: usize,
    n_ff: usize,
) -> Vec<u8> {
    let mut blob = vec![0u8; desc.total_bytes as usize];
    let mut fill_mat = |tr_off: u32, suh_off: u32, svh_off: u32, k: usize, n: usize, k2: u16| {
        let nw = (k / 16) * (n / 16) * (4 * (k2 as usize));
        for i in 0..nw {
            let w = rng.next_u32().to_le_bytes();
            let o = (tr_off as usize) + i * 4;
            blob[o..o + 4].copy_from_slice(&w);
        }
        for i in 0..k {
            let h = ds41_f32_to_f16(rng.next_f32(-0.35, 0.35)).to_le_bytes();
            let o = (suh_off as usize) + i * 2;
            blob[o..o + 2].copy_from_slice(&h);
        }
        for i in 0..n {
            let h = ds41_f32_to_f16(rng.next_f32(-0.35, 0.35)).to_le_bytes();
            let o = (svh_off as usize) + i * 2;
            blob[o..o + 2].copy_from_slice(&h);
        }
    };
    fill_mat(
        desc.gate_trellis_off,
        desc.gate_suh_off,
        desc.gate_svh_off,
        n_embd,
        n_ff,
        desc.k2_gate,
    );
    fill_mat(
        desc.up_trellis_off,
        desc.up_suh_off,
        desc.up_svh_off,
        n_embd,
        n_ff,
        desc.k2_up,
    );
    fill_mat(
        desc.down_trellis_off,
        desc.down_suh_off,
        desc.down_svh_off,
        n_ff,
        n_embd,
        desc.k2_down,
    );
    blob
}

fn rate_descs_as_u8_slice(descs: &[Ds41Exl3RateDesc]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(descs.as_ptr() as *const u8, std::mem::size_of_val(descs)) }
}

fn test_runtime_and_pack() -> (Arc<SharedDeviceRuntime>, Arc<DeepSeekV4Kernels>) {
    let shared_rt = SharedDeviceRuntime::new(
        0,
        VramBrokerConfig {
            budget_bytes: Some(256 << 20),
            headroom_bytes: 0,
            enforce_live_headroom: false,
            ..VramBrokerConfig::default()
        },
        None,
    )
    .expect("CUDA runtime required for deepseek_v4_parity");
    assert!(!shared_rt.is_kernel_pack_loaded(KernelPackId::DeepSeekV4));
    let pack = shared_rt.kernel_pack(KernelPackId::DeepSeekV4).unwrap();
    assert_eq!(pack.id(), KernelPackId::DeepSeekV4);
    assert!(shared_rt.is_kernel_pack_loaded(KernelPackId::DeepSeekV4));
    let kernels = DeepSeekV4Kernels::from_pack(&pack).unwrap();
    let local_report = kernels.verify_zero_local_memory().unwrap();
    assert_eq!(local_report.len(), DEEPSEEK_V4_KERNEL_COUNT);
    for (name, local) in &local_report {
        assert_eq!(*local, 0, "kernel {name} spilled {local}B local memory");
    }
    (shared_rt, kernels)
}

#[test]
fn pack_registration_zero_local_mem_and_had128_swiglu_parity() {
    let (shared_rt, kernels) = test_runtime_and_pack();
    let rt = shared_rt.runtime().unwrap();
    let report = kernels.verify_zero_local_memory().unwrap();
    assert_eq!(DEEPSEEK_V4_KERNEL_COUNT, 50);
    assert_eq!(report.len(), 50);
    println!("verified {} DeepSeekV4 kernels with LOCAL=0B", report.len());

    let d_stamps = GpuBuffer::alloc(&rt, 4 * 8).unwrap();
    kernels
        .launch_record_globaltimer_u64(rt.compute_stream, d_stamps.dev_ptr(), 0)
        .unwrap();
    kernels
        .launch_record_globaltimer_u64(rt.compute_stream, d_stamps.dev_ptr(), 1)
        .unwrap();
    let mut got_stamps = [0u64; 2];
    d_stamps.copy_to_slice_sync(0, &mut got_stamps).unwrap();
    assert!(got_stamps[0] > 0);
    assert!(got_stamps[1] >= got_stamps[0]);

    let mut rng = SimpleRng::new(101);
    let num_tokens = 5usize;
    let k_dim = 5120usize;
    let x: Vec<f32> = (0..num_tokens * k_dim)
        .map(|_| rng.next_f32(-1.5, 1.5))
        .collect();
    let suh: Vec<u16> = (0..k_dim)
        .map(|_| ds41_f32_to_f16(rng.next_f32(0.25, 1.75)))
        .collect();
    let ref_had = ds41_cpu_had128_mul_f16(&x, &suh, k_dim);

    let d_x = GpuBuffer::alloc(&rt, x.len() * 4).unwrap();
    let d_suh = GpuBuffer::alloc(&rt, suh.len() * 2).unwrap();
    let d_out = GpuBuffer::alloc(&rt, ref_had.len() * 2).unwrap();
    d_x.copy_from_slice_sync(0, &x).unwrap();
    d_suh.copy_from_slice_sync(0, &suh).unwrap();

    kernels
        .launch_had128_mul_f16(
            rt.compute_stream,
            Ds41Had128MulParams {
                x: d_x.dev_ptr(),
                suh: d_suh.dev_ptr(),
                out: d_out.dev_ptr(),
                num_tokens: num_tokens as u32,
                k_dim: k_dim as u32,
                x_is_f16: false,
            },
        )
        .unwrap();
    let mut got_had = vec![0u16; ref_had.len()];
    d_out.copy_to_slice_sync(0, &mut got_had).unwrap();

    let ref_had_f32: Vec<f32> = ref_had.iter().copied().map(ds41_f16_to_f32).collect();
    let got_had_f32: Vec<f32> = got_had.iter().copied().map(ds41_f16_to_f32).collect();
    let had_diff = max_abs_diff(&got_had_f32, &ref_had_f32);
    println!("ds41_had128_mul_f16 max_abs={had_diff:.3e}");
    assert!(had_diff < 1e-3, "had128 max_abs={had_diff}");

    let n_swiglu = 6 * 2304usize;
    let gate: Vec<f32> = (0..n_swiglu).map(|_| rng.next_f32(-15.0, 15.0)).collect();
    let up: Vec<f32> = (0..n_swiglu).map(|_| rng.next_f32(-15.0, 15.0)).collect();
    let ref_sw = ds41_cpu_clamped_swiglu_f32(&gate, &up, 10.0);

    let d_gate = GpuBuffer::alloc(&rt, gate.len() * 4).unwrap();
    let d_up = GpuBuffer::alloc(&rt, up.len() * 4).unwrap();
    let d_sw = GpuBuffer::alloc(&rt, ref_sw.len() * 4).unwrap();
    d_gate.copy_from_slice_sync(0, &gate).unwrap();
    d_up.copy_from_slice_sync(0, &up).unwrap();
    kernels
        .launch_clamped_swiglu_f32(
            rt.compute_stream,
            Ds41ClampedSwigluParams {
                gate: d_gate.dev_ptr(),
                up: d_up.dev_ptr(),
                out: d_sw.dev_ptr(),
                n: n_swiglu as u32,
                limit: 10.0,
            },
        )
        .unwrap();
    let mut got_sw = vec![0.0f32; ref_sw.len()];
    d_sw.copy_to_slice_sync(0, &mut got_sw).unwrap();
    let sw_diff = max_abs_diff(&got_sw, &ref_sw);
    println!("ds41_clamped_swiglu_f32 max_abs={sw_diff:.3e}");
    assert!(sw_diff < 1e-5, "clamped_swiglu max_abs={sw_diff}");
}

#[test]
fn exl3_mul1_gemv_k2_2_4_5_6_8_10_12_14_16_parity() {
    let (shared_rt, kernels) = test_runtime_and_pack();
    let rt = shared_rt.runtime().unwrap();

    for &(k2, num_tokens, k_dim, n_dim) in &[
        (2usize, 5usize, 512usize, 256usize),
        (4usize, 1usize, 512usize, 256usize),
        (5usize, 6usize, 512usize, 384usize),
        (6usize, 8usize, 640usize, 256usize),
        (8usize, 5usize, 512usize, 256usize),
        (10usize, 3usize, 256usize, 256usize),
        (12usize, 4usize, 256usize, 256usize),
        (14usize, 2usize, 256usize, 256usize),
        (16usize, 3usize, 256usize, 256usize),
    ] {
        let mut rng = SimpleRng::new(1000 + (k2 as u64) * 37);
        let nw = (k_dim / 16) * (n_dim / 16) * (4 * k2);
        let trellis: Vec<u32> = (0..nw).map(|_| rng.next_u32()).collect();
        let x: Vec<f32> = (0..num_tokens * k_dim)
            .map(|_| rng.next_f32(-0.5, 0.5))
            .collect();
        let suh: Vec<u16> = (0..k_dim)
            .map(|_| ds41_f32_to_f16(rng.next_f32(-0.35, 0.35)))
            .collect();
        let svh: Vec<u16> = (0..n_dim)
            .map(|_| ds41_f32_to_f16(rng.next_f32(-0.35, 0.35)))
            .collect();

        let ref_y = ds41_cpu_exl3_mul1_gemv(&trellis, &x, &suh, &svh, k_dim, n_dim, k2);

        let d_tr = GpuBuffer::alloc(&rt, trellis.len() * 4).unwrap();
        let d_x = GpuBuffer::alloc(&rt, x.len() * 4).unwrap();
        let d_suh = GpuBuffer::alloc(&rt, suh.len() * 2).unwrap();
        let d_svh = GpuBuffer::alloc(&rt, svh.len() * 2).unwrap();
        let d_y = GpuBuffer::alloc(&rt, ref_y.len() * 4).unwrap();
        d_tr.copy_from_slice_sync(0, &trellis).unwrap();
        d_x.copy_from_slice_sync(0, &x).unwrap();
        d_suh.copy_from_slice_sync(0, &suh).unwrap();
        d_svh.copy_from_slice_sync(0, &svh).unwrap();

        kernels
            .launch_exl3_mul1_gemv(
                rt.compute_stream,
                Ds41Exl3Mul1GemvParams {
                    trellis: d_tr.dev_ptr(),
                    x: d_x.dev_ptr(),
                    suh: d_suh.dev_ptr(),
                    svh: d_svh.dev_ptr(),
                    y: d_y.dev_ptr(),
                    k_dim: k_dim as u32,
                    n_dim: n_dim as u32,
                    num_tokens: num_tokens as u32,
                    k2: k2 as u32,
                },
            )
            .unwrap();
        let mut got_y = vec![0.0f32; ref_y.len()];
        d_y.copy_to_slice_sync(0, &mut got_y).unwrap();
        let diff = max_abs_diff(&got_y, &ref_y);
        let rl2 = rel_l2_err(&got_y, &ref_y);
        println!("ds41_exl3_mul1_gemv k2={k2} T={num_tokens} max_abs={diff:.3e} rel_l2={rl2:.3e}");
        assert!(diff < 1e-3, "exl3_mul1_gemv k2={k2} max_abs={diff}");
        assert!(rl2 < 1e-3, "exl3_mul1_gemv k2={k2} rel_l2={rl2}");
    }
}

#[test]
fn exl3_grouped_gemv_tc_gemm_and_dspark_moe_fused_parity() {
    let (shared_rt, kernels) = test_runtime_and_pack();
    let rt = shared_rt.runtime().unwrap();

    let mut rng = SimpleRng::new(7711);
    let n_embd = 384usize;
    let n_ff = 256usize;
    let rate_descs = vec![
        ds41_exl3_rate_desc_for_k2(2, 2, 2, n_embd, n_ff).unwrap(),
        ds41_exl3_rate_desc_for_k2(4, 4, 4, n_embd, n_ff).unwrap(),
        ds41_exl3_rate_desc_for_k2(5, 5, 5, n_embd, n_ff).unwrap(),
        ds41_exl3_rate_desc_for_k2(6, 6, 6, n_embd, n_ff).unwrap(),
        ds41_exl3_rate_desc_for_k2(8, 8, 8, n_embd, n_ff).unwrap(),
        ds41_exl3_rate_desc_for_k2(5, 6, 4, n_embd, n_ff).unwrap(),
        ds41_exl3_rate_desc_for_k2(10, 10, 12, n_embd, n_ff).unwrap(),
        ds41_exl3_rate_desc_for_k2(14, 16, 16, n_embd, n_ff).unwrap(),
    ];
    let num_experts = 24usize;
    let mut rate_buckets = Vec::with_capacity(num_experts);
    let mut host_blobs = Vec::with_capacity(num_experts);
    let mut dev_blobs = Vec::with_capacity(num_experts);
    let mut expert_ptrs = Vec::with_capacity(num_experts);

    for e in 0..num_experts {
        let bkt = (e % rate_descs.len()) as u8;
        rate_buckets.push(bkt);
        if e % 7 == 6 {
            host_blobs.push(None);
            dev_blobs.push(None);
            expert_ptrs.push(0u64);
        } else {
            let blob =
                build_synthetic_exl3_expert_blob(&mut rng, rate_descs[bkt as usize], n_embd, n_ff);
            let dbuf = GpuBuffer::alloc(&rt, blob.len()).unwrap();
            dbuf.copy_from_slice_sync(0, &blob).unwrap();
            expert_ptrs.push(dbuf.dev_ptr());
            host_blobs.push(Some(blob));
            dev_blobs.push(Some(dbuf));
        }
    }

    let d_descs = GpuBuffer::alloc(&rt, std::mem::size_of_val(rate_descs.as_slice())).unwrap();
    d_descs
        .copy_from_slice_sync(0, rate_descs_as_u8_slice(&rate_descs))
        .unwrap();
    let d_ptrs = GpuBuffer::alloc(&rt, expert_ptrs.len() * 8).unwrap();
    d_ptrs.copy_from_slice_sync(0, &expert_ptrs).unwrap();
    let d_bkts = GpuBuffer::alloc(&rt, rate_buckets.len()).unwrap();
    d_bkts.copy_from_slice_sync(0, &rate_buckets).unwrap();

    let host_blob_refs: Vec<Option<&[u8]>> = host_blobs.iter().map(|b| b.as_deref()).collect();

    for &(num_tokens, top_k, swiglu_limit, force_tc) in &[
        (5usize, 3usize, 7.0f32, false),
        (8usize, 6usize, 10.0f32, false),
        (1usize, 6usize, 10.0f32, true),
        (37usize, 6usize, 10.0f32, true),
        (73usize, 4usize, 7.0f32, false),
    ] {
        let x: Vec<f32> = (0..num_tokens * n_embd)
            .map(|_| rng.next_f32(-0.5, 0.5))
            .collect();
        let mut top_ids = Vec::with_capacity(num_tokens * top_k);
        let mut top_weights = Vec::with_capacity(num_tokens * top_k);
        for _ in 0..num_tokens {
            let mut chosen = Vec::with_capacity(top_k);
            while chosen.len() < top_k {
                let cand = ((rng.next_u32() as usize) % num_experts) as i32;
                if !chosen.contains(&cand) {
                    chosen.push(cand);
                }
            }
            let mut wsum = 0.0f32;
            let mut ws = Vec::with_capacity(top_k);
            for _ in 0..top_k {
                let w = rng.next_f32(0.05, 1.0);
                wsum += w;
                ws.push(w);
            }
            for (id, w) in chosen.into_iter().zip(ws) {
                top_ids.push(id);
                top_weights.push((w / wsum) * 1.5);
            }
        }

        let cpu_out = ds41_cpu_exl3_grouped_moe(
            &host_blob_refs,
            &rate_buckets,
            &rate_descs,
            &top_ids,
            &top_weights,
            &x,
            num_tokens,
            top_k,
            n_embd,
            n_ff,
            swiglu_limit,
        );

        let d_x = GpuBuffer::alloc(&rt, x.len() * 4).unwrap();
        let d_ids = GpuBuffer::alloc(&rt, top_ids.len() * 4).unwrap();
        let d_wts = GpuBuffer::alloc(&rt, top_weights.len() * 4).unwrap();
        let d_out = GpuBuffer::alloc(&rt, cpu_out.len() * 4).unwrap();
        d_x.copy_from_slice_sync(0, &x).unwrap();
        d_ids.copy_from_slice_sync(0, &top_ids).unwrap();
        d_wts.copy_from_slice_sync(0, &top_weights).unwrap();

        let max_entries = num_tokens * top_k;
        let max_groups = max_entries.min(num_experts);
        let scr_bytes = ds41_dspark_moe_scratch_bytes(max_entries, max_groups, n_ff);
        let d_scr = GpuBuffer::alloc(&rt, scr_bytes).unwrap();

        if force_tc {
            let a256 = |v: usize| (v + 255) & !255usize;
            let mut cur = d_scr.dev_ptr();
            let grp_ptr = cur;
            cur += a256(max_groups * 8) as u64;
            let grp_eid = cur;
            cur += a256(max_groups * 4) as u64;
            let grp_bkt = cur;
            cur += a256(max_groups) as u64;
            let grp_start = cur;
            cur += a256((max_groups + 1) * 4) as u64;
            let n_groups = cur;
            cur += 256;
            let ent_tok = cur;
            cur += a256(max_entries * 4) as u64;
            let ent_wts = cur;
            cur += a256(max_entries * 4) as u64;
            let inter = cur;

            kernels
                .launch_dspark_build_groups(
                    rt.compute_stream,
                    Ds41DSparkBuildGroupsParams {
                        top_ids: d_ids.dev_ptr(),
                        top_weights: Some(d_wts.dev_ptr()),
                        expert_ptrs: Some(d_ptrs.dev_ptr()),
                        rate_buckets: Some(d_bkts.dev_ptr()),
                        grp_ptr_out: grp_ptr,
                        grp_eid_out: Some(grp_eid),
                        grp_bucket_out: Some(grp_bkt),
                        grp_start_out: grp_start,
                        n_groups_out: n_groups,
                        ent_tok_out: ent_tok,
                        ent_weights_out: Some(ent_wts),
                        out_to_zero: Some(d_out.dev_ptr()),
                        num_tokens: num_tokens as u32,
                        top_k: top_k as u32,
                        num_experts: num_experts as u32,
                        out_zero_floats: (num_tokens * n_embd) as u32,
                    },
                )
                .unwrap();

            kernels
                .launch_exl3_grouped_tc_gu_swiglu_gemm(
                    rt.compute_stream,
                    Ds41Exl3GroupedGuSwigluParams {
                        rate_descs: d_descs.dev_ptr(),
                        expert_ptrs: Some(d_ptrs.dev_ptr()),
                        rate_buckets: Some(d_bkts.dev_ptr()),
                        grp_ptr: Some(grp_ptr),
                        grp_eid: Some(grp_eid),
                        grp_bucket: Some(grp_bkt),
                        grp_start,
                        n_groups_ptr: Some(n_groups),
                        ent_tok: Some(ent_tok),
                        ent_dst: None,
                        x: d_x.dev_ptr(),
                        inter_out: inter,
                        n_embd: n_embd as u32,
                        n_ff: n_ff as u32,
                        num_experts: num_experts as u32,
                        num_rate_descs: rate_descs.len() as u32,
                        max_groups: max_groups as u32,
                        max_entries_per_group: num_tokens as u32,
                        swiglu_limit,
                    },
                )
                .unwrap();

            kernels
                .launch_exl3_grouped_tc_down_gemm(
                    rt.compute_stream,
                    Ds41Exl3GroupedDownParams {
                        rate_descs: d_descs.dev_ptr(),
                        expert_ptrs: Some(d_ptrs.dev_ptr()),
                        rate_buckets: Some(d_bkts.dev_ptr()),
                        grp_ptr: Some(grp_ptr),
                        grp_eid: Some(grp_eid),
                        grp_bucket: Some(grp_bkt),
                        grp_start,
                        n_groups_ptr: Some(n_groups),
                        ent_src: None,
                        ent_tok: Some(ent_tok),
                        ent_weights: Some(ent_wts),
                        inter_in: inter,
                        out: d_out.dev_ptr(),
                        n_embd: n_embd as u32,
                        n_ff: n_ff as u32,
                        num_experts: num_experts as u32,
                        num_rate_descs: rate_descs.len() as u32,
                        max_groups: max_groups as u32,
                        max_entries_per_group: num_tokens as u32,
                        atomic_accum: true,
                    },
                )
                .unwrap();
        } else {
            kernels
                .launch_dspark_exl3_moe_fused(
                    rt.compute_stream,
                    Ds41DSparkExl3MoeFusedParams {
                        rate_descs: d_descs.dev_ptr(),
                        expert_ptrs: d_ptrs.dev_ptr(),
                        rate_buckets: d_bkts.dev_ptr(),
                        top_ids: d_ids.dev_ptr(),
                        top_weights: d_wts.dev_ptr(),
                        x: d_x.dev_ptr(),
                        scratch: d_scr.dev_ptr(),
                        scratch_bytes: scr_bytes,
                        out: d_out.dev_ptr(),
                        num_tokens: num_tokens as u32,
                        top_k: top_k as u32,
                        num_experts: num_experts as u32,
                        num_rate_descs: rate_descs.len() as u32,
                        n_embd: n_embd as u32,
                        n_ff: n_ff as u32,
                        swiglu_limit,
                    },
                )
                .unwrap();
        }

        let mut got_out = vec![0.0f32; cpu_out.len()];
        d_out.copy_to_slice_sync(0, &mut got_out).unwrap();
        let rl2 = rel_l2_err(&got_out, &cpu_out);
        let diff = max_abs_diff(&got_out, &cpu_out);
        println!(
            "exl3_grouped T={num_tokens} top_k={top_k} lim={swiglu_limit} tc={force_tc} rel_l2={rl2:.3e} max_abs={diff:.3e}"
        );
        assert!(rl2 < 1e-3, "exl3_grouped T={num_tokens} rel_l2={rl2}");
    }
    drop(dev_blobs);
}

#[test]
fn act_quant_fp4_nvfp4_mxfp4_paged_scatter_and_swa_ring_bf16_parity() {
    let (shared_rt, kernels) = test_runtime_and_pack();
    let rt = shared_rt.runtime().unwrap();
    let mut rng = SimpleRng::new(8822);

    let mut fq16_in: Vec<f32> = (0..4096).map(|_| rng.next_f32(-45.0, 45.0)).collect();
    for v in &mut fq16_in[0..16] {
        *v = 0.0;
    }
    for (i, v) in fq16_in[16..32].iter_mut().enumerate() {
        *v = (i as f32) * 1.0e-5;
    }
    let ties = [0.25f32, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0];
    for (i, &tv) in ties.iter().enumerate() {
        fq16_in[32 + i] = tv;
        fq16_in[40 + i] = -tv;
    }
    let cpu_fq16 = ds41_cpu_fake_quant_fp4_e4m3_16_f32(&fq16_in);
    let d_fq16_in = GpuBuffer::alloc(&rt, fq16_in.len() * 4).unwrap();
    let d_fq16_out = GpuBuffer::alloc(&rt, fq16_in.len() * 4).unwrap();
    d_fq16_in.copy_from_slice_sync(0, &fq16_in).unwrap();
    kernels
        .launch_fake_quant_fp4_e4m3_16_f32(
            rt.compute_stream,
            Ds41FakeQuantFp4Params {
                src: d_fq16_in.dev_ptr(),
                dst: d_fq16_out.dev_ptr(),
                n: fq16_in.len() as u32,
            },
        )
        .unwrap();
    let mut got_fq16 = vec![0.0f32; fq16_in.len()];
    d_fq16_out.copy_to_slice_sync(0, &mut got_fq16).unwrap();
    let fq16_diff = max_abs_diff(&got_fq16, &cpu_fq16);
    println!("ds41_fake_quant_fp4_e4m3_16_f32 max_abs={fq16_diff:.3e}");
    assert_eq!(
        fq16_diff, 0.0,
        "fp4_e4m3_16 bit-exact mismatch: {fq16_diff}"
    );

    let mut fq32_in = fq16_in.clone();
    for (i, v) in fq32_in[64..96].iter_mut().enumerate() {
        *v = (i as f32) * 1.0e-30;
    }
    let cpu_fq32 = ds41_cpu_fake_quant_fp4_pow2_32_f32(&fq32_in);
    let d_fq32_in = GpuBuffer::alloc(&rt, fq32_in.len() * 4).unwrap();
    let d_fq32_out = GpuBuffer::alloc(&rt, fq32_in.len() * 4).unwrap();
    d_fq32_in.copy_from_slice_sync(0, &fq32_in).unwrap();
    kernels
        .launch_fake_quant_fp4_pow2_32_f32(
            rt.compute_stream,
            Ds41FakeQuantFp4Params {
                src: d_fq32_in.dev_ptr(),
                dst: d_fq32_out.dev_ptr(),
                n: fq32_in.len() as u32,
            },
        )
        .unwrap();
    let mut got_fq32 = vec![0.0f32; fq32_in.len()];
    d_fq32_out.copy_to_slice_sync(0, &mut got_fq32).unwrap();
    let fq32_diff = max_abs_diff(&got_fq32, &cpu_fq32);
    println!("ds41_fake_quant_fp4_pow2_32_f32 max_abs={fq32_diff:.3e}");
    assert_eq!(
        fq32_diff, 0.0,
        "fp4_pow2_32 bit-exact mismatch: {fq32_diff}"
    );

    let page_size = 4usize;
    let block_table: [u32; 4] = [2, 0, 3, 1];
    let num_phys_rows = 16usize;
    let cslots: [i32; 6] = [7, 0, -1, 7, 5, 11];
    let num_tok = cslots.len();

    let kv_src: Vec<f32> = (0..num_tok * 512)
        .map(|_| rng.next_f32(-12.0, 12.0))
        .collect();
    let idxk_src: Vec<f32> = (0..num_tok * 128)
        .map(|_| rng.next_f32(-8.0, 8.0))
        .collect();

    let mut cpu_nvfp4_cache = vec![0u8; num_phys_rows * DS41_NVFP4_D512_ROW_BYTES];
    let mut cpu_mxfp4_cache = vec![0u8; num_phys_rows * DS41_MXFP4_ID128_ROW_BYTES];
    for (t, &sl) in cslots.iter().enumerate() {
        if sl < 0 {
            continue;
        }
        let s = sl as usize;
        let phys = (block_table[s / page_size] as usize) * page_size + (s % page_size);
        let packed_nv = ds41_cpu_kv_pack_nvfp4_row(&kv_src[t * 512..(t + 1) * 512]);
        let dec_nv = ds41_cpu_kv_unpack_nvfp4_row(&packed_nv, 512);
        let ref_fq_nv = ds41_cpu_fake_quant_fp4_e4m3_16_f32(&kv_src[t * 512..(t + 1) * 512]);
        assert_eq!(max_abs_diff(&dec_nv, &ref_fq_nv), 0.0);
        cpu_nvfp4_cache[phys * DS41_NVFP4_D512_ROW_BYTES..(phys + 1) * DS41_NVFP4_D512_ROW_BYTES]
            .copy_from_slice(&packed_nv);

        let packed_mx = ds41_cpu_idxk_pack_mxfp4_row(&idxk_src[t * 128..(t + 1) * 128]);
        let dec_mx = ds41_cpu_idxk_unpack_mxfp4_row(&packed_mx, 128);
        let ref_fq_mx = ds41_cpu_fake_quant_fp4_pow2_32_f32(&idxk_src[t * 128..(t + 1) * 128]);
        assert_eq!(max_abs_diff(&dec_mx, &ref_fq_mx), 0.0);
        cpu_mxfp4_cache[phys * DS41_MXFP4_ID128_ROW_BYTES..(phys + 1) * DS41_MXFP4_ID128_ROW_BYTES]
            .copy_from_slice(&packed_mx);
    }

    let d_bt = GpuBuffer::alloc(&rt, block_table.len() * 4).unwrap();
    let d_cslots = GpuBuffer::alloc(&rt, cslots.len() * 4).unwrap();
    let d_kv_src = GpuBuffer::alloc(&rt, kv_src.len() * 4).unwrap();
    let d_idxk_src = GpuBuffer::alloc(&rt, idxk_src.len() * 4).unwrap();
    let d_nv_cache = GpuBuffer::alloc(&rt, cpu_nvfp4_cache.len()).unwrap();
    let d_mx_cache = GpuBuffer::alloc(&rt, cpu_mxfp4_cache.len()).unwrap();
    d_bt.copy_from_slice_sync(0, &block_table).unwrap();
    d_cslots.copy_from_slice_sync(0, &cslots).unwrap();
    d_kv_src.copy_from_slice_sync(0, &kv_src).unwrap();
    d_idxk_src.copy_from_slice_sync(0, &idxk_src).unwrap();
    d_nv_cache
        .copy_from_slice_sync(0, &vec![0u8; cpu_nvfp4_cache.len()])
        .unwrap();
    d_mx_cache
        .copy_from_slice_sync(0, &vec![0u8; cpu_mxfp4_cache.len()])
        .unwrap();

    kernels
        .launch_kv_pack_nvfp4_scatter(
            rt.compute_stream,
            Ds41KvPackScatterParams {
                src: d_kv_src.dev_ptr(),
                dst_cache: d_nv_cache.dev_ptr(),
                block_table: Some(d_bt.dev_ptr()),
                cslots: Some(d_cslots.dev_ptr()),
                num_tokens: num_tok as u32,
                row_dim: 512,
                page_size: page_size as u32,
                slot_offset: 0,
            },
        )
        .unwrap();
    kernels
        .launch_idxk_pack_mxfp4_scatter(
            rt.compute_stream,
            Ds41KvPackScatterParams {
                src: d_idxk_src.dev_ptr(),
                dst_cache: d_mx_cache.dev_ptr(),
                block_table: Some(d_bt.dev_ptr()),
                cslots: Some(d_cslots.dev_ptr()),
                num_tokens: num_tok as u32,
                row_dim: 128,
                page_size: page_size as u32,
                slot_offset: 0,
            },
        )
        .unwrap();

    let mut got_nv_cache = vec![0u8; cpu_nvfp4_cache.len()];
    let mut got_mx_cache = vec![0u8; cpu_mxfp4_cache.len()];
    d_nv_cache.copy_to_slice_sync(0, &mut got_nv_cache).unwrap();
    d_mx_cache.copy_to_slice_sync(0, &mut got_mx_cache).unwrap();
    assert_eq!(got_nv_cache, cpu_nvfp4_cache);
    assert_eq!(got_mx_cache, cpu_mxfp4_cache);
    println!("ds41_kv_pack_nvfp4_scatter & ds41_idxk_pack_mxfp4_scatter byte-identical");

    let raw_cap = 144usize;
    let ring_toks = 200usize;
    let ring_in: Vec<f32> = (0..ring_toks * 512)
        .map(|_| rng.next_f32(-50.0, 50.0))
        .collect();
    let mut cpu_ring = vec![0u16; raw_cap * 512];
    let mut cpu_ring_pos = vec![-1i32; raw_cap];
    let cpu_fq_out = ds41_cpu_swa_ring_write_bf16(
        &ring_in,
        None,
        &mut cpu_ring,
        Some(&mut cpu_ring_pos),
        ring_toks,
        512,
        raw_cap,
        10,
        true,
    );

    let d_ring_in = GpuBuffer::alloc(&rt, ring_in.len() * 4).unwrap();
    let d_ring = GpuBuffer::alloc(&rt, cpu_ring.len() * 2).unwrap();
    let d_ring_pos = GpuBuffer::alloc(&rt, cpu_ring_pos.len() * 4).unwrap();
    let d_ring_fq = GpuBuffer::alloc(&rt, cpu_fq_out.len() * 4).unwrap();
    d_ring_in.copy_from_slice_sync(0, &ring_in).unwrap();
    d_ring
        .copy_from_slice_sync(0, &vec![0u16; cpu_ring.len()])
        .unwrap();
    d_ring_pos
        .copy_from_slice_sync(0, &vec![-1i32; cpu_ring_pos.len()])
        .unwrap();

    kernels
        .launch_swa_ring_write_bf16(
            rt.compute_stream,
            Ds41SwaRingWriteBf16Params {
                kv_in: d_ring_in.dev_ptr(),
                positions: None,
                swa_ring: d_ring.dev_ptr(),
                swa_ring_pos: Some(d_ring_pos.dev_ptr()),
                kv_fq_out: Some(d_ring_fq.dev_ptr()),
                num_tokens: ring_toks as u32,
                d_head: 512,
                raw_cap: raw_cap as u32,
                pos_offset: 10,
                apply_fp8_fake_quant: true,
            },
        )
        .unwrap();

    let mut got_ring = vec![0u16; cpu_ring.len()];
    let mut got_ring_pos = vec![0i32; cpu_ring_pos.len()];
    let mut got_ring_fq = vec![0.0f32; cpu_fq_out.len()];
    d_ring.copy_to_slice_sync(0, &mut got_ring).unwrap();
    d_ring_pos.copy_to_slice_sync(0, &mut got_ring_pos).unwrap();
    d_ring_fq.copy_to_slice_sync(0, &mut got_ring_fq).unwrap();
    assert_eq!(got_ring, cpu_ring);
    assert_eq!(got_ring_pos, cpu_ring_pos);
    assert_eq!(max_abs_diff(&got_ring_fq, &cpu_fq_out), 0.0);
    println!("ds41_swa_ring_write_bf16 byte-identical across 200->144 wrap");
}

#[test]
fn lightning_indexer_cand_block_select_and_topk_sorted_parity() {
    let (shared_rt, kernels) = test_runtime_and_pack();
    let rt = shared_rt.runtime().unwrap();
    let mut rng = SimpleRng::new(9933);

    let q_count = 3usize;
    let n_heads = 32usize;
    let id_dim = 128usize;
    let cbs = 8usize;
    let cb = 128usize;
    let top_k = 96usize;
    let gcap = 2304usize;
    let page_size = 64usize;
    let num_pages = gcap / page_size;
    let block_table: Vec<u32> = (0..num_pages).rev().map(|p| p as u32).collect();
    let nvis: [i32; 3] = [2300, 1500, 40];
    let weight_scale = 1.0f32 / ((id_dim * n_heads) as f32).sqrt();

    let iq_raw: Vec<f32> = (0..q_count * n_heads * id_dim)
        .map(|_| rng.next_f32(-1.5, 1.5))
        .collect();
    let iq = ds41_cpu_fake_quant_fp4_pow2_32_f32(&iq_raw);
    let iw: Vec<f32> = (0..q_count * n_heads)
        .map(|_| rng.next_f32(-1.0, 2.0))
        .collect();

    let mut idxk_cache = vec![0u8; gcap * DS41_MXFP4_ID128_ROW_BYTES];
    for k in 0..gcap {
        let row_f32: Vec<f32> = (0..id_dim).map(|_| rng.next_f32(-2.0, 2.0)).collect();
        let packed = ds41_cpu_idxk_pack_mxfp4_row(&row_f32);
        let pid = block_table[k / page_size] as usize;
        let phys = pid * page_size + (k % page_size);
        idxk_cache[phys * DS41_MXFP4_ID128_ROW_BYTES..(phys + 1) * DS41_MXFP4_ID128_ROW_BYTES]
            .copy_from_slice(&packed);
    }

    let cpu_sc_l20 = ds41_cpu_lightning_indexer_scores_mxfp4(
        &iq,
        &iw,
        &idxk_cache,
        Some(&block_table),
        Some(&nvis),
        None,
        q_count,
        gcap,
        n_heads,
        id_dim,
        page_size,
        0,
        0,
        weight_scale,
    );
    let cpu_cand =
        ds41_cpu_cand_block_select(&cpu_sc_l20, Some(&nvis), q_count, gcap, cbs, cb, false);
    let cpu_sc_l24 = ds41_cpu_lightning_indexer_scores_mxfp4(
        &iq,
        &iw,
        &idxk_cache,
        Some(&block_table),
        Some(&nvis),
        Some(&cpu_cand),
        q_count,
        gcap,
        n_heads,
        id_dim,
        page_size,
        cb,
        cbs,
        weight_scale,
    );
    let (cpu_sel, cpu_selm) =
        ds41_cpu_indexer_topk_sorted(&cpu_sc_l24, Some(&nvis), q_count, gcap, top_k);

    let d_iq = GpuBuffer::alloc(&rt, iq.len() * 4).unwrap();
    let d_iw = GpuBuffer::alloc(&rt, iw.len() * 4).unwrap();
    let d_idxk = GpuBuffer::alloc(&rt, idxk_cache.len()).unwrap();
    let d_bt = GpuBuffer::alloc(&rt, block_table.len() * 4).unwrap();
    let d_nvis = GpuBuffer::alloc(&rt, nvis.len() * 4).unwrap();
    let d_sc20 = GpuBuffer::alloc(&rt, cpu_sc_l20.len() * 4).unwrap();
    let d_cand = GpuBuffer::alloc(&rt, cpu_cand.len() * 4).unwrap();
    let d_sc24 = GpuBuffer::alloc(&rt, cpu_sc_l24.len() * 4).unwrap();
    let d_sel = GpuBuffer::alloc(&rt, cpu_sel.len() * 4).unwrap();
    let d_selm = GpuBuffer::alloc(&rt, cpu_selm.len() * 4).unwrap();

    d_iq.copy_from_slice_sync(0, &iq).unwrap();
    d_iw.copy_from_slice_sync(0, &iw).unwrap();
    d_idxk.copy_from_slice_sync(0, &idxk_cache).unwrap();
    d_bt.copy_from_slice_sync(0, &block_table).unwrap();
    d_nvis.copy_from_slice_sync(0, &nvis).unwrap();

    kernels
        .launch_lightning_indexer_scores_mxfp4(
            rt.compute_stream,
            Ds41LightningIndexerScoresParams {
                iq: d_iq.dev_ptr(),
                iw: d_iw.dev_ptr(),
                idxk_cache: d_idxk.dev_ptr(),
                block_table: Some(d_bt.dev_ptr()),
                nvis: Some(d_nvis.dev_ptr()),
                cand_blocks: None,
                scores_out: d_sc20.dev_ptr(),
                q_count: q_count as u32,
                gcap: gcap as u32,
                n_heads: n_heads as u32,
                id_dim: id_dim as u32,
                page_size: page_size as u32,
                cand_k: 0,
                cand_block_size: 0,
                weight_scale,
            },
        )
        .unwrap();

    kernels
        .launch_cand_block_select(
            rt.compute_stream,
            Ds41CandBlockSelectParams {
                scores: d_sc20.dev_ptr(),
                nvis: Some(d_nvis.dev_ptr()),
                cand_blocks_out: d_cand.dev_ptr(),
                q_count: q_count as u32,
                gcap: gcap as u32,
                cbs: cbs as u32,
                cb: cb as u32,
                sort_ascending: false,
            },
        )
        .unwrap();

    kernels
        .launch_lightning_indexer_scores_mxfp4(
            rt.compute_stream,
            Ds41LightningIndexerScoresParams {
                iq: d_iq.dev_ptr(),
                iw: d_iw.dev_ptr(),
                idxk_cache: d_idxk.dev_ptr(),
                block_table: Some(d_bt.dev_ptr()),
                nvis: Some(d_nvis.dev_ptr()),
                cand_blocks: Some(d_cand.dev_ptr()),
                scores_out: d_sc24.dev_ptr(),
                q_count: q_count as u32,
                gcap: gcap as u32,
                n_heads: n_heads as u32,
                id_dim: id_dim as u32,
                page_size: page_size as u32,
                cand_k: cb as u32,
                cand_block_size: cbs as u32,
                weight_scale,
            },
        )
        .unwrap();

    kernels
        .launch_indexer_topk_sorted(
            rt.compute_stream,
            Ds41IndexerTopkSortedParams {
                scores: d_sc24.dev_ptr(),
                nvis: Some(d_nvis.dev_ptr()),
                sel_out: d_sel.dev_ptr(),
                selm_out: Some(d_selm.dev_ptr()),
                q_count: q_count as u32,
                gcap: gcap as u32,
                top_k: top_k as u32,
            },
        )
        .unwrap();

    let mut got_sc20 = vec![0.0f32; cpu_sc_l20.len()];
    let mut got_cand = vec![0i32; cpu_cand.len()];
    let mut got_sc24 = vec![0.0f32; cpu_sc_l24.len()];
    let mut got_sel = vec![0i32; cpu_sel.len()];
    let mut got_selm = vec![0.0f32; cpu_selm.len()];
    d_sc20.copy_to_slice_sync(0, &mut got_sc20).unwrap();
    d_cand.copy_to_slice_sync(0, &mut got_cand).unwrap();
    d_sc24.copy_to_slice_sync(0, &mut got_sc24).unwrap();
    d_sel.copy_to_slice_sync(0, &mut got_sel).unwrap();
    d_selm.copy_to_slice_sync(0, &mut got_selm).unwrap();

    let sc20_diff = max_abs_diff(&got_sc20, &cpu_sc_l20);
    let sc24_diff = max_abs_diff(&got_sc24, &cpu_sc_l24);
    println!("lightning_indexer max_abs: L20={sc20_diff:.3e} L24(masked)={sc24_diff:.3e}");
    assert!(sc20_diff < 1e-4, "L20 scores max_abs={sc20_diff}");
    assert!(sc24_diff < 1e-4, "L24 scores max_abs={sc24_diff}");
    assert_eq!(got_cand, cpu_cand);
    assert_eq!(got_sel, cpu_sel);
    assert_eq!(got_selm, cpu_selm);
    for q in 0..q_count {
        let row = &got_sel[q * top_k..(q + 1) * top_k];
        assert!(
            row.windows(2).all(|w| w[0] < w[1]),
            "sel not strictly ascending"
        );
    }

    let large_gcap = 20_480usize;
    let large_sc: Vec<f32> = (0..2 * large_gcap)
        .map(|_| rng.next_f32(-5.0, 20.0))
        .collect();
    let large_nvis = [20_475i32, 8_191i32];
    let cpu_large_cb =
        ds41_cpu_cand_block_select(&large_sc, Some(&large_nvis), 2, large_gcap, 8, 2048, true);
    let d_lsc = GpuBuffer::alloc(&rt, large_sc.len() * 4).unwrap();
    let d_lnv = GpuBuffer::alloc(&rt, large_nvis.len() * 4).unwrap();
    let d_lcb = GpuBuffer::alloc(&rt, cpu_large_cb.len() * 4).unwrap();
    d_lsc.copy_from_slice_sync(0, &large_sc).unwrap();
    d_lnv.copy_from_slice_sync(0, &large_nvis).unwrap();
    kernels
        .launch_cand_block_select(
            rt.compute_stream,
            Ds41CandBlockSelectParams {
                scores: d_lsc.dev_ptr(),
                nvis: Some(d_lnv.dev_ptr()),
                cand_blocks_out: d_lcb.dev_ptr(),
                q_count: 2,
                gcap: large_gcap as u32,
                cbs: 8,
                cb: 2048,
                sort_ascending: true,
            },
        )
        .unwrap();
    let mut got_large_cb = vec![0i32; cpu_large_cb.len()];
    d_lcb.copy_to_slice_sync(0, &mut got_large_cb).unwrap();
    assert_eq!(got_large_cb, cpu_large_cb);
    println!("ds41_cand_block_select streaming CB=2048 over 2560 blocks exact match");
}

#[test]
fn csa_flash_attn_d512_mixed_splitk_prefill_and_inv_rope_parity() {
    let (shared_rt, kernels) = test_runtime_and_pack();
    let rt = shared_rt.runtime().unwrap();
    let mut rng = SimpleRng::new(6644);

    let n_head = 64usize;
    let raw_cap = 144usize;
    let swa_window = 128usize;
    let scale = 1.0f32 / (512.0f32).sqrt();
    let yarn = Ds41YarnConfig::default();

    let mut swa_ring = vec![0u16; raw_cap * 512];
    let mut swa_ring_pos = vec![-1i32; raw_cap];
    let prior_len = 210usize;
    let prior_kv: Vec<f32> = (0..prior_len * 512)
        .map(|_| rng.next_f32(-0.6, 0.6))
        .collect();
    ds41_cpu_swa_ring_write_bf16(
        &prior_kv,
        None,
        &mut swa_ring,
        Some(&mut swa_ring_pos),
        prior_len,
        512,
        raw_cap,
        0,
        true,
    );

    let page_size = 16usize;
    let comp_cap = 128usize;
    let block_table: Vec<u32> = (0..(comp_cap / page_size))
        .rev()
        .map(|i| i as u32)
        .collect();
    let mut comp_nvfp4 = vec![0u8; comp_cap * DS41_NVFP4_D512_ROW_BYTES];
    let mut comp_deq_f32 = vec![0.0f32; comp_cap * 512];
    for r in 0..comp_cap {
        let row: Vec<f32> = (0..512).map(|_| rng.next_f32(-0.6, 0.6)).collect();
        let pk = ds41_cpu_kv_pack_nvfp4_row(&row);
        let dq = ds41_cpu_kv_unpack_nvfp4_row(&pk, 512);
        comp_deq_f32[r * 512..(r + 1) * 512].copy_from_slice(&dq);
        let pid = block_table[r / page_size] as usize;
        let phys = pid * page_size + (r % page_size);
        comp_nvfp4[phys * DS41_NVFP4_D512_ROW_BYTES..(phys + 1) * DS41_NVFP4_D512_ROW_BYTES]
            .copy_from_slice(&pk);
    }

    let sinks: Vec<f32> = (0..n_head).map(|_| rng.next_f32(-2.0, 2.0)).collect();
    let q_dec_len = 3usize;
    let q_dec_pos = [207i32, 208, 209];
    let q_dec: Vec<f32> = (0..q_dec_len * n_head * 512)
        .map(|_| rng.next_f32(-0.5, 0.5))
        .collect();
    let comp_topk = 64usize;
    let mut comp_indices = vec![0i32; q_dec_len * comp_topk];
    let mut comp_mask = vec![0.0f32; q_dec_len * comp_topk];
    for t in 0..q_dec_len {
        for c in 0..comp_topk {
            comp_indices[t * comp_topk + c] = (c * 2) as i32;
            comp_mask[t * comp_topk + c] = if c >= 58 { f32::NEG_INFINITY } else { 0.0 };
        }
    }

    let cpu_dec = ds41_cpu_csa_flash_attn_d512_mixed(
        &q_dec,
        Some(&q_dec_pos),
        Some(&swa_ring),
        Some(&swa_ring_pos),
        None,
        Some(&comp_nvfp4),
        Some(&block_table),
        Some(&comp_indices),
        Some(&comp_mask),
        None,
        Some(&sinks),
        q_dec_len,
        n_head,
        raw_cap,
        swa_window,
        page_size,
        comp_cap,
        comp_topk,
        0,
        0,
        scale,
        true,
        2,
        10_000.0,
        yarn,
    );

    let swa_f32: Vec<f32> = swa_ring.iter().copied().map(ds41_bf16_to_f32).collect();
    let mut flat_swa_idx = vec![-1i32; q_dec_len * swa_window];
    for t in 0..q_dec_len {
        let qp = q_dec_pos[t];
        let p_lo = (qp - (swa_window as i32) + 1).max(0);
        for (j, p) in (p_lo..=qp).enumerate() {
            flat_swa_idx[t * swa_window + j] = p.rem_euclid(raw_cap as i32);
        }
    }
    let mut masked_comp_idx = comp_indices.clone();
    for i in 0..masked_comp_idx.len() {
        if !comp_mask[i].is_finite() {
            masked_comp_idx[i] = -1;
        }
    }
    let cpu_base_attn = ds41_cpu_csa_flash_attn_d512_f32(
        &q_dec,
        &swa_f32,
        Some(&flat_swa_idx),
        swa_window,
        Some(&comp_deq_f32),
        Some(&masked_comp_idx),
        comp_topk,
        Some(&sinks),
        q_dec_len,
        n_head,
        scale,
    );
    let cpu_base_derope = ds41_cpu_rope_tail64_normal_f32(
        &cpu_base_attn,
        Some(&q_dec_pos),
        q_dec_len,
        n_head,
        512,
        0,
        2,
        true,
        10_000.0,
        yarn,
    );
    assert!(max_abs_diff(&cpu_dec, &cpu_base_derope) < 1e-6);

    let d_q_dec = GpuBuffer::alloc(&rt, q_dec.len() * 4).unwrap();
    let d_q_pos = GpuBuffer::alloc(&rt, q_dec_pos.len() * 4).unwrap();
    let d_ring = GpuBuffer::alloc(&rt, swa_ring.len() * 2).unwrap();
    let d_ring_pos = GpuBuffer::alloc(&rt, swa_ring_pos.len() * 4).unwrap();
    let d_comp = GpuBuffer::alloc(&rt, comp_nvfp4.len()).unwrap();
    let d_bt = GpuBuffer::alloc(&rt, block_table.len() * 4).unwrap();
    let d_cidx = GpuBuffer::alloc(&rt, comp_indices.len() * 4).unwrap();
    let d_cmask = GpuBuffer::alloc(&rt, comp_mask.len() * 4).unwrap();
    let d_sinks = GpuBuffer::alloc(&rt, sinks.len() * 4).unwrap();
    let split_scr_bytes = ds41_csa_splitk_scratch_bytes(q_dec_len, n_head, 4);
    let d_split_scr = GpuBuffer::alloc(&rt, split_scr_bytes).unwrap();
    let d_out_dec = GpuBuffer::alloc(&rt, cpu_dec.len() * 4).unwrap();

    d_q_dec.copy_from_slice_sync(0, &q_dec).unwrap();
    d_q_pos.copy_from_slice_sync(0, &q_dec_pos).unwrap();
    d_ring.copy_from_slice_sync(0, &swa_ring).unwrap();
    d_ring_pos.copy_from_slice_sync(0, &swa_ring_pos).unwrap();
    d_comp.copy_from_slice_sync(0, &comp_nvfp4).unwrap();
    d_bt.copy_from_slice_sync(0, &block_table).unwrap();
    d_cidx.copy_from_slice_sync(0, &comp_indices).unwrap();
    d_cmask.copy_from_slice_sync(0, &comp_mask).unwrap();
    d_sinks.copy_from_slice_sync(0, &sinks).unwrap();

    for num_splits in [1u32, 4u32] {
        kernels
            .launch_csa_flash_attn_d512_mixed(
                rt.compute_stream,
                Ds41CsaFlashAttnD512MixedParams {
                    q: d_q_dec.dev_ptr(),
                    q_positions: Some(d_q_pos.dev_ptr()),
                    swa_ring_bf16: Some(d_ring.dev_ptr()),
                    swa_ring_pos: Some(d_ring_pos.dev_ptr()),
                    cur_kv_f32: None,
                    comp_kv_nvfp4: Some(d_comp.dev_ptr()),
                    block_table: Some(d_bt.dev_ptr()),
                    comp_indices: Some(d_cidx.dev_ptr()),
                    comp_mask: Some(d_cmask.dev_ptr()),
                    comp_nvis: None,
                    attn_sinks: Some(d_sinks.dev_ptr()),
                    splitk_scratch: if num_splits > 1 {
                        Some(d_split_scr.dev_ptr())
                    } else {
                        None
                    },
                    splitk_scratch_bytes: split_scr_bytes,
                    out: d_out_dec.dev_ptr(),
                    q_len: q_dec_len as u32,
                    n_head: n_head as u32,
                    raw_cap: raw_cap as u32,
                    swa_window: swa_window as u32,
                    page_size: page_size as u32,
                    comp_cap: comp_cap as u32,
                    comp_topk: comp_topk as u32,
                    num_splits,
                    pos_offset: 0,
                    cur_kv_pos0: 0,
                    scale,
                    apply_inv_rope: true,
                    bidir_block: false,
                    ratio: 2,
                    rope_theta: 10_000.0,
                    yarn,
                },
            )
            .unwrap();
        let mut got = vec![0.0f32; cpu_dec.len()];
        d_out_dec.copy_to_slice_sync(0, &mut got).unwrap();
        let diff = max_abs_diff(&got, &cpu_dec);
        let rl2 = rel_l2_err(&got, &cpu_dec);
        println!(
            "ds41_csa_flash_attn_d512_mixed decode splits={num_splits} max_abs={diff:.3e} rel_l2={rl2:.3e}"
        );
        assert!(diff < 1e-4, "mixed attn splits={num_splits} max_abs={diff}");
        assert!(rl2 < 1e-4, "mixed attn splits={num_splits} rel_l2={rl2}");
    }

    let cpu_swa_only = ds41_cpu_csa_flash_attn_d512_mixed(
        &q_dec,
        Some(&q_dec_pos),
        Some(&swa_ring),
        Some(&swa_ring_pos),
        None,
        None,
        None,
        None,
        None,
        None,
        Some(&sinks),
        q_dec_len,
        n_head,
        raw_cap,
        swa_window,
        0,
        0,
        0,
        0,
        0,
        scale,
        true,
        0,
        10_000.0,
        yarn,
    );
    kernels
        .launch_csa_flash_attn_d512_mixed(
            rt.compute_stream,
            Ds41CsaFlashAttnD512MixedParams {
                q: d_q_dec.dev_ptr(),
                q_positions: Some(d_q_pos.dev_ptr()),
                swa_ring_bf16: Some(d_ring.dev_ptr()),
                swa_ring_pos: Some(d_ring_pos.dev_ptr()),
                cur_kv_f32: None,
                comp_kv_nvfp4: None,
                block_table: None,
                comp_indices: None,
                comp_mask: None,
                comp_nvis: None,
                attn_sinks: Some(d_sinks.dev_ptr()),
                splitk_scratch: Some(d_split_scr.dev_ptr()),
                splitk_scratch_bytes: split_scr_bytes,
                out: d_out_dec.dev_ptr(),
                q_len: q_dec_len as u32,
                n_head: n_head as u32,
                raw_cap: raw_cap as u32,
                swa_window: swa_window as u32,
                page_size: 0,
                comp_cap: 0,
                comp_topk: 0,
                num_splits: 3,
                pos_offset: 0,
                cur_kv_pos0: 0,
                scale,
                apply_inv_rope: true,
                bidir_block: false,
                ratio: 0,
                rope_theta: 10_000.0,
                yarn,
            },
        )
        .unwrap();
    let mut got_swa_only = vec![0.0f32; cpu_swa_only.len()];
    d_out_dec.copy_to_slice_sync(0, &mut got_swa_only).unwrap();
    let swa_only_diff = max_abs_diff(&got_swa_only, &cpu_swa_only);
    println!("ds41_csa_flash_attn_d512_mixed ratio=0 K=0 max_abs={swa_only_diff:.3e}");
    assert!(swa_only_diff < 1e-4);

    let prefill_len = 160usize;
    let q_pre: Vec<f32> = (0..prefill_len * n_head * 512)
        .map(|_| rng.next_f32(-0.5, 0.5))
        .collect();
    let cur_kv: Vec<f32> = (0..prefill_len * 512)
        .map(|_| rng.next_f32(-0.5, 0.5))
        .collect();
    let pre_topk = 32usize;
    let pre_cidx: Vec<i32> = (0..prefill_len * pre_topk)
        .map(|i| (i % comp_cap) as i32)
        .collect();
    let cpu_pre = ds41_cpu_csa_flash_attn_d512_mixed(
        &q_pre,
        None,
        Some(&swa_ring),
        Some(&swa_ring_pos),
        Some(&cur_kv),
        Some(&comp_nvfp4),
        Some(&block_table),
        Some(&pre_cidx),
        None,
        None,
        Some(&sinks),
        prefill_len,
        n_head,
        raw_cap,
        swa_window,
        page_size,
        comp_cap,
        pre_topk,
        prior_len as i32,
        prior_len as i32,
        scale,
        false,
        1,
        10_000.0,
        yarn,
    );

    let d_q_pre = GpuBuffer::alloc(&rt, q_pre.len() * 4).unwrap();
    let d_cur_kv = GpuBuffer::alloc(&rt, cur_kv.len() * 4).unwrap();
    let d_pre_cidx = GpuBuffer::alloc(&rt, pre_cidx.len() * 4).unwrap();
    let d_out_pre = GpuBuffer::alloc(&rt, cpu_pre.len() * 4).unwrap();
    d_q_pre.copy_from_slice_sync(0, &q_pre).unwrap();
    d_cur_kv.copy_from_slice_sync(0, &cur_kv).unwrap();
    d_pre_cidx.copy_from_slice_sync(0, &pre_cidx).unwrap();

    kernels
        .launch_csa_flash_attn_d512_mixed(
            rt.compute_stream,
            Ds41CsaFlashAttnD512MixedParams {
                q: d_q_pre.dev_ptr(),
                q_positions: None,
                swa_ring_bf16: Some(d_ring.dev_ptr()),
                swa_ring_pos: Some(d_ring_pos.dev_ptr()),
                cur_kv_f32: Some(d_cur_kv.dev_ptr()),
                comp_kv_nvfp4: Some(d_comp.dev_ptr()),
                block_table: Some(d_bt.dev_ptr()),
                comp_indices: Some(d_pre_cidx.dev_ptr()),
                comp_mask: None,
                comp_nvis: None,
                attn_sinks: Some(d_sinks.dev_ptr()),
                splitk_scratch: None,
                splitk_scratch_bytes: 0,
                out: d_out_pre.dev_ptr(),
                q_len: prefill_len as u32,
                n_head: n_head as u32,
                raw_cap: raw_cap as u32,
                swa_window: swa_window as u32,
                page_size: page_size as u32,
                comp_cap: comp_cap as u32,
                comp_topk: pre_topk as u32,
                num_splits: 1,
                pos_offset: prior_len as i32,
                cur_kv_pos0: prior_len as i32,
                scale,
                apply_inv_rope: false,
                bidir_block: false,
                ratio: 1,
                rope_theta: 10_000.0,
                yarn,
            },
        )
        .unwrap();
    let mut got_pre = vec![0.0f32; cpu_pre.len()];
    d_out_pre.copy_to_slice_sync(0, &mut got_pre).unwrap();
    let pre_rl2 = rel_l2_err(&got_pre, &cpu_pre);
    println!("ds41_csa_flash_attn_d512_mixed prefill Q=160 rel_l2={pre_rl2:.3e}");
    assert!(pre_rl2 < 1e-4, "prefill mixed attn rel_l2={pre_rl2}");
}

#[test]
fn csa_flash_attn_d512_mixed_bidir_block_parity() {
    let (shared_rt, kernels) = test_runtime_and_pack();
    let rt = shared_rt.runtime().unwrap();
    let mut rng = SimpleRng::new(4151);

    let n_head = 64usize;
    let raw_cap = 64usize;
    let swa_window = 128usize;
    let q_len = 5usize;
    let cur_kv_pos0 = 180i32;
    let q_positions = [180i32, 181, 182, 183, 184];
    let scale = 1.0f32 / (512.0f32).sqrt();
    let yarn = Ds41YarnConfig::default();

    let mut swa_ring = vec![0x7fc0u16; raw_cap * 512];
    let mut swa_ring_pos = vec![-1i32; raw_cap];
    let ring_write_start = 122i32;
    let ring_write_toks = 58usize;
    let prior_kv: Vec<f32> = (0..ring_write_toks * 512)
        .map(|_| rng.next_f32(-0.65, 0.65))
        .collect();
    ds41_cpu_swa_ring_write_bf16(
        &prior_kv,
        None,
        &mut swa_ring,
        Some(&mut swa_ring_pos),
        ring_write_toks,
        512,
        raw_cap,
        ring_write_start,
        true,
    );
    assert_eq!(&swa_ring_pos[52..58], &[-1; 6]);

    let cur_kv_f32: Vec<f32> = (0..q_len * 512)
        .map(|_| rng.next_f32(-0.65, 0.65))
        .collect();
    let q: Vec<f32> = (0..q_len * n_head * 512)
        .map(|_| rng.next_f32(-0.5, 0.5))
        .collect();

    let page_size = 16usize;
    let comp_cap = 64usize;
    let block_table: Vec<u32> = (0..(comp_cap / page_size))
        .rev()
        .map(|i| i as u32)
        .collect();
    let mut comp_nvfp4 = vec![0u8; comp_cap * DS41_NVFP4_D512_ROW_BYTES];
    let mut comp_deq_f32 = vec![0.0f32; comp_cap * 512];
    for r in 0..comp_cap {
        let row: Vec<f32> = (0..512).map(|_| rng.next_f32(-0.6, 0.6)).collect();
        let pk = ds41_cpu_kv_pack_nvfp4_row(&row);
        let dq = ds41_cpu_kv_unpack_nvfp4_row(&pk, 512);
        comp_deq_f32[r * 512..(r + 1) * 512].copy_from_slice(&dq);
        let pid = block_table[r / page_size] as usize;
        let phys = pid * page_size + (r % page_size);
        comp_nvfp4[phys * DS41_NVFP4_D512_ROW_BYTES..(phys + 1) * DS41_NVFP4_D512_ROW_BYTES]
            .copy_from_slice(&pk);
    }

    let comp_topk = 32usize;
    let mut comp_indices = vec![0i32; q_len * comp_topk];
    let mut comp_mask = vec![0.0f32; q_len * comp_topk];
    for t in 0..q_len {
        for c in 0..comp_topk {
            comp_indices[t * comp_topk + c] = ((t * 7 + c * 2) % comp_cap) as i32;
            comp_mask[t * comp_topk + c] = if c >= 28 { f32::NEG_INFINITY } else { 0.0 };
        }
    }
    let sinks: Vec<f32> = (0..n_head).map(|_| rng.next_f32(-1.5, 1.5)).collect();

    let cpu_bidir = ds41_cpu_csa_flash_attn_d512_mixed_bidir(
        &q,
        Some(&q_positions),
        Some(&swa_ring),
        Some(&swa_ring_pos),
        Some(&cur_kv_f32),
        Some(&comp_nvfp4),
        Some(&block_table),
        Some(&comp_indices),
        Some(&comp_mask),
        None,
        Some(&sinks),
        q_len,
        n_head,
        raw_cap,
        swa_window,
        page_size,
        comp_cap,
        comp_topk,
        0,
        cur_kv_pos0,
        scale,
        true,
        true,
        2,
        10_000.0,
        yarn,
    );

    let mut explicit_swa_rows: Vec<f32> = Vec::new();
    for p in ring_write_start..cur_kv_pos0 {
        let rslot = p.rem_euclid(raw_cap as i32) as usize;
        assert_eq!(swa_ring_pos[rslot], p);
        for d in 0..512 {
            explicit_swa_rows.push(ds41_bf16_to_f32(swa_ring[rslot * 512 + d]));
        }
    }
    for blk_t in 0..q_len {
        explicit_swa_rows.extend_from_slice(&cur_kv_f32[blk_t * 512..(blk_t + 1) * 512]);
    }
    let explicit_swa_count = ring_write_toks + q_len;
    let mut flat_swa_idx = Vec::with_capacity(q_len * explicit_swa_count);
    for _ in 0..q_len {
        for j in 0..explicit_swa_count {
            flat_swa_idx.push(j as i32);
        }
    }
    let mut masked_comp_idx = comp_indices.clone();
    for i in 0..masked_comp_idx.len() {
        if !comp_mask[i].is_finite() {
            masked_comp_idx[i] = -1;
        }
    }
    let explicit_attn = ds41_cpu_csa_flash_attn_d512_f32(
        &q,
        &explicit_swa_rows,
        Some(&flat_swa_idx),
        explicit_swa_count,
        Some(&comp_deq_f32),
        Some(&masked_comp_idx),
        comp_topk,
        Some(&sinks),
        q_len,
        n_head,
        scale,
    );
    let explicit_ref = ds41_cpu_rope_tail64_normal_f32(
        &explicit_attn,
        Some(&q_positions),
        q_len,
        n_head,
        512,
        0,
        2,
        true,
        10_000.0,
        yarn,
    );
    assert!(
        rel_l2_err(&cpu_bidir, &explicit_ref) < 1e-6,
        "CPU mixed bidir helper mismatch vs explicit F32 reference"
    );

    let d_q = GpuBuffer::alloc(&rt, q.len() * 4).unwrap();
    let d_q_pos = GpuBuffer::alloc(&rt, q_positions.len() * 4).unwrap();
    let d_ring = GpuBuffer::alloc(&rt, swa_ring.len() * 2).unwrap();
    let d_ring_pos = GpuBuffer::alloc(&rt, swa_ring_pos.len() * 4).unwrap();
    let d_cur_kv = GpuBuffer::alloc(&rt, cur_kv_f32.len() * 4).unwrap();
    let d_comp = GpuBuffer::alloc(&rt, comp_nvfp4.len()).unwrap();
    let d_bt = GpuBuffer::alloc(&rt, block_table.len() * 4).unwrap();
    let d_cidx = GpuBuffer::alloc(&rt, comp_indices.len() * 4).unwrap();
    let d_cmask = GpuBuffer::alloc(&rt, comp_mask.len() * 4).unwrap();
    let d_sinks = GpuBuffer::alloc(&rt, sinks.len() * 4).unwrap();
    let split_scr_bytes = ds41_csa_splitk_scratch_bytes(q_len, n_head, 4);
    let d_split_scr = GpuBuffer::alloc(&rt, split_scr_bytes).unwrap();
    let d_out = GpuBuffer::alloc(&rt, explicit_ref.len() * 4).unwrap();

    d_q.copy_from_slice_sync(0, &q).unwrap();
    d_q_pos.copy_from_slice_sync(0, &q_positions).unwrap();
    d_ring.copy_from_slice_sync(0, &swa_ring).unwrap();
    d_ring_pos.copy_from_slice_sync(0, &swa_ring_pos).unwrap();
    d_cur_kv.copy_from_slice_sync(0, &cur_kv_f32).unwrap();
    d_comp.copy_from_slice_sync(0, &comp_nvfp4).unwrap();
    d_bt.copy_from_slice_sync(0, &block_table).unwrap();
    d_cidx.copy_from_slice_sync(0, &comp_indices).unwrap();
    d_cmask.copy_from_slice_sync(0, &comp_mask).unwrap();
    d_sinks.copy_from_slice_sync(0, &sinks).unwrap();
    d_split_scr
        .copy_from_slice_sync(0, &vec![0u8; split_scr_bytes])
        .unwrap();

    for num_splits in [1u32, 4u32] {
        kernels
            .launch_csa_flash_attn_d512_mixed(
                rt.compute_stream,
                Ds41CsaFlashAttnD512MixedParams {
                    q: d_q.dev_ptr(),
                    q_positions: Some(d_q_pos.dev_ptr()),
                    swa_ring_bf16: Some(d_ring.dev_ptr()),
                    swa_ring_pos: Some(d_ring_pos.dev_ptr()),
                    cur_kv_f32: Some(d_cur_kv.dev_ptr()),
                    comp_kv_nvfp4: Some(d_comp.dev_ptr()),
                    block_table: Some(d_bt.dev_ptr()),
                    comp_indices: Some(d_cidx.dev_ptr()),
                    comp_mask: Some(d_cmask.dev_ptr()),
                    comp_nvis: None,
                    attn_sinks: Some(d_sinks.dev_ptr()),
                    splitk_scratch: if num_splits > 1 {
                        Some(d_split_scr.dev_ptr())
                    } else {
                        None
                    },
                    splitk_scratch_bytes: if num_splits > 1 { split_scr_bytes } else { 0 },
                    out: d_out.dev_ptr(),
                    q_len: q_len as u32,
                    n_head: n_head as u32,
                    raw_cap: raw_cap as u32,
                    swa_window: swa_window as u32,
                    page_size: page_size as u32,
                    comp_cap: comp_cap as u32,
                    comp_topk: comp_topk as u32,
                    num_splits,
                    pos_offset: 0,
                    cur_kv_pos0,
                    scale,
                    apply_inv_rope: true,
                    bidir_block: true,
                    ratio: 2,
                    rope_theta: 10_000.0,
                    yarn,
                },
            )
            .unwrap();
        let mut got = vec![0.0f32; explicit_ref.len()];
        d_out.copy_to_slice_sync(0, &mut got).unwrap();
        assert!(
            got.iter().all(|v| v.is_finite()),
            "non-finite output in bidir_block splits={num_splits}"
        );
        let diff = max_abs_diff(&got, &explicit_ref);
        let rl2 = rel_l2_err(&got, &explicit_ref);
        println!(
            "ds41_csa_flash_attn_d512_mixed bidir_block Q={q_len} splits={num_splits} max_abs={diff:.3e} rel_l2={rl2:.3e}"
        );
        assert!(
            rl2 < 1e-5,
            "bidir_block splits={num_splits} rel_l2={rl2} >= 1e-5"
        );
    }
}

#[test]
fn pinned_host_mmap_direct_read_async_and_multi_layer_fallback() {
    struct MockMultiLayerFallback;
    impl HostExpertDiskFallback for MockMultiLayerFallback {
        fn read_expert(
            &self,
            layer: usize,
            expert_id: usize,
            dst: &mut [u8],
        ) -> Result<usize, caldera_cuda::CudaError> {
            let tag = ((layer * 31 + expert_id * 7 + 3) & 0xff) as u8;
            dst.fill(tag);
            Ok(dst.len())
        }
    }

    let fb = MockMultiLayerFallback;
    let mut e0 = vec![0u8; 64];
    let mut e1 = vec![0u8; 96];
    {
        let mut reqs: [(usize, usize, &mut [u8]); 2] =
            [(2, 11, e0.as_mut_slice()), (5, 19, e1.as_mut_slice())];
        let total = fb.read_experts_multi_layer(&mut reqs).unwrap();
        assert_eq!(total, 160);
    }
    assert!(
        e0.iter()
            .all(|&b| b == ((2 * 31 + 11 * 7 + 3) & 0xff) as u8)
    );
    assert!(
        e1.iter()
            .all(|&b| b == ((5 * 31 + 19 * 7 + 3) & 0xff) as u8)
    );

    let (shared_rt, _kernels) = test_runtime_and_pack();
    let rt = shared_rt.runtime().unwrap();
    let pool = DirectReadPool::with_workers(8).unwrap();

    let path = std::env::temp_dir().join(format!(
        "caldera_pinned_direct_async_{}.bin",
        std::process::id()
    ));
    let file_len = (3 << 20) + 1777;
    let data: Vec<u8> = (0..file_len as u32)
        .map(|i| ((i.wrapping_mul(191) ^ (i >> 5) ^ 0x4e) & 0xff) as u8)
        .collect();
    std::fs::write(&path, &data).unwrap();

    let mut pinned = PinnedHostMmap::alloc_and_register(&rt, 4 << 20, 0).unwrap();
    pinned.as_bytes_mut().fill(0x55);

    assert!(
        pinned
            .read_spans_direct_async(
                &pool,
                &[
                    PinnedDirectSpan {
                        path: path.clone(),
                        file_offset: 0,
                        dst_offset: 0,
                        len: 5000,
                    },
                    PinnedDirectSpan {
                        path: path.clone(),
                        file_offset: 8192,
                        dst_offset: 4999,
                        len: 4096,
                    },
                ],
                8,
            )
            .is_err()
    );

    let spans_tight = [
        PinnedDirectSpan {
            path: path.clone(),
            file_offset: 4096,
            dst_offset: 0,
            len: 5000,
        },
        PinnedDirectSpan {
            path: path.clone(),
            file_offset: 16_384,
            dst_offset: 5000,
            len: 6000,
        },
        PinnedDirectSpan {
            path: path.clone(),
            file_offset: 32_768,
            dst_offset: 16_384,
            len: (2 << 20) + 999,
        },
    ];
    let got_tight = pinned
        .read_spans_direct_sync(&pool, &spans_tight, 16)
        .unwrap();
    assert_eq!(got_tight, 5000 + 6000 + (2 << 20) + 999);
    assert_eq!(&pinned.as_bytes()[0..5000], &data[4096..9096]);
    assert_eq!(&pinned.as_bytes()[5000..11_000], &data[16_384..22_384]);
    assert_eq!(pinned.as_bytes()[11_000], 0x55);
    assert_eq!(
        &pinned.as_bytes()[16_384..16_384 + (2 << 20) + 999],
        &data[32_768..32_768 + (2 << 20) + 999]
    );

    pinned.as_bytes_mut().fill(0x22);
    {
        let _guard = pinned
            .read_spans_direct_async(
                &pool,
                &[PinnedDirectSpan {
                    path: path.clone(),
                    file_offset: 0,
                    dst_offset: 0,
                    len: 2 << 20,
                }],
                16,
            )
            .unwrap();
    }
    assert_eq!(&pinned.as_bytes()[0..(2 << 20)], &data[0..(2 << 20)]);

    let _ = std::fs::remove_file(&path);
}

#[test]
fn grouped_wo_a_hc_pre_post_rmsnorm_1e20_lora_and_markov_conf_parity() {
    let (shared_rt, kernels) = test_runtime_and_pack();
    let rt = shared_rt.runtime().unwrap();
    let mut rng = SimpleRng::new(5511);

    let num_tokens = 11usize;
    let o_groups = 8usize;
    let ogd = 512usize;
    let o_lora = 128usize;
    let o_in: Vec<f32> = (0..num_tokens * o_groups * ogd)
        .map(|_| rng.next_f32(-4.0, 4.0))
        .collect();
    let wo_a_raw: Vec<f32> = (0..o_groups * o_lora * ogd)
        .map(|_| rng.next_f32(-0.5, 0.5))
        .collect();

    let mut wo_a_q8 = Vec::new();
    let mut wo_a_q8_deq = Vec::with_capacity(wo_a_raw.len());
    let mut wo_a_q6 = Vec::new();
    let mut wo_a_q6_deq = Vec::with_capacity(wo_a_raw.len());
    let mut wo_a_f16 = Vec::with_capacity(wo_a_raw.len());
    let mut wo_a_f16_deq = Vec::with_capacity(wo_a_raw.len());
    let mut wo_a_bf16 = Vec::with_capacity(wo_a_raw.len());
    let mut wo_a_bf16_deq = Vec::with_capacity(wo_a_raw.len());

    for row in wo_a_raw.chunks_exact(ogd) {
        let q8 = ds41_cpu_quantize_q8_0_row(row);
        wo_a_q8_deq.extend_from_slice(&ds41_cpu_dequantize_q8_0_row(&q8, ogd));
        wo_a_q8.extend_from_slice(&q8);

        let q6 = ds41_cpu_quantize_q6_k_row(row);
        wo_a_q6_deq.extend_from_slice(&ds41_cpu_dequantize_q6_k_row(&q6, ogd));
        wo_a_q6.extend_from_slice(&q6);

        for &v in row {
            let h = ds41_f32_to_f16(v);
            wo_a_f16.push(h);
            wo_a_f16_deq.push(ds41_f16_to_f32(h));
            let b = ds41_f32_to_bf16(v);
            wo_a_bf16.push(b);
            wo_a_bf16_deq.push(ds41_bf16_to_f32(b));
        }
    }

    let d_o_in = GpuBuffer::alloc(&rt, o_in.len() * 4).unwrap();
    let d_wq8 = GpuBuffer::alloc(&rt, wo_a_q8.len()).unwrap();
    let d_wq6 = GpuBuffer::alloc(&rt, wo_a_q6.len()).unwrap();
    let d_wf16 = GpuBuffer::alloc(&rt, wo_a_f16.len() * 2).unwrap();
    let d_wbf16 = GpuBuffer::alloc(&rt, wo_a_bf16.len() * 2).unwrap();
    let d_oa = GpuBuffer::alloc(&rt, num_tokens * o_groups * o_lora * 4).unwrap();
    d_o_in.copy_from_slice_sync(0, &o_in).unwrap();
    d_wq8.copy_from_slice_sync(0, &wo_a_q8).unwrap();
    d_wq6.copy_from_slice_sync(0, &wo_a_q6).unwrap();
    d_wf16.copy_from_slice_sync(0, &wo_a_f16).unwrap();
    d_wbf16.copy_from_slice_sync(0, &wo_a_bf16).unwrap();

    for (fmt, d_w, deq_w, o_fp8) in [
        (
            Ds41DenseWeightFormat::Q8_0,
            d_wq8.dev_ptr(),
            &wo_a_q8_deq,
            true,
        ),
        (
            Ds41DenseWeightFormat::Q6K,
            d_wq6.dev_ptr(),
            &wo_a_q6_deq,
            true,
        ),
        (
            Ds41DenseWeightFormat::F16,
            d_wf16.dev_ptr(),
            &wo_a_f16_deq,
            true,
        ),
        (
            Ds41DenseWeightFormat::Bf16,
            d_wbf16.dev_ptr(),
            &wo_a_bf16_deq,
            false,
        ),
    ] {
        let cpu_oa =
            ds41_cpu_grouped_wo_a_f32(&o_in, deq_w, num_tokens, o_groups, ogd, o_lora, o_fp8);
        kernels
            .launch_grouped_wo_a(
                rt.compute_stream,
                Ds41GroupedWoAParams {
                    o_in: d_o_in.dev_ptr(),
                    wo_a: d_w,
                    oa_out: d_oa.dev_ptr(),
                    num_tokens: num_tokens as u32,
                    o_groups: o_groups as u32,
                    ogd: ogd as u32,
                    o_lora: o_lora as u32,
                    attn_o_fp8: o_fp8,
                    w_format: fmt,
                },
            )
            .unwrap();
        let mut got_oa = vec![0.0f32; cpu_oa.len()];
        d_oa.copy_to_slice_sync(0, &mut got_oa).unwrap();
        let rl2 = rel_l2_err(&got_oa, &cpu_oa);
        println!("ds41_grouped_wo_a fmt={fmt:?} fp8={o_fp8} rel_l2={rl2:.3e}");
        assert!(rl2 < 1e-5, "grouped_wo_a {fmt:?} rel_l2={rl2}");
    }

    let hc_toks = 4usize;
    let hc_d = 5120usize;
    let mixes: Vec<f32> = (0..hc_toks * 24).map(|_| rng.next_f32(-2.0, 2.0)).collect();
    let hc_scale = [0.75f32, 1.15f32, 0.85f32];
    let mut hc_base = [0.0f32; 24];
    for v in &mut hc_base {
        *v = rng.next_f32(-0.5, 0.5);
    }
    let x_state: Vec<f32> = (0..hc_toks * 4 * hc_d)
        .map(|_| rng.next_f32(-1.0, 1.0))
        .collect();
    let delta: Vec<f32> = (0..hc_toks * hc_d)
        .map(|_| rng.next_f32(-1.0, 1.0))
        .collect();
    let cpu_hc = ds41_cpu_hc_mix_sinkhorn_f32(
        &mixes, &hc_scale, &hc_base, &x_state, None, &delta, hc_toks, hc_d, 20, 1e-6,
    );
    assert!(
        max_abs_diff(
            &ds41_cpu_hc_pre_f32(&x_state, &cpu_hc.hc_pre, hc_toks, hc_d, 4),
            &cpu_hc.x_collapsed
        ) < 1e-6
    );
    assert!(
        max_abs_diff(
            &ds41_cpu_hc_post_f32(
                &delta,
                &x_state,
                &cpu_hc.hc_post,
                &cpu_hc.hc_comb,
                hc_toks,
                hc_d,
                4
            ),
            &cpu_hc.x_state_out
        ) < 1e-6
    );

    let d_xs_in = GpuBuffer::alloc(&rt, x_state.len() * 4).unwrap();
    let d_pre_w = GpuBuffer::alloc(&rt, cpu_hc.hc_pre.len() * 4).unwrap();
    let d_post_w = GpuBuffer::alloc(&rt, cpu_hc.hc_post.len() * 4).unwrap();
    let d_comb_w = GpuBuffer::alloc(&rt, cpu_hc.hc_comb.len() * 4).unwrap();
    let d_delta = GpuBuffer::alloc(&rt, delta.len() * 4).unwrap();
    let d_coll = GpuBuffer::alloc(&rt, cpu_hc.x_collapsed.len() * 4).unwrap();
    d_xs_in.copy_from_slice_sync(0, &x_state).unwrap();
    d_pre_w.copy_from_slice_sync(0, &cpu_hc.hc_pre).unwrap();
    d_post_w.copy_from_slice_sync(0, &cpu_hc.hc_post).unwrap();
    d_comb_w.copy_from_slice_sync(0, &cpu_hc.hc_comb).unwrap();
    d_delta.copy_from_slice_sync(0, &delta).unwrap();

    kernels
        .launch_hc_pre_f32(
            rt.compute_stream,
            Ds41HcPreParams {
                x_state: d_xs_in.dev_ptr(),
                hc_pre: d_pre_w.dev_ptr(),
                x_collapsed_out: d_coll.dev_ptr(),
                num_tokens: hc_toks as u32,
                hidden_size: hc_d as u32,
                hc_count: 4,
            },
        )
        .unwrap();
    kernels
        .launch_hc_post_f32(
            rt.compute_stream,
            Ds41HcPostParams {
                delta: d_delta.dev_ptr(),
                x_state: d_xs_in.dev_ptr(),
                hc_post: d_post_w.dev_ptr(),
                hc_comb: d_comb_w.dev_ptr(),
                x_out: d_xs_in.dev_ptr(),
                num_tokens: hc_toks as u32,
                hidden_size: hc_d as u32,
                hc_count: 4,
            },
        )
        .unwrap();
    let mut got_coll = vec![0.0f32; cpu_hc.x_collapsed.len()];
    let mut got_post_xs = vec![0.0f32; cpu_hc.x_state_out.len()];
    d_coll.copy_to_slice_sync(0, &mut got_coll).unwrap();
    d_xs_in.copy_to_slice_sync(0, &mut got_post_xs).unwrap();
    assert!(max_abs_diff(&got_coll, &cpu_hc.x_collapsed) < 1e-5);
    assert!(max_abs_diff(&got_post_xs, &cpu_hc.x_state_out) < 1e-5);

    let rms_rows = 4usize;
    let rms_d = 5120usize;
    let mut rms_x: Vec<f32> = (0..rms_rows * rms_d)
        .map(|_| rng.next_f32(-2.0, 2.0))
        .collect();
    for v in &mut rms_x[rms_d..2 * rms_d] {
        *v *= 1.0e-9;
    }
    for v in &mut rms_x[2 * rms_d..3 * rms_d] {
        *v *= 1.0e-18;
    }
    let rms_w: Vec<f32> = (0..rms_d).map(|_| rng.next_f32(0.5, 1.5)).collect();
    let cpu_rms = ds41_cpu_rms_norm_f32(&rms_x, Some(&rms_w), rms_rows, rms_d, 1.0e-20);
    let d_rx = GpuBuffer::alloc(&rt, rms_x.len() * 4).unwrap();
    let d_rw = GpuBuffer::alloc(&rt, rms_w.len() * 4).unwrap();
    let d_ro = GpuBuffer::alloc(&rt, cpu_rms.len() * 4).unwrap();
    d_rx.copy_from_slice_sync(0, &rms_x).unwrap();
    d_rw.copy_from_slice_sync(0, &rms_w).unwrap();
    kernels
        .launch_rms_norm_f32(
            rt.compute_stream,
            Ds41RmsNormParams {
                x: d_rx.dev_ptr(),
                weight: Some(d_rw.dev_ptr()),
                out: d_ro.dev_ptr(),
                rows: rms_rows as u32,
                hidden_size: rms_d as u32,
                w_dtype: DType::F32,
                eps: 1.0e-20,
            },
        )
        .unwrap();
    let mut got_rms = vec![0.0f32; cpu_rms.len()];
    d_ro.copy_to_slice_sync(0, &mut got_rms).unwrap();
    let rms_rl2 = rel_l2_err(&got_rms, &cpu_rms);
    println!("ds41_rms_norm_f32 (eps=1e-20, 1e-18 scale row) rel_l2={rms_rl2:.3e}");
    assert!(rms_rl2 < 1e-5, "rms_norm eps=1e-20 rel_l2={rms_rl2}");

    for &(lora_toks, rank) in &[(1usize, 2usize), (40usize, 16usize)] {
        let in_f = 1024usize;
        let out_f = 2048usize;
        let lx: Vec<f32> = (0..lora_toks * in_f)
            .map(|_| rng.next_f32(-1.0, 1.0))
            .collect();
        let la: Vec<f32> = (0..rank * in_f).map(|_| rng.next_f32(-0.2, 0.2)).collect();
        let lb: Vec<f32> = (0..out_f * rank).map(|_| rng.next_f32(-0.2, 0.2)).collect();
        let mut ly_cpu: Vec<f32> = (0..lora_toks * out_f)
            .map(|_| rng.next_f32(-1.0, 1.0))
            .collect();
        let ly_init = ly_cpu.clone();
        ds41_cpu_dense_lora_add_f32(
            &lx,
            &la,
            &lb,
            &mut ly_cpu,
            lora_toks,
            in_f,
            out_f,
            rank,
            0.75,
        );

        let d_lx = GpuBuffer::alloc(&rt, lx.len() * 4).unwrap();
        let d_la = GpuBuffer::alloc(&rt, la.len() * 4).unwrap();
        let d_lb = GpuBuffer::alloc(&rt, lb.len() * 4).unwrap();
        let d_ly = GpuBuffer::alloc(&rt, ly_init.len() * 4).unwrap();
        d_lx.copy_from_slice_sync(0, &lx).unwrap();
        d_la.copy_from_slice_sync(0, &la).unwrap();
        d_lb.copy_from_slice_sync(0, &lb).unwrap();
        d_ly.copy_from_slice_sync(0, &ly_init).unwrap();

        kernels
            .launch_dense_lora_add_f32(
                rt.compute_stream,
                Ds41DenseLoraAddParams {
                    x: d_lx.dev_ptr(),
                    lora_a: d_la.dev_ptr(),
                    lora_b: d_lb.dev_ptr(),
                    y: d_ly.dev_ptr(),
                    num_tokens: lora_toks as u32,
                    in_features: in_f as u32,
                    out_features: out_f as u32,
                    rank: rank as u32,
                    scale: 0.75,
                },
            )
            .unwrap();
        let mut got_ly = vec![0.0f32; ly_cpu.len()];
        d_ly.copy_to_slice_sync(0, &mut got_ly).unwrap();
        let l_rl2 = rel_l2_err(&got_ly, &ly_cpu);
        println!("ds41_dense_lora_add_f32 T={lora_toks} r={rank} rel_l2={l_rl2:.3e}");
        assert!(l_rl2 < 1e-5, "dense_lora rel_l2={l_rl2}");
    }

    for markov_dim in [256usize, 64usize] {
        let vocab = 4096usize;
        let hidden = 512usize;
        let bs = 5usize;
        let logits_all: Vec<f32> = (0..bs * vocab).map(|_| rng.next_f32(-6.0, 6.0)).collect();
        let hn_all: Vec<f32> = (0..bs * hidden).map(|_| rng.next_f32(-1.0, 1.0)).collect();
        let w1_raw: Vec<f32> = (0..vocab * markov_dim)
            .map(|_| rng.next_f32(-0.5, 0.5))
            .collect();
        let w2_raw: Vec<f32> = (0..vocab * markov_dim)
            .map(|_| rng.next_f32(-0.5, 0.5))
            .collect();
        let mut w2_q8 = Vec::new();
        let mut w2_deq = Vec::with_capacity(w2_raw.len());
        for row in w2_raw.chunks_exact(markov_dim) {
            let q8 = ds41_cpu_quantize_q8_0_row(row);
            w2_deq.extend_from_slice(&ds41_cpu_dequantize_q8_0_row(&q8, markov_dim));
            w2_q8.extend_from_slice(&q8);
        }
        let conf_proj: Vec<f32> = (0..hidden + markov_dim)
            .map(|_| rng.next_f32(-0.4, 0.4))
            .collect();

        let d_lg = GpuBuffer::alloc(&rt, logits_all.len() * 4).unwrap();
        let d_hn = GpuBuffer::alloc(&rt, hn_all.len() * 4).unwrap();
        let d_w1 = GpuBuffer::alloc(&rt, w1_raw.len() * 4).unwrap();
        let d_w2 = GpuBuffer::alloc(&rt, w2_q8.len()).unwrap();
        let d_cp = GpuBuffer::alloc(&rt, conf_proj.len() * 4).unwrap();
        let d_bonus = GpuBuffer::alloc(&rt, 4).unwrap();
        let d_draft_ids = GpuBuffer::alloc(&rt, bs * 4).unwrap();
        let d_draft_conf = GpuBuffer::alloc(&rt, bs * 4).unwrap();
        let d_adj = GpuBuffer::alloc(&rt, vocab * 4).unwrap();
        let m_scr_bytes = ds41_dspark_markov_scratch_bytes();
        let d_mscr = GpuBuffer::alloc(&rt, m_scr_bytes).unwrap();
        d_mscr
            .copy_from_slice_sync(0, &vec![0xA5u8; m_scr_bytes])
            .unwrap();

        let bonus = 17i32;
        d_lg.copy_from_slice_sync(0, &logits_all).unwrap();
        d_hn.copy_from_slice_sync(0, &hn_all).unwrap();
        d_w1.copy_from_slice_sync(0, &w1_raw).unwrap();
        d_w2.copy_from_slice_sync(0, &w2_q8).unwrap();
        d_cp.copy_from_slice_sync(0, &conf_proj).unwrap();
        d_bonus.copy_from_slice_sync(0, &[bonus]).unwrap();

        for &(temp, use_scratch) in &[(0.0f32, true), (0.8f32, true), (0.0f32, false)] {
            let mut cpu_prev = bonus as usize;
            let mut cpu_ids = Vec::with_capacity(bs);
            let mut cpu_confs = Vec::with_capacity(bs);
            let mut last_cpu_adj = Vec::new();
            for step in 0..bs {
                let (tok, cf, adj) = ds41_cpu_dspark_markov_conf_step(
                    &logits_all[step * vocab..(step + 1) * vocab],
                    &hn_all[step * hidden..(step + 1) * hidden],
                    &w1_raw,
                    &w2_deq,
                    &conf_proj,
                    cpu_prev,
                    None,
                    vocab,
                    hidden,
                    markov_dim,
                    temp,
                    0xCAFE_BABE_1234_5678,
                    step as u32,
                    0.125,
                    true,
                );
                cpu_prev = tok as usize;
                cpu_ids.push(tok);
                cpu_confs.push(cf);
                last_cpu_adj = adj;

                let prev_ptr = if step == 0 {
                    d_bonus.dev_ptr()
                } else {
                    d_draft_ids.dev_ptr() + ((step - 1) * 4) as u64
                };
                kernels
                    .launch_dspark_markov_conf_step(
                        rt.compute_stream,
                        Ds41DSparkMarkovConfStepParams {
                            logits: d_lg.dev_ptr() + (step * vocab * 4) as u64,
                            hn: Some(d_hn.dev_ptr() + (step * hidden * 4) as u64),
                            markov_w1: d_w1.dev_ptr(),
                            markov_w2: d_w2.dev_ptr(),
                            conf_proj: Some(d_cp.dev_ptr()),
                            prev_tok_ptr: Some(prev_ptr),
                            gumbel_noise: None,
                            adjusted_logits_out: if step + 1 == bs {
                                Some(d_adj.dev_ptr())
                            } else {
                                None
                            },
                            scratch: if use_scratch {
                                Some(d_mscr.dev_ptr())
                            } else {
                                None
                            },
                            scratch_bytes: m_scr_bytes,
                            next_tok_out: d_draft_ids.dev_ptr() + (step * 4) as u64,
                            conf_out: Some(d_draft_conf.dev_ptr() + (step * 4) as u64),
                            vocab_size: vocab as u32,
                            hidden_size: hidden as u32,
                            markov_dim: markov_dim as u32,
                            w1_format: Ds41DenseWeightFormat::F32,
                            w2_format: Ds41DenseWeightFormat::Q8_0,
                            prev_tok_fallback: 0,
                            temperature: temp,
                            rng_seed: 0xCAFE_BABE_1234_5678,
                            step_idx: step as u32,
                            conf_bias: 0.125,
                            apply_sigmoid: true,
                        },
                    )
                    .unwrap();
            }

            let mut got_ids = vec![0i32; bs];
            let mut got_confs = vec![0.0f32; bs];
            let mut got_adj = vec![0.0f32; vocab];
            d_draft_ids.copy_to_slice_sync(0, &mut got_ids).unwrap();
            d_draft_conf.copy_to_slice_sync(0, &mut got_confs).unwrap();
            d_adj.copy_to_slice_sync(0, &mut got_adj).unwrap();
            let cf_diff = max_abs_diff(&got_confs, &cpu_confs);
            let adj_diff = max_abs_diff(&got_adj, &last_cpu_adj);
            println!(
                "ds41_dspark_markov_conf_step mdim={markov_dim} T={temp} scr={use_scratch} conf_diff={cf_diff:.3e} adj_diff={adj_diff:.3e}"
            );
            assert_eq!(got_ids, cpu_ids);
            assert!(cf_diff < 1e-5);
            assert!(adj_diff < 1e-4);
        }
    }
}

#[test]
fn vision_2d_rope_flash_attn_hd64_downsample_and_layernorm_parity() {
    let (shared_rt, kernels) = test_runtime_and_pack();
    let rt = shared_rt.runtime().unwrap();
    let mut rng = SimpleRng::new(4411);

    let h_patches = 7usize;
    let w_patches = 11usize;
    let n_patches = h_patches * w_patches;
    let n_heads = 16usize;
    let head_dim = 64usize;
    let hidden = n_heads * head_dim;

    let qkv_raw: Vec<f32> = (0..n_patches * 3 * hidden)
        .map(|_| rng.next_f32(-1.0, 1.0))
        .collect();
    let qkv_bias: Vec<f32> = (0..3 * hidden).map(|_| rng.next_f32(-0.2, 0.2)).collect();

    let mut q_only = vec![0.0f32; n_patches * hidden];
    let mut k_only = vec![0.0f32; n_patches * hidden];
    let mut v_only = vec![0.0f32; n_patches * hidden];
    for p in 0..n_patches {
        q_only[p * hidden..(p + 1) * hidden]
            .copy_from_slice(&qkv_raw[p * 3 * hidden..p * 3 * hidden + hidden]);
        k_only[p * hidden..(p + 1) * hidden]
            .copy_from_slice(&qkv_raw[p * 3 * hidden + hidden..p * 3 * hidden + 2 * hidden]);
        for d in 0..hidden {
            v_only[p * hidden + d] = qkv_raw[p * 3 * hidden + 2 * hidden + d];
        }
    }
    let cpu_q_rot = ds41_cpu_vision_2d_rope_f32(
        &q_only,
        Some(&qkv_bias[0..hidden]),
        h_patches,
        w_patches,
        n_heads,
        head_dim,
        10_000.0,
    );
    let cpu_k_rot = ds41_cpu_vision_2d_rope_f32(
        &k_only,
        Some(&qkv_bias[hidden..2 * hidden]),
        h_patches,
        w_patches,
        n_heads,
        head_dim,
        10_000.0,
    );
    let cpu_attn = ds41_cpu_vision_flash_attn_hd64_f32(
        &cpu_q_rot, &cpu_k_rot, &v_only, n_patches, n_heads, 0.125,
    );

    let d_qkv = GpuBuffer::alloc(&rt, qkv_raw.len() * 4).unwrap();
    let d_bias = GpuBuffer::alloc(&rt, qkv_bias.len() * 4).unwrap();
    let d_attn_out = GpuBuffer::alloc(&rt, cpu_attn.len() * 4).unwrap();
    d_qkv.copy_from_slice_sync(0, &qkv_raw).unwrap();
    d_bias.copy_from_slice_sync(0, &qkv_bias).unwrap();

    kernels
        .launch_vision_2d_rope_f32(
            rt.compute_stream,
            Ds41Vision2dRopeParams {
                src: d_qkv.dev_ptr(),
                bias: Some(d_bias.dev_ptr()),
                dst: d_qkv.dev_ptr(),
                h_patches: h_patches as u32,
                w_patches: w_patches as u32,
                n_heads: n_heads as u32,
                head_dim: head_dim as u32,
                src_row_stride: (3 * hidden) as u32,
                dst_row_stride: (3 * hidden) as u32,
                rope_theta: 10_000.0,
            },
        )
        .unwrap();
    kernels
        .launch_vision_2d_rope_f32(
            rt.compute_stream,
            Ds41Vision2dRopeParams {
                src: d_qkv.dev_ptr() + (hidden * 4) as u64,
                bias: Some(d_bias.dev_ptr() + (hidden * 4) as u64),
                dst: d_qkv.dev_ptr() + (hidden * 4) as u64,
                h_patches: h_patches as u32,
                w_patches: w_patches as u32,
                n_heads: n_heads as u32,
                head_dim: head_dim as u32,
                src_row_stride: (3 * hidden) as u32,
                dst_row_stride: (3 * hidden) as u32,
                rope_theta: 10_000.0,
            },
        )
        .unwrap();
    kernels
        .launch_vision_flash_attn_hd64_f32(
            rt.compute_stream,
            Ds41VisionFlashAttnHd64Params {
                q: d_qkv.dev_ptr(),
                k: d_qkv.dev_ptr() + (hidden * 4) as u64,
                v: d_qkv.dev_ptr() + (2 * hidden * 4) as u64,
                out: d_attn_out.dev_ptr(),
                n_patches: n_patches as u32,
                n_heads: n_heads as u32,
                q_row_stride: (3 * hidden) as u32,
                k_row_stride: (3 * hidden) as u32,
                v_row_stride: (3 * hidden) as u32,
                out_row_stride: hidden as u32,
                scale: 0.125,
            },
        )
        .unwrap();

    let mut got_attn = vec![0.0f32; cpu_attn.len()];
    d_attn_out.copy_to_slice_sync(0, &mut got_attn).unwrap();
    let v_attn_diff = max_abs_diff(&got_attn, &cpu_attn);
    let v_attn_rl2 = rel_l2_err(&got_attn, &cpu_attn);
    println!(
        "ds41_vision_2d_rope + flash_attn_hd64 max_abs={v_attn_diff:.3e} rel_l2={v_attn_rl2:.3e}"
    );
    assert!(v_attn_diff < 1e-5);
    assert!(v_attn_rl2 < 1e-5);

    let cpu_unfold =
        ds41_cpu_vision_downsample_concat_f32(&got_attn, h_patches, w_patches, hidden, 3);
    let d_unfold = GpuBuffer::alloc(&rt, cpu_unfold.len() * 4).unwrap();
    kernels
        .launch_vision_downsample_concat_f32(
            rt.compute_stream,
            Ds41VisionDownsampleConcatParams {
                src: d_attn_out.dev_ptr(),
                dst: d_unfold.dev_ptr(),
                h_patches: h_patches as u32,
                w_patches: w_patches as u32,
                channels: hidden as u32,
                scale_factor: 3,
            },
        )
        .unwrap();
    let mut got_unfold = vec![0.0f32; cpu_unfold.len()];
    d_unfold.copy_to_slice_sync(0, &mut got_unfold).unwrap();
    assert_eq!(max_abs_diff(&got_unfold, &cpu_unfold), 0.0);
    println!("ds41_vision_downsample_concat_f32 (7x11 -> 3x4 x 9216) exact match");

    let ln_w: Vec<f32> = (0..hidden).map(|_| rng.next_f32(0.5, 1.5)).collect();
    let ln_b: Vec<f32> = (0..hidden).map(|_| rng.next_f32(-0.2, 0.2)).collect();
    let d_ln_w = GpuBuffer::alloc(&rt, ln_w.len() * 4).unwrap();
    let d_ln_b = GpuBuffer::alloc(&rt, ln_b.len() * 4).unwrap();
    let d_ln_out = GpuBuffer::alloc(&rt, got_attn.len() * 4).unwrap();
    d_ln_w.copy_from_slice_sync(0, &ln_w).unwrap();
    d_ln_b.copy_from_slice_sync(0, &ln_b).unwrap();

    for subtract_mean in [false, true] {
        let cpu_ln = ds41_cpu_vision_layernorm_f32(
            &got_attn,
            Some(&ln_w),
            if subtract_mean { Some(&ln_b) } else { None },
            n_patches,
            hidden,
            1.0e-6,
            subtract_mean,
        );
        kernels
            .launch_vision_layernorm_f32(
                rt.compute_stream,
                Ds41VisionLayerNormParams {
                    x: d_attn_out.dev_ptr(),
                    weight: Some(d_ln_w.dev_ptr()),
                    bias: if subtract_mean {
                        Some(d_ln_b.dev_ptr())
                    } else {
                        None
                    },
                    out: d_ln_out.dev_ptr(),
                    rows: n_patches as u32,
                    hidden_size: hidden as u32,
                    eps: 1.0e-6,
                    subtract_mean,
                },
            )
            .unwrap();
        let mut got_ln = vec![0.0f32; cpu_ln.len()];
        d_ln_out.copy_to_slice_sync(0, &mut got_ln).unwrap();
        let ln_diff = max_abs_diff(&got_ln, &cpu_ln);
        println!("ds41_vision_layernorm_f32 subtract_mean={subtract_mean} max_abs={ln_diff:.3e}");
        assert!(ln_diff < 1e-5);
    }

    let big_np = 323usize;
    let big_q: Vec<f32> = (0..big_np * hidden)
        .map(|_| rng.next_f32(-1.25, 1.25))
        .collect();
    let big_k: Vec<f32> = (0..big_np * hidden)
        .map(|_| rng.next_f32(-1.25, 1.25))
        .collect();
    let big_v: Vec<f32> = (0..big_np * hidden)
        .map(|_| rng.next_f32(-1.25, 1.25))
        .collect();
    let cpu_big_attn =
        ds41_cpu_vision_flash_attn_hd64_f32(&big_q, &big_k, &big_v, big_np, n_heads, 0.125);
    let d_big_q = GpuBuffer::alloc(&rt, big_q.len() * 4).unwrap();
    let d_big_k = GpuBuffer::alloc(&rt, big_k.len() * 4).unwrap();
    let d_big_v = GpuBuffer::alloc(&rt, big_v.len() * 4).unwrap();
    let d_big_o = GpuBuffer::alloc(&rt, cpu_big_attn.len() * 4).unwrap();
    d_big_q.copy_from_slice_sync(0, &big_q).unwrap();
    d_big_k.copy_from_slice_sync(0, &big_k).unwrap();
    d_big_v.copy_from_slice_sync(0, &big_v).unwrap();
    kernels
        .launch_vision_flash_attn_hd64_f32(
            rt.compute_stream,
            Ds41VisionFlashAttnHd64Params {
                q: d_big_q.dev_ptr(),
                k: d_big_k.dev_ptr(),
                v: d_big_v.dev_ptr(),
                out: d_big_o.dev_ptr(),
                n_patches: big_np as u32,
                n_heads: n_heads as u32,
                q_row_stride: hidden as u32,
                k_row_stride: hidden as u32,
                v_row_stride: hidden as u32,
                out_row_stride: hidden as u32,
                scale: 0.125,
            },
        )
        .unwrap();
    let mut got_big_attn = vec![0.0f32; cpu_big_attn.len()];
    d_big_o.copy_to_slice_sync(0, &mut got_big_attn).unwrap();
    let big_diff = max_abs_diff(&got_big_attn, &cpu_big_attn);
    let big_rl2 = rel_l2_err(&got_big_attn, &cpu_big_attn);
    println!(
        "ds41_vision_flash_attn_hd64_f32 (N={big_np}, H={n_heads}) max_abs={big_diff:.3e} rel_l2={big_rl2:.3e}"
    );
    assert!(big_diff < 1e-5, "big flash_attn max_abs={big_diff}");
    assert!(big_rl2 < 1e-5, "big flash_attn rel_l2={big_rl2}");
}

#[test]
fn vision_fast_ops_bias_add_split_qkv_gelu_erf_and_f32_to_bf16_parity() {
    let (shared_rt, kernels) = test_runtime_and_pack();
    let rt = shared_rt.runtime().unwrap();
    let mut rng = SimpleRng::new(9421);

    let rows = 137usize;
    let cols = 771usize;
    let mut cpu_mat: Vec<f32> = (0..rows * cols).map(|_| rng.next_f32(-3.0, 3.0)).collect();
    let bias: Vec<f32> = (0..cols).map(|_| rng.next_f32(-0.5, 0.5)).collect();
    let d_mat = GpuBuffer::alloc(&rt, cpu_mat.len() * 4).unwrap();
    let d_bias = GpuBuffer::alloc(&rt, bias.len() * 4).unwrap();
    d_mat.copy_from_slice_sync(0, &cpu_mat).unwrap();
    d_bias.copy_from_slice_sync(0, &bias).unwrap();

    ds41_cpu_add_bias_rows_f32(&mut cpu_mat, &bias, rows, cols);
    kernels
        .launch_add_bias_rows_f32(
            rt.compute_stream,
            Ds41AddBiasRowsParams {
                mat: d_mat.dev_ptr(),
                bias: d_bias.dev_ptr(),
                rows: rows as u32,
                cols: cols as u32,
            },
        )
        .unwrap();
    let mut got_mat = vec![0.0f32; cpu_mat.len()];
    d_mat.copy_to_slice_sync(0, &mut got_mat).unwrap();
    let bias_diff = max_abs_diff(&got_mat, &cpu_mat);
    println!("ds41_add_bias_rows_f32 max_abs={bias_diff:.3e}");
    assert!(bias_diff < 1e-6);

    let delta: Vec<f32> = (0..rows * cols).map(|_| rng.next_f32(-2.0, 2.0)).collect();
    let d_delta = GpuBuffer::alloc(&rt, delta.len() * 4).unwrap();
    d_delta.copy_from_slice_sync(0, &delta).unwrap();
    ds41_cpu_add_inplace_f32(&mut cpu_mat, &delta);
    kernels
        .launch_add_inplace_f32(
            rt.compute_stream,
            Ds41AddInplaceParams {
                dst: d_mat.dev_ptr(),
                delta: d_delta.dev_ptr(),
                n: cpu_mat.len() as u32,
            },
        )
        .unwrap();
    d_mat.copy_to_slice_sync(0, &mut got_mat).unwrap();
    let add_diff = max_abs_diff(&got_mat, &cpu_mat);
    println!("ds41_add_inplace_f32 max_abs={add_diff:.3e}");
    assert!(add_diff < 1e-6);

    let qkv_rows = 113usize;
    let width = 387usize;
    let qkv_in: Vec<f32> = (0..qkv_rows * 3 * width)
        .map(|_| rng.next_f32(-4.0, 4.0))
        .collect();
    let (cpu_q, cpu_k, cpu_v) = ds41_cpu_split_qkv_f32(&qkv_in, qkv_rows, width);
    let d_qkv = GpuBuffer::alloc(&rt, qkv_in.len() * 4).unwrap();
    let d_q = GpuBuffer::alloc(&rt, cpu_q.len() * 4).unwrap();
    let d_k = GpuBuffer::alloc(&rt, cpu_k.len() * 4).unwrap();
    let d_v = GpuBuffer::alloc(&rt, cpu_v.len() * 4).unwrap();
    d_qkv.copy_from_slice_sync(0, &qkv_in).unwrap();
    kernels
        .launch_split_qkv_f32(
            rt.compute_stream,
            Ds41SplitQkvParams {
                qkv: d_qkv.dev_ptr(),
                q: d_q.dev_ptr(),
                k: d_k.dev_ptr(),
                v: d_v.dev_ptr(),
                rows: qkv_rows as u32,
                width: width as u32,
            },
        )
        .unwrap();
    let mut got_q = vec![0.0f32; cpu_q.len()];
    let mut got_k = vec![0.0f32; cpu_k.len()];
    let mut got_v = vec![0.0f32; cpu_v.len()];
    d_q.copy_to_slice_sync(0, &mut got_q).unwrap();
    d_k.copy_to_slice_sync(0, &mut got_k).unwrap();
    d_v.copy_to_slice_sync(0, &mut got_v).unwrap();
    assert_eq!(got_q, cpu_q);
    assert_eq!(got_k, cpu_k);
    assert_eq!(got_v, cpu_v);
    println!("ds41_split_qkv_f32 exact match");

    let gelu_n = 4357usize;
    let mut cpu_gelu: Vec<f32> = (0..gelu_n).map(|_| rng.next_f32(-8.0, 8.0)).collect();
    cpu_gelu[0] = 0.0;
    cpu_gelu[1] = -0.0;
    cpu_gelu[2] = -12.0;
    cpu_gelu[3] = 12.0;
    let d_gelu = GpuBuffer::alloc(&rt, cpu_gelu.len() * 4).unwrap();
    d_gelu.copy_from_slice_sync(0, &cpu_gelu).unwrap();
    ds41_cpu_gelu_erf_inplace_f32(&mut cpu_gelu);
    kernels
        .launch_gelu_erf_inplace_f32(
            rt.compute_stream,
            Ds41GeluErfInplaceParams {
                x: d_gelu.dev_ptr(),
                n: gelu_n as u32,
            },
        )
        .unwrap();
    let mut got_gelu = vec![0.0f32; gelu_n];
    d_gelu.copy_to_slice_sync(0, &mut got_gelu).unwrap();
    let gelu_diff = max_abs_diff(&got_gelu, &cpu_gelu);
    println!("ds41_gelu_erf_inplace_f32 max_abs={gelu_diff:.3e}");
    assert!(gelu_diff < 1e-5, "gelu_erf max_abs={gelu_diff}");

    let bf16_n = 4119usize;
    let mut bf16_src: Vec<f32> = (0..bf16_n).map(|_| rng.next_f32(-120.0, 120.0)).collect();
    bf16_src[0] = 0.0;
    bf16_src[1] = -0.0;
    bf16_src[2] = f32::from_bits(0x3f80_8000);
    bf16_src[3] = f32::from_bits(0x3f81_8000);
    bf16_src[4] = f32::from_bits(0xbf80_8000);
    bf16_src[5] = f32::from_bits(0xbf81_8000);
    bf16_src[6] = f32::INFINITY;
    bf16_src[7] = f32::NEG_INFINITY;
    let cpu_bf16 = ds41_cpu_f32_to_bf16_vec(&bf16_src);
    let d_bf16_src = GpuBuffer::alloc(&rt, (bf16_n + 4) * 4).unwrap();
    let d_bf16_dst = GpuBuffer::alloc(&rt, (bf16_n + 4) * 2).unwrap();
    d_bf16_src.copy_from_slice_sync(0, &bf16_src).unwrap();
    kernels
        .launch_f32_to_bf16(
            rt.compute_stream,
            Ds41F32ToBf16Params {
                src: d_bf16_src.dev_ptr(),
                dst: d_bf16_dst.dev_ptr(),
                n: bf16_n as u32,
            },
        )
        .unwrap();
    let mut got_bf16 = vec![0u16; bf16_n];
    d_bf16_dst.copy_to_slice_sync(0, &mut got_bf16).unwrap();
    assert_eq!(got_bf16, cpu_bf16);

    d_bf16_src.copy_from_slice_sync(4, &bf16_src).unwrap();
    kernels
        .launch_f32_to_bf16(
            rt.compute_stream,
            Ds41F32ToBf16Params {
                src: d_bf16_src.dev_ptr() + 4,
                dst: d_bf16_dst.dev_ptr() + 2,
                n: bf16_n as u32,
            },
        )
        .unwrap();
    let mut got_bf16_unaligned = vec![0u16; bf16_n];
    d_bf16_dst
        .copy_to_slice_sync(2, &mut got_bf16_unaligned)
        .unwrap();
    assert_eq!(got_bf16_unaligned, cpu_bf16);
    println!("ds41_f32_to_bf16 aligned + unaligned odd-len exact RNE match");
}

#[test]
fn sinkhorn_hc_20_iter_and_residual_mix_parity() {
    let (shared_rt, kernels) = test_runtime_and_pack();
    let rt = shared_rt.runtime().unwrap();

    let mut rng = SimpleRng::new(2026);
    let num_tokens = 4usize;
    let hidden_size = 5120usize;
    let mixes: Vec<f32> = (0..num_tokens * 24)
        .map(|_| rng.next_f32(-2.0, 2.0))
        .collect();
    let hc_scale = [0.75f32, 1.15f32, 0.85f32];
    let mut hc_base = [0.0f32; 24];
    for v in &mut hc_base {
        *v = rng.next_f32(-0.5, 0.5);
    }
    let x_state: Vec<f32> = (0..num_tokens * 4 * hidden_size)
        .map(|_| rng.next_f32(-1.0, 1.0))
        .collect();
    let pre_override: Vec<f32> = (0..num_tokens * 4)
        .map(|_| rng.next_f32(0.05, 0.95))
        .collect();
    let sublayer_out: Vec<f32> = (0..num_tokens * hidden_size)
        .map(|_| rng.next_f32(-1.0, 1.0))
        .collect();

    let cpu = ds41_cpu_hc_mix_sinkhorn_f32(
        &mixes,
        &hc_scale,
        &hc_base,
        &x_state,
        Some(&pre_override),
        &sublayer_out,
        num_tokens,
        hidden_size,
        20,
        1e-6,
    );

    for t in 0..num_tokens {
        let cb = &cpu.hc_comb[t * 16..(t + 1) * 16];
        for r in 0..4 {
            let rsum: f32 = (0..4).map(|c| cb[r * 4 + c]).sum();
            assert!((rsum - 1.0).abs() < 1e-3);
        }
        for c in 0..4 {
            let csum: f32 = (0..4).map(|r| cb[r * 4 + c]).sum();
            assert!((csum - 1.0).abs() < 1e-3);
        }
    }

    let d_mixes = GpuBuffer::alloc(&rt, mixes.len() * 4).unwrap();
    let d_scale = GpuBuffer::alloc(&rt, 12).unwrap();
    let d_base = GpuBuffer::alloc(&rt, 96).unwrap();
    let d_xs = GpuBuffer::alloc(&rt, x_state.len() * 4).unwrap();
    let d_po = GpuBuffer::alloc(&rt, pre_override.len() * 4).unwrap();
    let d_sub = GpuBuffer::alloc(&rt, sublayer_out.len() * 4).unwrap();
    let d_pre = GpuBuffer::alloc(&rt, cpu.hc_pre.len() * 4).unwrap();
    let d_post = GpuBuffer::alloc(&rt, cpu.hc_post.len() * 4).unwrap();
    let d_comb = GpuBuffer::alloc(&rt, cpu.hc_comb.len() * 4).unwrap();
    let d_coll = GpuBuffer::alloc(&rt, cpu.x_collapsed.len() * 4).unwrap();
    let d_xs_out = GpuBuffer::alloc(&rt, cpu.x_state_out.len() * 4).unwrap();

    d_mixes.copy_from_slice_sync(0, &mixes).unwrap();
    d_scale.copy_from_slice_sync(0, &hc_scale).unwrap();
    d_base.copy_from_slice_sync(0, &hc_base).unwrap();
    d_xs.copy_from_slice_sync(0, &x_state).unwrap();
    d_po.copy_from_slice_sync(0, &pre_override).unwrap();
    d_sub.copy_from_slice_sync(0, &sublayer_out).unwrap();

    kernels
        .launch_hc_mix_sinkhorn_f32(
            rt.compute_stream,
            Ds41HcMixSinkhornParams {
                mixes: d_mixes.dev_ptr(),
                hc_scale: d_scale.dev_ptr(),
                hc_base: d_base.dev_ptr(),
                x_state: Some(d_xs.dev_ptr()),
                pre_override: Some(d_po.dev_ptr()),
                sublayer_out: Some(d_sub.dev_ptr()),
                hc_pre_out: Some(d_pre.dev_ptr()),
                hc_post_out: Some(d_post.dev_ptr()),
                hc_comb_out: Some(d_comb.dev_ptr()),
                x_collapsed_out: Some(d_coll.dev_ptr()),
                x_state_out: Some(d_xs_out.dev_ptr()),
                num_tokens: num_tokens as u32,
                hidden_size: hidden_size as u32,
                hc_iters: 20,
                hc_eps: 1e-6,
            },
        )
        .unwrap();

    let mut got_pre = vec![0.0f32; cpu.hc_pre.len()];
    let mut got_post = vec![0.0f32; cpu.hc_post.len()];
    let mut got_comb = vec![0.0f32; cpu.hc_comb.len()];
    let mut got_coll = vec![0.0f32; cpu.x_collapsed.len()];
    let mut got_xs_out = vec![0.0f32; cpu.x_state_out.len()];
    d_pre.copy_to_slice_sync(0, &mut got_pre).unwrap();
    d_post.copy_to_slice_sync(0, &mut got_post).unwrap();
    d_comb.copy_to_slice_sync(0, &mut got_comb).unwrap();
    d_coll.copy_to_slice_sync(0, &mut got_coll).unwrap();
    d_xs_out.copy_to_slice_sync(0, &mut got_xs_out).unwrap();

    let pre_diff = max_abs_diff(&got_pre, &cpu.hc_pre);
    let post_diff = max_abs_diff(&got_post, &cpu.hc_post);
    let comb_diff = max_abs_diff(&got_comb, &cpu.hc_comb);
    let coll_diff = max_abs_diff(&got_coll, &cpu.x_collapsed);
    let xs_out_diff = max_abs_diff(&got_xs_out, &cpu.x_state_out);
    println!(
        "ds41_hc_mix_sinkhorn_f32 max_abs: pre={pre_diff:.3e} post={post_diff:.3e} comb={comb_diff:.3e} collapsed={coll_diff:.3e} x_state={xs_out_diff:.3e}"
    );
    assert!(pre_diff < 1e-5);
    assert!(post_diff < 1e-5);
    assert!(comb_diff < 1e-5);
    assert!(coll_diff < 1e-5);
    assert!(xs_out_diff < 1e-5);
}

#[test]
fn rope_tail64_forward_inverse_yarn_and_fake_quant_fp8_parity() {
    let (shared_rt, kernels) = test_runtime_and_pack();
    let rt = shared_rt.runtime().unwrap();

    let mut rng = SimpleRng::new(3030);
    let num_tokens = 3usize;
    let num_heads = 8usize;
    let head_dim = 512usize;
    let positions = [0i32, 131_072, 524_287];
    let src: Vec<f32> = (0..num_tokens * num_heads * head_dim)
        .map(|_| rng.next_f32(-1.25, 1.25))
        .collect();
    let yarn = Ds41YarnConfig::default();

    let d_src = GpuBuffer::alloc(&rt, src.len() * 4).unwrap();
    let d_fwd = GpuBuffer::alloc(&rt, src.len() * 4).unwrap();
    let d_inv = GpuBuffer::alloc(&rt, src.len() * 4).unwrap();
    let d_pos = GpuBuffer::alloc(&rt, positions.len() * 4).unwrap();
    d_src.copy_from_slice_sync(0, &src).unwrap();
    d_pos.copy_from_slice_sync(0, &positions).unwrap();

    for ratio in [0u32, 2u32] {
        let cpu_fwd = ds41_cpu_rope_tail64_normal_f32(
            &src,
            Some(&positions),
            num_tokens,
            num_heads,
            head_dim,
            0,
            ratio,
            false,
            10_000.0,
            yarn,
        );
        kernels
            .launch_rope_tail64_normal_f32(
                rt.compute_stream,
                Ds41RopeTail64Params {
                    src: d_src.dev_ptr(),
                    dst: d_fwd.dev_ptr(),
                    positions: Some(d_pos.dev_ptr()),
                    num_tokens: num_tokens as u32,
                    num_heads: num_heads as u32,
                    head_dim: head_dim as u32,
                    pos_offset: 0,
                    ratio,
                    inverse: false,
                    rope_theta: 10_000.0,
                    yarn,
                },
            )
            .unwrap();
        let mut got_fwd = vec![0.0f32; src.len()];
        d_fwd.copy_to_slice_sync(0, &mut got_fwd).unwrap();
        let diff_fwd = max_abs_diff(&got_fwd, &cpu_fwd);
        println!("ds41_rope_tail64_normal_f32 fwd ratio={ratio} max_abs={diff_fwd:.3e}");
        assert!(diff_fwd < 1e-5, "rope fwd ratio={ratio} max_abs={diff_fwd}");

        kernels
            .launch_rope_tail64_normal_f32(
                rt.compute_stream,
                Ds41RopeTail64Params {
                    src: d_fwd.dev_ptr(),
                    dst: d_inv.dev_ptr(),
                    positions: Some(d_pos.dev_ptr()),
                    num_tokens: num_tokens as u32,
                    num_heads: num_heads as u32,
                    head_dim: head_dim as u32,
                    pos_offset: 0,
                    ratio,
                    inverse: true,
                    rope_theta: 10_000.0,
                    yarn,
                },
            )
            .unwrap();
        let mut got_roundtrip = vec![0.0f32; src.len()];
        d_inv.copy_to_slice_sync(0, &mut got_roundtrip).unwrap();
        let diff_rt = max_abs_diff(&got_roundtrip, &src);
        println!("ds41_rope_tail64_normal_f32 inv roundtrip ratio={ratio} max_abs={diff_rt:.3e}");
        assert!(
            diff_rt < 1e-5,
            "rope inverse roundtrip ratio={ratio} max_abs={diff_rt}"
        );
    }

    let mut fq_in: Vec<f32> = (0..4096).map(|_| rng.next_f32(-600.0, 600.0)).collect();
    for v in &mut fq_in[0..32] {
        *v = 0.0;
    }
    for (i, v) in fq_in[32..64].iter_mut().enumerate() {
        *v = (i as f32) * 1e-6;
    }
    let cpu_fq = ds41_cpu_fake_quant_fp8_pow2_32_f32(&fq_in);
    let d_fq_in = GpuBuffer::alloc(&rt, fq_in.len() * 4).unwrap();
    let d_fq_out = GpuBuffer::alloc(&rt, fq_in.len() * 4).unwrap();
    d_fq_in.copy_from_slice_sync(0, &fq_in).unwrap();
    kernels
        .launch_fake_quant_fp8_pow2_32_f32(
            rt.compute_stream,
            Ds41FakeQuantFp8Pow2Params {
                src: d_fq_in.dev_ptr(),
                dst: d_fq_out.dev_ptr(),
                n: fq_in.len() as u32,
            },
        )
        .unwrap();
    let mut got_fq = vec![0.0f32; fq_in.len()];
    d_fq_out.copy_to_slice_sync(0, &mut got_fq).unwrap();
    let fq_diff = max_abs_diff(&got_fq, &cpu_fq);
    println!("ds41_fake_quant_fp8_pow2_32_f32 max_abs={fq_diff:.3e}");
    assert_eq!(fq_diff, 0.0, "fake_quant_fp8_pow2_32 max_abs={fq_diff}");
}

#[test]
fn kv_compress_pool2_and_csa_flash_attn_d512_sinks_parity() {
    let (shared_rt, kernels) = test_runtime_and_pack();
    let rt = shared_rt.runtime().unwrap();

    let mut rng = SimpleRng::new(4040);
    let d_head = 512usize;
    let num_tokens = 5usize;
    let pos0 = 7usize;

    let mut st_kv_cpu: Vec<f32> = (0..2 * d_head).map(|_| rng.next_f32(-1.0, 1.0)).collect();
    let mut st_sc_cpu: Vec<f32> = (0..2 * d_head).map(|_| rng.next_f32(-2.0, 2.0)).collect();
    let cur_kv: Vec<f32> = (0..num_tokens * d_head)
        .map(|_| rng.next_f32(-1.0, 1.0))
        .collect();
    let cur_sc: Vec<f32> = (0..num_tokens * d_head)
        .map(|_| rng.next_f32(-2.0, 2.0))
        .collect();

    let d_st_kv = GpuBuffer::alloc(&rt, st_kv_cpu.len() * 4).unwrap();
    let d_st_sc = GpuBuffer::alloc(&rt, st_sc_cpu.len() * 4).unwrap();
    let d_cur_kv = GpuBuffer::alloc(&rt, cur_kv.len() * 4).unwrap();
    let d_cur_sc = GpuBuffer::alloc(&rt, cur_sc.len() * 4).unwrap();
    let d_lat = GpuBuffer::alloc(&rt, cur_kv.len() * 4).unwrap();
    d_st_kv.copy_from_slice_sync(0, &st_kv_cpu).unwrap();
    d_st_sc.copy_from_slice_sync(0, &st_sc_cpu).unwrap();
    d_cur_kv.copy_from_slice_sync(0, &cur_kv).unwrap();
    d_cur_sc.copy_from_slice_sync(0, &cur_sc).unwrap();

    let cpu_lat = ds41_cpu_kv_compress_pool2_f32(
        &mut st_kv_cpu,
        &mut st_sc_cpu,
        &cur_kv,
        &cur_sc,
        num_tokens,
        d_head,
        pos0,
    );

    kernels
        .launch_kv_compress_pool2_f32(
            rt.compute_stream,
            Ds41KvCompressPool2Params {
                st_kv: d_st_kv.dev_ptr(),
                st_sc: d_st_sc.dev_ptr(),
                cur_kv: d_cur_kv.dev_ptr(),
                cur_sc: d_cur_sc.dev_ptr(),
                latent_out: d_lat.dev_ptr(),
                num_tokens: num_tokens as u32,
                d_head: d_head as u32,
                pos0: pos0 as i32,
            },
        )
        .unwrap();

    let mut got_lat = vec![0.0f32; cpu_lat.len()];
    let mut got_st_kv = vec![0.0f32; st_kv_cpu.len()];
    let mut got_st_sc = vec![0.0f32; st_sc_cpu.len()];
    d_lat.copy_to_slice_sync(0, &mut got_lat).unwrap();
    d_st_kv.copy_to_slice_sync(0, &mut got_st_kv).unwrap();
    d_st_sc.copy_to_slice_sync(0, &mut got_st_sc).unwrap();
    let lat_diff = max_abs_diff(&got_lat, &cpu_lat);
    let st_kv_diff = max_abs_diff(&got_st_kv, &st_kv_cpu);
    let st_sc_diff = max_abs_diff(&got_st_sc, &st_sc_cpu);
    println!(
        "ds41_kv_compress_pool2_f32 max_abs: latent={lat_diff:.3e} st_kv={st_kv_diff:.3e} st_sc={st_sc_diff:.3e}"
    );
    assert!(lat_diff < 1e-5);
    assert!(st_kv_diff < 1e-5);
    assert!(st_sc_diff < 1e-5);

    let q_tokens = 3usize;
    let n_head = 64usize;
    let swa_cap = 128usize;
    let swa_len = 64usize;
    let comp_cap = 96usize;
    let comp_topk = 37usize;
    let scale = 1.0f32 / (512.0f32).sqrt();

    let q: Vec<f32> = (0..q_tokens * n_head * 512)
        .map(|_| rng.next_f32(-0.5, 0.5))
        .collect();
    let swa_kv: Vec<f32> = (0..swa_cap * 512)
        .map(|_| rng.next_f32(-0.5, 0.5))
        .collect();
    let comp_kv: Vec<f32> = (0..comp_cap * 512)
        .map(|_| rng.next_f32(-0.5, 0.5))
        .collect();
    let sinks: Vec<f32> = (0..n_head).map(|_| rng.next_f32(-2.0, 2.0)).collect();
    let swa_indices: Vec<i32> = (0..q_tokens * swa_len)
        .map(|i| {
            if i % 11 == 0 {
                -1
            } else {
                ((rng.next_u32() as usize) % swa_cap) as i32
            }
        })
        .collect();
    let comp_indices: Vec<i32> = (0..q_tokens * comp_topk)
        .map(|i| {
            if i % 7 == 0 {
                -1
            } else {
                ((rng.next_u32() as usize) % comp_cap) as i32
            }
        })
        .collect();

    let cpu_attn = ds41_cpu_csa_flash_attn_d512_f32(
        &q,
        &swa_kv,
        Some(&swa_indices),
        swa_len,
        Some(&comp_kv),
        Some(&comp_indices),
        comp_topk,
        Some(&sinks),
        q_tokens,
        n_head,
        scale,
    );

    let d_q = GpuBuffer::alloc(&rt, q.len() * 4).unwrap();
    let d_swa = GpuBuffer::alloc(&rt, swa_kv.len() * 4).unwrap();
    let d_swa_idx = GpuBuffer::alloc(&rt, swa_indices.len() * 4).unwrap();
    let d_comp = GpuBuffer::alloc(&rt, comp_kv.len() * 4).unwrap();
    let d_comp_idx = GpuBuffer::alloc(&rt, comp_indices.len() * 4).unwrap();
    let d_sinks = GpuBuffer::alloc(&rt, sinks.len() * 4).unwrap();
    let d_out = GpuBuffer::alloc(&rt, cpu_attn.len() * 4).unwrap();

    d_q.copy_from_slice_sync(0, &q).unwrap();
    d_swa.copy_from_slice_sync(0, &swa_kv).unwrap();
    d_swa_idx.copy_from_slice_sync(0, &swa_indices).unwrap();
    d_comp.copy_from_slice_sync(0, &comp_kv).unwrap();
    d_comp_idx.copy_from_slice_sync(0, &comp_indices).unwrap();
    d_sinks.copy_from_slice_sync(0, &sinks).unwrap();

    kernels
        .launch_csa_flash_attn_d512_f32(
            rt.compute_stream,
            Ds41CsaFlashAttnD512Params {
                q: d_q.dev_ptr(),
                swa_kv: Some(d_swa.dev_ptr()),
                swa_indices: Some(d_swa_idx.dev_ptr()),
                swa_cap: swa_cap as u32,
                swa_len: swa_len as u32,
                comp_kv: Some(d_comp.dev_ptr()),
                comp_indices: Some(d_comp_idx.dev_ptr()),
                comp_cap: comp_cap as u32,
                comp_topk: comp_topk as u32,
                attn_sinks: Some(d_sinks.dev_ptr()),
                out: d_out.dev_ptr(),
                num_tokens: q_tokens as u32,
                n_head: n_head as u32,
                scale,
            },
        )
        .unwrap();

    let mut got_attn = vec![0.0f32; cpu_attn.len()];
    d_out.copy_to_slice_sync(0, &mut got_attn).unwrap();
    let attn_diff = max_abs_diff(&got_attn, &cpu_attn);
    println!("ds41_csa_flash_attn_d512_f32 max_abs={attn_diff:.3e}");
    assert!(attn_diff < 1e-5, "csa_flash_attn_d512 max_abs={attn_diff}");
}

#[test]
fn router_sqrt_softplus_vl_bias_and_engram_gate_img_mask_parity() {
    let (shared_rt, kernels) = test_runtime_and_pack();
    let rt = shared_rt.runtime().unwrap();

    let mut rng = SimpleRng::new(5050);
    let num_tokens = 6usize;
    let num_experts = 384usize;
    let top_k = 6usize;
    let logits: Vec<f32> = (0..num_tokens * num_experts)
        .map(|_| rng.next_f32(-6.0, 25.0))
        .collect();
    let bias: Vec<f32> = (0..num_experts).map(|_| rng.next_f32(-0.5, 0.5)).collect();
    let vl_bias: Vec<f32> = (0..num_experts).map(|_| rng.next_f32(-0.5, 0.5)).collect();
    let route_bias: Vec<f32> = (0..num_experts)
        .map(|i| if i % 19 == 0 { -0.25 } else { 0.0 })
        .collect();
    let is_img: Vec<u8> = vec![0, 1, 0, 1, 1, 0];

    let (cpu_ids, cpu_wts) = ds41_cpu_router_sqrt_softplus_topk_f32(
        &logits,
        Some(&bias),
        Some(&vl_bias),
        Some(&is_img),
        Some(&route_bias),
        num_tokens,
        num_experts,
        top_k,
        true,
        1.5,
    );

    let d_logits = GpuBuffer::alloc(&rt, logits.len() * 4).unwrap();
    let d_bias = GpuBuffer::alloc(&rt, bias.len() * 4).unwrap();
    let d_vl_bias = GpuBuffer::alloc(&rt, vl_bias.len() * 4).unwrap();
    let d_rb = GpuBuffer::alloc(&rt, route_bias.len() * 4).unwrap();
    let d_img = GpuBuffer::alloc(&rt, is_img.len()).unwrap();
    let d_ids = GpuBuffer::alloc(&rt, cpu_ids.len() * 4).unwrap();
    let d_wts = GpuBuffer::alloc(&rt, cpu_wts.len() * 4).unwrap();

    d_logits.copy_from_slice_sync(0, &logits).unwrap();
    d_bias.copy_from_slice_sync(0, &bias).unwrap();
    d_vl_bias.copy_from_slice_sync(0, &vl_bias).unwrap();
    d_rb.copy_from_slice_sync(0, &route_bias).unwrap();
    d_img.copy_from_slice_sync(0, &is_img).unwrap();

    kernels
        .launch_router_sqrt_softplus_topk_f32(
            rt.compute_stream,
            Ds41RouterTopkParams {
                logits: d_logits.dev_ptr(),
                bias: Some(d_bias.dev_ptr()),
                vl_bias: Some(d_vl_bias.dev_ptr()),
                is_img: Some(d_img.dev_ptr()),
                route_bias: Some(d_rb.dev_ptr()),
                top_ids: d_ids.dev_ptr(),
                top_weights: Some(d_wts.dev_ptr()),
                num_tokens: num_tokens as u32,
                num_experts: num_experts as u32,
                top_k: top_k as u32,
                norm_topk: true,
                weights_scale: 1.5,
            },
        )
        .unwrap();

    let mut got_ids = vec![0i32; cpu_ids.len()];
    let mut got_wts = vec![0.0f32; cpu_wts.len()];
    d_ids.copy_to_slice_sync(0, &mut got_ids).unwrap();
    d_wts.copy_to_slice_sync(0, &mut got_wts).unwrap();
    assert_eq!(got_ids, cpu_ids);
    let wts_diff = max_abs_diff(&got_wts, &cpu_wts);
    println!("ds41_router_sqrt_softplus_topk_f32 max_abs={wts_diff:.3e}");
    assert!(wts_diff < 1e-5, "router weights max_abs={wts_diff}");

    let hidden_size = 5120usize;
    let hc_count = 4usize;
    let mut x_state_cpu: Vec<f32> = (0..num_tokens * hc_count * hidden_size)
        .map(|_| rng.next_f32(-1.0, 1.0))
        .collect();
    let x_state_orig = x_state_cpu.clone();
    let engram_kv: Vec<f32> = (0..num_tokens * (hc_count + 1) * hidden_size)
        .map(|_| rng.next_f32(-0.75, 0.75))
        .collect();
    let wqk: Vec<f32> = (0..hc_count * hidden_size)
        .map(|_| rng.next_f32(-1.25, 1.25))
        .collect();

    let d_xs = GpuBuffer::alloc(&rt, x_state_cpu.len() * 4).unwrap();
    let d_ekv = GpuBuffer::alloc(&rt, engram_kv.len() * 4).unwrap();
    let d_wqk = GpuBuffer::alloc(&rt, wqk.len() * 4).unwrap();
    let d_gates = GpuBuffer::alloc(&rt, num_tokens * hc_count * 4).unwrap();
    d_xs.copy_from_slice_sync(0, &x_state_cpu).unwrap();
    d_ekv.copy_from_slice_sync(0, &engram_kv).unwrap();
    d_wqk.copy_from_slice_sync(0, &wqk).unwrap();

    let cpu_gates = ds41_cpu_engram_gate_add_f32(
        &mut x_state_cpu,
        &engram_kv,
        &wqk,
        Some(&is_img),
        num_tokens,
        hidden_size,
        hc_count,
        1e-20,
    );

    kernels
        .launch_engram_gate_add_f32(
            rt.compute_stream,
            Ds41EngramGateAddParams {
                x_state: d_xs.dev_ptr(),
                engram_kv: d_ekv.dev_ptr(),
                wqk: d_wqk.dev_ptr(),
                is_img: Some(d_img.dev_ptr()),
                gates_out: Some(d_gates.dev_ptr()),
                num_tokens: num_tokens as u32,
                hidden_size: hidden_size as u32,
                hc_count: hc_count as u32,
                rms_eps: 1e-20,
            },
        )
        .unwrap();

    let mut got_xs = vec![0.0f32; x_state_cpu.len()];
    let mut got_gates = vec![0.0f32; cpu_gates.len()];
    d_xs.copy_to_slice_sync(0, &mut got_xs).unwrap();
    d_gates.copy_to_slice_sync(0, &mut got_gates).unwrap();

    for (t, &img) in is_img.iter().enumerate() {
        if img != 0 {
            for h in 0..hc_count {
                assert_eq!(got_gates[t * hc_count + h], 0.0);
            }
            let slice_got = &got_xs[t * hc_count * hidden_size..(t + 1) * hc_count * hidden_size];
            let slice_orig =
                &x_state_orig[t * hc_count * hidden_size..(t + 1) * hc_count * hidden_size];
            assert_eq!(slice_got, slice_orig);
        }
    }

    let gate_diff = max_abs_diff(&got_gates, &cpu_gates);
    let xs_diff = max_abs_diff(&got_xs, &x_state_cpu);
    println!("ds41_engram_gate_add_f32 max_abs: gates={gate_diff:.3e} x_state={xs_diff:.3e}");
    assert!(gate_diff < 1e-5, "engram gates max_abs={gate_diff}");
    assert!(xs_diff < 1e-5, "engram x_state max_abs={xs_diff}");
}

#[test]
fn parity_quantize_x_q8_1_and_gemv_q6_k_q8_1() {
    use caldera_cuda::{
        Ds41GemvQ81Params, Ds41QuantizeXQ81Params, ds41_cpu_quantize_dequantize_q8_1_f32,
        ds41_dense_splitk_scratch_bytes, ds41_q8_1_scratch_offsets,
    };

    let (shared_rt, kernels) = test_runtime_and_pack();
    let rt_arc = shared_rt.runtime().unwrap();
    let rt = &rt_arc;
    let s = rt.compute_stream;
    let mut rng = SimpleRng::new(0x41B0_0001);

    let cases = [
        (1usize, 64usize, 5120usize, false),
        (1usize, 1024usize, 1280usize, false),
        (8usize, 128usize, 512usize, true),
        (1usize, 64usize, 256usize, false),
        (2usize, 128usize, 1024usize, true),
    ];

    let q8_bytes = ds41_q8_1_scratch_offsets(64, 5120).1;
    let splitk_bytes = ds41_dense_splitk_scratch_bytes(8, 2048);
    let q8_buf = GpuBuffer::alloc(rt, q8_bytes).unwrap();
    let splitk_buf = GpuBuffer::alloc(rt, splitk_bytes).unwrap();

    for (o_groups, o_lora, k, apply_fp8) in cases {
        let total_n = o_groups * o_lora;
        let row_bytes = (k / 256) * 210;
        let mut w_packed = vec![0u8; total_n * row_bytes];
        let mut w_deq = vec![0.0f32; total_n * k];
        for n in 0..total_n {
            let w_src: Vec<f32> = (0..k).map(|_| rng.next_f32(-0.45, 0.45)).collect();
            let q6 = ds41_cpu_quantize_q6_k_row(&w_src);
            let deq = ds41_cpu_dequantize_q6_k_row(&q6, k);
            w_packed[n * row_bytes..(n + 1) * row_bytes].copy_from_slice(&q6);
            w_deq[n * k..(n + 1) * k].copy_from_slice(&deq);
        }
        let d_w = GpuBuffer::alloc(rt, w_packed.len()).unwrap();
        d_w.copy_from_slice_sync(0, &w_packed).unwrap();

        let max_m = 8usize;
        let x_all: Vec<f32> = (0..max_m * o_groups * k)
            .map(|_| rng.next_f32(-1.25, 1.25))
            .collect();
        let d_x = GpuBuffer::alloc(rt, x_all.len() * 4).unwrap();
        d_x.copy_from_slice_sync(0, &x_all).unwrap();
        let d_y = GpuBuffer::alloc(rt, max_m * total_n * 4).unwrap();

        let mut y_m1_tok0 = Vec::new();

        for &m in &[1usize, 2, 4, 5, 8] {
            let x_slice = &x_all[..m * o_groups * k];
            let x_q8_deq = ds41_cpu_quantize_dequantize_q8_1_f32(x_slice, apply_fp8);
            let cpu_ref =
                ds41_cpu_grouped_wo_a_f32(&x_q8_deq, &w_deq, m, o_groups, k, o_lora, false);

            kernels
                .launch_quantize_x_q8_1(
                    s,
                    Ds41QuantizeXQ81Params {
                        x: d_x.dev_ptr(),
                        q8_scratch: q8_buf.dev_ptr(),
                        q8_scratch_bytes: q8_buf.len(),
                        total_rows: (m * o_groups) as u32,
                        k: k as u32,
                        apply_fp8_fake_quant: apply_fp8,
                    },
                )
                .unwrap();
            kernels
                .launch_gemv_q6_k_q8_1(
                    s,
                    Ds41GemvQ81Params {
                        q8_scratch: q8_buf.dev_ptr(),
                        q8_scratch_bytes: q8_buf.len(),
                        w: d_w.dev_ptr(),
                        y: d_y.dev_ptr(),
                        splitk_scratch: Some(splitk_buf.dev_ptr()),
                        splitk_scratch_bytes: splitk_buf.len(),
                        m: m as u32,
                        o_groups: o_groups as u32,
                        o_lora: o_lora as u32,
                        k: k as u32,
                    },
                )
                .unwrap();
            let mut got = vec![0.0f32; m * total_n];
            d_y.copy_to_slice_sync(0, &mut got).unwrap();

            let rl2 = rel_l2_err(&got, &cpu_ref);
            assert!(
                rl2 < 2.0e-4,
                "gemv_q6_k_q8_1 m={m} g={o_groups} n={o_lora} k={k} fp8={apply_fp8} rl2={rl2}"
            );
            if m == 1 {
                y_m1_tok0 = got;
            } else {
                assert_eq!(
                    &got[..total_n],
                    y_m1_tok0.as_slice(),
                    "gemv_q6_k_q8_1 M=1 vs M={m} token-0 determinism mismatch"
                );
            }
        }
    }
}

#[test]
fn parity_gemv_q8_0_q8_1() {
    use caldera_cuda::{
        Ds41GemvQ81Params, Ds41QuantizeXQ81Params, ds41_cpu_quantize_dequantize_q8_1_f32,
        ds41_dense_splitk_scratch_bytes, ds41_q8_1_scratch_offsets,
    };

    let (shared_rt, kernels) = test_runtime_and_pack();
    let rt_arc = shared_rt.runtime().unwrap();
    let rt = &rt_arc;
    let s = rt.compute_stream;
    let mut rng = SimpleRng::new(0x41B0_0002);

    let cases = [
        (1usize, 128usize, 5120usize),
        (1usize, 1024usize, 544usize),
        (4usize, 64usize, 352usize),
    ];

    let q8_bytes = ds41_q8_1_scratch_offsets(32, 5120).1;
    let splitk_bytes = ds41_dense_splitk_scratch_bytes(8, 2048);
    let q8_buf = GpuBuffer::alloc(rt, q8_bytes).unwrap();
    let splitk_buf = GpuBuffer::alloc(rt, splitk_bytes).unwrap();

    for (o_groups, o_lora, k) in cases {
        let total_n = o_groups * o_lora;
        let row_bytes = (k / 32) * 34;
        let mut w_packed = vec![0u8; total_n * row_bytes];
        let mut w_deq = vec![0.0f32; total_n * k];
        for n in 0..total_n {
            let w_src: Vec<f32> = (0..k).map(|_| rng.next_f32(-0.5, 0.5)).collect();
            let q8 = ds41_cpu_quantize_q8_0_row(&w_src);
            let deq = ds41_cpu_dequantize_q8_0_row(&q8, k);
            w_packed[n * row_bytes..(n + 1) * row_bytes].copy_from_slice(&q8);
            w_deq[n * k..(n + 1) * k].copy_from_slice(&deq);
        }
        let d_w = GpuBuffer::alloc(rt, w_packed.len()).unwrap();
        d_w.copy_from_slice_sync(0, &w_packed).unwrap();

        let max_m = 8usize;
        let x_all: Vec<f32> = (0..max_m * o_groups * k)
            .map(|_| rng.next_f32(-1.1, 1.1))
            .collect();
        let d_x = GpuBuffer::alloc(rt, x_all.len() * 4).unwrap();
        d_x.copy_from_slice_sync(0, &x_all).unwrap();
        let d_y = GpuBuffer::alloc(rt, max_m * total_n * 4).unwrap();

        let mut y_m1_tok0 = Vec::new();

        for &m in &[1usize, 4, 5, 8] {
            let x_slice = &x_all[..m * o_groups * k];
            let x_q8_deq = ds41_cpu_quantize_dequantize_q8_1_f32(x_slice, false);
            let cpu_ref =
                ds41_cpu_grouped_wo_a_f32(&x_q8_deq, &w_deq, m, o_groups, k, o_lora, false);

            kernels
                .launch_quantize_x_q8_1(
                    s,
                    Ds41QuantizeXQ81Params {
                        x: d_x.dev_ptr(),
                        q8_scratch: q8_buf.dev_ptr(),
                        q8_scratch_bytes: q8_buf.len(),
                        total_rows: (m * o_groups) as u32,
                        k: k as u32,
                        apply_fp8_fake_quant: false,
                    },
                )
                .unwrap();
            kernels
                .launch_gemv_q8_0_q8_1(
                    s,
                    Ds41GemvQ81Params {
                        q8_scratch: q8_buf.dev_ptr(),
                        q8_scratch_bytes: q8_buf.len(),
                        w: d_w.dev_ptr(),
                        y: d_y.dev_ptr(),
                        splitk_scratch: Some(splitk_buf.dev_ptr()),
                        splitk_scratch_bytes: splitk_buf.len(),
                        m: m as u32,
                        o_groups: o_groups as u32,
                        o_lora: o_lora as u32,
                        k: k as u32,
                    },
                )
                .unwrap();
            let mut got = vec![0.0f32; m * total_n];
            d_y.copy_to_slice_sync(0, &mut got).unwrap();

            let rl2 = rel_l2_err(&got, &cpu_ref);
            assert!(
                rl2 < 2.0e-4,
                "gemv_q8_0_q8_1 m={m} g={o_groups} n={o_lora} k={k} rl2={rl2}"
            );
            if m == 1 {
                y_m1_tok0 = got;
            } else {
                assert_eq!(
                    &got[..total_n],
                    y_m1_tok0.as_slice(),
                    "gemv_q8_0_q8_1 M=1 vs M={m} token-0 determinism mismatch"
                );
            }
        }
    }
}

#[test]
fn parity_gemv_bf16_f16_splitk() {
    use caldera_cuda::{Ds41GemvFloatSplitKParams, ds41_dense_splitk_scratch_bytes};

    let (shared_rt, kernels) = test_runtime_and_pack();
    let rt_arc = shared_rt.runtime().unwrap();
    let rt = &rt_arc;
    let s = rt.compute_stream;
    let mut rng = SimpleRng::new(0x41B0_0003);

    let splitk_bytes = ds41_dense_splitk_scratch_bytes(8, 2048);
    let splitk_buf = GpuBuffer::alloc(rt, splitk_bytes).unwrap();

    let shapes = [
        (1usize, 24usize, 20480usize),
        (1usize, 384usize, 5120usize),
        (2usize, 19usize, 260usize),
    ];

    for &dt in &[DType::F32, DType::Bf16, DType::F16] {
        for (o_groups, o_lora, k) in shapes {
            let total_n = o_groups * o_lora;
            let mut w_deq = vec![0.0f32; total_n * k];
            let d_w = match dt {
                DType::F32 => {
                    for v in &mut w_deq {
                        *v = rng.next_f32(-0.35, 0.35);
                    }
                    let b = GpuBuffer::alloc(rt, w_deq.len() * 4).unwrap();
                    b.copy_from_slice_sync(0, &w_deq).unwrap();
                    b
                }
                DType::Bf16 => {
                    let mut raw = vec![0u16; total_n * k];
                    for (r, d) in raw.iter_mut().zip(w_deq.iter_mut()) {
                        let bits = ds41_f32_to_bf16(rng.next_f32(-0.35, 0.35));
                        *r = bits;
                        *d = ds41_bf16_to_f32(bits);
                    }
                    let b = GpuBuffer::alloc(rt, raw.len() * 2).unwrap();
                    b.copy_from_slice_sync(0, &raw).unwrap();
                    b
                }
                DType::F16 => {
                    let mut raw = vec![0u16; total_n * k];
                    for (r, d) in raw.iter_mut().zip(w_deq.iter_mut()) {
                        let bits = ds41_f32_to_f16(rng.next_f32(-0.35, 0.35));
                        *r = bits;
                        *d = ds41_f16_to_f32(bits);
                    }
                    let b = GpuBuffer::alloc(rt, raw.len() * 2).unwrap();
                    b.copy_from_slice_sync(0, &raw).unwrap();
                    b
                }
                _ => unreachable!(),
            };

            let max_m = 8usize;
            let x_all: Vec<f32> = (0..max_m * o_groups * k)
                .map(|_| rng.next_f32(-0.9, 0.9))
                .collect();
            let d_x = GpuBuffer::alloc(rt, x_all.len() * 4).unwrap();
            d_x.copy_from_slice_sync(0, &x_all).unwrap();
            let d_y = GpuBuffer::alloc(rt, max_m * total_n * 4).unwrap();

            let mut y_m1_tok0 = Vec::new();
            for &m in &[1usize, 4, 5, 8] {
                let x_slice = &x_all[..m * o_groups * k];
                let cpu_ref =
                    ds41_cpu_grouped_wo_a_f32(x_slice, &w_deq, m, o_groups, k, o_lora, false);
                kernels
                    .launch_gemv_bf16_f16_splitk(
                        s,
                        Ds41GemvFloatSplitKParams {
                            x: d_x.dev_ptr(),
                            w: d_w.dev_ptr(),
                            y: d_y.dev_ptr(),
                            splitk_scratch: Some(splitk_buf.dev_ptr()),
                            splitk_scratch_bytes: splitk_buf.len(),
                            m: m as u32,
                            o_groups: o_groups as u32,
                            o_lora: o_lora as u32,
                            k: k as u32,
                            w_dtype: dt,
                        },
                    )
                    .unwrap();
                let mut got = vec![0.0f32; m * total_n];
                d_y.copy_to_slice_sync(0, &mut got).unwrap();

                let rl2 = rel_l2_err(&got, &cpu_ref);
                assert!(
                    rl2 < 1.0e-5,
                    "gemv_bf16_f16_splitk dt={dt:?} m={m} g={o_groups} n={o_lora} k={k} rl2={rl2}"
                );
                if m == 1 {
                    y_m1_tok0 = got;
                } else {
                    assert_eq!(
                        &got[..total_n],
                        y_m1_tok0.as_slice(),
                        "gemv_bf16_f16_splitk dt={dt:?} M=1 vs M={m} token-0 determinism mismatch"
                    );
                }
            }
        }
    }
}

#[test]
fn parity_gemv_gate_up_clamped_swiglu_q6_k_and_q8_0() {
    use caldera_cuda::{
        Ds41GemvGateUpSwigluQ81Params, Ds41QuantizeXQ81Params,
        ds41_cpu_quantize_dequantize_q8_1_f32, ds41_q8_1_scratch_offsets,
    };

    let (shared_rt, kernels) = test_runtime_and_pack();
    let rt_arc = shared_rt.runtime().unwrap();
    let rt = &rt_arc;
    let s = rt.compute_stream;
    let mut rng = SimpleRng::new(0x41B0_0004);

    let n = 576usize;
    let k = 1024usize;
    let limit = 7.0f32;
    let max_m = 8usize;

    let q8_bytes = ds41_q8_1_scratch_offsets(max_m, k).1;
    let q8_buf = GpuBuffer::alloc(rt, q8_bytes).unwrap();

    let x_all: Vec<f32> = (0..max_m * k).map(|_| rng.next_f32(-1.2, 1.2)).collect();
    let d_x = GpuBuffer::alloc(rt, x_all.len() * 4).unwrap();
    d_x.copy_from_slice_sync(0, &x_all).unwrap();
    let d_out = GpuBuffer::alloc(rt, max_m * n * 4).unwrap();

    let q6_rb = (k / 256) * 210;
    let mut wg_q6 = vec![0u8; n * q6_rb];
    let mut wu_q6 = vec![0u8; n * q6_rb];
    let mut wg_q6_deq = vec![0.0f32; n * k];
    let mut wu_q6_deq = vec![0.0f32; n * k];

    let q8_rb = (k / 32) * 34;
    let mut wg_q8 = vec![0u8; n * q8_rb];
    let mut wu_q8 = vec![0u8; n * q8_rb];
    let mut wg_q8_deq = vec![0.0f32; n * k];
    let mut wu_q8_deq = vec![0.0f32; n * k];

    for row in 0..n {
        let g_src: Vec<f32> = (0..k).map(|_| rng.next_f32(-0.35, 0.35)).collect();
        let u_src: Vec<f32> = (0..k).map(|_| rng.next_f32(-0.35, 0.35)).collect();

        let g6 = ds41_cpu_quantize_q6_k_row(&g_src);
        let u6 = ds41_cpu_quantize_q6_k_row(&u_src);
        wg_q6[row * q6_rb..(row + 1) * q6_rb].copy_from_slice(&g6);
        wu_q6[row * q6_rb..(row + 1) * q6_rb].copy_from_slice(&u6);
        wg_q6_deq[row * k..(row + 1) * k].copy_from_slice(&ds41_cpu_dequantize_q6_k_row(&g6, k));
        wu_q6_deq[row * k..(row + 1) * k].copy_from_slice(&ds41_cpu_dequantize_q6_k_row(&u6, k));

        let g8 = ds41_cpu_quantize_q8_0_row(&g_src);
        let u8s = ds41_cpu_quantize_q8_0_row(&u_src);
        wg_q8[row * q8_rb..(row + 1) * q8_rb].copy_from_slice(&g8);
        wu_q8[row * q8_rb..(row + 1) * q8_rb].copy_from_slice(&u8s);
        wg_q8_deq[row * k..(row + 1) * k].copy_from_slice(&ds41_cpu_dequantize_q8_0_row(&g8, k));
        wu_q8_deq[row * k..(row + 1) * k].copy_from_slice(&ds41_cpu_dequantize_q8_0_row(&u8s, k));
    }

    let d_wg_q6 = GpuBuffer::alloc(rt, wg_q6.len()).unwrap();
    let d_wu_q6 = GpuBuffer::alloc(rt, wu_q6.len()).unwrap();
    d_wg_q6.copy_from_slice_sync(0, &wg_q6).unwrap();
    d_wu_q6.copy_from_slice_sync(0, &wu_q6).unwrap();

    let d_wg_q8 = GpuBuffer::alloc(rt, wg_q8.len()).unwrap();
    let d_wu_q8 = GpuBuffer::alloc(rt, wu_q8.len()).unwrap();
    d_wg_q8.copy_from_slice_sync(0, &wg_q8).unwrap();
    d_wu_q8.copy_from_slice_sync(0, &wu_q8).unwrap();

    for &m in &[1usize, 4, 5, 8] {
        let x_slice = &x_all[..m * k];
        let x_deq = ds41_cpu_quantize_dequantize_q8_1_f32(x_slice, false);
        kernels
            .launch_quantize_x_q8_1(
                s,
                Ds41QuantizeXQ81Params {
                    x: d_x.dev_ptr(),
                    q8_scratch: q8_buf.dev_ptr(),
                    q8_scratch_bytes: q8_buf.len(),
                    total_rows: m as u32,
                    k: k as u32,
                    apply_fp8_fake_quant: false,
                },
            )
            .unwrap();

        let gate_q6 = ds41_cpu_grouped_wo_a_f32(&x_deq, &wg_q6_deq, m, 1, k, n, false);
        let up_q6 = ds41_cpu_grouped_wo_a_f32(&x_deq, &wu_q6_deq, m, 1, k, n, false);
        let ref_q6 = ds41_cpu_clamped_swiglu_f32(&gate_q6, &up_q6, limit);

        kernels
            .launch_gemv_gate_up_clamped_swiglu_q6_k_q8_1(
                s,
                Ds41GemvGateUpSwigluQ81Params {
                    q8_scratch: q8_buf.dev_ptr(),
                    q8_scratch_bytes: q8_buf.len(),
                    w_gate: d_wg_q6.dev_ptr(),
                    w_up: d_wu_q6.dev_ptr(),
                    inter_out: d_out.dev_ptr(),
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    limit,
                },
            )
            .unwrap();
        let mut got_q6 = vec![0.0f32; m * n];
        d_out.copy_to_slice_sync(0, &mut got_q6).unwrap();
        let rl2_q6 = rel_l2_err(&got_q6, &ref_q6);
        assert!(rl2_q6 < 2.0e-4, "fused shexp q6_k m={m} rl2={rl2_q6}");

        let gate_q8 = ds41_cpu_grouped_wo_a_f32(&x_deq, &wg_q8_deq, m, 1, k, n, false);
        let up_q8 = ds41_cpu_grouped_wo_a_f32(&x_deq, &wu_q8_deq, m, 1, k, n, false);
        let ref_q8 = ds41_cpu_clamped_swiglu_f32(&gate_q8, &up_q8, limit);

        kernels
            .launch_gemv_gate_up_clamped_swiglu_q8_0_q8_1(
                s,
                Ds41GemvGateUpSwigluQ81Params {
                    q8_scratch: q8_buf.dev_ptr(),
                    q8_scratch_bytes: q8_buf.len(),
                    w_gate: d_wg_q8.dev_ptr(),
                    w_up: d_wu_q8.dev_ptr(),
                    inter_out: d_out.dev_ptr(),
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    limit,
                },
            )
            .unwrap();
        let mut got_q8 = vec![0.0f32; m * n];
        d_out.copy_to_slice_sync(0, &mut got_q8).unwrap();
        let rl2_q8 = rel_l2_err(&got_q8, &ref_q8);
        assert!(rl2_q8 < 2.0e-4, "fused shexp q8_0 m={m} rl2={rl2_q8}");
    }
}

#[test]
fn parity_graph_safe_kv_compress_hist_and_csa_qpos_pos0() {
    use caldera_cuda::{DS41_CUR_KV_POS0_FROM_QPOS, Ds41KvCompressPool2WithHistParams};

    let (shared_rt, kernels) = test_runtime_and_pack();
    let rt_arc = shared_rt.runtime().unwrap();
    let rt = &rt_arc;
    let s = rt.compute_stream;
    let mut rng = SimpleRng::new(0x41B0_0005);

    let d_head = 512usize;
    let hist_cap = 16usize;
    let mut st_kv = vec![0.0f32; 2 * d_head];
    let mut st_sc = vec![-1.0e30f32; 2 * d_head];
    for v in &mut st_kv {
        *v = rng.next_f32(-0.5, 0.5);
    }
    for v in &mut st_sc {
        *v = rng.next_f32(-1.0, 1.0);
    }
    let d_st_kv = GpuBuffer::alloc(rt, st_kv.len() * 4).unwrap();
    let d_st_sc = GpuBuffer::alloc(rt, st_sc.len() * 4).unwrap();
    d_st_kv.copy_from_slice_sync(0, &st_kv).unwrap();
    d_st_sc.copy_from_slice_sync(0, &st_sc).unwrap();

    let d_hist_kv = GpuBuffer::alloc(rt, hist_cap * d_head * 4).unwrap();
    let d_hist_sc = GpuBuffer::alloc(rt, hist_cap * d_head * 4).unwrap();
    rt.memset_async(d_hist_kv.dev_ptr(), 0, d_hist_kv.len(), s)
        .unwrap();
    rt.memset_async(d_hist_sc.dev_ptr(), 0, d_hist_sc.len(), s)
        .unwrap();

    let pos0 = 29usize;
    let m = 5usize;
    let pos_vec: Vec<i32> = (0..m).map(|t| (pos0 + t) as i32).collect();
    let cur_kv: Vec<f32> = (0..m * d_head).map(|_| rng.next_f32(-0.8, 0.8)).collect();
    let cur_sc: Vec<f32> = (0..m * d_head).map(|_| rng.next_f32(-1.5, 1.5)).collect();

    let d_pos = GpuBuffer::alloc(rt, pos_vec.len() * 4).unwrap();
    let d_ckv = GpuBuffer::alloc(rt, cur_kv.len() * 4).unwrap();
    let d_csc = GpuBuffer::alloc(rt, cur_sc.len() * 4).unwrap();
    let d_lat = GpuBuffer::alloc(rt, cur_kv.len() * 4).unwrap();
    d_pos.copy_from_slice_sync(0, &pos_vec).unwrap();
    d_ckv.copy_from_slice_sync(0, &cur_kv).unwrap();
    d_csc.copy_from_slice_sync(0, &cur_sc).unwrap();

    let cpu_lat =
        ds41_cpu_kv_compress_pool2_f32(&mut st_kv, &mut st_sc, &cur_kv, &cur_sc, m, d_head, pos0);
    kernels
        .launch_kv_compress_pool2_with_hist_f32(
            s,
            Ds41KvCompressPool2WithHistParams {
                st_kv: d_st_kv.dev_ptr(),
                st_sc: d_st_sc.dev_ptr(),
                cur_kv: d_ckv.dev_ptr(),
                cur_sc: d_csc.dev_ptr(),
                latent_out: d_lat.dev_ptr(),
                positions_ptr: Some(d_pos.dev_ptr()),
                hist_kv: Some(d_hist_kv.dev_ptr()),
                hist_sc: Some(d_hist_sc.dev_ptr()),
                num_tokens: m as u32,
                d_head: d_head as u32,
                pos0: 0,
                hist_cap: hist_cap as u32,
            },
        )
        .unwrap();

    let mut got_lat = vec![0.0f32; m * d_head];
    let mut got_st_kv = vec![0.0f32; 2 * d_head];
    let mut got_hist_kv = vec![0.0f32; hist_cap * d_head];
    d_lat.copy_to_slice_sync(0, &mut got_lat).unwrap();
    d_st_kv.copy_to_slice_sync(0, &mut got_st_kv).unwrap();
    d_hist_kv.copy_to_slice_sync(0, &mut got_hist_kv).unwrap();

    assert!(max_abs_diff(&got_lat, &cpu_lat) < 1.0e-5);
    assert!(max_abs_diff(&got_st_kv, &st_kv) < 1.0e-6);
    for t in 0..m {
        let hslot = (pos0 + t) % hist_cap;
        assert_eq!(
            &got_hist_kv[hslot * d_head..(hslot + 1) * d_head],
            &cur_kv[t * d_head..(t + 1) * d_head]
        );
    }

    let n_head = 8usize;
    let raw_cap = 32usize;
    let q_vec: Vec<f32> = (0..m * n_head * d_head)
        .map(|_| rng.next_f32(-0.5, 0.5))
        .collect();
    let mut swa_ring = vec![0u16; raw_cap * d_head];
    let mut swa_pos = vec![-1i32; raw_cap];
    for p in 16..pos0 {
        let slot = p % raw_cap;
        swa_pos[slot] = p as i32;
        for d in 0..d_head {
            swa_ring[slot * d_head + d] = ds41_f32_to_bf16(rng.next_f32(-0.5, 0.5));
        }
    }
    let d_q = GpuBuffer::alloc(rt, q_vec.len() * 4).unwrap();
    let d_ring = GpuBuffer::alloc(rt, swa_ring.len() * 2).unwrap();
    let d_rpos = GpuBuffer::alloc(rt, swa_pos.len() * 4).unwrap();
    let d_out_explicit = GpuBuffer::alloc(rt, q_vec.len() * 4).unwrap();
    let d_out_from_qpos = GpuBuffer::alloc(rt, q_vec.len() * 4).unwrap();
    let d_splitk = GpuBuffer::alloc(rt, ds41_csa_splitk_scratch_bytes(m, n_head, 4)).unwrap();
    d_q.copy_from_slice_sync(0, &q_vec).unwrap();
    d_ring.copy_from_slice_sync(0, &swa_ring).unwrap();
    d_rpos.copy_from_slice_sync(0, &swa_pos).unwrap();

    let mut base_params = Ds41CsaFlashAttnD512MixedParams {
        q: d_q.dev_ptr(),
        q_positions: Some(d_pos.dev_ptr()),
        swa_ring_bf16: Some(d_ring.dev_ptr()),
        swa_ring_pos: Some(d_rpos.dev_ptr()),
        cur_kv_f32: Some(d_ckv.dev_ptr()),
        comp_kv_nvfp4: None,
        block_table: None,
        comp_indices: None,
        comp_mask: None,
        comp_nvis: None,
        attn_sinks: None,
        splitk_scratch: Some(d_splitk.dev_ptr()),
        splitk_scratch_bytes: d_splitk.len(),
        out: d_out_explicit.dev_ptr(),
        q_len: m as u32,
        n_head: n_head as u32,
        raw_cap: raw_cap as u32,
        swa_window: 16,
        page_size: 0,
        comp_cap: 0,
        comp_topk: 0,
        num_splits: 4,
        pos_offset: 0,
        cur_kv_pos0: pos0 as i32,
        scale: 1.0 / 512.0f32.sqrt(),
        apply_inv_rope: false,
        bidir_block: false,
        ratio: 0,
        rope_theta: 10000.0,
        yarn: Ds41YarnConfig::default(),
    };
    kernels
        .launch_csa_flash_attn_d512_mixed(s, base_params)
        .unwrap();

    base_params.out = d_out_from_qpos.dev_ptr();
    base_params.cur_kv_pos0 = DS41_CUR_KV_POS0_FROM_QPOS;
    kernels
        .launch_csa_flash_attn_d512_mixed(s, base_params)
        .unwrap();

    let mut got_a = vec![0.0f32; q_vec.len()];
    let mut got_b = vec![0.0f32; q_vec.len()];
    d_out_explicit.copy_to_slice_sync(0, &mut got_a).unwrap();
    d_out_from_qpos.copy_to_slice_sync(0, &mut got_b).unwrap();
    assert_eq!(got_a, got_b);
}
