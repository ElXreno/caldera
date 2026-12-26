use caldera_cuda::{
    DEEPSEEK_V4_KERNEL_COUNT, DeepSeekV4Kernels, Ds41ClampedSwigluParams,
    Ds41CsaFlashAttnD512Params, Ds41EngramGateAddParams, Ds41Exl3Mul1GemvParams,
    Ds41FakeQuantFp8Pow2Params, Ds41Had128MulParams, Ds41HcMixSinkhornParams,
    Ds41KvCompressPool2Params, Ds41RopeTail64Params, Ds41RouterTopkParams, Ds41YarnConfig,
    GpuBuffer, KernelPackId, SharedDeviceRuntime, VramBrokerConfig, ds41_cpu_clamped_swiglu_f32,
    ds41_cpu_csa_flash_attn_d512_f32, ds41_cpu_engram_gate_add_f32, ds41_cpu_exl3_mul1_gemv,
    ds41_cpu_fake_quant_fp8_pow2_32_f32, ds41_cpu_had128_mul_f16, ds41_cpu_hc_mix_sinkhorn_f32,
    ds41_cpu_kv_compress_pool2_f32, ds41_cpu_rope_tail64_normal_f32,
    ds41_cpu_router_sqrt_softplus_topk_f32, ds41_f16_to_f32, ds41_f32_to_f16,
};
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
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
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
fn exl3_mul1_gemv_k2_4_5_6_8_half_bit_roundtrip_parity() {
    let (shared_rt, kernels) = test_runtime_and_pack();
    let rt = shared_rt.runtime().unwrap();

    for &(k2, num_tokens, k_dim, n_dim) in &[
        (4usize, 1usize, 512usize, 256usize),
        (5usize, 6usize, 512usize, 384usize),
        (6usize, 8usize, 640usize, 256usize),
        (8usize, 5usize, 512usize, 256usize),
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
        println!("ds41_exl3_mul1_gemv k2={k2} T={num_tokens} max_abs={diff:.3e}");
        assert!(
            diff < 1e-3,
            "exl3_mul1_gemv k2={k2} T={num_tokens} max_abs={diff}"
        );
    }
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
    assert!(fq_diff < 1e-5, "fake_quant_fp8_pow2_32 max_abs={fq_diff}");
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
