use caldera_cuda::{
    CuDevicePtr, CudaRuntime, DeepSeekV4Kernels, GdpCommit2dParams, GdpCommitLayerWeights,
    GdpConvPrepParams, GdpScanParams, GpuBuffer, KernelLibrary, KernelPackId, KernelPackRegistry,
    MXFP8_Q8_1_BLOCK_BYTES, MoeGroupHotSmallParams, MoePlanQ81Params, MoeRouterEarlyBf16Params,
    MoeRouterLatentTop10Params, MoeRouterSigmoidTop10Params, MxFp4MoeUpQ81Pair24Params,
    MxFp8DecodeGemvQ81Params, MxFp8DecodeGemvRelu2Q81Params, MxFp8DensePlanesParams,
    MxFp8PairDownQ81Params, MxFp8PairPackParams, MxFp8PrefillGemmParams, MxFp8QuantizePlanesParams,
    MxHeadProxyPackParams, MxVheadParams, MxVheadWithPmaxParams, NvrtcGemmBackend, OwnedCuModule,
    Sm89Kernels, Sm89MoeKernels, ds41_bf16_to_f32, ds41_e2m1_to_f32, ds41_f16_to_f32,
    ds41_f32_to_bf16, ds41_f32_to_f16, ds41_f32_to_fp8_e4m3, ds41_fp8_e4m3_to_f32,
    ds41_ue8m0_to_f32, mx_head_proxy_bytes, mxfp8_planes_bytes, mxfp8_planes_scale_offset,
    mxfp8_q8_1_bytes, verify_sm89_general_compilation,
};
use caldera_hal::DType;
use std::sync::Arc;

struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }

    fn next_f32(&mut self) -> f32 {
        let u = (self.next_u32() >> 8) as f32 / ((1u32 << 24) as f32);
        u * 2.0 - 1.0
    }
}

fn rel_l2(got: &[f32], exp: &[f32]) -> f32 {
    assert_eq!(got.len(), exp.len());
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&g, &e) in got.iter().zip(exp.iter()) {
        let d = (g as f64) - (e as f64);
        num += d * d;
        den += (e as f64) * (e as f64);
    }
    if den == 0.0 {
        num.sqrt() as f32
    } else {
        (num / den).sqrt() as f32
    }
}

fn max_abs_diff(got: &[f32], exp: &[f32]) -> f32 {
    assert_eq!(got.len(), exp.len());
    let mut m = 0.0f32;
    for (&g, &e) in got.iter().zip(exp.iter()) {
        let d = (g - e).abs();
        if d.is_nan() || d > m {
            m = d;
        }
    }
    m
}

fn make_mxfp8_matrix(rows: usize, cols: usize, rng: &mut Lcg, scale: f32) -> (Vec<u8>, Vec<f32>) {
    assert!(cols.is_multiple_of(128));
    let n_chunks = cols / 128;
    let mut raw = vec![0u8; rows * n_chunks * 132];
    let mut deq = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..n_chunks {
            let blk_off = (r * n_chunks + c) * 132;
            for sg in 0..4 {
                let mut vals = [0.0f32; 32];
                let mut amax = 0.0f32;
                for v in &mut vals {
                    let x = rng.next_f32() * scale;
                    *v = x;
                    amax = amax.max(x.abs());
                }
                let exp_u8 = if amax == 0.0 {
                    127u8
                } else {
                    let ratio = (amax / 448.0).max(f32::MIN_POSITIVE);
                    let e = ratio.log2().ceil() as i32 + 127;
                    e.clamp(1, 254) as u8
                };
                let sc = ds41_ue8m0_to_f32(exp_u8);
                raw[blk_off + sg] = exp_u8;
                for i in 0..32 {
                    let q = ds41_f32_to_fp8_e4m3(vals[i] / sc);
                    raw[blk_off + 4 + sg * 32 + i] = q;
                    deq[r * cols + c * 128 + sg * 32 + i] = ds41_fp8_e4m3_to_f32(q) * sc;
                }
            }
        }
    }
    (raw, deq)
}

fn cpu_quantize_q8_1(x: &[f32], rows: usize, cols: usize) -> (Vec<u8>, Vec<f32>) {
    assert!(cols.is_multiple_of(32));
    let nb = cols / 32;
    let mut raw = vec![0u8; rows * nb * MXFP8_Q8_1_BLOCK_BYTES];
    let mut deq = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for b in 0..nb {
            let slice = &x[r * cols + b * 32..r * cols + (b + 1) * 32];
            let mut amax = 0.0f32;
            for &v in slice {
                amax = amax.max(v.abs());
            }
            let mut d = amax / 127.0;
            if d.abs() > 65504.0 {
                d = 65504.0f32.copysign(d);
            }
            let d16 = ds41_f32_to_f16(d);
            let df = ds41_f16_to_f32(d16);
            let mut qsum = 0i32;
            let off = (r * nb + b) * 36;
            for i in 0..32 {
                let qi = if amax > 0.0 && d > 0.0 {
                    (slice[i] / d).round_ties_even().clamp(-127.0, 127.0) as i32
                } else {
                    0
                };
                qsum += qi;
                raw[off + 4 + i] = (qi as i8) as u8;
                deq[r * cols + b * 32 + i] = (qi as f32) * df;
            }
            let mut s = d * (qsum as f32);
            if s.abs() > 65504.0 {
                s = 65504.0f32.copysign(s);
            }
            let s16 = ds41_f32_to_f16(s);
            raw[off..off + 2].copy_from_slice(&d16.to_le_bytes());
            raw[off + 2..off + 4].copy_from_slice(&s16.to_le_bytes());
        }
    }
    (raw, deq)
}

fn relu2_clamped_cpu(z: f32, clamp: f32) -> f32 {
    if z <= 0.0 || clamp <= 0.0 {
        return 0.0;
    }
    let v = (clamp * (z / clamp).tanh()).max(0.0);
    v * v
}

fn make_mxfp4_matrix(rows: usize, cols: usize, rng: &mut Lcg, scale: f32) -> (Vec<u8>, Vec<f32>) {
    assert!(cols.is_multiple_of(32));
    let nb = cols / 32;
    let mut raw = vec![0u8; rows * nb * 17];
    let mut deq = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for b in 0..nb {
            let off = (r * nb + b) * 17;
            let exp_u8 = (124 + (rng.next_u32() % 5) as u8).clamp(1, 254);
            raw[off] = exp_u8;
            let sc = ds41_ue8m0_to_f32(exp_u8) * scale;
            raw[off] = if sc > 0.0 {
                (sc.log2().round() as i32 + 127).clamp(2, 250) as u8
            } else {
                127
            };
            let eff_sc = ds41_ue8m0_to_f32(raw[off]);
            for i in 0..16 {
                let lo = (rng.next_u32() & 0xf) as u8;
                let hi = (rng.next_u32() & 0xf) as u8;
                raw[off + 1 + i] = lo | (hi << 4);
                deq[r * cols + b * 32 + i] = ds41_e2m1_to_f32(lo) * eff_sc;
                deq[r * cols + b * 32 + 16 + i] = ds41_e2m1_to_f32(hi) * eff_sc;
            }
        }
    }
    (raw, deq)
}

#[test]
fn test_stage_f_zero_local_mem_and_sm89_compile() {
    verify_sm89_general_compilation().expect("compute_89 NVRTC compilation failed");

    let Ok(rt) = CudaRuntime::new(0) else {
        return;
    };

    let vhdr_sm89_src = r#"
#include <caldera/ptx_common.cuh>
#include <caldera/pdl.cuh>
extern "C" __global__ void sm89_ptx_helpers_smoke(const u32* src, u32* dst, u32 n, u32 pdl) {
    u64 pol = l2_evict_first_policy();
    u32 pre = (threadIdx.x < n) ? ld_stream_ef_u32(src + threadIdx.x, pol) : 0u;
    pdl_wait(pdl);
    const u32* csrc = pdl_coherent(src);
    u32 v = (threadIdx.x < n) ? (pre ^ ld_nc_l2_256b_u32(csrc + threadIdx.x)) : 0u;
    if (threadIdx.x < n) dst[threadIdx.x] = v;
    if (threadIdx.x == 0u) l2_discard_128(dst);
    pdl_launch_dependents(pdl);
}
"#;
    let m_sm89 = OwnedCuModule::compile_and_load(
        &rt,
        "sm89_ptx_helpers_smoke_mod",
        vhdr_sm89_src,
        &["--gpu-architecture=compute_89"],
        None,
    )
    .unwrap();
    let f_sm89 = m_sm89.get_function("sm89_ptx_helpers_smoke").unwrap();
    assert_eq!(f_sm89.local_size_bytes().unwrap(), 0);

    let lib = KernelLibrary::load(Arc::clone(&rt), None).unwrap();
    let stats = lib.kernel_resource_stats();
    assert!(!stats.is_empty());
    for &(name, regs, local_bytes, shared_bytes) in &stats {
        assert_eq!(
            local_bytes, 0,
            "KernelLibrary kernel {name} has non-zero local memory: {local_bytes}B (regs={regs}, smem={shared_bytes})"
        );
    }

    let required_general = [
        "l2_discard_kernel",
        "mxfp8_quantize_x_q8_1_kernel",
        "mxfp8_pair_layout_pack_kernel",
        "mxfp8_pair_decode_gemv_f32_kernel",
        "moe_router_early_3072_bf16_g2",
        "moe_router_early_general_bf16",
        "moe_router_latent_top10_3072",
        "moe_router_latent_top10_general",
        "moe_plan_q8_1_kernel",
        "mxfp4_moe_up_q8_1_pair24_kernel",
        "gdp_commit_2d_kernel",
    ];
    for req in required_general {
        assert!(
            stats.iter().any(|&(name, _, _, _)| name == req),
            "missing general Stage F kernel {req} in kernel_resource_stats"
        );
    }
    if rt.info.is_sm120() {
        let required_sm120 = [
            "mx8_dense_tma_paired",
            "mx8_dense_cpasync_paired",
            "mxfp8_decode_gemv_q8_1_w8_r16",
            "mxfp8_decode_gemv_q8_1_w16_r16",
            "mxfp8_decode_gemv_q8_1_w16_r8",
            "mxfp8_decode_gemv_q8_1_w32_r16",
            "mxfp8_decode_gemv_q8_1_w32_r8",
            "mxfp8_decode_gemv_q8_1_paired_w8_r16",
            "mxfp8_decode_gemv_q8_1_paired_w16_r16",
            "mxfp8_decode_gemv_q8_1_paired_w32_r16",
            "mxfp8_decode_gemv_q8_1_relu2_q8_1_w8",
            "mxfp8_decode_gemv_q8_1_relu2_q8_1_w16",
            "mxfp8_pair_down_q8_1_kernel",
            "mx_vhead_rescore_exact",
            "mx_vhead_exact_fallback",
            "mx_vhead_argmax_cols",
        ];
        for req in required_sm120 {
            assert!(
                stats.iter().any(|&(name, _, _, _)| name == req),
                "missing SM120 Stage F kernel {req} in kernel_resource_stats"
            );
        }
    }

    for &(name, regs, shared_bytes, local_bytes) in &lib.qwen4_kernel_resource_stats() {
        assert_eq!(
            local_bytes, 0,
            "Qwen4 kernel {name} has non-zero local memory: {local_bytes}B (regs={regs}, smem={shared_bytes})"
        );
    }

    let ds = DeepSeekV4Kernels::load(Arc::clone(&rt), None).unwrap();
    let ds_stats = ds.verify_zero_local_memory().unwrap();
    assert!(!ds_stats.is_empty());

    let sm89 = Sm89Kernels::load_ptx_compute89(Arc::clone(&rt), None).unwrap();
    let sm89_stats = sm89.verify_zero_local_memory().unwrap();
    assert!(!sm89_stats.is_empty());

    let sm89_moe = Sm89MoeKernels::load_ptx_compute89(Arc::clone(&rt), None).unwrap();
    let sm89_moe_stats = sm89_moe.verify_zero_local_memory().unwrap();
    assert!(!sm89_moe_stats.is_empty());

    let gemm = NvrtcGemmBackend::new(Arc::clone(&rt), None).unwrap();
    for &(name, regs, local_bytes, shared_bytes) in &gemm.kernel_resource_stats() {
        assert_eq!(
            local_bytes, 0,
            "NvrtcGemm kernel {name} has non-zero local memory: {local_bytes}B (regs={regs}, smem={shared_bytes})"
        );
    }

    let reg = KernelPackRegistry::new(Arc::clone(&rt), None);
    for pack_id in KernelPackId::ALL {
        let _pack = reg.get_pack(pack_id).unwrap();
    }
    println!(
        "STAGE_F_STATS: kl={} qwen4={} ds41={} sm89={} sm89_moe={} gemm={} all_local_0B=true",
        stats.len(),
        lib.qwen4_kernel_resource_stats().len(),
        ds_stats.len(),
        sm89_stats.len(),
        sm89_moe_stats.len(),
        gemm.kernel_resource_stats().len()
    );
}

#[test]
fn test_stage_f_mxfp8_decode_gemv_q8_1_parity() {
    let Ok(rt) = CudaRuntime::new(0) else {
        return;
    };
    if !rt.info.is_sm120() {
        return;
    }
    let lib = KernelLibrary::load(Arc::clone(&rt), None).unwrap();
    let stream = rt.compute_stream;
    let mut rng = Lcg::new(0x51a6_ef01_1234_5678);

    let shapes = [
        (3072usize, 3072usize),
        (3072usize, 2048usize),
        (3072usize, 12288usize),
        (256usize, 4096usize),
    ];

    for &(n, k) in &shapes {
        let (w_raw, w_f32) = make_mxfp8_matrix(n, k, &mut rng, 0.5);
        let d_w = GpuBuffer::alloc(&rt, w_raw.len()).unwrap();
        d_w.copy_from_slice_async(0, &w_raw, stream).unwrap();

        let d_w_paired = GpuBuffer::alloc(&rt, w_raw.len()).unwrap();
        let d_flag = GpuBuffer::alloc_zeroed(&rt, 4, stream).unwrap();
        if k % 512 == 0 {
            lib.mxfp8_pair_layout_pack(
                stream,
                MxFp8PairPackParams {
                    src: d_w.dev_ptr(),
                    dst: d_w_paired.dev_ptr(),
                    invalid_flag: d_flag.dev_ptr(),
                    n: n as u32,
                    k: k as u32,
                    enable_pdl: true,
                },
            )
            .unwrap();
            let mut flag = [1u32];
            d_flag.copy_to_slice_async(0, &mut flag, stream).unwrap();
            rt.blocking_sync_compute().unwrap();
            assert_eq!(flag[0], 0);
        }

        for &m in &[1usize, 2usize, 4usize, 8usize] {
            let x_f32: Vec<f32> = (0..m * k).map(|_| rng.next_f32() * 1.25).collect();
            let (x_q8_cpu, x_deq) = cpu_quantize_q8_1(&x_f32, m, k);

            let mut ref_fp32 = vec![0.0f32; m * n];
            let mut ref_q8 = vec![0.0f32; m * n];
            for row_m in 0..m {
                let xm = &x_f32[row_m * k..(row_m + 1) * k];
                let xqm = &x_deq[row_m * k..(row_m + 1) * k];
                for col_n in 0..n {
                    let wn = &w_f32[col_n * k..(col_n + 1) * k];
                    let mut s_fp = 0.0f64;
                    let mut s_q8 = 0.0f64;
                    for i in 0..k {
                        s_fp += (xm[i] as f64) * (wn[i] as f64);
                        s_q8 += (xqm[i] as f64) * (wn[i] as f64);
                    }
                    ref_fp32[row_m * n + col_n] = s_fp as f32;
                    ref_q8[row_m * n + col_n] = s_q8 as f32;
                }
            }

            let d_x = GpuBuffer::alloc(&rt, x_f32.len() * 4).unwrap();
            let d_q8 = GpuBuffer::alloc(&rt, mxfp8_q8_1_bytes(m as u32, k as u32)).unwrap();
            let d_y1 = GpuBuffer::alloc_zeroed(&rt, m * n * 4, stream).unwrap();
            let d_y2 = GpuBuffer::alloc_zeroed(&rt, m * n * 4, stream).unwrap();
            d_x.copy_from_slice_async(0, &x_f32, stream).unwrap();

            lib.mxfp8_decode_gemv_q8_1(
                stream,
                MxFp8DecodeGemvQ81Params {
                    x_f32: d_x.dev_ptr(),
                    x_q8_1: 0,
                    q8_scratch: d_q8.dev_ptr(),
                    w: d_w.dev_ptr(),
                    y: d_y1.dev_ptr(),
                    ld_y: n as u64,
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    paired_weights: false,
                    early_pdl_trigger: true,
                    enable_pdl: true,
                },
            )
            .unwrap();

            let mut got_q8 = vec![0u8; x_q8_cpu.len()];
            d_q8.copy_to_slice_async(0, &mut got_q8, stream).unwrap();

            if k % 512 == 0 {
                lib.mxfp8_decode_gemv_q8_1(
                    stream,
                    MxFp8DecodeGemvQ81Params {
                        x_f32: 0,
                        x_q8_1: d_q8.dev_ptr(),
                        q8_scratch: 0,
                        w: d_w_paired.dev_ptr(),
                        y: d_y2.dev_ptr(),
                        ld_y: n as u64,
                        m: m as u32,
                        n: n as u32,
                        k: k as u32,
                        paired_weights: true,
                        early_pdl_trigger: false,
                        enable_pdl: true,
                    },
                )
                .unwrap();
            }

            let mut got1 = vec![0.0f32; m * n];
            let mut got2 = vec![0.0f32; m * n];
            d_y1.copy_to_slice_async(0, &mut got1, stream).unwrap();
            if k % 512 == 0 {
                d_y2.copy_to_slice_async(0, &mut got2, stream).unwrap();
            }
            rt.blocking_sync_compute().unwrap();

            assert_eq!(got_q8, x_q8_cpu, "q8_1 bytes mismatch for m={m} k={k}");

            let err_fp32 = rel_l2(&got1, &ref_fp32);
            let err_q8 = rel_l2(&got1, &ref_q8);
            assert!(
                err_fp32 < 1.5e-2,
                "mxfp8_decode_gemv_q8_1 rel_l2 vs fp32 too high (N={n}, K={k}, m={m}): {err_fp32}"
            );
            assert!(
                err_q8 < 5e-4,
                "mxfp8_decode_gemv_q8_1 rel_l2 vs q8_ref too high (N={n}, K={k}, m={m}): {err_q8}"
            );
            if k % 512 == 0 {
                let pair_diff = max_abs_diff(&got1, &got2);
                assert!(
                    pair_diff < 1e-4,
                    "paired vs unpacked mxfp8_decode_gemv_q8_1 diff (N={n}, K={k}, m={m}): {pair_diff}"
                );
            }
            if m == 8 && n == 3072 && (k == 3072 || k == 12288) {
                println!(
                    "STAGE_F_PARITY mxfp8_decode_gemv_q8_1 N={n} K={k} m={m}: rel_l2_fp32={err_fp32:.6e} rel_l2_q8={err_q8:.6e}"
                );
            }
        }
    }
}

#[test]
fn test_stage_f_fused_relu2_q8_1_and_pair_pack_and_pair_down_sparse() {
    let Ok(rt) = CudaRuntime::new(0) else {
        return;
    };
    let lib = KernelLibrary::load(Arc::clone(&rt), None).unwrap();
    let stream = rt.compute_stream;
    let mut rng = Lcg::new(0x9a17_d00d_cafe_beef);

    {
        let n = 32usize;
        let k = 512usize;
        let (good_raw, _) = make_mxfp8_matrix(n, k, &mut rng, 0.4);
        let d_src = GpuBuffer::alloc(&rt, good_raw.len()).unwrap();
        let d_dst = GpuBuffer::alloc(&rt, good_raw.len()).unwrap();
        let d_flag = GpuBuffer::alloc_zeroed(&rt, 4, stream).unwrap();

        for bad_case in 0..4 {
            let mut cur = good_raw.clone();
            match bad_case {
                1 => cur[4 + 17] = 0x7f,
                2 => cur[132 + 4 + 99] = 0xff,
                3 => cur[264 + 2] = 0xff,
                _ => {}
            }
            d_src.copy_from_slice_async(0, &cur, stream).unwrap();
            lib.mxfp8_pair_layout_pack(
                stream,
                MxFp8PairPackParams {
                    src: d_src.dev_ptr(),
                    dst: d_dst.dev_ptr(),
                    invalid_flag: d_flag.dev_ptr(),
                    n: n as u32,
                    k: k as u32,
                    enable_pdl: true,
                },
            )
            .unwrap();
            let mut flag = [0u32];
            d_flag.copy_to_slice_async(0, &mut flag, stream).unwrap();
            rt.blocking_sync_compute().unwrap();
            if bad_case == 0 {
                assert_eq!(flag[0], 0, "valid MXFP8 flagged as invalid");
            } else {
                assert_eq!(flag[0], 1, "non-finite case {bad_case} was not flagged");
            }
        }
    }

    if !rt.info.is_sm120() {
        return;
    }

    let clamp = 16.0f32;
    let h_in = 3072usize;
    let n_out = 3072usize;
    for &k_mid in &[2048usize, 12288usize] {
        let (mut w_up_raw, mut w_up_f32) = make_mxfp8_matrix(k_mid, h_in, &mut rng, 0.35);
        for r in 0..k_mid {
            let keep_active = (r % 7) == 0;
            if !keep_active {
                let n_chunks = h_in / 128;
                for c in 0..n_chunks {
                    let blk_off = (r * n_chunks + c) * 132;
                    for sg in 0..4 {
                        w_up_raw[blk_off + sg] = 112;
                        let sc = ds41_ue8m0_to_f32(112);
                        for i in 0..32 {
                            let q = ds41_f32_to_fp8_e4m3(-2.0);
                            w_up_raw[blk_off + 4 + sg * 32 + i] = q;
                            w_up_f32[r * h_in + c * 128 + sg * 32 + i] =
                                ds41_fp8_e4m3_to_f32(q) * sc;
                        }
                    }
                }
            }
        }
        let (w_down_raw, w_down_f32) = make_mxfp8_matrix(n_out, k_mid, &mut rng, 0.35);

        let d_w_up = GpuBuffer::alloc(&rt, w_up_raw.len()).unwrap();
        let d_w_down = GpuBuffer::alloc(&rt, w_down_raw.len()).unwrap();
        let d_w_down_paired = GpuBuffer::alloc(&rt, w_down_raw.len()).unwrap();
        let d_flag = GpuBuffer::alloc_zeroed(&rt, 4, stream).unwrap();
        d_w_up.copy_from_slice_async(0, &w_up_raw, stream).unwrap();
        d_w_down
            .copy_from_slice_async(0, &w_down_raw, stream)
            .unwrap();

        lib.mxfp8_pair_layout_pack(
            stream,
            MxFp8PairPackParams {
                src: d_w_down.dev_ptr(),
                dst: d_w_down_paired.dev_ptr(),
                invalid_flag: d_flag.dev_ptr(),
                n: n_out as u32,
                k: k_mid as u32,
                enable_pdl: true,
            },
        )
        .unwrap();

        for &m in &[1usize, 2usize, 4usize, 8usize] {
            let mut x_f32 = vec![0.0f32; m * h_in];
            for v in &mut x_f32 {
                *v = (rng.next_f32() + 0.85) * 0.6;
            }
            let (_, x_deq) = cpu_quantize_q8_1(&x_f32, m, h_in);

            let mut mid_ref = vec![0.0f32; m * k_mid];
            let mut zero_count = 0usize;
            for rm in 0..m {
                let xm = &x_deq[rm * h_in..(rm + 1) * h_in];
                for rk in 0..k_mid {
                    let wk = &w_up_f32[rk * h_in..(rk + 1) * h_in];
                    let mut s = 0.0f64;
                    for i in 0..h_in {
                        s += (xm[i] as f64) * (wk[i] as f64);
                    }
                    let act = relu2_clamped_cpu(s as f32, clamp);
                    if act == 0.0 {
                        zero_count += 1;
                    }
                    mid_ref[rm * k_mid + rk] = act;
                }
            }
            let zero_frac = (zero_count as f32) / ((m * k_mid) as f32);
            assert!(
                zero_frac > 0.80,
                "expected ~85% zeros in ReLU^2 test, got {zero_frac}"
            );

            let mut out_fp32_ref = vec![0.0f32; m * n_out];
            for rm in 0..m {
                let mm = &mid_ref[rm * k_mid..(rm + 1) * k_mid];
                for rn in 0..n_out {
                    let wn = &w_down_f32[rn * k_mid..(rn + 1) * k_mid];
                    let mut s = 0.0f64;
                    for i in 0..k_mid {
                        s += (mm[i] as f64) * (wn[i] as f64);
                    }
                    out_fp32_ref[rm * n_out + rn] = s as f32;
                }
            }

            let d_x = GpuBuffer::alloc(&rt, x_f32.len() * 4).unwrap();
            let d_xq8 = GpuBuffer::alloc(&rt, mxfp8_q8_1_bytes(m as u32, h_in as u32)).unwrap();
            let d_mid_q8 = GpuBuffer::alloc(&rt, mxfp8_q8_1_bytes(m as u32, k_mid as u32)).unwrap();
            let d_mid_f32 = GpuBuffer::alloc_zeroed(&rt, m * k_mid * 4, stream).unwrap();
            let d_y_dense = GpuBuffer::alloc_zeroed(&rt, m * n_out * 4, stream).unwrap();
            let d_y_sparse = GpuBuffer::alloc_zeroed(&rt, m * n_out * 4, stream).unwrap();
            d_x.copy_from_slice_async(0, &x_f32, stream).unwrap();

            lib.mxfp8_decode_gemv_q8_1_relu2_q8_1(
                stream,
                MxFp8DecodeGemvRelu2Q81Params {
                    x_f32: d_x.dev_ptr(),
                    x_q8_1: 0,
                    q8_scratch: d_xq8.dev_ptr(),
                    w: d_w_up.dev_ptr(),
                    out_q8_1: d_mid_q8.dev_ptr(),
                    out_f32: if m == 2 { d_mid_f32.dev_ptr() } else { 0 },
                    m: m as u32,
                    n: k_mid as u32,
                    k: h_in as u32,
                    clamp,
                    enable_pdl: true,
                },
            )
            .unwrap();

            lib.mxfp8_decode_gemv_q8_1(
                stream,
                MxFp8DecodeGemvQ81Params {
                    x_f32: 0,
                    x_q8_1: d_mid_q8.dev_ptr(),
                    q8_scratch: 0,
                    w: d_w_down.dev_ptr(),
                    y: d_y_dense.dev_ptr(),
                    ld_y: n_out as u64,
                    m: m as u32,
                    n: n_out as u32,
                    k: k_mid as u32,
                    paired_weights: false,
                    early_pdl_trigger: false,
                    enable_pdl: true,
                },
            )
            .unwrap();

            lib.mxfp8_pair_down_q8_1(
                stream,
                MxFp8PairDownQ81Params {
                    w_paired: d_w_down_paired.dev_ptr(),
                    x_q8_1: d_mid_q8.dev_ptr(),
                    y: d_y_sparse.dev_ptr(),
                    ld_y: n_out as u64,
                    m: m as u32,
                    n: n_out as u32,
                    k: k_mid as u32,
                    discard_x_q8: m == 8,
                    enable_pdl: true,
                },
            )
            .unwrap();

            let mut got_dense = vec![0.0f32; m * n_out];
            let mut got_sparse = vec![0.0f32; m * n_out];
            d_y_dense
                .copy_to_slice_async(0, &mut got_dense, stream)
                .unwrap();
            d_y_sparse
                .copy_to_slice_async(0, &mut got_sparse, stream)
                .unwrap();
            if m == 2 {
                let mut got_mid_f32 = vec![0.0f32; m * k_mid];
                d_mid_f32
                    .copy_to_slice_async(0, &mut got_mid_f32, stream)
                    .unwrap();
                rt.blocking_sync_compute().unwrap();
                assert!(
                    rel_l2(&got_mid_f32, &mid_ref) < 2e-3,
                    "out_f32 mismatch in fused relu2_q8_1"
                );
            } else {
                rt.blocking_sync_compute().unwrap();
            }

            let sparse_vs_dense = max_abs_diff(&got_sparse, &got_dense);
            let sparse_vs_fp32 = rel_l2(&got_sparse, &out_fp32_ref);
            assert!(
                sparse_vs_dense < 1e-5,
                "mxfp8_pair_down_q8_1 vs dense q8_1 max_abs={sparse_vs_dense} (K={k_mid}, m={m})"
            );
            assert!(
                sparse_vs_fp32 < 1.5e-2,
                "mxfp8_pair_down_q8_1 vs fp32 rel_l2={sparse_vs_fp32} (K={k_mid}, m={m})"
            );
            if m == 4 || m == 8 {
                println!(
                    "STAGE_F_PARITY pair_down K={k_mid} m={m} zero_frac={zero_frac:.3}: max_abs_vs_dense={sparse_vs_dense:.6e} rel_l2_vs_fp32={sparse_vs_fp32:.6e}"
                );
            }
        }
    }
}

#[test]
fn test_stage_f_mx8_dense_tma_paired_and_f32_fallback() {
    let Ok(rt) = CudaRuntime::new(0) else {
        return;
    };
    let lib = KernelLibrary::load(Arc::clone(&rt), None).unwrap();
    let stream = rt.compute_stream;
    let mut rng = Lcg::new(0x1357_9bdf_2468_ace0);

    for &(m, n, k) in &[
        (64usize, 3072usize, 2048usize),
        (211usize, 512usize, 1024usize),
    ] {
        let (w_raw, w_f32) = make_mxfp8_matrix(n, k, &mut rng, 0.45);
        let x_f32: Vec<f32> = (0..m * k).map(|_| rng.next_f32() * 0.9).collect();

        let d_w = GpuBuffer::alloc(&rt, w_raw.len()).unwrap();
        let d_w_paired = GpuBuffer::alloc(&rt, w_raw.len()).unwrap();
        let d_flag = GpuBuffer::alloc_zeroed(&rt, 4, stream).unwrap();
        let d_x = GpuBuffer::alloc(&rt, x_f32.len() * 4).unwrap();
        d_w.copy_from_slice_async(0, &w_raw, stream).unwrap();
        d_x.copy_from_slice_async(0, &x_f32, stream).unwrap();

        lib.mxfp8_pair_layout_pack(
            stream,
            MxFp8PairPackParams {
                src: d_w.dev_ptr(),
                dst: d_w_paired.dev_ptr(),
                invalid_flag: d_flag.dev_ptr(),
                n: n as u32,
                k: k as u32,
                enable_pdl: true,
            },
        )
        .unwrap();

        if m <= 64 {
            let mut ref_fp32 = vec![0.0f32; m * n];
            for rm in 0..m {
                for rn in 0..n {
                    let mut s = 0.0f64;
                    for i in 0..k {
                        s += (x_f32[rm * k + i] as f64) * (w_f32[rn * k + i] as f64);
                    }
                    ref_fp32[rm * n + rn] = s as f32;
                }
            }
            let d_y_fb = GpuBuffer::alloc_zeroed(&rt, m * n * 4, stream).unwrap();
            lib.mxfp8_pair_decode_gemv_f32(
                stream,
                d_x.dev_ptr(),
                d_w_paired.dev_ptr(),
                d_y_fb.dev_ptr(),
                n as u64,
                m as u32,
                n as u32,
                k as u32,
                true,
            )
            .unwrap();
            let mut got_fb = vec![0.0f32; m * n];
            d_y_fb.copy_to_slice_async(0, &mut got_fb, stream).unwrap();
            rt.blocking_sync_compute().unwrap();
            assert!(
                max_abs_diff(&got_fb, &ref_fp32) < 1e-3,
                "mxfp8_pair_decode_gemv_f32 mismatch"
            );
        }

        if !rt.info.is_sm120() {
            continue;
        }

        let scratch_bytes = mxfp8_planes_bytes(m as u32, k as u32) + 1024;
        let d_scratch = GpuBuffer::alloc(&rt, scratch_bytes).unwrap();
        let d_y_std = GpuBuffer::alloc_zeroed(&rt, m * n * 4, stream).unwrap();
        let d_y_pair = GpuBuffer::alloc_zeroed(&rt, m * n * 4, stream).unwrap();
        let d_y_cpasync = GpuBuffer::alloc_zeroed(&rt, m * n * 4, stream).unwrap();

        lib.mxfp8_prefill_gemm_native(
            stream,
            MxFp8PrefillGemmParams {
                x: d_x.dev_ptr(),
                x_dtype: DType::F32,
                w: d_w.dev_ptr(),
                y: d_y_std.dev_ptr(),
                y_dtype: DType::F32,
                scratch: d_scratch.dev_ptr(),
                scratch_bytes,
                m: m as u32,
                n: n as u32,
                k: k as u32,
                tile_n: 0,
                enable_pdl: true,
            },
        )
        .unwrap();

        lib.mxfp8_prefill_gemm_native_paired(
            stream,
            MxFp8PrefillGemmParams {
                x: d_x.dev_ptr(),
                x_dtype: DType::F32,
                w: d_w_paired.dev_ptr(),
                y: d_y_pair.dev_ptr(),
                y_dtype: DType::F32,
                scratch: d_scratch.dev_ptr(),
                scratch_bytes,
                m: m as u32,
                n: n as u32,
                k: k as u32,
                tile_n: 0,
                enable_pdl: true,
            },
        )
        .unwrap();

        let sc_off = mxfp8_planes_scale_offset(m as u32, k as u32);
        let d_unaligned_w = GpuBuffer::alloc(&rt, w_raw.len() + 16).unwrap();
        rt.copy_dtod_async(
            d_unaligned_w.dev_ptr() + 4,
            d_w_paired.dev_ptr(),
            w_raw.len(),
            stream,
        )
        .unwrap();
        lib.mxfp8_quantize_planes(
            stream,
            MxFp8QuantizePlanesParams {
                x: d_x.dev_ptr(),
                row_ids: 0,
                x_dtype: DType::F32,
                out_codes: d_scratch.dev_ptr(),
                out_scales: d_scratch.dev_ptr() + sc_off as u64,
                rows: m as u32,
                cols: k as u32,
                enable_pdl: true,
            },
        )
        .unwrap();
        lib.mxfp8_dense_planes_paired(
            stream,
            MxFp8DensePlanesParams {
                a_codes: d_scratch.dev_ptr(),
                a_scales: d_scratch.dev_ptr() + sc_off as u64,
                w: d_unaligned_w.dev_ptr() + 4,
                y: d_y_cpasync.dev_ptr(),
                y_dtype: DType::F32,
                ld_y: n as u64,
                m: m as u32,
                n: n as u32,
                k: k as u32,
                enable_pdl: true,
            },
        )
        .unwrap();

        let mut got_std = vec![0.0f32; m * n];
        let mut got_pair = vec![0.0f32; m * n];
        let mut got_cp = vec![0.0f32; m * n];
        d_y_std
            .copy_to_slice_async(0, &mut got_std, stream)
            .unwrap();
        d_y_pair
            .copy_to_slice_async(0, &mut got_pair, stream)
            .unwrap();
        d_y_cpasync
            .copy_to_slice_async(0, &mut got_cp, stream)
            .unwrap();
        rt.blocking_sync_compute().unwrap();

        let diff_tma = max_abs_diff(&got_pair, &got_std);
        let diff_cp = max_abs_diff(&got_cp, &got_std);
        assert!(
            diff_tma < 1e-4,
            "mx8_dense_tma_paired vs mx8_dense_tma max_abs={diff_tma} (M={m}, N={n}, K={k})"
        );
        assert!(
            diff_cp < 1e-4,
            "mx8_dense_cpasync_paired vs mx8_dense_tma max_abs={diff_cp} (M={m}, N={n}, K={k})"
        );
        println!(
            "STAGE_F_PARITY mx8_dense_paired M={m} N={n} K={k}: tma_max_abs={diff_tma:.6e} cpasync_max_abs={diff_cp:.6e}"
        );
    }
}

#[test]
fn test_stage_f_mx_vhead_tc_rescore_and_out_pmax() {
    let Ok(rt) = CudaRuntime::new(0) else {
        return;
    };
    if !rt.info.is_sm120() {
        return;
    }
    let lib = KernelLibrary::load(Arc::clone(&rt), None).unwrap();
    let stream = rt.compute_stream;
    let mut rng = Lcg::new(0x4242_8888_aaaa_5555);

    let vocab = 16384usize;
    let k = 3072usize;
    let (w_raw, w_f32) = make_mxfp8_matrix(vocab, k, &mut rng, 0.08);
    let proxy_bytes = mx_head_proxy_bytes(vocab as u32, k as u32);
    let scratch_bytes = KernelLibrary::mx_vhead_scratch_bytes(8, k as u32);

    let d_w = GpuBuffer::alloc(&rt, w_raw.len()).unwrap();
    let d_proxy = GpuBuffer::alloc(&rt, proxy_bytes).unwrap();
    let d_scratch = GpuBuffer::alloc(&rt, scratch_bytes).unwrap();
    let d_x = GpuBuffer::alloc(&rt, 8 * k * 4).unwrap();
    let d_y = GpuBuffer::alloc_zeroed(&rt, 8 * vocab * 4, stream).unwrap();
    let d_ids = GpuBuffer::alloc_zeroed(&rt, 8 * 4, stream).unwrap();
    let d_pmax = GpuBuffer::alloc_zeroed(&rt, 8 * 4, stream).unwrap();
    d_w.copy_from_slice_async(0, &w_raw, stream).unwrap();

    lib.mx_head_proxy_pack(
        stream,
        MxHeadProxyPackParams {
            head_mxfp8: d_w.dev_ptr(),
            proxy_buf: d_proxy.dev_ptr(),
            vocab: vocab as u32,
            k: k as u32,
            enable_pdl: true,
        },
    )
    .unwrap();

    for &m in &[1usize, 4usize, 8usize] {
        let mut xm = vec![0.0f32; m * k];
        for c in 0..m {
            match c % 3 {
                0 => {
                    let target = (c * 2027 + 313) % vocab;
                    for i in 0..k {
                        xm[c * k + i] = rng.next_f32() * 0.25 + 1.15 * w_f32[target * k + i];
                    }
                }
                1 => {
                    let target = (c * 4099 + 71) % vocab;
                    for i in 0..k {
                        xm[c * k + i] = rng.next_f32() * 0.35 + 0.55 * w_f32[target * k + i];
                    }
                }
                _ => {
                    for i in 0..k {
                        xm[c * k + i] = rng.next_f32() * 0.18;
                    }
                }
            }
        }
        let (_, x_deq) = cpu_quantize_q8_1(&xm, m, k);

        let mut ref_ids = vec![0u32; m];
        let mut ref_top_q8 = vec![0.0f32; m];
        let mut ref_pmax = vec![0.0f32; m];
        for c in 0..m {
            let xq = &x_deq[c * k..(c + 1) * k];
            let mut logits = vec![0.0f32; vocab];
            let mut best_v = f32::NEG_INFINITY;
            let mut best_i = 0u32;
            for r in 0..vocab {
                let wr = &w_f32[r * k..(r + 1) * k];
                let mut dot = 0.0f64;
                for i in 0..k {
                    dot += (wr[i] as f64) * (xq[i] as f64);
                }
                let v = dot as f32;
                logits[r] = v;
                if v > best_v {
                    best_v = v;
                    best_i = r as u32;
                }
            }
            let mut denom = 0.0f64;
            for &v in &logits {
                denom += ((v as f64) - (best_v as f64)).exp();
            }
            ref_ids[c] = best_i;
            ref_top_q8[c] = best_v;
            ref_pmax[c] = (1.0 / denom) as f32;
        }

        d_x.copy_from_slice_async(0, &xm, stream).unwrap();
        lib.mx_vhead_with_pmax(
            stream,
            MxVheadWithPmaxParams {
                w_mxfp8: d_w.dev_ptr(),
                proxy_buf: d_proxy.dev_ptr(),
                x: d_x.dev_ptr(),
                y: d_y.dev_ptr(),
                ld_y: vocab as u64,
                scratch: d_scratch.dev_ptr(),
                scratch_bytes,
                out_token_ids: d_ids.dev_ptr(),
                out_pmax: d_pmax.dev_ptr(),
                m: m as u32,
                vocab: vocab as u32,
                k: k as u32,
                enable_pdl: true,
            },
        )
        .unwrap();

        let mut got_ids = vec![0u32; m];
        let mut got_pmax = vec![0.0f32; m];
        let mut got_y = vec![0.0f32; m * vocab];
        d_ids.copy_to_slice_async(0, &mut got_ids, stream).unwrap();
        d_pmax
            .copy_to_slice_async(0, &mut got_pmax, stream)
            .unwrap();
        d_y.copy_to_slice_async(0, &mut got_y, stream).unwrap();
        rt.blocking_sync_compute().unwrap();

        for c in 0..m {
            assert_eq!(
                got_ids[c], ref_ids[c],
                "mx_vhead_with_pmax top1 mismatch m={m} col={c}: got={} ref={}",
                got_ids[c], ref_ids[c]
            );
            let got_top = got_y[c * vocab + (ref_ids[c] as usize)];
            assert!(
                (got_top - ref_top_q8[c]).abs() < 2e-3,
                "mx_vhead_with_pmax top1 logit mismatch m={m} col={c}: got={got_top} ref={}",
                ref_top_q8[c]
            );
            let pmax_err = (got_pmax[c] - ref_pmax[c]).abs();
            assert!(
                pmax_err < 1e-4,
                "mx_vhead_with_pmax pmax error >= 1e-4 (m={m} col={c}): got={} ref={} err={pmax_err}",
                got_pmax[c],
                ref_pmax[c]
            );
        }

        let d_ids_legacy = GpuBuffer::alloc_zeroed(&rt, m * 4, stream).unwrap();
        lib.mx_vhead(
            stream,
            MxVheadParams {
                w_mxfp8: d_w.dev_ptr(),
                proxy_buf: d_proxy.dev_ptr(),
                x: d_x.dev_ptr(),
                y: d_y.dev_ptr(),
                ld_y: vocab as u64,
                scratch: d_scratch.dev_ptr(),
                scratch_bytes,
                out_token_ids: d_ids_legacy.dev_ptr(),
                m: m as u32,
                vocab: vocab as u32,
                k: k as u32,
                enable_pdl: true,
            },
        )
        .unwrap();
        let mut got_legacy = vec![0u32; m];
        d_ids_legacy
            .copy_to_slice_async(0, &mut got_legacy, stream)
            .unwrap();
        rt.blocking_sync_compute().unwrap();
        assert_eq!(got_legacy, ref_ids);
        let max_pmax_err = got_pmax
            .iter()
            .zip(ref_pmax.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("STAGE_F_PARITY mx_vhead_with_pmax m={m}: max_pmax_err={max_pmax_err:.6e}");
    }
}

#[test]
fn test_stage_f_moe_router_early_and_latent_top10_and_pair24() {
    let Ok(rt) = CudaRuntime::new(0) else {
        return;
    };
    let lib = KernelLibrary::load(Arc::clone(&rt), None).unwrap();
    let stream = rt.compute_stream;
    let mut rng = Lcg::new(0x7777_3333_cccc_9999);

    let h = 3072usize;
    let n_exp = 512usize;
    let lat = 768usize;
    let top_k = 10usize;
    let routed_scale = 2.5f32;

    let w_gate_bf16: Vec<u16> = (0..n_exp * h)
        .map(|_| ds41_f32_to_bf16(rng.next_f32() * 0.08))
        .collect();
    let w_lat_bf16: Vec<u16> = (0..lat * h)
        .map(|_| ds41_f32_to_bf16(rng.next_f32() * 0.08))
        .collect();
    let bias: Vec<f32> = (0..n_exp).map(|_| rng.next_f32() * 0.05).collect();

    let d_w_gate = GpuBuffer::alloc(&rt, w_gate_bf16.len() * 2).unwrap();
    let d_w_lat = GpuBuffer::alloc(&rt, w_lat_bf16.len() * 2).unwrap();
    let d_bias = GpuBuffer::alloc(&rt, bias.len() * 4).unwrap();
    d_w_gate
        .copy_from_slice_async(0, &w_gate_bf16, stream)
        .unwrap();
    d_w_lat
        .copy_from_slice_async(0, &w_lat_bf16, stream)
        .unwrap();
    d_bias.copy_from_slice_async(0, &bias, stream).unwrap();

    for &m in &[1usize, 2usize, 4usize, 8usize] {
        let x_f32: Vec<f32> = (0..m * h).map(|_| rng.next_f32() * 1.1).collect();

        let mut ref_logits = vec![0.0f32; m * n_exp];
        let mut ref_lat = vec![0.0f32; m * lat];
        for tok in 0..m {
            let xt = &x_f32[tok * h..(tok + 1) * h];
            for e in 0..n_exp {
                let wg = &w_gate_bf16[e * h..(e + 1) * h];
                let mut s = 0.0f64;
                for i in 0..h {
                    s += (ds41_bf16_to_f32(wg[i]) as f64) * (xt[i] as f64);
                }
                ref_logits[tok * n_exp + e] = s as f32;
            }
            for l in 0..lat {
                let wl = &w_lat_bf16[l * h..(l + 1) * h];
                let mut s = 0.0f64;
                for i in 0..h {
                    s += (ds41_bf16_to_f32(wl[i]) as f64) * (xt[i] as f64);
                }
                ref_lat[tok * lat + l] = s as f32;
            }
        }

        let d_x = GpuBuffer::alloc(&rt, x_f32.len() * 4).unwrap();
        let d_logits = GpuBuffer::alloc_zeroed(&rt, m * n_exp * 4, stream).unwrap();
        let d_ids_fused = GpuBuffer::alloc_zeroed(&rt, m * top_k * 4, stream).unwrap();
        let d_w_fused = GpuBuffer::alloc_zeroed(&rt, m * top_k * 4, stream).unwrap();
        let d_lat_fused = GpuBuffer::alloc_zeroed(&rt, m * lat * 4, stream).unwrap();
        let d_ids_ref = GpuBuffer::alloc_zeroed(&rt, m * top_k * 4, stream).unwrap();
        let d_w_ref = GpuBuffer::alloc_zeroed(&rt, m * top_k * 4, stream).unwrap();
        d_x.copy_from_slice_async(0, &x_f32, stream).unwrap();

        lib.moe_router_early_bf16(
            stream,
            MoeRouterEarlyBf16Params {
                x: d_x.dev_ptr(),
                w_bf16: d_w_gate.dev_ptr(),
                logits: d_logits.dev_ptr(),
                m: m as u32,
                num_experts: n_exp as u32,
                hidden_size: h as u32,
                enable_pdl: true,
            },
        )
        .unwrap();

        lib.moe_router_latent_top10(
            stream,
            MoeRouterLatentTop10Params {
                logits: d_logits.dev_ptr(),
                bias: d_bias.dev_ptr(),
                x: d_x.dev_ptr(),
                w_lat_bf16: d_w_lat.dev_ptr(),
                out_ids: d_ids_fused.dev_ptr(),
                out_weights: d_w_fused.dev_ptr(),
                out_lat: d_lat_fused.dev_ptr(),
                m: m as u32,
                num_experts: n_exp as u32,
                top_k: top_k as u32,
                hidden_size: h as u32,
                latent_dim: lat as u32,
                routed_scale,
                enable_pdl: true,
            },
        )
        .unwrap();

        lib.moe_router_sigmoid_top10(
            stream,
            MoeRouterSigmoidTop10Params {
                logits: d_logits.dev_ptr(),
                bias: d_bias.dev_ptr(),
                out_ids: d_ids_ref.dev_ptr(),
                out_weights: d_w_ref.dev_ptr(),
                num_tokens: m as u32,
                num_experts: n_exp as u32,
                top_k: top_k as u32,
                routed_scale,
                enable_pdl: true,
            },
        )
        .unwrap();

        let mut got_logits = vec![0.0f32; m * n_exp];
        let mut got_ids = vec![0u32; m * top_k];
        let mut exp_ids = vec![0u32; m * top_k];
        let mut got_w = vec![0.0f32; m * top_k];
        let mut exp_w = vec![0.0f32; m * top_k];
        let mut got_lat = vec![0.0f32; m * lat];
        d_logits
            .copy_to_slice_async(0, &mut got_logits, stream)
            .unwrap();
        d_ids_fused
            .copy_to_slice_async(0, &mut got_ids, stream)
            .unwrap();
        d_ids_ref
            .copy_to_slice_async(0, &mut exp_ids, stream)
            .unwrap();
        d_w_fused
            .copy_to_slice_async(0, &mut got_w, stream)
            .unwrap();
        d_w_ref.copy_to_slice_async(0, &mut exp_w, stream).unwrap();
        d_lat_fused
            .copy_to_slice_async(0, &mut got_lat, stream)
            .unwrap();
        rt.blocking_sync_compute().unwrap();

        assert!(
            max_abs_diff(&got_logits, &ref_logits) < 1e-3,
            "moe_router_early_bf16 logits diff m={m}"
        );
        assert_eq!(
            got_ids, exp_ids,
            "moe_router_latent_top10 ids mismatch m={m}"
        );
        assert!(
            max_abs_diff(&got_w, &exp_w) < 1e-6,
            "moe_router_latent_top10 weights mismatch m={m}"
        );
        assert!(
            max_abs_diff(&got_lat, &ref_lat) < 1e-3 && rel_l2(&got_lat, &ref_lat) < 1e-5,
            "moe_router_latent_top10 latent projection mismatch m={m}"
        );
        if m == 8 {
            println!(
                "STAGE_F_PARITY moe_router m={m}: logits_max_abs={:.6e} weights_max_abs={:.6e} lat_rel_l2={:.6e}",
                max_abs_diff(&got_logits, &ref_logits),
                max_abs_diff(&got_w, &exp_w),
                rel_l2(&got_lat, &ref_lat)
            );
        }
    }

    let n_ff = 2048usize;
    let n_hot = 6usize;
    let blob_off = 128usize;
    let mut dev_experts = Vec::with_capacity(n_hot);
    let mut host_experts_f32 = Vec::with_capacity(n_hot);
    let mut exp_table = vec![0u64; n_exp];
    for e_idx in 0..n_hot {
        let (raw_w, deq_w) = make_mxfp4_matrix(n_ff, lat, &mut rng, 0.2);
        let mut blob = vec![0u8; blob_off + raw_w.len()];
        blob[blob_off..].copy_from_slice(&raw_w);
        let d_blob = GpuBuffer::alloc(&rt, blob.len()).unwrap();
        d_blob.copy_from_slice_async(0, &blob, stream).unwrap();
        let eid = e_idx * 17 + 3;
        exp_table[eid] = d_blob.dev_ptr();
        dev_experts.push((eid as u32, d_blob));
        host_experts_f32.push((eid as u32, deq_w));
    }
    let d_exp_table = GpuBuffer::alloc(&rt, exp_table.len() * 8).unwrap();
    d_exp_table
        .copy_from_slice_async(0, &exp_table, stream)
        .unwrap();

    for &batch in &[1usize, 2usize, 4usize, 8usize] {
        let total_tasks = batch * top_k;
        let max_groups = total_tasks;
        let lat_f32: Vec<f32> = (0..batch * lat).map(|_| rng.next_f32() * 0.9).collect();
        let mut expert_ids = vec![0u32; total_tasks];
        for t in 0..total_tasks {
            if t % 4 == 3 {
                expert_ids[t] = 500;
            } else {
                expert_ids[t] = dev_experts[t % n_hot].0;
            }
        }

        let d_lat = GpuBuffer::alloc(&rt, lat_f32.len() * 4).unwrap();
        let d_lat_q8 = GpuBuffer::alloc(&rt, mxfp8_q8_1_bytes(batch as u32, lat as u32)).unwrap();
        let d_eids = GpuBuffer::alloc(&rt, total_tasks * 4).unwrap();
        let d_geids = GpuBuffer::alloc_zeroed(&rt, max_groups * 4, stream).unwrap();
        let d_goffs = GpuBuffer::alloc_zeroed(&rt, (max_groups + 1) * 4, stream).unwrap();
        let d_stids = GpuBuffer::alloc_zeroed(&rt, total_tasks * 4, stream).unwrap();
        let d_geids_ref = GpuBuffer::alloc_zeroed(&rt, max_groups * 4, stream).unwrap();
        let d_goffs_ref = GpuBuffer::alloc_zeroed(&rt, (max_groups + 1) * 4, stream).unwrap();
        let d_stids_ref = GpuBuffer::alloc_zeroed(&rt, total_tasks * 4, stream).unwrap();

        let ng_ff = n_ff / 32;
        let d_aux_q8 = GpuBuffer::alloc_zeroed(&rt, total_tasks * ng_ff * 36, stream).unwrap();
        let d_masks = GpuBuffer::alloc_zeroed(&rt, total_tasks * ng_ff * 4, stream).unwrap();
        let d_out_f32 = GpuBuffer::alloc_zeroed(&rt, total_tasks * n_ff * 4, stream).unwrap();

        d_lat.copy_from_slice_async(0, &lat_f32, stream).unwrap();
        d_eids
            .copy_from_slice_async(0, &expert_ids, stream)
            .unwrap();

        lib.moe_plan_q8_1(
            stream,
            MoePlanQ81Params {
                lat_f32: d_lat.dev_ptr(),
                out_lat_q8_1: d_lat_q8.dev_ptr(),
                expert_ids: d_eids.dev_ptr(),
                expert_table: d_exp_table.dev_ptr(),
                group_eids: d_geids.dev_ptr(),
                group_offs: d_goffs.dev_ptr(),
                sorted_tids: d_stids.dev_ptr(),
                batch: batch as u32,
                latent_dim: lat as u32,
                total_tasks: total_tasks as u32,
                num_experts: n_exp as u32,
                max_groups: max_groups as u32,
                enable_pdl: true,
            },
        )
        .unwrap();

        lib.moe_group_hot_small(
            stream,
            MoeGroupHotSmallParams {
                expert_ids: d_eids.dev_ptr(),
                expert_table: d_exp_table.dev_ptr(),
                group_eids: d_geids_ref.dev_ptr(),
                group_offs: d_goffs_ref.dev_ptr(),
                sorted_tids: d_stids_ref.dev_ptr(),
                total_tasks: total_tasks as u32,
                num_experts: n_exp as u32,
                max_groups: max_groups as u32,
                enable_pdl: true,
            },
        )
        .unwrap();

        lib.mxfp4_moe_up_q8_1_pair24(
            stream,
            MxFp4MoeUpQ81Pair24Params {
                lat_q8_1: d_lat_q8.dev_ptr(),
                expert_table: d_exp_table.dev_ptr(),
                group_expert_ids: d_geids.dev_ptr(),
                group_offsets: d_goffs.dev_ptr(),
                sorted_task_ids: d_stids.dev_ptr(),
                task_token_ids: 0,
                out_aux_q8: d_aux_q8.dev_ptr(),
                out_group_masks: d_masks.dev_ptr(),
                out_f32: d_out_f32.dev_ptr(),
                blob_offset_bytes: blob_off as u64,
                num_groups: max_groups as u32,
                num_tasks: total_tasks as u32,
                num_experts: n_exp as u32,
                top_k: top_k as u32,
                n: n_ff as u32,
                k: lat as u32,
                relu2_clamp: 16.0,
                out_indexed_by_pos: false,
                enable_pdl: true,
            },
        )
        .unwrap();

        let mut ge1 = vec![0u32; max_groups];
        let mut ge2 = vec![0u32; max_groups];
        let mut go1 = vec![0u32; max_groups + 1];
        let mut go2 = vec![0u32; max_groups + 1];
        let mut st1 = vec![0u32; total_tasks];
        let mut st2 = vec![0u32; total_tasks];
        let mut aux_raw = vec![0u8; total_tasks * ng_ff * 36];
        let mut masks = vec![0u32; total_tasks * ng_ff];
        let mut got_f32 = vec![0.0f32; total_tasks * n_ff];
        d_geids.copy_to_slice_async(0, &mut ge1, stream).unwrap();
        d_geids_ref
            .copy_to_slice_async(0, &mut ge2, stream)
            .unwrap();
        d_goffs.copy_to_slice_async(0, &mut go1, stream).unwrap();
        d_goffs_ref
            .copy_to_slice_async(0, &mut go2, stream)
            .unwrap();
        d_stids.copy_to_slice_async(0, &mut st1, stream).unwrap();
        d_stids_ref
            .copy_to_slice_async(0, &mut st2, stream)
            .unwrap();
        d_aux_q8
            .copy_to_slice_async(0, &mut aux_raw, stream)
            .unwrap();
        d_masks.copy_to_slice_async(0, &mut masks, stream).unwrap();
        d_out_f32
            .copy_to_slice_async(0, &mut got_f32, stream)
            .unwrap();
        rt.blocking_sync_compute().unwrap();

        assert_eq!(ge1, ge2);
        assert_eq!(go1, go2);
        assert_eq!(st1, st2);

        for t_id in 0..total_tasks {
            let eid = expert_ids[t_id];
            let Some((_, w_deq)) = host_experts_f32.iter().find(|&&(id, _)| id == eid) else {
                continue;
            };
            let tok = t_id / top_k;
            let xt = &lat_f32[tok * lat..(tok + 1) * lat];
            let mut ref_up = vec![0.0f32; n_ff];
            for r in 0..n_ff {
                let wr = &w_deq[r * lat..(r + 1) * lat];
                let mut s = 0.0f64;
                for i in 0..lat {
                    s += (xt[i] as f64) * (wr[i] as f64);
                }
                ref_up[r] = relu2_clamped_cpu(s as f32, 16.0);
            }

            let mut aux_deq = vec![0.0f32; n_ff];
            for blk in 0..ng_ff {
                let off = (t_id * ng_ff + blk) * 36;
                let d = f32::from_le_bytes(aux_raw[off..off + 4].try_into().unwrap());
                let mut exp_mask = 0u32;
                for lane in 0..32 {
                    let q = aux_raw[off + 4 + lane] as i8;
                    if q != 0 {
                        exp_mask |= 1u32 << lane;
                    }
                    aux_deq[blk * 32 + lane] = (q as f32) * d;
                }
                assert_eq!(
                    masks[t_id * ng_ff + blk],
                    exp_mask,
                    "group_masks mismatch task={t_id} blk={blk}"
                );
            }

            let err_f32 = rel_l2(&got_f32[t_id * n_ff..(t_id + 1) * n_ff], &ref_up);
            let err_aux = rel_l2(&aux_deq, &ref_up);
            assert!(
                err_f32 < 2e-2 && err_aux < 2e-2,
                "mxfp4_moe_up_q8_1_pair24 rel_l2 too high (batch={batch} task={t_id}): f32={err_f32} aux={err_aux}"
            );
            if batch == 8 && t_id == 0 {
                println!(
                    "STAGE_F_PARITY mxfp4_moe_up_q8_1_pair24 batch={batch}: rel_l2_f32={err_f32:.6e} rel_l2_aux={err_aux:.6e}"
                );
            }
        }
    }
}

#[test]
fn test_stage_f_gdp_commit_2d_parity() {
    let Ok(rt) = CudaRuntime::new(0) else {
        return;
    };
    let lib = KernelLibrary::load(Arc::clone(&rt), None).unwrap();
    let stream = rt.compute_stream;
    let mut rng = Lcg::new(0x2026_1229_abcd_ef01);

    let n_gdp = 6usize;
    let n_heads = 8usize;
    let qk_dim = 128usize;
    let v_dim = 64usize;
    let num_hh = 3usize;
    let conv_cols = n_heads * (qk_dim + num_hh * qk_dim + num_hh * v_dim);
    let proj_stride = conv_cols + n_heads * v_dim;
    let ab_stride = n_heads * (1 + num_hh);
    let max_steps = 6usize;

    let s_elems = n_heads * v_dim * qk_dim;
    let conv_elems = 3 * conv_cols;
    let s_bytes = s_elems * 4;
    let conv_bytes = conv_elems * 4;
    let layer_state_bytes = s_bytes + conv_bytes;

    let mut d_conv_ws = Vec::with_capacity(n_gdp);
    let mut d_alogs = Vec::with_capacity(n_gdp);
    let mut d_dtbiases = Vec::with_capacity(n_gdp);
    let mut layer_weights = Vec::with_capacity(n_gdp);

    for _ in 0..n_gdp {
        let cw: Vec<f32> = (0..conv_cols * 4).map(|_| rng.next_f32() * 0.25).collect();
        let al: Vec<f32> = (0..n_heads).map(|_| rng.next_f32() * 0.5 - 1.5).collect();
        let db: Vec<f32> = (0..n_heads).map(|_| rng.next_f32() * 0.2).collect();
        let dcw = GpuBuffer::alloc(&rt, cw.len() * 4).unwrap();
        let dal = GpuBuffer::alloc(&rt, al.len() * 4).unwrap();
        let ddb = GpuBuffer::alloc(&rt, db.len() * 4).unwrap();
        dcw.copy_from_slice_async(0, &cw, stream).unwrap();
        dal.copy_from_slice_async(0, &al, stream).unwrap();
        ddb.copy_from_slice_async(0, &db, stream).unwrap();
        layer_weights.push(GdpCommitLayerWeights {
            conv_w: dcw.dev_ptr(),
            a_log: dal.dev_ptr(),
            dt_bias: ddb.dev_ptr(),
        });
        d_conv_ws.push(dcw);
        d_alogs.push(dal);
        d_dtbiases.push(ddb);
    }

    for &batch in &[1usize, 2usize] {
        for &accepted in &[1usize, 3usize, 5usize] {
            let proj_layer_elems = batch * max_steps * proj_stride;
            let ab_layer_elems = batch * max_steps * ab_stride;
            let saved_proj: Vec<f32> = (0..n_gdp * proj_layer_elems)
                .map(|_| rng.next_f32() * 0.4)
                .collect();
            let saved_ab: Vec<f32> = (0..n_gdp * ab_layer_elems)
                .map(|_| rng.next_f32() * 0.6)
                .collect();
            let init_state: Vec<f32> = (0..batch * n_gdp * (layer_state_bytes / 4))
                .map(|_| rng.next_f32() * 0.15)
                .collect();

            let d_proj = GpuBuffer::alloc(&rt, saved_proj.len() * 4).unwrap();
            let d_ab = GpuBuffer::alloc(&rt, saved_ab.len() * 4).unwrap();
            let d_state_2d = GpuBuffer::alloc(&rt, init_state.len() * 4).unwrap();
            let d_state_ptrs_buf = GpuBuffer::alloc(&rt, init_state.len() * 4).unwrap();
            let d_state_ref = GpuBuffer::alloc(&rt, init_state.len() * 4).unwrap();
            d_proj
                .copy_from_slice_async(0, &saved_proj, stream)
                .unwrap();
            d_ab.copy_from_slice_async(0, &saved_ab, stream).unwrap();
            d_state_2d
                .copy_from_slice_async(0, &init_state, stream)
                .unwrap();
            d_state_ptrs_buf
                .copy_from_slice_async(0, &init_state, stream)
                .unwrap();
            d_state_ref
                .copy_from_slice_async(0, &init_state, stream)
                .unwrap();

            lib.gdp_commit_2d(
                stream,
                GdpCommit2dParams {
                    saved_proj_base: d_proj.dev_ptr(),
                    saved_ab_base: d_ab.dev_ptr(),
                    proj_layer_stride_elems: proj_layer_elems as u64,
                    ab_layer_stride_elems: ab_layer_elems as u64,
                    proj_batch_stride_elems: (max_steps * proj_stride) as u64,
                    ab_batch_stride_elems: (max_steps * ab_stride) as u64,
                    s_state_base: d_state_2d.dev_ptr(),
                    s_state_layer_stride_bytes: layer_state_bytes as u64,
                    conv_state_offset_bytes: s_bytes as u64,
                    s_state_batch_stride_bytes: (n_gdp * layer_state_bytes) as u64,
                    s_state_ptrs: 0,
                    conv_state_ptrs: 0,
                    ptr_layer_stride: 0,
                    layer_weights_dev: 0,
                    layers: &layer_weights,
                    n_gdp: n_gdp as u32,
                    batch: batch as u32,
                    accepted_tokens: accepted as u32,
                    n_heads: n_heads as u32,
                    qk_dim: qk_dim as u32,
                    v_dim: v_dim as u32,
                    num_householder: num_hh as u32,
                    conv_cols: conv_cols as u32,
                    proj_stride: proj_stride as u32,
                    ab_stride: ab_stride as u32,
                    enable_pdl: true,
                },
            )
            .unwrap();

            let mut s_ptrs = vec![0u64; n_gdp * batch];
            let mut c_ptrs = vec![0u64; n_gdp * batch];
            for g in 0..n_gdp {
                for b in 0..batch {
                    let base =
                        d_state_ptrs_buf.dev_ptr() + ((b * n_gdp + g) * layer_state_bytes) as u64;
                    s_ptrs[g * batch + b] = base;
                    c_ptrs[g * batch + b] = base + s_bytes as u64;
                }
            }
            let d_sptrs = GpuBuffer::alloc(&rt, s_ptrs.len() * 8).unwrap();
            let d_cptrs = GpuBuffer::alloc(&rt, c_ptrs.len() * 8).unwrap();
            d_sptrs.copy_from_slice_async(0, &s_ptrs, stream).unwrap();
            d_cptrs.copy_from_slice_async(0, &c_ptrs, stream).unwrap();

            lib.gdp_commit_2d(
                stream,
                GdpCommit2dParams {
                    saved_proj_base: d_proj.dev_ptr(),
                    saved_ab_base: d_ab.dev_ptr(),
                    proj_layer_stride_elems: proj_layer_elems as u64,
                    ab_layer_stride_elems: ab_layer_elems as u64,
                    proj_batch_stride_elems: (max_steps * proj_stride) as u64,
                    ab_batch_stride_elems: (max_steps * ab_stride) as u64,
                    s_state_base: 0,
                    s_state_layer_stride_bytes: 0,
                    conv_state_offset_bytes: 0,
                    s_state_batch_stride_bytes: 0,
                    s_state_ptrs: d_sptrs.dev_ptr(),
                    conv_state_ptrs: d_cptrs.dev_ptr(),
                    ptr_layer_stride: batch as u32,
                    layer_weights_dev: 0,
                    layers: &layer_weights,
                    n_gdp: n_gdp as u32,
                    batch: batch as u32,
                    accepted_tokens: accepted as u32,
                    n_heads: n_heads as u32,
                    qk_dim: qk_dim as u32,
                    v_dim: v_dim as u32,
                    num_householder: num_hh as u32,
                    conv_cols: conv_cols as u32,
                    proj_stride: proj_stride as u32,
                    ab_stride: ab_stride as u32,
                    enable_pdl: true,
                },
            )
            .unwrap();

            let d_conv_y = GpuBuffer::alloc_zeroed(&rt, conv_cols * 4, stream).unwrap();
            let d_scan_out = GpuBuffer::alloc_zeroed(&rt, n_heads * v_dim * 4, stream).unwrap();

            for (g, lw) in layer_weights.iter().enumerate() {
                for b in 0..batch {
                    let st_base: CuDevicePtr =
                        d_state_ref.dev_ptr() + ((b * n_gdp + g) * layer_state_bytes) as u64;
                    let conv_st_ptr = st_base + s_bytes as u64;
                    for t in 0..accepted {
                        let p_ptr = d_proj.dev_ptr()
                            + ((g * proj_layer_elems
                                + b * max_steps * proj_stride
                                + t * proj_stride)
                                * 4) as u64;
                        let ab_ptr = d_ab.dev_ptr()
                            + ((g * ab_layer_elems + b * max_steps * ab_stride + t * ab_stride) * 4)
                                as u64;
                        lib.gdp_conv_prep(
                            stream,
                            GdpConvPrepParams {
                                proj: p_ptr,
                                conv_w: lw.conv_w,
                                conv_state: conv_st_ptr,
                                conv_state_ptrs: 0,
                                y_out: d_conv_y.dev_ptr(),
                                batch: 1,
                                tokens_per_seq: 1,
                                conv_cols: conv_cols as u32,
                                proj_stride: proj_stride as u32,
                                enable_pdl: false,
                            },
                        )
                        .unwrap();
                        lib.gdp_scan(
                            stream,
                            GdpScanParams {
                                conv_y: d_conv_y.dev_ptr(),
                                ab: ab_ptr,
                                a_log: lw.a_log,
                                dt_bias: lw.dt_bias,
                                s_state: st_base,
                                s_state_ptrs: 0,
                                out: d_scan_out.dev_ptr(),
                                batch: 1,
                                tokens_per_seq: 1,
                                n_heads: n_heads as u32,
                                qk_dim: qk_dim as u32,
                                v_dim: v_dim as u32,
                                num_householder: num_hh as u32,
                                conv_cols: conv_cols as u32,
                                ab_stride: ab_stride as u32,
                                enable_pdl: false,
                            },
                        )
                        .unwrap();
                    }
                }
            }

            let mut got_2d = vec![0.0f32; init_state.len()];
            let mut got_ptrs = vec![0.0f32; init_state.len()];
            let mut exp_ref = vec![0.0f32; init_state.len()];
            d_state_2d
                .copy_to_slice_async(0, &mut got_2d, stream)
                .unwrap();
            d_state_ptrs_buf
                .copy_to_slice_async(0, &mut got_ptrs, stream)
                .unwrap();
            d_state_ref
                .copy_to_slice_async(0, &mut exp_ref, stream)
                .unwrap();
            rt.blocking_sync_compute().unwrap();

            let diff_base = max_abs_diff(&got_2d, &exp_ref);
            let diff_ptrs = max_abs_diff(&got_ptrs, &exp_ref);
            assert!(
                diff_base < 1e-5 && diff_ptrs < 1e-5,
                "gdp_commit_2d mismatch (batch={batch} accepted={accepted}): base={diff_base} ptrs={diff_ptrs}"
            );
            if batch == 2 && accepted == 5 {
                println!(
                    "STAGE_F_PARITY gdp_commit_2d batch={batch} accepted={accepted}: base_max_abs={diff_base:.6e} ptrs_max_abs={diff_ptrs:.6e}"
                );
            }
        }
    }
}
