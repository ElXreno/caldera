#![forbid(unsafe_code)]

use caldera_cpu::{
    MXFP4_BLOCK_BYTES, MXFP4_BLOCK_ELEMS, Q4_K_BLOCK_BYTES, Q4_K_BLOCK_ELEMS, Q5_K_BLOCK_BYTES,
    Q5_K_BLOCK_ELEMS, Q6_K_BLOCK_BYTES, Q6_K_BLOCK_ELEMS, Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMS,
    bf16_to_f32, dequant_q4_k_row, dequant_q5_k_row, dequant_q6_k_row, dequant_q8_0_row,
    e8m0_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, mxfp4_dot, q4_k_dot, q5_k_dot, q6_k_dot,
    q8_0_dot,
};
use caldera_cuda::{
    CudaRuntime, GemmBackend, GemmExOp, GpuBuffer, KernelPackId, NvrtcApi, NvrtcGemmBackend,
    OwnedCuStream, SharedDeviceRuntime, Sm89DequantParams, Sm89EmbedLookupParams,
    Sm89FlashAttnParams, Sm89Fp8GemmParams, Sm89GemmParams, Sm89GemvParams, Sm89Kernels,
    Sm89KvAppendParams, Sm89NvFp4DequantParams, Sm89NvFp4GemvParams, Sm89PerHeadRmsNormParams,
    Sm89RmsNormParams, Sm89RopeNeoxParams, VRAM_BROKER_SLAB_BYTES, VramBrokerConfig,
    compile_sm89_ptx_and_cubin, default_vram_headroom_mib_for_total,
    recommended_sm89_vram_budget_bytes,
};
use caldera_hal::DType;
use std::fs;
use std::process::Command;
use std::sync::Arc;

fn lcg_next(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let u = ((*state >> 40) as u32) as f32 / ((1u32 << 24) as f32);
    u * 2.0 - 1.0
}

fn cos_sim_and_max_abs(expected: &[f32], actual: &[f32]) -> (f64, f32) {
    assert_eq!(expected.len(), actual.len());
    let mut dot = 0.0f64;
    let mut ne = 0.0f64;
    let mut na = 0.0f64;
    let mut max_abs = 0.0f32;
    for (&e, &a) in expected.iter().zip(actual.iter()) {
        assert!(e.is_finite() && a.is_finite(), "non-finite {e} vs {a}");
        dot += (e as f64) * (a as f64);
        ne += (e as f64) * (e as f64);
        na += (a as f64) * (a as f64);
        let diff = (e - a).abs();
        if diff > max_abs {
            max_abs = diff;
        }
    }
    let denom = (ne * na).sqrt();
    let cos = if denom > 0.0 { dot / denom } else { 1.0 };
    (cos, max_abs)
}

fn fp8_e4m3_to_f32_host(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((b >> 3) & 0x0f) as i32;
    let mant = (b & 0x07) as f32;
    let mag = if exp == 0 {
        mant * (1.0 / 512.0)
    } else if exp == 15 && (b & 0x07) == 7 {
        f32::NAN
    } else {
        (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
    };
    sign * mag
}

fn f32_to_fp8_e4m3_host(x: f32) -> u8 {
    let sign = if x.is_sign_negative() { 0x80u8 } else { 0u8 };
    let ax = x.abs().min(448.0);
    let mut best_code = 0u8;
    let mut best_err = f32::INFINITY;
    for c in 0u8..=0x7eu8 {
        let v = fp8_e4m3_to_f32_host(c);
        let err = (v - ax).abs();
        if err < best_err {
            best_err = err;
            best_code = c;
        }
    }
    sign | best_code
}

fn e2m1_to_f32_host(nib: u8) -> f32 {
    const MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let v = MAG[(nib & 7) as usize];
    if (nib & 8) != 0 { -v } else { v }
}

fn ue4m3_to_f32_host(b: u8) -> f32 {
    if (b & 0x7f) == 0x7f {
        0.0
    } else {
        fp8_e4m3_to_f32_host(b)
    }
}

fn pack_k4_scales(sc: [u8; 8], m: [u8; 8]) -> [u8; 12] {
    let mut out = [0u8; 12];
    for j in 0..4 {
        out[j] = (sc[j] & 63) | ((sc[j + 4] & 0x30) << 2);
        out[j + 4] = (m[j] & 63) | ((m[j + 4] & 0x30) << 2);
        out[j + 8] = (sc[j + 4] & 0x0f) | ((m[j + 4] & 0x0f) << 4);
    }
    out
}

fn verify_cubin_zero_local_with_cuobjdump(cubin_bytes: &[u8], tag: &str) {
    assert_eq!(&cubin_bytes[..4], b"\x7fELF", "{tag} is not an ELF CUBIN");
    let path = std::env::temp_dir().join(format!("caldera_{tag}_{}.cubin", std::process::id()));
    fs::write(&path, cubin_bytes).unwrap();
    let output = Command::new("cuobjdump")
        .arg("--dump-resource-usage")
        .arg(&path)
        .output();
    let _ = fs::remove_file(&path);
    if let Ok(out) = output
        && out.status.success()
    {
        let stdout = String::from_utf8_lossy(&out.stdout);
        let mut checked = 0usize;
        for line in stdout.lines() {
            if let Some(pos) = line.find("LOCAL:") {
                let tail = line[pos + 6..].trim_start();
                let num_str: String = tail.chars().take_while(|c| c.is_ascii_digit()).collect();
                let local_bytes: usize = num_str.parse().unwrap_or(usize::MAX);
                assert_eq!(
                    local_bytes, 0,
                    "{tag} cuobjdump reported non-zero LOCAL in line: {line}"
                );
                checked += 1;
            }
        }
        assert!(
            checked > 0,
            "{tag} cuobjdump output had 0 LOCAL lines: {stdout}"
        );
        eprintln!(
            "sm89_cubin_check [{tag}]: size={}B kernels_checked={checked} local=0B",
            cubin_bytes.len()
        );
    }
}

#[test]
fn sm89_vram_budget_native_cubin_zero_local_and_lazy_d3cold_lifecycle() {
    assert_eq!(default_vram_headroom_mib_for_total(8 << 30), 512);
    assert_eq!(default_vram_headroom_mib_for_total(9 << 30), 512);
    assert_eq!(default_vram_headroom_mib_for_total(24 << 30), 1331);

    let budget_8g = recommended_sm89_vram_budget_bytes(8 << 30);
    assert_eq!(budget_8g, (8 << 30) - (512 << 20));
    assert!(budget_8g <= (8 << 30));

    let budget_24g = recommended_sm89_vram_budget_bytes(24 << 30);
    assert_eq!(budget_24g, 8 << 30);

    let nvrtc = NvrtcApi::load().unwrap();
    let (ptx_bytes, cubin_bytes) = compile_sm89_ptx_and_cubin(&nvrtc).unwrap();
    let ptx_text = String::from_utf8_lossy(&ptx_bytes);
    assert!(
        !ptx_text.contains(".local"),
        "SM89 PTX contains .local spill declaration"
    );
    verify_cubin_zero_local_with_cuobjdump(&cubin_bytes, "sm89_kernels");

    let gemm_cubin = NvrtcGemmBackend::compile_sm89_gemm_cubin(&nvrtc).unwrap();
    verify_cubin_zero_local_with_cuobjdump(&gemm_cubin, "sm89_nvrtc_gemm");

    let shared_rt = SharedDeviceRuntime::new_lazy(
        0,
        VramBrokerConfig {
            budget_bytes: Some(2 * VRAM_BROKER_SLAB_BYTES),
            headroom_bytes: 512 << 20,
            slab_bytes: VRAM_BROKER_SLAB_BYTES,
            enforce_live_headroom: false,
        },
        None,
    );
    assert!(!shared_rt.is_context_retained());
    assert!(!shared_rt.is_sm89_kernels_loaded());
    assert!(!shared_rt.is_kernel_pack_loaded(KernelPackId::Sm89));
    assert!(!shared_rt.release_if_idle().unwrap());

    let Ok(rt) = shared_rt.runtime() else {
        return;
    };
    assert!(shared_rt.is_context_retained());
    drop(rt);
    assert!(shared_rt.release_if_idle().unwrap());
    assert!(!shared_rt.is_context_retained());

    let sm89_k1 = shared_rt.sm89_kernels().unwrap();
    let sm89_k2 = shared_rt.sm89_kernels().unwrap();
    assert!(Arc::ptr_eq(&sm89_k1, &sm89_k2));
    assert!(shared_rt.is_context_retained());
    assert!(shared_rt.is_sm89_kernels_loaded());
    assert!(!shared_rt.release_if_idle().unwrap());
    drop(sm89_k1);
    drop(sm89_k2);
    assert!(shared_rt.release_if_idle().unwrap());
    assert!(!shared_rt.is_context_retained());
    assert!(!shared_rt.is_sm89_kernels_loaded());

    let sm89_pack = shared_rt.kernel_pack(KernelPackId::Sm89).unwrap();
    assert!(shared_rt.is_context_retained());
    assert!(shared_rt.is_kernel_pack_loaded(KernelPackId::Sm89));
    assert!(!shared_rt.release_if_idle().unwrap());
    drop(sm89_pack);
    assert!(shared_rt.release_if_idle().unwrap());
    assert!(!shared_rt.is_context_retained());
}

#[test]
fn sm89_kernels_live_gpu_zero_local_and_numerical_parity() {
    let Ok(rt) = CudaRuntime::new(0) else {
        return;
    };
    let stream = OwnedCuStream::new_non_blocking(&rt).unwrap();
    let kernels = Sm89Kernels::load_ptx_compute89(&rt, None).unwrap();

    let local_stats = kernels.verify_zero_local_memory().unwrap();
    assert_eq!(local_stats.len(), 28);
    for (name, local) in &local_stats {
        assert_eq!(*local, 0, "kernel {name} had local={local}");
    }

    let gemm_sm89 = NvrtcGemmBackend::new_sm89_ptx(&rt, None).unwrap();
    assert_eq!(gemm_sm89.name(), "nvrtc-sm89");
    for (name, _regs, local, _smem) in gemm_sm89.kernel_resource_stats() {
        assert_eq!(local, 0, "nvrtc-sm89 {name} had local={local}");
    }

    let mut rng = 0x1234_5678_9abc_def0u64;

    for &(m, n, k, trans_b) in &[(64usize, 128usize, 96usize, true), (37, 73, 85, false)] {
        let a_bf16: Vec<u16> = (0..m * k)
            .map(|_| f32_to_bf16(lcg_next(&mut rng) * 0.5))
            .collect();
        let b_bf16: Vec<u16> = (0..n * k)
            .map(|_| f32_to_bf16(lcg_next(&mut rng) * 0.5))
            .collect();
        let c_f32: Vec<f32> = (0..m * n).map(|_| lcg_next(&mut rng) * 0.25).collect();
        let alpha = 1.125f32;
        let beta = 0.375f32;

        let mut exp = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f32;
                for p in 0..k {
                    let av = bf16_to_f32(a_bf16[i * k + p]);
                    let bv = if trans_b {
                        bf16_to_f32(b_bf16[j * k + p])
                    } else {
                        bf16_to_f32(b_bf16[p * n + j])
                    };
                    acc += av * bv;
                }
                exp[i * n + j] = alpha * acc + beta * c_f32[i * n + j];
            }
        }

        let d_a = GpuBuffer::alloc(&rt, a_bf16.len() * 2).unwrap();
        let d_b = GpuBuffer::alloc(&rt, b_bf16.len() * 2).unwrap();
        let d_c = GpuBuffer::alloc(&rt, c_f32.len() * 4).unwrap();
        let d_d = GpuBuffer::alloc_zeroed(&rt, exp.len() * 4, stream.raw()).unwrap();
        d_a.copy_from_slice_async(0, &a_bf16, stream.raw()).unwrap();
        d_b.copy_from_slice_async(0, &b_bf16, stream.raw()).unwrap();
        d_c.copy_from_slice_async(0, &c_f32, stream.raw()).unwrap();

        kernels
            .launch_gemm_bf16_mma(
                stream.raw(),
                Sm89GemmParams {
                    a: d_a.dev_ptr(),
                    b: d_b.dev_ptr(),
                    c: Some(d_c.dev_ptr()),
                    d: d_d.dev_ptr(),
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    c_dtype: DType::F32,
                    d_dtype: DType::F32,
                    trans_a: false,
                    trans_b,
                    alpha,
                    beta,
                },
            )
            .unwrap();
        let mut got = vec![0.0f32; m * n];
        d_d.copy_to_slice_async(0, &mut got, stream.raw()).unwrap();
        stream.synchronize().unwrap();
        let (cos, max_err) = cos_sim_and_max_abs(&exp, &got);
        eprintln!(
            "sm89_gemm_bf16_mma ({m}x{n}x{k} tb={trans_b}): cos={cos:.7} max_abs={max_err:.3e}"
        );
        assert!(cos >= 0.9999 && max_err < 1e-2);
    }

    for &(m, n, k, trans_b) in &[(64usize, 96usize, 128usize, true), (29, 67, 77, false)] {
        let a_f16: Vec<u16> = (0..m * k)
            .map(|_| f32_to_f16(lcg_next(&mut rng) * 0.5))
            .collect();
        let b_f16: Vec<u16> = (0..n * k)
            .map(|_| f32_to_f16(lcg_next(&mut rng) * 0.5))
            .collect();
        let mut exp = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f32;
                for p in 0..k {
                    let av = f16_to_f32(a_f16[i * k + p]);
                    let bv = if trans_b {
                        f16_to_f32(b_f16[j * k + p])
                    } else {
                        f16_to_f32(b_f16[p * n + j])
                    };
                    acc += av * bv;
                }
                exp[i * n + j] = acc;
            }
        }
        let d_a = GpuBuffer::alloc(&rt, a_f16.len() * 2).unwrap();
        let d_b = GpuBuffer::alloc(&rt, b_f16.len() * 2).unwrap();
        let d_d = GpuBuffer::alloc_zeroed(&rt, exp.len() * 4, stream.raw()).unwrap();
        d_a.copy_from_slice_async(0, &a_f16, stream.raw()).unwrap();
        d_b.copy_from_slice_async(0, &b_f16, stream.raw()).unwrap();
        kernels
            .launch_gemm_f16_mma(
                stream.raw(),
                Sm89GemmParams {
                    a: d_a.dev_ptr(),
                    b: d_b.dev_ptr(),
                    c: None,
                    d: d_d.dev_ptr(),
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    c_dtype: DType::F32,
                    d_dtype: DType::F32,
                    trans_a: false,
                    trans_b,
                    alpha: 1.0,
                    beta: 0.0,
                },
            )
            .unwrap();
        let mut got = vec![0.0f32; m * n];
        d_d.copy_to_slice_async(0, &mut got, stream.raw()).unwrap();
        stream.synchronize().unwrap();
        let (cos, max_err) = cos_sim_and_max_abs(&exp, &got);
        eprintln!(
            "sm89_gemm_f16_mma ({m}x{n}x{k} tb={trans_b}): cos={cos:.7} max_abs={max_err:.3e}"
        );
        assert!(cos >= 0.9999 && max_err < 1e-2);
    }

    for &(m, n, k, trans_b) in &[(64usize, 128usize, 128usize, true), (45, 71, 99, false)] {
        let a_fp8: Vec<u8> = (0..m * k)
            .map(|_| f32_to_fp8_e4m3_host(lcg_next(&mut rng) * 0.5))
            .collect();
        let b_fp8: Vec<u8> = (0..n * k)
            .map(|_| f32_to_fp8_e4m3_host(lcg_next(&mut rng) * 0.5))
            .collect();
        let sa = [0.25f32];
        let sb = [0.5f32];
        let mut exp = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f32;
                for p in 0..k {
                    let av = fp8_e4m3_to_f32_host(a_fp8[i * k + p]);
                    let bv = if trans_b {
                        fp8_e4m3_to_f32_host(b_fp8[j * k + p])
                    } else {
                        fp8_e4m3_to_f32_host(b_fp8[p * n + j])
                    };
                    acc += av * bv;
                }
                exp[i * n + j] = acc * sa[0] * sb[0];
            }
        }
        let d_a = GpuBuffer::alloc(&rt, a_fp8.len()).unwrap();
        let d_b = GpuBuffer::alloc(&rt, b_fp8.len()).unwrap();
        let d_sa = GpuBuffer::alloc(&rt, 4).unwrap();
        let d_sb = GpuBuffer::alloc(&rt, 4).unwrap();
        let d_d = GpuBuffer::alloc_zeroed(&rt, exp.len() * 4, stream.raw()).unwrap();
        d_a.copy_from_slice_async(0, &a_fp8, stream.raw()).unwrap();
        d_b.copy_from_slice_async(0, &b_fp8, stream.raw()).unwrap();
        d_sa.copy_from_slice_async(0, &sa, stream.raw()).unwrap();
        d_sb.copy_from_slice_async(0, &sb, stream.raw()).unwrap();

        kernels
            .launch_gemm_fp8_mma(
                stream.raw(),
                Sm89Fp8GemmParams {
                    a: d_a.dev_ptr(),
                    b: d_b.dev_ptr(),
                    c: None,
                    d: d_d.dev_ptr(),
                    a_scale: Some(d_sa.dev_ptr()),
                    b_scale: Some(d_sb.dev_ptr()),
                    d_scale: None,
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    c_dtype: DType::F32,
                    d_dtype: DType::F32,
                    trans_a: false,
                    trans_b,
                    alpha: 1.0,
                    beta: 0.0,
                },
            )
            .unwrap();
        let mut got = vec![0.0f32; m * n];
        d_d.copy_to_slice_async(0, &mut got, stream.raw()).unwrap();
        stream.synchronize().unwrap();
        let (cos, max_err) = cos_sim_and_max_abs(&exp, &got);
        eprintln!(
            "sm89_gemm_fp8_mma ({m}x{n}x{k} tb={trans_b}): cos={cos:.7} max_abs={max_err:.3e}"
        );
        assert!(cos >= 0.9999 && max_err < 1e-2);

        let d_d2 = GpuBuffer::alloc_zeroed(&rt, exp.len() * 4, stream.raw()).unwrap();
        gemm_sm89
            .matmul_ex(
                stream.raw(),
                GemmExOp {
                    m,
                    n,
                    k,
                    a: d_a.dev_ptr(),
                    b: d_b.dev_ptr(),
                    c: 0,
                    d: d_d2.dev_ptr(),
                    a_dtype: DType::Fp8E4m3,
                    b_dtype: DType::Fp8E4m3,
                    c_dtype: DType::F32,
                    d_dtype: DType::F32,
                    trans_a: false,
                    trans_b,
                    alpha: 1.0,
                    beta: 0.0,
                    a_scale: Some(d_sa.dev_ptr()),
                    b_scale: Some(d_sb.dev_ptr()),
                    d_scale: None,
                },
            )
            .unwrap();
        let mut got2 = vec![0.0f32; m * n];
        d_d2.copy_to_slice_async(0, &mut got2, stream.raw())
            .unwrap();
        stream.synchronize().unwrap();
        let (cos2, max_err2) = cos_sim_and_max_abs(&exp, &got2);
        eprintln!(
            "nvrtc_gemm_sm89_fp8 ({m}x{n}x{k} tb={trans_b}): cos={cos2:.7} max_abs={max_err2:.3e}"
        );
        assert!(cos2 >= 0.9999 && max_err2 < 1e-2);
    }

    let gemv_m = 5usize;
    let gemv_n = 39usize;
    let gemv_k = 512usize;
    let x_f32: Vec<f32> = (0..gemv_m * gemv_k)
        .map(|_| lcg_next(&mut rng) * 0.5)
        .collect();
    let d_x = GpuBuffer::alloc(&rt, x_f32.len() * 4).unwrap();
    d_x.copy_from_slice_async(0, &x_f32, stream.raw()).unwrap();

    let w_bf16: Vec<u16> = (0..gemv_n * gemv_k)
        .map(|_| f32_to_bf16(lcg_next(&mut rng) * 0.25))
        .collect();
    let mut exp_bf16 = vec![0.0f32; gemv_m * gemv_n];
    for mi in 0..gemv_m {
        for r in 0..gemv_n {
            exp_bf16[mi * gemv_n + r] = (0..gemv_k)
                .map(|c| bf16_to_f32(w_bf16[r * gemv_k + c]) * x_f32[mi * gemv_k + c])
                .sum();
        }
    }
    let d_w_bf16 = GpuBuffer::alloc(&rt, w_bf16.len() * 2).unwrap();
    let d_y = GpuBuffer::alloc_zeroed(&rt, exp_bf16.len() * 4, stream.raw()).unwrap();
    d_w_bf16
        .copy_from_slice_async(0, &w_bf16, stream.raw())
        .unwrap();
    kernels
        .launch_gemv_bf16(
            stream.raw(),
            Sm89GemvParams {
                x: d_x.dev_ptr(),
                w: d_w_bf16.dev_ptr(),
                y: d_y.dev_ptr(),
                m: gemv_m as u32,
                n: gemv_n as u32,
                k: gemv_k as u32,
                x_dtype: DType::F32,
                y_dtype: DType::F32,
            },
        )
        .unwrap();
    let mut got_y = vec![0.0f32; exp_bf16.len()];
    d_y.copy_to_slice_async(0, &mut got_y, stream.raw())
        .unwrap();
    stream.synchronize().unwrap();
    let (cos_gbf, err_gbf) = cos_sim_and_max_abs(&exp_bf16, &got_y);
    eprintln!("sm89_gemv_bf16: cos={cos_gbf:.7} max_abs={err_gbf:.3e}");
    assert!(cos_gbf >= 0.9999 && err_gbf < 1e-3);

    let w_f16: Vec<u16> = (0..gemv_n * gemv_k)
        .map(|_| f32_to_f16(lcg_next(&mut rng) * 0.25))
        .collect();
    let mut exp_f16 = vec![0.0f32; gemv_m * gemv_n];
    for mi in 0..gemv_m {
        for r in 0..gemv_n {
            exp_f16[mi * gemv_n + r] = (0..gemv_k)
                .map(|c| f16_to_f32(w_f16[r * gemv_k + c]) * x_f32[mi * gemv_k + c])
                .sum();
        }
    }
    let d_w_f16 = GpuBuffer::alloc(&rt, w_f16.len() * 2).unwrap();
    d_w_f16
        .copy_from_slice_async(0, &w_f16, stream.raw())
        .unwrap();
    kernels
        .launch_gemv_f16(
            stream.raw(),
            Sm89GemvParams {
                x: d_x.dev_ptr(),
                w: d_w_f16.dev_ptr(),
                y: d_y.dev_ptr(),
                m: gemv_m as u32,
                n: gemv_n as u32,
                k: gemv_k as u32,
                x_dtype: DType::F32,
                y_dtype: DType::F32,
            },
        )
        .unwrap();
    d_y.copy_to_slice_async(0, &mut got_y, stream.raw())
        .unwrap();
    stream.synchronize().unwrap();
    let (cos_gf, err_gf) = cos_sim_and_max_abs(&exp_f16, &got_y);
    eprintln!("sm89_gemv_f16: cos={cos_gf:.7} max_abs={err_gf:.3e}");
    assert!(cos_gf >= 0.9999 && err_gf < 1e-3);

    let q8_row_bytes = (gemv_k / Q8_0_BLOCK_ELEMS) * Q8_0_BLOCK_BYTES;
    let mut w_q8 = vec![0u8; gemv_n * q8_row_bytes];
    for r in 0..gemv_n {
        for b in 0..(gemv_k / 32) {
            let off = r * q8_row_bytes + b * 34;
            let d = f32_to_f16(0.015 + ((r + b) % 5) as f32 * 0.003).to_le_bytes();
            w_q8[off] = d[0];
            w_q8[off + 1] = d[1];
            for i in 0..32 {
                w_q8[off + 2 + i] = ((((r * 13 + b * 17 + i * 7) % 241) as i32 - 120) as i8) as u8;
            }
        }
    }
    let mut exp_q8 = vec![0.0f32; gemv_m * gemv_n];
    for mi in 0..gemv_m {
        let xm = &x_f32[mi * gemv_k..(mi + 1) * gemv_k];
        for r in 0..gemv_n {
            exp_q8[mi * gemv_n + r] = q8_0_dot(&w_q8[r * q8_row_bytes..(r + 1) * q8_row_bytes], xm);
        }
    }
    let d_w_q8 = GpuBuffer::alloc(&rt, w_q8.len()).unwrap();
    d_w_q8
        .copy_from_slice_async(0, &w_q8, stream.raw())
        .unwrap();
    kernels
        .launch_gemv_q8_0(
            stream.raw(),
            Sm89GemvParams {
                x: d_x.dev_ptr(),
                w: d_w_q8.dev_ptr(),
                y: d_y.dev_ptr(),
                m: gemv_m as u32,
                n: gemv_n as u32,
                k: gemv_k as u32,
                x_dtype: DType::F32,
                y_dtype: DType::F32,
            },
        )
        .unwrap();
    d_y.copy_to_slice_async(0, &mut got_y, stream.raw())
        .unwrap();
    let d_deq = GpuBuffer::alloc_zeroed(&rt, gemv_n * gemv_k * 2, stream.raw()).unwrap();
    kernels
        .launch_dequant_q8_0(
            stream.raw(),
            Sm89DequantParams {
                w: d_w_q8.dev_ptr(),
                dst: d_deq.dev_ptr(),
                row_start: 0,
                num_rows: gemv_n as u32,
                k: gemv_k as u32,
                dst_f16: false,
            },
        )
        .unwrap();
    let mut got_deq_bf16 = vec![0u16; gemv_n * gemv_k];
    d_deq
        .copy_to_slice_async(0, &mut got_deq_bf16, stream.raw())
        .unwrap();
    stream.synchronize().unwrap();
    let (cos_q8, err_q8) = cos_sim_and_max_abs(&exp_q8, &got_y);
    eprintln!("sm89_gemv_q8_0: cos={cos_q8:.7} max_abs={err_q8:.3e}");
    assert!(cos_q8 >= 0.9999 && err_q8 < 1e-3);
    let mut exp_deq_q8 = vec![0.0f32; gemv_n * gemv_k];
    for r in 0..gemv_n {
        dequant_q8_0_row(
            &w_q8[r * q8_row_bytes..(r + 1) * q8_row_bytes],
            &mut exp_deq_q8[r * gemv_k..(r + 1) * gemv_k],
        )
        .unwrap();
    }
    let got_deq_f32: Vec<f32> = got_deq_bf16.iter().copied().map(bf16_to_f32).collect();
    let (cos_dq8, err_dq8) = cos_sim_and_max_abs(&exp_deq_q8, &got_deq_f32);
    assert!(cos_dq8 >= 0.9999 && err_dq8 < 1e-2);

    let q4_row_bytes = (gemv_k / Q4_K_BLOCK_ELEMS) * Q4_K_BLOCK_BYTES;
    let mut w_q4 = vec![0u8; gemv_n * q4_row_bytes];
    for r in 0..gemv_n {
        for b in 0..(gemv_k / 256) {
            let off = r * q4_row_bytes + b * 144;
            let d = f32_to_f16(0.02).to_le_bytes();
            let dm = f32_to_f16(0.01).to_le_bytes();
            w_q4[off] = d[0];
            w_q4[off + 1] = d[1];
            w_q4[off + 2] = dm[0];
            w_q4[off + 3] = dm[1];
            let mut sc = [0u8; 8];
            let mut mn = [0u8; 8];
            for j in 0..8 {
                sc[j] = ((r * 5 + b * 7 + j * 11) % 31 + 1) as u8;
                mn[j] = ((r * 3 + b * 13 + j * 7) % 19) as u8;
            }
            w_q4[off + 4..off + 16].copy_from_slice(&pack_k4_scales(sc, mn));
            for i in 0..128 {
                w_q4[off + 16 + i] =
                    (((r * 11 + b * 17 + i * 7) & 0x0f) | (((r * 7 + i * 13) & 0x0f) << 4)) as u8;
            }
        }
    }
    let mut exp_q4 = vec![0.0f32; gemv_m * gemv_n];
    for mi in 0..gemv_m {
        let xm = &x_f32[mi * gemv_k..(mi + 1) * gemv_k];
        for r in 0..gemv_n {
            exp_q4[mi * gemv_n + r] = q4_k_dot(&w_q4[r * q4_row_bytes..(r + 1) * q4_row_bytes], xm);
        }
    }
    let d_w_q4 = GpuBuffer::alloc(&rt, w_q4.len()).unwrap();
    d_w_q4
        .copy_from_slice_async(0, &w_q4, stream.raw())
        .unwrap();
    kernels
        .launch_gemv_q4_k(
            stream.raw(),
            Sm89GemvParams {
                x: d_x.dev_ptr(),
                w: d_w_q4.dev_ptr(),
                y: d_y.dev_ptr(),
                m: gemv_m as u32,
                n: gemv_n as u32,
                k: gemv_k as u32,
                x_dtype: DType::F32,
                y_dtype: DType::F32,
            },
        )
        .unwrap();
    kernels
        .launch_dequant_q4_k(
            stream.raw(),
            Sm89DequantParams {
                w: d_w_q4.dev_ptr(),
                dst: d_deq.dev_ptr(),
                row_start: 0,
                num_rows: gemv_n as u32,
                k: gemv_k as u32,
                dst_f16: false,
            },
        )
        .unwrap();
    d_y.copy_to_slice_async(0, &mut got_y, stream.raw())
        .unwrap();
    d_deq
        .copy_to_slice_async(0, &mut got_deq_bf16, stream.raw())
        .unwrap();
    stream.synchronize().unwrap();
    let (cos_q4, err_q4) = cos_sim_and_max_abs(&exp_q4, &got_y);
    eprintln!("sm89_gemv_q4_k: cos={cos_q4:.7} max_abs={err_q4:.3e}");
    assert!(cos_q4 >= 0.9999 && err_q4 < 2e-3);
    let mut exp_deq_q4 = vec![0.0f32; gemv_n * gemv_k];
    for r in 0..gemv_n {
        dequant_q4_k_row(
            &w_q4[r * q4_row_bytes..(r + 1) * q4_row_bytes],
            &mut exp_deq_q4[r * gemv_k..(r + 1) * gemv_k],
        )
        .unwrap();
    }
    let got_deq_q4: Vec<f32> = got_deq_bf16.iter().copied().map(bf16_to_f32).collect();
    let (cos_dq4, _) = cos_sim_and_max_abs(&exp_deq_q4, &got_deq_q4);
    assert!(cos_dq4 >= 0.9999);

    let q5_row_bytes = (gemv_k / Q5_K_BLOCK_ELEMS) * Q5_K_BLOCK_BYTES;
    let mut w_q5 = vec![0u8; gemv_n * q5_row_bytes];
    for r in 0..gemv_n {
        for b in 0..(gemv_k / 256) {
            let off = r * q5_row_bytes + b * 176;
            let d = f32_to_f16(0.015).to_le_bytes();
            let dm = f32_to_f16(0.008).to_le_bytes();
            w_q5[off] = d[0];
            w_q5[off + 1] = d[1];
            w_q5[off + 2] = dm[0];
            w_q5[off + 3] = dm[1];
            let mut sc = [0u8; 8];
            let mut mn = [0u8; 8];
            for j in 0..8 {
                sc[j] = ((r * 7 + b * 5 + j * 9) % 31 + 1) as u8;
                mn[j] = ((r * 11 + b * 3 + j * 5) % 19) as u8;
            }
            w_q5[off + 4..off + 16].copy_from_slice(&pack_k4_scales(sc, mn));
            for i in 0..32 {
                w_q5[off + 16 + i] = ((r * 19 + b * 23 + i * 29) & 0xff) as u8;
            }
            for i in 0..128 {
                w_q5[off + 48 + i] =
                    (((r * 13 + b * 19 + i * 5) & 0x0f) | (((r * 3 + i * 11) & 0x0f) << 4)) as u8;
            }
        }
    }
    let mut exp_q5 = vec![0.0f32; gemv_m * gemv_n];
    for mi in 0..gemv_m {
        let xm = &x_f32[mi * gemv_k..(mi + 1) * gemv_k];
        for r in 0..gemv_n {
            exp_q5[mi * gemv_n + r] = q5_k_dot(&w_q5[r * q5_row_bytes..(r + 1) * q5_row_bytes], xm);
        }
    }
    let d_w_q5 = GpuBuffer::alloc(&rt, w_q5.len()).unwrap();
    d_w_q5
        .copy_from_slice_async(0, &w_q5, stream.raw())
        .unwrap();
    kernels
        .launch_gemv_q5_k(
            stream.raw(),
            Sm89GemvParams {
                x: d_x.dev_ptr(),
                w: d_w_q5.dev_ptr(),
                y: d_y.dev_ptr(),
                m: gemv_m as u32,
                n: gemv_n as u32,
                k: gemv_k as u32,
                x_dtype: DType::F32,
                y_dtype: DType::F32,
            },
        )
        .unwrap();
    kernels
        .launch_dequant_q5_k(
            stream.raw(),
            Sm89DequantParams {
                w: d_w_q5.dev_ptr(),
                dst: d_deq.dev_ptr(),
                row_start: 0,
                num_rows: gemv_n as u32,
                k: gemv_k as u32,
                dst_f16: false,
            },
        )
        .unwrap();
    d_y.copy_to_slice_async(0, &mut got_y, stream.raw())
        .unwrap();
    d_deq
        .copy_to_slice_async(0, &mut got_deq_bf16, stream.raw())
        .unwrap();
    stream.synchronize().unwrap();
    let (cos_q5, err_q5) = cos_sim_and_max_abs(&exp_q5, &got_y);
    eprintln!("sm89_gemv_q5_k: cos={cos_q5:.7} max_abs={err_q5:.3e}");
    assert!(cos_q5 >= 0.9999 && err_q5 < 2e-3);
    let mut exp_deq_q5 = vec![0.0f32; gemv_n * gemv_k];
    for r in 0..gemv_n {
        dequant_q5_k_row(
            &w_q5[r * q5_row_bytes..(r + 1) * q5_row_bytes],
            &mut exp_deq_q5[r * gemv_k..(r + 1) * gemv_k],
        )
        .unwrap();
    }
    let got_deq_q5: Vec<f32> = got_deq_bf16.iter().copied().map(bf16_to_f32).collect();
    let (cos_dq5, _) = cos_sim_and_max_abs(&exp_deq_q5, &got_deq_q5);
    assert!(cos_dq5 >= 0.9999);

    let q6_row_bytes = (gemv_k / Q6_K_BLOCK_ELEMS) * Q6_K_BLOCK_BYTES;
    let mut w_q6 = vec![0u8; gemv_n * q6_row_bytes];
    for r in 0..gemv_n {
        for b in 0..(gemv_k / 256) {
            let off = r * q6_row_bytes + b * 210;
            for i in 0..128 {
                w_q6[off + i] =
                    (((r * 7 + b * 11 + i * 5) & 0x0f) | (((r * 13 + i * 3) & 0x0f) << 4)) as u8;
            }
            for i in 0..64 {
                w_q6[off + 128 + i] = ((r * 17 + b * 29 + i * 23) & 0xff) as u8;
            }
            for i in 0..16 {
                w_q6[off + 192 + i] = ((((r * 5 + b * 7 + i * 11) % 41) as i32 - 20) as i8) as u8;
            }
            let d = f32_to_f16(0.012).to_le_bytes();
            w_q6[off + 208] = d[0];
            w_q6[off + 209] = d[1];
        }
    }
    let mut exp_q6 = vec![0.0f32; gemv_m * gemv_n];
    for mi in 0..gemv_m {
        let xm = &x_f32[mi * gemv_k..(mi + 1) * gemv_k];
        for r in 0..gemv_n {
            exp_q6[mi * gemv_n + r] = q6_k_dot(&w_q6[r * q6_row_bytes..(r + 1) * q6_row_bytes], xm);
        }
    }
    let d_w_q6 = GpuBuffer::alloc(&rt, w_q6.len()).unwrap();
    d_w_q6
        .copy_from_slice_async(0, &w_q6, stream.raw())
        .unwrap();
    kernels
        .launch_gemv_q6_k(
            stream.raw(),
            Sm89GemvParams {
                x: d_x.dev_ptr(),
                w: d_w_q6.dev_ptr(),
                y: d_y.dev_ptr(),
                m: gemv_m as u32,
                n: gemv_n as u32,
                k: gemv_k as u32,
                x_dtype: DType::F32,
                y_dtype: DType::F32,
            },
        )
        .unwrap();
    kernels
        .launch_dequant_q6_k(
            stream.raw(),
            Sm89DequantParams {
                w: d_w_q6.dev_ptr(),
                dst: d_deq.dev_ptr(),
                row_start: 0,
                num_rows: gemv_n as u32,
                k: gemv_k as u32,
                dst_f16: false,
            },
        )
        .unwrap();
    d_y.copy_to_slice_async(0, &mut got_y, stream.raw())
        .unwrap();
    d_deq
        .copy_to_slice_async(0, &mut got_deq_bf16, stream.raw())
        .unwrap();
    stream.synchronize().unwrap();
    let (cos_q6, err_q6) = cos_sim_and_max_abs(&exp_q6, &got_y);
    eprintln!("sm89_gemv_q6_k: cos={cos_q6:.7} max_abs={err_q6:.3e}");
    assert!(cos_q6 >= 0.9999 && err_q6 < 2e-3);
    let mut exp_deq_q6 = vec![0.0f32; gemv_n * gemv_k];
    for r in 0..gemv_n {
        dequant_q6_k_row(
            &w_q6[r * q6_row_bytes..(r + 1) * q6_row_bytes],
            &mut exp_deq_q6[r * gemv_k..(r + 1) * gemv_k],
        )
        .unwrap();
    }
    let got_deq_q6: Vec<f32> = got_deq_bf16.iter().copied().map(bf16_to_f32).collect();
    let (cos_dq6, _) = cos_sim_and_max_abs(&exp_deq_q6, &got_deq_q6);
    assert!(cos_dq6 >= 0.9999);

    let mx_row_bytes = (gemv_k / MXFP4_BLOCK_ELEMS) * MXFP4_BLOCK_BYTES;
    let mut w_mx = vec![0u8; gemv_n * mx_row_bytes];
    let mut exp_deq_mx = vec![0.0f32; gemv_n * gemv_k];
    for r in 0..gemv_n {
        for b in 0..(gemv_k / 32) {
            let off = r * mx_row_bytes + b * 17;
            let e = 123 + ((r + b) % 5) as u8;
            w_mx[off] = e;
            let sc = e8m0_to_f32(e);
            for i in 0..16 {
                let lo = ((r * 11 + b * 7 + i * 3) & 0x0f) as u8;
                let hi = ((r * 5 + b * 13 + i * 9) & 0x0f) as u8;
                w_mx[off + 1 + i] = lo | (hi << 4);
                exp_deq_mx[r * gemv_k + b * 32 + i] = sc * e2m1_to_f32_host(lo);
                exp_deq_mx[r * gemv_k + b * 32 + 16 + i] = sc * e2m1_to_f32_host(hi);
            }
        }
    }
    let mut exp_mx = vec![0.0f32; gemv_m * gemv_n];
    for mi in 0..gemv_m {
        let xm = &x_f32[mi * gemv_k..(mi + 1) * gemv_k];
        for r in 0..gemv_n {
            exp_mx[mi * gemv_n + r] =
                mxfp4_dot(&w_mx[r * mx_row_bytes..(r + 1) * mx_row_bytes], xm);
        }
    }
    let d_w_mx = GpuBuffer::alloc(&rt, w_mx.len()).unwrap();
    d_w_mx
        .copy_from_slice_async(0, &w_mx, stream.raw())
        .unwrap();
    kernels
        .launch_gemv_mxfp4(
            stream.raw(),
            Sm89GemvParams {
                x: d_x.dev_ptr(),
                w: d_w_mx.dev_ptr(),
                y: d_y.dev_ptr(),
                m: gemv_m as u32,
                n: gemv_n as u32,
                k: gemv_k as u32,
                x_dtype: DType::F32,
                y_dtype: DType::F32,
            },
        )
        .unwrap();
    kernels
        .launch_dequant_mxfp4(
            stream.raw(),
            Sm89DequantParams {
                w: d_w_mx.dev_ptr(),
                dst: d_deq.dev_ptr(),
                row_start: 0,
                num_rows: gemv_n as u32,
                k: gemv_k as u32,
                dst_f16: false,
            },
        )
        .unwrap();
    d_y.copy_to_slice_async(0, &mut got_y, stream.raw())
        .unwrap();
    d_deq
        .copy_to_slice_async(0, &mut got_deq_bf16, stream.raw())
        .unwrap();
    stream.synchronize().unwrap();
    let (cos_mx, err_mx) = cos_sim_and_max_abs(&exp_mx, &got_y);
    eprintln!("sm89_gemv_mxfp4: cos={cos_mx:.7} max_abs={err_mx:.3e}");
    assert!(cos_mx >= 0.9999 && err_mx < 1e-3);
    let got_deq_mx: Vec<f32> = got_deq_bf16.iter().copied().map(bf16_to_f32).collect();
    let (cos_dmx, _) = cos_sim_and_max_abs(&exp_deq_mx, &got_deq_mx);
    assert!(cos_dmx >= 0.9999);

    for ggml_interleaved in [false, true] {
        let nv_row_bytes = (gemv_k / 16) * 9;
        let mut w_nv = vec![0u8; gemv_n * nv_row_bytes];
        let mut exp_deq_nv = vec![0.0f32; gemv_n * gemv_k];
        let w_scale = 0.0625f32;
        for r in 0..gemv_n {
            if ggml_interleaved {
                for c64 in 0..(gemv_k / 64) {
                    let blk = r * nv_row_bytes + c64 * 36;
                    for s in 0..4 {
                        let sb = 0x30u8 + ((r + c64 + s) % 9) as u8;
                        w_nv[blk + s] = sb;
                        let sc = ue4m3_to_f32_host(sb) * w_scale;
                        for j in 0..8 {
                            let lo = ((r * 7 + c64 * 11 + s * 5 + j * 3) & 0x0f) as u8;
                            let hi = ((r * 13 + c64 * 3 + s * 7 + j * 5) & 0x0f) as u8;
                            w_nv[blk + 4 + s * 8 + j] = lo | (hi << 4);
                            exp_deq_nv[r * gemv_k + (c64 * 4 + s) * 16 + j] =
                                sc * e2m1_to_f32_host(lo);
                            exp_deq_nv[r * gemv_k + (c64 * 4 + s) * 16 + 8 + j] =
                                sc * e2m1_to_f32_host(hi);
                        }
                    }
                }
            } else {
                for g16 in 0..(gemv_k / 16) {
                    let blk = r * nv_row_bytes + g16 * 9;
                    let sb = 0x30u8 + ((r + g16) % 9) as u8;
                    w_nv[blk] = sb;
                    let sc = ue4m3_to_f32_host(sb) * w_scale;
                    for j in 0..8 {
                        let lo = ((r * 7 + g16 * 5 + j * 3) & 0x0f) as u8;
                        let hi = ((r * 11 + g16 * 3 + j * 5) & 0x0f) as u8;
                        w_nv[blk + 1 + j] = lo | (hi << 4);
                        exp_deq_nv[r * gemv_k + g16 * 16 + 2 * j] = sc * e2m1_to_f32_host(lo);
                        exp_deq_nv[r * gemv_k + g16 * 16 + 2 * j + 1] = sc * e2m1_to_f32_host(hi);
                    }
                }
            }
        }
        let mut exp_nv = vec![0.0f32; gemv_m * gemv_n];
        for mi in 0..gemv_m {
            for r in 0..gemv_n {
                exp_nv[mi * gemv_n + r] = (0..gemv_k)
                    .map(|c| exp_deq_nv[r * gemv_k + c] * x_f32[mi * gemv_k + c])
                    .sum();
            }
        }
        let d_w_nv = GpuBuffer::alloc(&rt, w_nv.len()).unwrap();
        d_w_nv
            .copy_from_slice_async(0, &w_nv, stream.raw())
            .unwrap();
        kernels
            .launch_gemv_nvfp4(
                stream.raw(),
                Sm89NvFp4GemvParams {
                    x: d_x.dev_ptr(),
                    w: d_w_nv.dev_ptr(),
                    y: d_y.dev_ptr(),
                    m: gemv_m as u32,
                    n: gemv_n as u32,
                    k: gemv_k as u32,
                    x_dtype: DType::F32,
                    y_dtype: DType::F32,
                    ggml_interleaved,
                    w_scale,
                },
            )
            .unwrap();
        kernels
            .launch_dequant_nvfp4(
                stream.raw(),
                Sm89NvFp4DequantParams {
                    w: d_w_nv.dev_ptr(),
                    dst: d_deq.dev_ptr(),
                    row_start: 0,
                    num_rows: gemv_n as u32,
                    k: gemv_k as u32,
                    dst_f16: false,
                    ggml_interleaved,
                    w_scale,
                },
            )
            .unwrap();
        d_y.copy_to_slice_async(0, &mut got_y, stream.raw())
            .unwrap();
        d_deq
            .copy_to_slice_async(0, &mut got_deq_bf16, stream.raw())
            .unwrap();
        stream.synchronize().unwrap();
        let (cos_nv, err_nv) = cos_sim_and_max_abs(&exp_nv, &got_y);
        eprintln!(
            "sm89_gemv_nvfp4 (ggml={ggml_interleaved}): cos={cos_nv:.7} max_abs={err_nv:.3e}"
        );
        assert!(cos_nv >= 0.9999 && err_nv < 1e-3);
        let got_deq_nv: Vec<f32> = got_deq_bf16.iter().copied().map(bf16_to_f32).collect();
        let (cos_dnv, _) = cos_sim_and_max_abs(&exp_deq_nv, &got_deq_nv);
        assert!(cos_dnv >= 0.9999);
    }

    let rms_rows = 11usize;
    let rms_dim = 512usize;
    let rms_eps = 1e-5f32;
    let rms_x: Vec<f32> = (0..rms_rows * rms_dim)
        .map(|_| lcg_next(&mut rng))
        .collect();
    let rms_w: Vec<f32> = (0..rms_dim)
        .map(|_| 0.5 + 0.5 * lcg_next(&mut rng))
        .collect();
    let mut exp_rms = vec![0.0f32; rms_rows * rms_dim];
    for r in 0..rms_rows {
        let row = &rms_x[r * rms_dim..(r + 1) * rms_dim];
        let sq: f32 = row.iter().map(|v| v * v).sum();
        let inv = 1.0 / (sq / (rms_dim as f32) + rms_eps).sqrt();
        for c in 0..rms_dim {
            exp_rms[r * rms_dim + c] = bf16_to_f32(f32_to_bf16(row[c] * inv * rms_w[c]));
        }
    }
    let d_rx = GpuBuffer::alloc(&rt, rms_x.len() * 4).unwrap();
    let d_rw = GpuBuffer::alloc(&rt, rms_w.len() * 4).unwrap();
    let d_ro = GpuBuffer::alloc_zeroed(&rt, exp_rms.len() * 2, stream.raw()).unwrap();
    d_rx.copy_from_slice_async(0, &rms_x, stream.raw()).unwrap();
    d_rw.copy_from_slice_async(0, &rms_w, stream.raw()).unwrap();
    kernels
        .launch_rmsnorm_f32_bf16(
            stream.raw(),
            Sm89RmsNormParams {
                x: d_rx.dev_ptr(),
                weight: d_rw.dev_ptr(),
                out: d_ro.dev_ptr(),
                rows: rms_rows as u32,
                hidden_size: rms_dim as u32,
                x_is_bf16: false,
                w_is_bf16: false,
                eps: rms_eps,
            },
        )
        .unwrap();
    let mut got_rms_u16 = vec![0u16; exp_rms.len()];
    d_ro.copy_to_slice_async(0, &mut got_rms_u16, stream.raw())
        .unwrap();
    stream.synchronize().unwrap();
    let got_rms: Vec<f32> = got_rms_u16.into_iter().map(bf16_to_f32).collect();
    let (cos_rms, err_rms) = cos_sim_and_max_abs(&exp_rms, &got_rms);
    eprintln!("sm89_rmsnorm_f32_bf16: cos={cos_rms:.7} max_abs={err_rms:.3e}");
    assert!(cos_rms >= 0.9999 && err_rms < 1e-2);

    let ph_toks = 5usize;
    let ph_heads = 8usize;
    let ph_dim = 128usize;
    let ph_w: Vec<f32> = (0..ph_dim)
        .map(|_| 0.75 + 0.25 * lcg_next(&mut rng))
        .collect();
    let ph_in: Vec<u16> = (0..ph_toks * ph_heads * ph_dim)
        .map(|_| f32_to_bf16(lcg_next(&mut rng)))
        .collect();
    let mut exp_ph = vec![0.0f32; ph_in.len()];
    for item in 0..(ph_toks * ph_heads) {
        let sl = &ph_in[item * ph_dim..(item + 1) * ph_dim];
        let sq: f32 = sl.iter().map(|&b| bf16_to_f32(b).powi(2)).sum();
        let inv = 1.0 / (sq / (ph_dim as f32) + rms_eps).sqrt();
        for d in 0..ph_dim {
            exp_ph[item * ph_dim + d] =
                bf16_to_f32(f32_to_bf16(bf16_to_f32(sl[d]) * inv * ph_w[d]));
        }
    }
    let d_ph_x = GpuBuffer::alloc(&rt, ph_in.len() * 2).unwrap();
    let d_ph_w = GpuBuffer::alloc(&rt, ph_w.len() * 4).unwrap();
    d_ph_x
        .copy_from_slice_async(0, &ph_in, stream.raw())
        .unwrap();
    d_ph_w
        .copy_from_slice_async(0, &ph_w, stream.raw())
        .unwrap();
    kernels
        .launch_rmsnorm_per_head_bf16(
            stream.raw(),
            Sm89PerHeadRmsNormParams {
                x: d_ph_x.dev_ptr(),
                weight: d_ph_w.dev_ptr(),
                num_tokens: ph_toks as u32,
                num_heads: ph_heads as u32,
                head_dim: ph_dim as u32,
                w_is_bf16: false,
                eps: rms_eps,
            },
        )
        .unwrap();
    let mut got_ph_u16 = vec![0u16; ph_in.len()];
    d_ph_x
        .copy_to_slice_async(0, &mut got_ph_u16, stream.raw())
        .unwrap();
    stream.synchronize().unwrap();
    let got_ph: Vec<f32> = got_ph_u16.into_iter().map(bf16_to_f32).collect();
    let (cos_ph, err_ph) = cos_sim_and_max_abs(&exp_ph, &got_ph);
    assert!(cos_ph >= 0.9999 && err_ph < 1e-2);

    let rope_toks = 4usize;
    let rope_qh = 8usize;
    let rope_kvh = 2usize;
    let rope_hd = 128usize;
    let rope_theta = 10000.0f32;
    let q_init: Vec<u16> = (0..rope_toks * rope_qh * rope_hd)
        .map(|_| f32_to_bf16(lcg_next(&mut rng)))
        .collect();
    let k_init: Vec<u16> = (0..rope_toks * rope_kvh * rope_hd)
        .map(|_| f32_to_bf16(lcg_next(&mut rng)))
        .collect();
    let mut exp_rope_q: Vec<f32> = q_init.iter().copied().map(bf16_to_f32).collect();
    let mut exp_rope_k: Vec<f32> = k_init.iter().copied().map(bf16_to_f32).collect();
    let half = rope_hd / 2;
    for tok in 0..rope_toks {
        let pos = (5 + tok) as f32;
        for h in 0..rope_qh {
            let base = (tok * rope_qh + h) * rope_hd;
            for p in 0..half {
                let angle = pos * rope_theta.powf(-((2 * p) as f32) / (rope_hd as f32));
                let (s, c) = angle.sin_cos();
                let x0 = exp_rope_q[base + p];
                let x1 = exp_rope_q[base + p + half];
                exp_rope_q[base + p] = bf16_to_f32(f32_to_bf16(x0 * c - x1 * s));
                exp_rope_q[base + p + half] = bf16_to_f32(f32_to_bf16(x0 * s + x1 * c));
            }
        }
        for h in 0..rope_kvh {
            let base = (tok * rope_kvh + h) * rope_hd;
            for p in 0..half {
                let angle = pos * rope_theta.powf(-((2 * p) as f32) / (rope_hd as f32));
                let (s, c) = angle.sin_cos();
                let x0 = exp_rope_k[base + p];
                let x1 = exp_rope_k[base + p + half];
                exp_rope_k[base + p] = bf16_to_f32(f32_to_bf16(x0 * c - x1 * s));
                exp_rope_k[base + p + half] = bf16_to_f32(f32_to_bf16(x0 * s + x1 * c));
            }
        }
    }
    let d_rq = GpuBuffer::alloc(&rt, q_init.len() * 2).unwrap();
    let d_rk = GpuBuffer::alloc(&rt, k_init.len() * 2).unwrap();
    d_rq.copy_from_slice_async(0, &q_init, stream.raw())
        .unwrap();
    d_rk.copy_from_slice_async(0, &k_init, stream.raw())
        .unwrap();
    kernels
        .launch_rope_neox_bf16(
            stream.raw(),
            Sm89RopeNeoxParams {
                q: d_rq.dev_ptr(),
                k: Some(d_rk.dev_ptr()),
                positions: None,
                num_tokens: rope_toks as u32,
                num_q_heads: rope_qh as u32,
                num_kv_heads: rope_kvh as u32,
                head_dim: rope_hd as u32,
                rotary_dim: rope_hd as u32,
                pos_offset: 5,
                rope_theta,
            },
        )
        .unwrap();
    let mut got_rq = vec![0u16; q_init.len()];
    let mut got_rk = vec![0u16; k_init.len()];
    d_rq.copy_to_slice_async(0, &mut got_rq, stream.raw())
        .unwrap();
    d_rk.copy_to_slice_async(0, &mut got_rk, stream.raw())
        .unwrap();
    stream.synchronize().unwrap();
    let got_rq_f: Vec<f32> = got_rq.into_iter().map(bf16_to_f32).collect();
    let got_rk_f: Vec<f32> = got_rk.into_iter().map(bf16_to_f32).collect();
    let (cos_rq, err_rq) = cos_sim_and_max_abs(&exp_rope_q, &got_rq_f);
    let (cos_rk, err_rk) = cos_sim_and_max_abs(&exp_rope_k, &got_rk_f);
    eprintln!("sm89_rope_neox_bf16: cos_q={cos_rq:.7} cos_k={cos_rk:.7} max_abs={err_rq:.3e}");
    assert!(cos_rq >= 0.9999 && err_rq < 1e-2);
    assert!(cos_rk >= 0.9999 && err_rk < 1e-2);

    let sw_n = 1037usize;
    let gate_bf16: Vec<u16> = (0..sw_n).map(|_| f32_to_bf16(lcg_next(&mut rng))).collect();
    let up_bf16: Vec<u16> = (0..sw_n).map(|_| f32_to_bf16(lcg_next(&mut rng))).collect();
    let exp_sw: Vec<f32> = gate_bf16
        .iter()
        .zip(up_bf16.iter())
        .map(|(&gb, &ub)| {
            let g = bf16_to_f32(gb);
            let u = bf16_to_f32(ub);
            bf16_to_f32(f32_to_bf16((g / (1.0 + (-g).exp())) * u))
        })
        .collect();
    let exp_res: Vec<f32> = gate_bf16
        .iter()
        .zip(up_bf16.iter())
        .map(|(&ab, &bb)| bf16_to_f32(f32_to_bf16(bf16_to_f32(ab) + 0.5 * bf16_to_f32(bb))))
        .collect();
    let d_gate = GpuBuffer::alloc(&rt, sw_n * 2).unwrap();
    let d_up = GpuBuffer::alloc(&rt, sw_n * 2).unwrap();
    let d_sw = GpuBuffer::alloc_zeroed(&rt, sw_n * 2, stream.raw()).unwrap();
    let d_res = GpuBuffer::alloc_zeroed(&rt, sw_n * 2, stream.raw()).unwrap();
    d_gate
        .copy_from_slice_async(0, &gate_bf16, stream.raw())
        .unwrap();
    d_up.copy_from_slice_async(0, &up_bf16, stream.raw())
        .unwrap();
    kernels
        .launch_swiglu_bf16(
            stream.raw(),
            d_gate.dev_ptr(),
            d_up.dev_ptr(),
            d_sw.dev_ptr(),
            sw_n as u32,
        )
        .unwrap();
    kernels
        .launch_add_residual_bf16(
            stream.raw(),
            d_res.dev_ptr(),
            d_gate.dev_ptr(),
            d_up.dev_ptr(),
            0.5,
            sw_n as u32,
        )
        .unwrap();
    let mut got_sw = vec![0u16; sw_n];
    let mut got_res = vec![0u16; sw_n];
    d_sw.copy_to_slice_async(0, &mut got_sw, stream.raw())
        .unwrap();
    d_res
        .copy_to_slice_async(0, &mut got_res, stream.raw())
        .unwrap();
    stream.synchronize().unwrap();
    let (cos_sw, err_sw) = cos_sim_and_max_abs(
        &exp_sw,
        &got_sw.into_iter().map(bf16_to_f32).collect::<Vec<_>>(),
    );
    let (cos_res, err_res) = cos_sim_and_max_abs(
        &exp_res,
        &got_res.into_iter().map(bf16_to_f32).collect::<Vec<_>>(),
    );
    eprintln!("sm89_swiglu_bf16: cos={cos_sw:.7} max_abs={err_sw:.3e}");
    assert!(cos_sw >= 0.9999 && err_sw < 1e-2);
    assert!(cos_res >= 0.9999 && err_res < 1e-2);

    let vocab = 16usize;
    let emb_dim = 128usize;
    let tok_ids = [3u32, 0u32, 15u32, 99u32];
    let emb_q8_row = (emb_dim / 32) * 34;
    let w_emb_q8 = w_q8[..vocab * emb_q8_row].to_vec();
    let d_emb_q8 = GpuBuffer::alloc(&rt, w_emb_q8.len()).unwrap();
    let d_toks = GpuBuffer::alloc(&rt, tok_ids.len() * 4).unwrap();
    let d_emb_out =
        GpuBuffer::alloc_zeroed(&rt, tok_ids.len() * emb_dim * 2, stream.raw()).unwrap();
    d_emb_q8
        .copy_from_slice_async(0, &w_emb_q8, stream.raw())
        .unwrap();
    d_toks
        .copy_from_slice_async(0, &tok_ids, stream.raw())
        .unwrap();
    kernels
        .launch_embed_lookup_q8_0(
            stream.raw(),
            Sm89EmbedLookupParams {
                table: d_emb_q8.dev_ptr(),
                token_ids: d_toks.dev_ptr(),
                out: d_emb_out.dev_ptr(),
                num_tokens: tok_ids.len() as u32,
                hidden_size: emb_dim as u32,
                vocab_size: vocab as u32,
            },
        )
        .unwrap();
    let mut got_emb = vec![0u16; tok_ids.len() * emb_dim];
    d_emb_out
        .copy_to_slice_async(0, &mut got_emb, stream.raw())
        .unwrap();
    stream.synchronize().unwrap();
    for (ti, &id) in tok_ids.iter().enumerate() {
        if (id as usize) < vocab {
            let mut row_f = vec![0.0f32; emb_dim];
            dequant_q8_0_row(
                &w_emb_q8[(id as usize) * emb_q8_row..(id as usize + 1) * emb_q8_row],
                &mut row_f,
            )
            .unwrap();
            let got_f: Vec<f32> = got_emb[ti * emb_dim..(ti + 1) * emb_dim]
                .iter()
                .copied()
                .map(bf16_to_f32)
                .collect();
            let (cos_e, err_e) = cos_sim_and_max_abs(&row_f, &got_f);
            assert!(cos_e >= 0.9999 && err_e < 1e-2);
        } else {
            assert!(
                got_emb[ti * emb_dim..(ti + 1) * emb_dim]
                    .iter()
                    .all(|&v| v == 0)
            );
        }
    }

    let w_emb_bf16 = w_bf16[..vocab * emb_dim].to_vec();
    let w_emb_f16 = w_f16[..vocab * emb_dim].to_vec();
    let d_emb_bf16 = GpuBuffer::alloc(&rt, w_emb_bf16.len() * 2).unwrap();
    let d_emb_f16 = GpuBuffer::alloc(&rt, w_emb_f16.len() * 2).unwrap();
    d_emb_bf16
        .copy_from_slice_async(0, &w_emb_bf16, stream.raw())
        .unwrap();
    d_emb_f16
        .copy_from_slice_async(0, &w_emb_f16, stream.raw())
        .unwrap();

    kernels
        .launch_embed_lookup_bf16(
            stream.raw(),
            Sm89EmbedLookupParams {
                table: d_emb_bf16.dev_ptr(),
                token_ids: d_toks.dev_ptr(),
                out: d_emb_out.dev_ptr(),
                num_tokens: tok_ids.len() as u32,
                hidden_size: emb_dim as u32,
                vocab_size: vocab as u32,
            },
        )
        .unwrap();
    d_emb_out
        .copy_to_slice_async(0, &mut got_emb, stream.raw())
        .unwrap();
    stream.synchronize().unwrap();
    for (ti, &id) in tok_ids.iter().enumerate() {
        if (id as usize) < vocab {
            assert_eq!(
                &got_emb[ti * emb_dim..(ti + 1) * emb_dim],
                &w_emb_bf16[(id as usize) * emb_dim..(id as usize + 1) * emb_dim]
            );
        } else {
            assert!(
                got_emb[ti * emb_dim..(ti + 1) * emb_dim]
                    .iter()
                    .all(|&v| v == 0)
            );
        }
    }

    kernels
        .launch_embed_lookup_f16(
            stream.raw(),
            Sm89EmbedLookupParams {
                table: d_emb_f16.dev_ptr(),
                token_ids: d_toks.dev_ptr(),
                out: d_emb_out.dev_ptr(),
                num_tokens: tok_ids.len() as u32,
                hidden_size: emb_dim as u32,
                vocab_size: vocab as u32,
            },
        )
        .unwrap();
    d_emb_out
        .copy_to_slice_async(0, &mut got_emb, stream.raw())
        .unwrap();
    stream.synchronize().unwrap();
    for (ti, &id) in tok_ids.iter().enumerate() {
        if (id as usize) < vocab {
            let exp_f: Vec<f32> = w_emb_f16[(id as usize) * emb_dim..(id as usize + 1) * emb_dim]
                .iter()
                .copied()
                .map(|h| bf16_to_f32(f32_to_bf16(f16_to_f32(h))))
                .collect();
            let got_f: Vec<f32> = got_emb[ti * emb_dim..(ti + 1) * emb_dim]
                .iter()
                .copied()
                .map(bf16_to_f32)
                .collect();
            assert_eq!(exp_f, got_f);
        } else {
            assert!(
                got_emb[ti * emb_dim..(ti + 1) * emb_dim]
                    .iter()
                    .all(|&v| v == 0)
            );
        }
    }

    for &head_dim in &[64usize, 128, 256] {
        let num_q_heads = 8usize;
        let num_kv_heads = 2usize;
        let past_len = 13usize;
        let q_len = 23usize;
        let total_kv = past_len + q_len;
        let scale = 1.0 / (head_dim as f32).sqrt();

        let q_bf16: Vec<u16> = (0..q_len * num_q_heads * head_dim)
            .map(|_| f32_to_bf16(lcg_next(&mut rng) * 0.5))
            .collect();
        let k_all: Vec<u16> = (0..total_kv * num_kv_heads * head_dim)
            .map(|_| f32_to_bf16(lcg_next(&mut rng) * 0.5))
            .collect();
        let v_all: Vec<u16> = (0..total_kv * num_kv_heads * head_dim)
            .map(|_| f32_to_bf16(lcg_next(&mut rng) * 0.5))
            .collect();

        let mut exp_prefill = vec![0.0f32; q_len * num_q_heads * head_dim];
        let gqa = num_q_heads / num_kv_heads;
        for tq in 0..q_len {
            let kv_end = past_len + tq + 1;
            for qh in 0..num_q_heads {
                let kvh = qh / gqa;
                let q_off = (tq * num_q_heads + qh) * head_dim;
                let mut scores = vec![0.0f32; kv_end];
                let mut m_max = f32::NEG_INFINITY;
                for (tk, score_slot) in scores.iter_mut().enumerate() {
                    let k_off = (tk * num_kv_heads + kvh) * head_dim;
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += bf16_to_f32(q_bf16[q_off + d]) * bf16_to_f32(k_all[k_off + d]);
                    }
                    let sc = dot * scale;
                    *score_slot = sc;
                    if sc > m_max {
                        m_max = sc;
                    }
                }
                let mut sum_exp = 0.0f32;
                for s in &mut scores {
                    *s = (*s - m_max).exp();
                    sum_exp += *s;
                }
                for d in 0..head_dim {
                    let mut acc = 0.0f32;
                    for (tk, &w) in scores.iter().enumerate() {
                        let v_off = (tk * num_kv_heads + kvh) * head_dim;
                        acc += w * bf16_to_f32(v_all[v_off + d]);
                    }
                    exp_prefill[q_off + d] = acc / sum_exp;
                }
            }
        }

        let d_q = GpuBuffer::alloc(&rt, q_bf16.len() * 2).unwrap();
        let d_kin = GpuBuffer::alloc(&rt, k_all.len() * 2).unwrap();
        let d_vin = GpuBuffer::alloc(&rt, v_all.len() * 2).unwrap();
        let d_kc = GpuBuffer::alloc_zeroed(&rt, k_all.len() * 2, stream.raw()).unwrap();
        let d_vc = GpuBuffer::alloc_zeroed(&rt, v_all.len() * 2, stream.raw()).unwrap();
        let d_out_pre = GpuBuffer::alloc_zeroed(&rt, q_bf16.len() * 2, stream.raw()).unwrap();
        let d_out_dec = GpuBuffer::alloc_zeroed(&rt, q_bf16.len() * 2, stream.raw()).unwrap();

        d_q.copy_from_slice_async(0, &q_bf16, stream.raw()).unwrap();
        d_kin
            .copy_from_slice_async(0, &k_all, stream.raw())
            .unwrap();
        d_vin
            .copy_from_slice_async(0, &v_all, stream.raw())
            .unwrap();

        kernels
            .launch_kv_append_bf16(
                stream.raw(),
                Sm89KvAppendParams {
                    k_in: d_kin.dev_ptr(),
                    v_in: d_vin.dev_ptr(),
                    k_cache: d_kc.dev_ptr(),
                    v_cache: d_vc.dev_ptr(),
                    block_table: None,
                    num_tokens: total_kv as u32,
                    num_kv_heads: num_kv_heads as u32,
                    head_dim: head_dim as u32,
                    page_size: 0,
                    start_pos: 0,
                },
            )
            .unwrap();

        kernels
            .launch_flash_attn_prefill_bf16(
                stream.raw(),
                Sm89FlashAttnParams {
                    q: d_q.dev_ptr(),
                    k_cache: d_kc.dev_ptr(),
                    v_cache: d_vc.dev_ptr(),
                    block_table: None,
                    out: d_out_pre.dev_ptr(),
                    q_len: q_len as u32,
                    past_len: past_len as u32,
                    total_kv_len: total_kv as u32,
                    num_q_heads: num_q_heads as u32,
                    num_kv_heads: num_kv_heads as u32,
                    head_dim: head_dim as u32,
                    page_size: 0,
                    scale,
                    causal: true,
                },
            )
            .unwrap();

        kernels
            .launch_flash_attn_decode_bf16(
                stream.raw(),
                Sm89FlashAttnParams {
                    q: d_q.dev_ptr(),
                    k_cache: d_kc.dev_ptr(),
                    v_cache: d_vc.dev_ptr(),
                    block_table: None,
                    out: d_out_dec.dev_ptr(),
                    q_len: q_len as u32,
                    past_len: past_len as u32,
                    total_kv_len: total_kv as u32,
                    num_q_heads: num_q_heads as u32,
                    num_kv_heads: num_kv_heads as u32,
                    head_dim: head_dim as u32,
                    page_size: 0,
                    scale,
                    causal: true,
                },
            )
            .unwrap();

        let mut got_pre_u16 = vec![0u16; q_bf16.len()];
        let mut got_dec_u16 = vec![0u16; q_bf16.len()];
        d_out_pre
            .copy_to_slice_async(0, &mut got_pre_u16, stream.raw())
            .unwrap();
        d_out_dec
            .copy_to_slice_async(0, &mut got_dec_u16, stream.raw())
            .unwrap();
        stream.synchronize().unwrap();

        let got_pre: Vec<f32> = got_pre_u16.into_iter().map(bf16_to_f32).collect();
        let got_dec: Vec<f32> = got_dec_u16.into_iter().map(bf16_to_f32).collect();
        let (cos_pre, err_pre) = cos_sim_and_max_abs(&exp_prefill, &got_pre);
        let (cos_dec, err_dec) = cos_sim_and_max_abs(&exp_prefill, &got_dec);
        eprintln!(
            "sm89_flash_attn (hd={head_dim}): prefill cos={cos_pre:.7} max_abs={err_pre:.3e}; decode cos={cos_dec:.7} max_abs={err_dec:.3e}"
        );
        assert!(cos_pre >= 0.9999 && err_pre < 1e-2);
        assert!(cos_dec >= 0.9999 && err_dec < 1e-2);
    }
}
