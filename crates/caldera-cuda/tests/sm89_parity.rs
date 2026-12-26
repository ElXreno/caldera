#![forbid(unsafe_code)]

use caldera_cpu::{
    MXFP4_BLOCK_BYTES, MXFP4_BLOCK_ELEMS, Q4_K_BLOCK_BYTES, Q4_K_BLOCK_ELEMS, Q5_K_BLOCK_BYTES,
    Q5_K_BLOCK_ELEMS, Q6_K_BLOCK_BYTES, Q6_K_BLOCK_ELEMS, Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMS,
    bf16_to_f32, dequant_q4_k_row, dequant_q5_k_row, dequant_q6_k_row, dequant_q8_0_row,
    e8m0_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, mxfp4_dot, q4_k_dot, q5_k_dot, q6_k_dot,
    q8_0_dot,
};
use caldera_cuda::sm89::{
    SM89_KERNEL_COUNT, Sm89AddRmsNormParams, Sm89FlashAttnFp8PrefillParams,
    Sm89FlashAttnSplitKParams, Sm89GateUpSwigluParams, Sm89KvAppendFp8Params,
    Sm89NvFp4EmbedLookupParams, Sm89NvFp4GateUpSwigluParams, Sm89QkNormRopeKvAppendParams,
    Sm89RopeParams, choose_sm89_decode_splits,
};
use caldera_cuda::{
    CudaRuntime, GemmBackend, GemmExOp, GpuBuffer, KernelLibrary, KernelPackId, NvrtcApi,
    NvrtcGemmBackend, OwnedCuStream, PagedAttentionParams, SharedDeviceRuntime, Sm89DequantParams,
    Sm89EmbedLookupParams, Sm89FlashAttnParams, Sm89Fp8GemmParams, Sm89GemmParams, Sm89GemvParams,
    Sm89Kernels, Sm89KvAppendParams, Sm89NvFp4DequantParams, Sm89NvFp4GemvParams,
    Sm89PerHeadRmsNormParams, Sm89RmsNormParams, Sm89RopeNeoxParams, VRAM_BROKER_SLAB_BYTES,
    VramBrokerConfig, compile_sm89_ptx_and_cubin, default_vram_headroom_mib_for_total,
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
    assert_eq!(local_stats.len(), SM89_KERNEL_COUNT);
    assert_eq!(SM89_KERNEL_COUNT, 50);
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

    let m1_x_bf16: Vec<u16> = (0..gemv_k).map(|c| f32_to_bf16(x_f32[c])).collect();
    let m1_x_f32: Vec<f32> = m1_x_bf16.iter().copied().map(bf16_to_f32).collect();
    let d_m1_x = GpuBuffer::alloc(&rt, gemv_k * 2).unwrap();
    let d_m1_y = GpuBuffer::alloc_zeroed(&rt, gemv_n * 4, stream.raw()).unwrap();
    d_m1_x
        .copy_from_slice_async(0, &m1_x_bf16, stream.raw())
        .unwrap();

    let check_m1_gemv = |label: &str, exp: &[f32], d_y_buf: &GpuBuffer| {
        let mut got = vec![0.0f32; gemv_n];
        d_y_buf
            .copy_to_slice_async(0, &mut got, stream.raw())
            .unwrap();
        stream.synchronize().unwrap();
        let (cos, err) = cos_sim_and_max_abs(exp, &got);
        eprintln!("sm89_gemv_m1_{label}: cos={cos:.7} max_abs={err:.3e}");
        assert!(cos >= 0.9999 && err < 2e-3, "{label}: cos={cos} err={err}");
    };

    let exp_m1_bf16: Vec<f32> = (0..gemv_n)
        .map(|r| {
            (0..gemv_k)
                .map(|c| bf16_to_f32(w_bf16[r * gemv_k + c]) * m1_x_f32[c])
                .sum()
        })
        .collect();
    kernels
        .launch_gemv_bf16(
            stream.raw(),
            Sm89GemvParams {
                x: d_m1_x.dev_ptr(),
                w: d_w_bf16.dev_ptr(),
                y: d_m1_y.dev_ptr(),
                m: 1,
                n: gemv_n as u32,
                k: gemv_k as u32,
                x_dtype: DType::Bf16,
                y_dtype: DType::F32,
            },
        )
        .unwrap();
    check_m1_gemv("bf16", &exp_m1_bf16, &d_m1_y);

    let exp_m1_f16: Vec<f32> = (0..gemv_n)
        .map(|r| {
            (0..gemv_k)
                .map(|c| f16_to_f32(w_f16[r * gemv_k + c]) * m1_x_f32[c])
                .sum()
        })
        .collect();
    kernels
        .launch_gemv_f16(
            stream.raw(),
            Sm89GemvParams {
                x: d_m1_x.dev_ptr(),
                w: d_w_f16.dev_ptr(),
                y: d_m1_y.dev_ptr(),
                m: 1,
                n: gemv_n as u32,
                k: gemv_k as u32,
                x_dtype: DType::Bf16,
                y_dtype: DType::F32,
            },
        )
        .unwrap();
    check_m1_gemv("f16", &exp_m1_f16, &d_m1_y);

    let exp_m1_q8: Vec<f32> = (0..gemv_n)
        .map(|r| q8_0_dot(&w_q8[r * q8_row_bytes..(r + 1) * q8_row_bytes], &m1_x_f32))
        .collect();
    kernels
        .launch_gemv_q8_0(
            stream.raw(),
            Sm89GemvParams {
                x: d_m1_x.dev_ptr(),
                w: d_w_q8.dev_ptr(),
                y: d_m1_y.dev_ptr(),
                m: 1,
                n: gemv_n as u32,
                k: gemv_k as u32,
                x_dtype: DType::Bf16,
                y_dtype: DType::F32,
            },
        )
        .unwrap();
    check_m1_gemv("q8_0", &exp_m1_q8, &d_m1_y);

    let exp_m1_q4: Vec<f32> = (0..gemv_n)
        .map(|r| q4_k_dot(&w_q4[r * q4_row_bytes..(r + 1) * q4_row_bytes], &m1_x_f32))
        .collect();
    kernels
        .launch_gemv_q4_k(
            stream.raw(),
            Sm89GemvParams {
                x: d_m1_x.dev_ptr(),
                w: d_w_q4.dev_ptr(),
                y: d_m1_y.dev_ptr(),
                m: 1,
                n: gemv_n as u32,
                k: gemv_k as u32,
                x_dtype: DType::Bf16,
                y_dtype: DType::F32,
            },
        )
        .unwrap();
    check_m1_gemv("q4_k", &exp_m1_q4, &d_m1_y);

    let exp_m1_q5: Vec<f32> = (0..gemv_n)
        .map(|r| q5_k_dot(&w_q5[r * q5_row_bytes..(r + 1) * q5_row_bytes], &m1_x_f32))
        .collect();
    kernels
        .launch_gemv_q5_k(
            stream.raw(),
            Sm89GemvParams {
                x: d_m1_x.dev_ptr(),
                w: d_w_q5.dev_ptr(),
                y: d_m1_y.dev_ptr(),
                m: 1,
                n: gemv_n as u32,
                k: gemv_k as u32,
                x_dtype: DType::Bf16,
                y_dtype: DType::F32,
            },
        )
        .unwrap();
    check_m1_gemv("q5_k", &exp_m1_q5, &d_m1_y);

    let exp_m1_q6: Vec<f32> = (0..gemv_n)
        .map(|r| q6_k_dot(&w_q6[r * q6_row_bytes..(r + 1) * q6_row_bytes], &m1_x_f32))
        .collect();
    kernels
        .launch_gemv_q6_k(
            stream.raw(),
            Sm89GemvParams {
                x: d_m1_x.dev_ptr(),
                w: d_w_q6.dev_ptr(),
                y: d_m1_y.dev_ptr(),
                m: 1,
                n: gemv_n as u32,
                k: gemv_k as u32,
                x_dtype: DType::Bf16,
                y_dtype: DType::F32,
            },
        )
        .unwrap();
    check_m1_gemv("q6_k", &exp_m1_q6, &d_m1_y);

    let exp_m1_mx: Vec<f32> = (0..gemv_n)
        .map(|r| mxfp4_dot(&w_mx[r * mx_row_bytes..(r + 1) * mx_row_bytes], &m1_x_f32))
        .collect();
    kernels
        .launch_gemv_mxfp4(
            stream.raw(),
            Sm89GemvParams {
                x: d_m1_x.dev_ptr(),
                w: d_w_mx.dev_ptr(),
                y: d_m1_y.dev_ptr(),
                m: 1,
                n: gemv_n as u32,
                k: gemv_k as u32,
                x_dtype: DType::Bf16,
                y_dtype: DType::F32,
            },
        )
        .unwrap();
    check_m1_gemv("mxfp4", &exp_m1_mx, &d_m1_y);

    let gu_n = 19usize;
    let d_gu_out = GpuBuffer::alloc_zeroed(&rt, gu_n * 2, stream.raw()).unwrap();
    let check_gate_up_swiglu = |label: &str, g_vals: &[f32], u_vals: &[f32], d_out: &GpuBuffer| {
        let exp: Vec<f32> = (0..gu_n)
            .map(|r| {
                let g = g_vals[r];
                let u = u_vals[r];
                bf16_to_f32(f32_to_bf16((g / (1.0 + (-g).exp())) * u))
            })
            .collect();
        let mut got_u16 = vec![0u16; gu_n];
        d_out
            .copy_to_slice_async(0, &mut got_u16, stream.raw())
            .unwrap();
        stream.synchronize().unwrap();
        let got: Vec<f32> = got_u16.into_iter().map(bf16_to_f32).collect();
        let (cos, err) = cos_sim_and_max_abs(&exp, &got);
        eprintln!("sm89_gate_up_swiglu_{label}: cos={cos:.7} max_abs={err:.3e}");
        assert!(cos >= 0.9999 && err < 1e-2, "{label}: cos={cos} err={err}");
    };

    let up_off_elems = gu_n * gemv_k;
    kernels
        .launch_gemv_gate_up_swiglu_bf16(
            stream.raw(),
            Sm89GateUpSwigluParams {
                x: d_m1_x.dev_ptr(),
                w_gate: d_w_bf16.dev_ptr(),
                w_up: d_w_bf16.dev_ptr() + (up_off_elems * 2) as u64,
                out: d_gu_out.dev_ptr(),
                n: gu_n as u32,
                k: gemv_k as u32,
                x_dtype: DType::Bf16,
            },
        )
        .unwrap();
    check_gate_up_swiglu(
        "bf16",
        &exp_m1_bf16[..gu_n],
        &exp_m1_bf16[gu_n..2 * gu_n],
        &d_gu_out,
    );

    kernels
        .launch_gemv_gate_up_swiglu_f16(
            stream.raw(),
            Sm89GateUpSwigluParams {
                x: d_m1_x.dev_ptr(),
                w_gate: d_w_f16.dev_ptr(),
                w_up: d_w_f16.dev_ptr() + (up_off_elems * 2) as u64,
                out: d_gu_out.dev_ptr(),
                n: gu_n as u32,
                k: gemv_k as u32,
                x_dtype: DType::Bf16,
            },
        )
        .unwrap();
    check_gate_up_swiglu(
        "f16",
        &exp_m1_f16[..gu_n],
        &exp_m1_f16[gu_n..2 * gu_n],
        &d_gu_out,
    );

    kernels
        .launch_gemv_gate_up_swiglu_q8_0(
            stream.raw(),
            Sm89GateUpSwigluParams {
                x: d_m1_x.dev_ptr(),
                w_gate: d_w_q8.dev_ptr(),
                w_up: d_w_q8.dev_ptr() + (gu_n * q8_row_bytes) as u64,
                out: d_gu_out.dev_ptr(),
                n: gu_n as u32,
                k: gemv_k as u32,
                x_dtype: DType::Bf16,
            },
        )
        .unwrap();
    check_gate_up_swiglu(
        "q8_0",
        &exp_m1_q8[..gu_n],
        &exp_m1_q8[gu_n..2 * gu_n],
        &d_gu_out,
    );

    kernels
        .launch_gemv_gate_up_swiglu_q4_k(
            stream.raw(),
            Sm89GateUpSwigluParams {
                x: d_m1_x.dev_ptr(),
                w_gate: d_w_q4.dev_ptr(),
                w_up: d_w_q4.dev_ptr() + (gu_n * q4_row_bytes) as u64,
                out: d_gu_out.dev_ptr(),
                n: gu_n as u32,
                k: gemv_k as u32,
                x_dtype: DType::Bf16,
            },
        )
        .unwrap();
    check_gate_up_swiglu(
        "q4_k",
        &exp_m1_q4[..gu_n],
        &exp_m1_q4[gu_n..2 * gu_n],
        &d_gu_out,
    );

    kernels
        .launch_gemv_gate_up_swiglu_q5_k(
            stream.raw(),
            Sm89GateUpSwigluParams {
                x: d_m1_x.dev_ptr(),
                w_gate: d_w_q5.dev_ptr(),
                w_up: d_w_q5.dev_ptr() + (gu_n * q5_row_bytes) as u64,
                out: d_gu_out.dev_ptr(),
                n: gu_n as u32,
                k: gemv_k as u32,
                x_dtype: DType::Bf16,
            },
        )
        .unwrap();
    check_gate_up_swiglu(
        "q5_k",
        &exp_m1_q5[..gu_n],
        &exp_m1_q5[gu_n..2 * gu_n],
        &d_gu_out,
    );

    kernels
        .launch_gemv_gate_up_swiglu_q6_k(
            stream.raw(),
            Sm89GateUpSwigluParams {
                x: d_m1_x.dev_ptr(),
                w_gate: d_w_q6.dev_ptr(),
                w_up: d_w_q6.dev_ptr() + (gu_n * q6_row_bytes) as u64,
                out: d_gu_out.dev_ptr(),
                n: gu_n as u32,
                k: gemv_k as u32,
                x_dtype: DType::Bf16,
            },
        )
        .unwrap();
    check_gate_up_swiglu(
        "q6_k",
        &exp_m1_q6[..gu_n],
        &exp_m1_q6[gu_n..2 * gu_n],
        &d_gu_out,
    );

    kernels
        .launch_gemv_gate_up_swiglu_mxfp4(
            stream.raw(),
            Sm89GateUpSwigluParams {
                x: d_m1_x.dev_ptr(),
                w_gate: d_w_mx.dev_ptr(),
                w_up: d_w_mx.dev_ptr() + (gu_n * mx_row_bytes) as u64,
                out: d_gu_out.dev_ptr(),
                n: gu_n as u32,
                k: gemv_k as u32,
                x_dtype: DType::Bf16,
            },
        )
        .unwrap();
    check_gate_up_swiglu(
        "mxfp4",
        &exp_m1_mx[..gu_n],
        &exp_m1_mx[gu_n..2 * gu_n],
        &d_gu_out,
    );

    let nv_row_b = (gemv_k / 16) * 9;
    let mut w_nv_gu = vec![0u8; (2 * gu_n) * nv_row_b];
    let mut exp_nv_gu_deq = vec![0.0f32; (2 * gu_n) * gemv_k];
    for r in 0..(2 * gu_n) {
        for g16 in 0..(gemv_k / 16) {
            let blk = r * nv_row_b + g16 * 9;
            let sb = 0x30u8 + ((r + g16) % 7) as u8;
            w_nv_gu[blk] = sb;
            let sc = ue4m3_to_f32_host(sb) * 0.125;
            for j in 0..8 {
                let lo = ((r * 5 + g16 * 3 + j) & 0x0f) as u8;
                let hi = ((r * 9 + g16 * 7 + j * 3) & 0x0f) as u8;
                w_nv_gu[blk + 1 + j] = lo | (hi << 4);
                exp_nv_gu_deq[r * gemv_k + g16 * 16 + 2 * j] = sc * e2m1_to_f32_host(lo);
                exp_nv_gu_deq[r * gemv_k + g16 * 16 + 2 * j + 1] = sc * e2m1_to_f32_host(hi);
            }
        }
    }
    let exp_m1_nv_gu: Vec<f32> = (0..(2 * gu_n))
        .map(|r| {
            (0..gemv_k)
                .map(|c| exp_nv_gu_deq[r * gemv_k + c] * m1_x_f32[c])
                .sum()
        })
        .collect();
    let d_w_nv_gu = GpuBuffer::alloc(&rt, w_nv_gu.len()).unwrap();
    d_w_nv_gu
        .copy_from_slice_async(0, &w_nv_gu, stream.raw())
        .unwrap();
    kernels
        .launch_gemv_gate_up_swiglu_nvfp4(
            stream.raw(),
            Sm89NvFp4GateUpSwigluParams {
                x: d_m1_x.dev_ptr(),
                w_gate: d_w_nv_gu.dev_ptr(),
                w_up: d_w_nv_gu.dev_ptr() + (gu_n * nv_row_b) as u64,
                out: d_gu_out.dev_ptr(),
                n: gu_n as u32,
                k: gemv_k as u32,
                x_dtype: DType::Bf16,
                ggml_interleaved: false,
                w_scale: 0.125,
            },
        )
        .unwrap();
    check_gate_up_swiglu(
        "nvfp4",
        &exp_m1_nv_gu[..gu_n],
        &exp_m1_nv_gu[gu_n..2 * gu_n],
        &d_gu_out,
    );

    let emb_q_dim = 512usize;
    let emb_q_vocab = 8usize;
    let emb_q_toks = [2u32, 0u32, 7u32, 44u32];
    let d_emb_q_toks = GpuBuffer::alloc(&rt, emb_q_toks.len() * 4).unwrap();
    let d_emb_q_out =
        GpuBuffer::alloc_zeroed(&rt, emb_q_toks.len() * emb_q_dim * 2, stream.raw()).unwrap();
    d_emb_q_toks
        .copy_from_slice_async(0, &emb_q_toks, stream.raw())
        .unwrap();
    let check_quant_embed = |label: &str, exp_mat: &[f32]| {
        let mut got_u16 = vec![0u16; emb_q_toks.len() * emb_q_dim];
        d_emb_q_out
            .copy_to_slice_async(0, &mut got_u16, stream.raw())
            .unwrap();
        stream.synchronize().unwrap();
        for (ti, &id) in emb_q_toks.iter().enumerate() {
            if (id as usize) < emb_q_vocab {
                let exp_row: Vec<f32> = exp_mat
                    [(id as usize) * emb_q_dim..(id as usize + 1) * emb_q_dim]
                    .iter()
                    .copied()
                    .map(|v| bf16_to_f32(f32_to_bf16(v)))
                    .collect();
                let got_row: Vec<f32> = got_u16[ti * emb_q_dim..(ti + 1) * emb_q_dim]
                    .iter()
                    .copied()
                    .map(bf16_to_f32)
                    .collect();
                let (cos, err) = cos_sim_and_max_abs(&exp_row, &got_row);
                assert!(cos >= 0.9999 && err < 1e-3, "{label}: cos={cos} err={err}");
            } else {
                assert!(
                    got_u16[ti * emb_q_dim..(ti + 1) * emb_q_dim]
                        .iter()
                        .all(|&v| v == 0)
                );
            }
        }
    };
    let emb_p = |tbl: u64| Sm89EmbedLookupParams {
        table: tbl,
        token_ids: d_emb_q_toks.dev_ptr(),
        out: d_emb_q_out.dev_ptr(),
        num_tokens: emb_q_toks.len() as u32,
        hidden_size: emb_q_dim as u32,
        vocab_size: emb_q_vocab as u32,
    };
    kernels
        .launch_embed_lookup_q4_k(stream.raw(), emb_p(d_w_q4.dev_ptr()))
        .unwrap();
    check_quant_embed("q4_k", &exp_deq_q4);
    kernels
        .launch_embed_lookup_q5_k(stream.raw(), emb_p(d_w_q5.dev_ptr()))
        .unwrap();
    check_quant_embed("q5_k", &exp_deq_q5);
    kernels
        .launch_embed_lookup_q6_k(stream.raw(), emb_p(d_w_q6.dev_ptr()))
        .unwrap();
    check_quant_embed("q6_k", &exp_deq_q6);
    kernels
        .launch_embed_lookup_mxfp4(stream.raw(), emb_p(d_w_mx.dev_ptr()))
        .unwrap();
    check_quant_embed("mxfp4", &exp_deq_mx);
    kernels
        .launch_embed_lookup_nvfp4(
            stream.raw(),
            Sm89NvFp4EmbedLookupParams {
                table: d_w_nv_gu.dev_ptr(),
                token_ids: d_emb_q_toks.dev_ptr(),
                out: d_emb_q_out.dev_ptr(),
                num_tokens: emb_q_toks.len() as u32,
                hidden_size: emb_q_dim as u32,
                vocab_size: emb_q_vocab as u32,
                ggml_interleaved: false,
                w_scale: 0.125,
            },
        )
        .unwrap();
    check_quant_embed("nvfp4", &exp_nv_gu_deq);

    let ar_rows = 7usize;
    let ar_dim = 512usize;
    let ar_rin: Vec<u16> = (0..ar_rows * ar_dim)
        .map(|_| f32_to_bf16(lcg_next(&mut rng)))
        .collect();
    let ar_dlt: Vec<u16> = (0..ar_rows * ar_dim)
        .map(|_| f32_to_bf16(lcg_next(&mut rng) * 0.5))
        .collect();
    let ar_w: Vec<u16> = (0..ar_dim)
        .map(|_| f32_to_bf16(0.75 + 0.25 * lcg_next(&mut rng)))
        .collect();
    let mut exp_ar_res = vec![0.0f32; ar_rows * ar_dim];
    let mut exp_ar_norm = vec![0.0f32; ar_rows * ar_dim];
    for r in 0..ar_rows {
        let mut sq = 0.0f32;
        for c in 0..ar_dim {
            let idx = r * ar_dim + c;
            let rv = bf16_to_f32(f32_to_bf16(
                bf16_to_f32(ar_rin[idx]) + bf16_to_f32(ar_dlt[idx]),
            ));
            exp_ar_res[idx] = rv;
            sq += rv * rv;
        }
        let inv = 1.0 / (sq / (ar_dim as f32) + rms_eps).sqrt();
        for (c, &w_b) in ar_w.iter().enumerate() {
            let idx = r * ar_dim + c;
            exp_ar_norm[idx] = bf16_to_f32(f32_to_bf16(exp_ar_res[idx] * inv * bf16_to_f32(w_b)));
        }
    }
    let d_ar_rin = GpuBuffer::alloc(&rt, ar_rin.len() * 2).unwrap();
    let d_ar_dlt = GpuBuffer::alloc(&rt, ar_dlt.len() * 2).unwrap();
    let d_ar_w = GpuBuffer::alloc(&rt, ar_w.len() * 2).unwrap();
    let d_ar_rout = GpuBuffer::alloc_zeroed(&rt, ar_rin.len() * 2, stream.raw()).unwrap();
    let d_ar_nout = GpuBuffer::alloc_zeroed(&rt, ar_rin.len() * 2, stream.raw()).unwrap();
    d_ar_rin
        .copy_from_slice_async(0, &ar_rin, stream.raw())
        .unwrap();
    d_ar_dlt
        .copy_from_slice_async(0, &ar_dlt, stream.raw())
        .unwrap();
    d_ar_w
        .copy_from_slice_async(0, &ar_w, stream.raw())
        .unwrap();
    kernels
        .launch_add_rmsnorm_bf16(
            stream.raw(),
            Sm89AddRmsNormParams {
                residual_out: d_ar_rout.dev_ptr(),
                residual_in: d_ar_rin.dev_ptr(),
                delta: d_ar_dlt.dev_ptr(),
                weight: d_ar_w.dev_ptr(),
                norm_out: d_ar_nout.dev_ptr(),
                rows: ar_rows as u32,
                hidden_size: ar_dim as u32,
                w_is_bf16: true,
                eps: rms_eps,
            },
        )
        .unwrap();
    let mut got_ar_r = vec![0u16; ar_rin.len()];
    let mut got_ar_n = vec![0u16; ar_rin.len()];
    d_ar_rout
        .copy_to_slice_async(0, &mut got_ar_r, stream.raw())
        .unwrap();
    d_ar_nout
        .copy_to_slice_async(0, &mut got_ar_n, stream.raw())
        .unwrap();
    stream.synchronize().unwrap();
    let (cos_arr, err_arr) = cos_sim_and_max_abs(
        &exp_ar_res,
        &got_ar_r.into_iter().map(bf16_to_f32).collect::<Vec<_>>(),
    );
    let (cos_arn, err_arn) = cos_sim_and_max_abs(
        &exp_ar_norm,
        &got_ar_n.into_iter().map(bf16_to_f32).collect::<Vec<_>>(),
    );
    eprintln!("sm89_add_rmsnorm_bf16: cos_res={cos_arr:.7} cos_norm={cos_arn:.7}");
    assert!(cos_arr >= 0.9999 && err_arr == 0.0);
    assert!(cos_arn >= 0.9999 && err_arn < 1e-2);

    let cvt_n = 259usize;
    let cvt_src: Vec<u16> = (0..cvt_n)
        .map(|_| f32_to_bf16(lcg_next(&mut rng)))
        .collect();
    let d_cvt_s = GpuBuffer::alloc(&rt, cvt_n * 2).unwrap();
    let d_cvt_d = GpuBuffer::alloc_zeroed(&rt, cvt_n * 2, stream.raw()).unwrap();
    d_cvt_s
        .copy_from_slice_async(0, &cvt_src, stream.raw())
        .unwrap();
    kernels
        .launch_cvt_bf16_to_f16(
            stream.raw(),
            d_cvt_s.dev_ptr(),
            d_cvt_d.dev_ptr(),
            cvt_n as u32,
        )
        .unwrap();
    let mut got_cvt = vec![0u16; cvt_n];
    d_cvt_d
        .copy_to_slice_async(0, &mut got_cvt, stream.raw())
        .unwrap();
    stream.synchronize().unwrap();
    for (&g, &s) in got_cvt.iter().zip(cvt_src.iter()) {
        assert_eq!(g, f32_to_f16(bf16_to_f32(s)));
    }

    let am_vocab = 4113usize;
    let mut am_logits: Vec<f32> = (0..am_vocab).map(|_| lcg_next(&mut rng) * 3.0).collect();
    am_logits[1337] = 11.5;
    am_logits[2999] = 11.5;
    let d_am_l = GpuBuffer::alloc(&rt, am_vocab * 4).unwrap();
    let d_am_tok = GpuBuffer::alloc_zeroed(&rt, 4, stream.raw()).unwrap();
    let d_am_pm = GpuBuffer::alloc_zeroed(&rt, 4, stream.raw()).unwrap();
    d_am_l
        .copy_from_slice_async(0, &am_logits, stream.raw())
        .unwrap();
    kernels
        .launch_argmax_pmax_f32(
            stream.raw(),
            d_am_l.dev_ptr(),
            d_am_tok.dev_ptr(),
            d_am_pm.dev_ptr(),
            am_vocab as u32,
        )
        .unwrap();
    let mut got_am_tok = [0u32];
    let mut got_am_pm = [0.0f32];
    d_am_tok
        .copy_to_slice_async(0, &mut got_am_tok, stream.raw())
        .unwrap();
    d_am_pm
        .copy_to_slice_async(0, &mut got_am_pm, stream.raw())
        .unwrap();
    stream.synchronize().unwrap();
    let exp_sum_e: f64 = am_logits.iter().map(|&v| ((v - 11.5) as f64).exp()).sum();
    let exp_pm = (1.0 / exp_sum_e) as f32;
    eprintln!(
        "sm89_argmax_pmax_f32: tok={} pmax={:.7} exp_pmax={:.7}",
        got_am_tok[0], got_am_pm[0], exp_pm
    );
    assert_eq!(got_am_tok[0], 1337);
    assert!((got_am_pm[0] - exp_pm).abs() < 1e-6);

    let mut nan_logits = vec![0.0f32; 2048];
    nan_logits[32] = f32::NAN;
    nan_logits[1056] = 100.0;
    let d_nan_l = GpuBuffer::alloc(&rt, nan_logits.len() * 4).unwrap();
    d_nan_l
        .copy_from_slice_async(0, &nan_logits, stream.raw())
        .unwrap();
    kernels
        .launch_argmax_pmax_f32(
            stream.raw(),
            d_nan_l.dev_ptr(),
            d_am_tok.dev_ptr(),
            d_am_pm.dev_ptr(),
            nan_logits.len() as u32,
        )
        .unwrap();
    d_am_tok
        .copy_to_slice_async(0, &mut got_am_tok, stream.raw())
        .unwrap();
    d_am_pm
        .copy_to_slice_async(0, &mut got_am_pm, stream.raw())
        .unwrap();
    stream.synchronize().unwrap();
    assert_eq!(got_am_tok[0], 1056);
    assert!((got_am_pm[0] - 1.0).abs() < 1e-6);

    let all_nan = vec![f32::NAN; 2048];
    d_nan_l
        .copy_from_slice_async(0, &all_nan, stream.raw())
        .unwrap();
    kernels
        .launch_argmax_pmax_f32(
            stream.raw(),
            d_nan_l.dev_ptr(),
            d_am_tok.dev_ptr(),
            d_am_pm.dev_ptr(),
            all_nan.len() as u32,
        )
        .unwrap();
    d_am_tok
        .copy_to_slice_async(0, &mut got_am_tok, stream.raw())
        .unwrap();
    d_am_pm
        .copy_to_slice_async(0, &mut got_am_pm, stream.raw())
        .unwrap();
    stream.synchronize().unwrap();
    assert_eq!(got_am_tok[0], 0);
    assert_eq!(got_am_pm[0], 0.0);

    for interleaved in [false, true] {
        for fp8_kv in [false, true] {
            let f_qh = 4usize;
            let f_kvh = 2usize;
            let f_hd = 64usize;
            let f_page = 8usize;
            let f_pos = 11usize;
            let f_pages = 3usize;
            let f_bt = [2u32, 0u32, 1u32];
            let step_meta = [77u32, f_pos as u32, (f_pos + 1) as u32, f_pages as u32];

            let q_in: Vec<u16> = (0..f_qh * f_hd)
                .map(|_| f32_to_bf16(lcg_next(&mut rng) * 0.5))
                .collect();
            let k_in: Vec<u16> = (0..f_kvh * f_hd)
                .map(|_| f32_to_bf16(lcg_next(&mut rng) * 0.5))
                .collect();
            let v_in: Vec<u16> = (0..f_kvh * f_hd)
                .map(|_| f32_to_bf16(lcg_next(&mut rng) * 0.5))
                .collect();
            let qb: Vec<u16> = (0..f_qh * f_hd)
                .map(|_| f32_to_bf16(lcg_next(&mut rng) * 0.05))
                .collect();
            let kb: Vec<u16> = (0..f_kvh * f_hd)
                .map(|_| f32_to_bf16(lcg_next(&mut rng) * 0.05))
                .collect();
            let vb: Vec<u16> = (0..f_kvh * f_hd)
                .map(|_| f32_to_bf16(lcg_next(&mut rng) * 0.05))
                .collect();
            let qnw: Vec<u16> = (0..f_hd)
                .map(|_| f32_to_bf16(0.8 + 0.2 * lcg_next(&mut rng)))
                .collect();
            let knw: Vec<u16> = (0..f_hd)
                .map(|_| f32_to_bf16(0.8 + 0.2 * lcg_next(&mut rng)))
                .collect();

            let norm_and_rope_host =
                |src: &[u16], bias: &[u16], nw: &[u16], heads: usize| -> Vec<f32> {
                    let mut out = vec![0.0f32; heads * f_hd];
                    for h in 0..heads {
                        let base = h * f_hd;
                        let mut sq = 0.0f32;
                        for d in 0..f_hd {
                            let v = bf16_to_f32(f32_to_bf16(
                                bf16_to_f32(src[base + d]) + bf16_to_f32(bias[base + d]),
                            ));
                            out[base + d] = v;
                            sq += v * v;
                        }
                        let inv = 1.0 / (sq / (f_hd as f32) + rms_eps).sqrt();
                        for (d, &nw_b) in nw.iter().enumerate() {
                            out[base + d] =
                                bf16_to_f32(f32_to_bf16(out[base + d] * inv * bf16_to_f32(nw_b)));
                        }
                        for p in 0..(f_hd / 2) {
                            let (i0, i1) = if interleaved {
                                (2 * p, 2 * p + 1)
                            } else {
                                (p, p + f_hd / 2)
                            };
                            let angle =
                                (f_pos as f32) * rope_theta.powf(-((2 * p) as f32) / (f_hd as f32));
                            let (s, c) = angle.sin_cos();
                            let x0 = out[base + i0];
                            let x1 = out[base + i1];
                            out[base + i0] = bf16_to_f32(f32_to_bf16(x0 * c - x1 * s));
                            out[base + i1] = bf16_to_f32(f32_to_bf16(x0 * s + x1 * c));
                        }
                    }
                    out
                };

            let exp_q = norm_and_rope_host(&q_in, &qb, &qnw, f_qh);
            let exp_k = norm_and_rope_host(&k_in, &kb, &knw, f_kvh);
            let exp_v: Vec<f32> = (0..f_kvh * f_hd)
                .map(|i| bf16_to_f32(f32_to_bf16(bf16_to_f32(v_in[i]) + bf16_to_f32(vb[i]))))
                .collect();

            let d_fq = GpuBuffer::alloc(&rt, q_in.len() * 2).unwrap();
            let d_fk = GpuBuffer::alloc(&rt, k_in.len() * 2).unwrap();
            let d_fv = GpuBuffer::alloc(&rt, v_in.len() * 2).unwrap();
            let d_fqb = GpuBuffer::alloc(&rt, qb.len() * 2).unwrap();
            let d_fkb = GpuBuffer::alloc(&rt, kb.len() * 2).unwrap();
            let d_fvb = GpuBuffer::alloc(&rt, vb.len() * 2).unwrap();
            let d_fqn = GpuBuffer::alloc(&rt, qnw.len() * 2).unwrap();
            let d_fkn = GpuBuffer::alloc(&rt, knw.len() * 2).unwrap();
            let d_fbt = GpuBuffer::alloc(&rt, f_bt.len() * 4).unwrap();
            let d_fmeta = GpuBuffer::alloc(&rt, 16).unwrap();
            let kv_cap_elems = f_pages * f_kvh * f_page * f_hd;
            let kv_eb = if fp8_kv { 1 } else { 2 };
            let d_fkc = GpuBuffer::alloc_zeroed(&rt, kv_cap_elems * kv_eb, stream.raw()).unwrap();
            let d_fvc = GpuBuffer::alloc_zeroed(&rt, kv_cap_elems * kv_eb, stream.raw()).unwrap();

            d_fq.copy_from_slice_async(0, &q_in, stream.raw()).unwrap();
            d_fk.copy_from_slice_async(0, &k_in, stream.raw()).unwrap();
            d_fv.copy_from_slice_async(0, &v_in, stream.raw()).unwrap();
            d_fqb.copy_from_slice_async(0, &qb, stream.raw()).unwrap();
            d_fkb.copy_from_slice_async(0, &kb, stream.raw()).unwrap();
            d_fvb.copy_from_slice_async(0, &vb, stream.raw()).unwrap();
            d_fqn.copy_from_slice_async(0, &qnw, stream.raw()).unwrap();
            d_fkn.copy_from_slice_async(0, &knw, stream.raw()).unwrap();
            d_fbt.copy_from_slice_async(0, &f_bt, stream.raw()).unwrap();
            d_fmeta
                .copy_from_slice_async(0, &step_meta, stream.raw())
                .unwrap();

            let prep_p = Sm89QkNormRopeKvAppendParams {
                q_io: d_fq.dev_ptr(),
                k_in: d_fk.dev_ptr(),
                v_in: d_fv.dev_ptr(),
                q_bias: Some(d_fqb.dev_ptr()),
                k_bias: Some(d_fkb.dev_ptr()),
                v_bias: Some(d_fvb.dev_ptr()),
                q_norm: Some(d_fqn.dev_ptr()),
                k_norm: Some(d_fkn.dev_ptr()),
                k_cache: d_fkc.dev_ptr(),
                v_cache: d_fvc.dev_ptr(),
                block_table: Some(d_fbt.dev_ptr()),
                step_meta: Some(d_fmeta.dev_ptr()),
                num_tokens: 1,
                num_q_heads: f_qh as u32,
                num_kv_heads: f_kvh as u32,
                head_dim: f_hd as u32,
                rotary_dim: f_hd as u32,
                page_size: f_page as u32,
                start_pos: 0,
                norm_w_is_bf16: true,
                interleaved,
                eps: rms_eps,
                rope_theta,
                k_scale: 1.0,
                v_scale: 1.0,
            };
            if fp8_kv {
                kernels
                    .launch_qk_norm_rope_kv_append_fp8(stream.raw(), prep_p)
                    .unwrap();
            } else {
                kernels
                    .launch_qk_norm_rope_kv_append_bf16(stream.raw(), prep_p)
                    .unwrap();
            }

            let mut got_fq_u16 = vec![0u16; q_in.len()];
            d_fq.copy_to_slice_async(0, &mut got_fq_u16, stream.raw())
                .unwrap();
            let page_id = f_bt[f_pos / f_page] as usize;
            let page_off = f_pos % f_page;
            if fp8_kv {
                let mut got_kc = vec![0u8; kv_cap_elems];
                let mut got_vc = vec![0u8; kv_cap_elems];
                d_fkc
                    .copy_to_slice_async(0, &mut got_kc, stream.raw())
                    .unwrap();
                d_fvc
                    .copy_to_slice_async(0, &mut got_vc, stream.raw())
                    .unwrap();
                stream.synchronize().unwrap();
                let mut got_k = vec![0.0f32; f_kvh * f_hd];
                let mut got_v = vec![0.0f32; f_kvh * f_hd];
                for kh in 0..f_kvh {
                    let base = ((page_id * f_kvh + kh) * f_page + page_off) * f_hd;
                    for d in 0..f_hd {
                        got_k[kh * f_hd + d] = fp8_e4m3_to_f32_host(got_kc[base + d]);
                        got_v[kh * f_hd + d] = fp8_e4m3_to_f32_host(got_vc[base + d]);
                    }
                }
                let (ck, _) = cos_sim_and_max_abs(&exp_k, &got_k);
                let (cv, _) = cos_sim_and_max_abs(&exp_v, &got_v);
                assert!(ck >= 0.999 && cv >= 0.999);
            } else {
                let mut got_kc = vec![0u16; kv_cap_elems];
                let mut got_vc = vec![0u16; kv_cap_elems];
                d_fkc
                    .copy_to_slice_async(0, &mut got_kc, stream.raw())
                    .unwrap();
                d_fvc
                    .copy_to_slice_async(0, &mut got_vc, stream.raw())
                    .unwrap();
                stream.synchronize().unwrap();
                let mut got_k = vec![0.0f32; f_kvh * f_hd];
                let mut got_v = vec![0.0f32; f_kvh * f_hd];
                for kh in 0..f_kvh {
                    let base = ((page_id * f_kvh + kh) * f_page + page_off) * f_hd;
                    for d in 0..f_hd {
                        got_k[kh * f_hd + d] = bf16_to_f32(got_kc[base + d]);
                        got_v[kh * f_hd + d] = bf16_to_f32(got_vc[base + d]);
                    }
                }
                let (ck, ek) = cos_sim_and_max_abs(&exp_k, &got_k);
                let (cv, ev) = cos_sim_and_max_abs(&exp_v, &got_v);
                assert!(ck >= 0.9999 && ek < 1e-2 && cv >= 0.9999 && ev == 0.0);
            }
            let got_fq: Vec<f32> = got_fq_u16.into_iter().map(bf16_to_f32).collect();
            let (cq, eq) = cos_sim_and_max_abs(&exp_q, &got_fq);
            eprintln!(
                "sm89_qk_norm_rope_kv_append (interleaved={interleaved} fp8={fp8_kv}): cos_q={cq:.7}"
            );
            assert!(cq >= 0.9999 && eq < 1e-2);
        }
    }

    let r_int_q: Vec<u16> = (0..64).map(|_| f32_to_bf16(lcg_next(&mut rng))).collect();
    let d_riq = GpuBuffer::alloc(&rt, 128).unwrap();
    let d_rimeta = GpuBuffer::alloc(&rt, 16).unwrap();
    d_riq
        .copy_from_slice_async(0, &r_int_q, stream.raw())
        .unwrap();
    d_rimeta
        .copy_from_slice_async(0, &[0u32, 7u32, 8u32, 1u32], stream.raw())
        .unwrap();
    kernels
        .launch_rope_bf16(
            stream.raw(),
            Sm89RopeParams {
                q: d_riq.dev_ptr(),
                k: None,
                positions: None,
                step_meta: Some(d_rimeta.dev_ptr()),
                num_tokens: 1,
                num_q_heads: 1,
                num_kv_heads: 0,
                head_dim: 64,
                rotary_dim: 64,
                pos_offset: 0,
                rope_theta,
                interleaved: true,
            },
        )
        .unwrap();
    let mut got_riq = vec![0u16; 64];
    d_riq
        .copy_to_slice_async(0, &mut got_riq, stream.raw())
        .unwrap();
    stream.synchronize().unwrap();
    let mut exp_riq = vec![0.0f32; 64];
    for p in 0..32 {
        let angle = 7.0f32 * rope_theta.powf(-((2 * p) as f32) / 64.0);
        let (s, c) = angle.sin_cos();
        let x0 = bf16_to_f32(r_int_q[2 * p]);
        let x1 = bf16_to_f32(r_int_q[2 * p + 1]);
        exp_riq[2 * p] = bf16_to_f32(f32_to_bf16(x0 * c - x1 * s));
        exp_riq[2 * p + 1] = bf16_to_f32(f32_to_bf16(x0 * s + x1 * c));
    }
    let (cos_riq, err_riq) = cos_sim_and_max_abs(
        &exp_riq,
        &got_riq.into_iter().map(bf16_to_f32).collect::<Vec<_>>(),
    );
    assert!(cos_riq >= 0.9999 && err_riq < 1e-2);

    for &seq_len in &[16usize, 512, 2048] {
        let sk_qh = 4usize;
        let sk_kvh = 2usize;
        let sk_hd = 64usize;
        let sk_page = 32usize;
        let sk_scale = 1.0 / (sk_hd as f32).sqrt();
        let num_pages = seq_len.div_ceil(sk_page);
        let bt: Vec<u32> = (0..num_pages).rev().map(|p| p as u32).collect();
        let step_meta = [0u32, (seq_len - 1) as u32, seq_len as u32, num_pages as u32];

        let q_dec: Vec<u16> = (0..sk_qh * sk_hd)
            .map(|_| f32_to_bf16(lcg_next(&mut rng) * 0.5))
            .collect();
        let k_seq: Vec<u16> = (0..seq_len * sk_kvh * sk_hd)
            .map(|_| f32_to_bf16(lcg_next(&mut rng) * 0.5))
            .collect();
        let v_seq: Vec<u16> = (0..seq_len * sk_kvh * sk_hd)
            .map(|_| f32_to_bf16(lcg_next(&mut rng) * 0.5))
            .collect();

        let mut exp_dec = vec![0.0f32; sk_qh * sk_hd];
        let gqa = sk_qh / sk_kvh;
        for qh in 0..sk_qh {
            let kvh = qh / gqa;
            let q_off = qh * sk_hd;
            let mut scores = vec![0.0f32; seq_len];
            let mut m_max = f32::NEG_INFINITY;
            for (tk, slot) in scores.iter_mut().enumerate() {
                let k_off = (tk * sk_kvh + kvh) * sk_hd;
                let mut dot = 0.0f32;
                for d in 0..sk_hd {
                    dot += bf16_to_f32(q_dec[q_off + d]) * bf16_to_f32(k_seq[k_off + d]);
                }
                let sc = dot * sk_scale;
                *slot = sc;
                if sc > m_max {
                    m_max = sc;
                }
            }
            let mut sum_e = 0.0f32;
            for s in &mut scores {
                *s = (*s - m_max).exp();
                sum_e += *s;
            }
            for d in 0..sk_hd {
                let mut acc = 0.0f32;
                for (tk, &w) in scores.iter().enumerate() {
                    acc += w * bf16_to_f32(v_seq[(tk * sk_kvh + kvh) * sk_hd + d]);
                }
                exp_dec[q_off + d] = acc / sum_e;
            }
        }

        let cap_elems = num_pages * sk_kvh * sk_page * sk_hd;
        let splits = choose_sm89_decode_splits(sk_qh as u32, seq_len as u32, true);
        assert!(splits >= 8);
        let d_sq = GpuBuffer::alloc(&rt, q_dec.len() * 2).unwrap();
        let d_skin = GpuBuffer::alloc(&rt, k_seq.len() * 2).unwrap();
        let d_svin = GpuBuffer::alloc(&rt, v_seq.len() * 2).unwrap();
        let d_sbt = GpuBuffer::alloc(&rt, bt.len() * 4).unwrap();
        let d_smeta = GpuBuffer::alloc(&rt, 16).unwrap();
        let d_kc_bf16 = GpuBuffer::alloc_zeroed(&rt, cap_elems * 2, stream.raw()).unwrap();
        let d_vc_bf16 = GpuBuffer::alloc_zeroed(&rt, cap_elems * 2, stream.raw()).unwrap();
        let d_kc_fp8 = GpuBuffer::alloc_zeroed(&rt, cap_elems, stream.raw()).unwrap();
        let d_vc_fp8 = GpuBuffer::alloc_zeroed(&rt, cap_elems, stream.raw()).unwrap();
        let d_pml = GpuBuffer::alloc(&rt, sk_qh * (splits as usize) * 2 * 4).unwrap();
        let d_po = GpuBuffer::alloc(&rt, sk_qh * (splits as usize) * sk_hd * 4).unwrap();
        let d_sout_bf16 = GpuBuffer::alloc_zeroed(&rt, q_dec.len() * 2, stream.raw()).unwrap();
        let d_sout_fp8 = GpuBuffer::alloc_zeroed(&rt, q_dec.len() * 2, stream.raw()).unwrap();

        d_sq.copy_from_slice_async(0, &q_dec, stream.raw()).unwrap();
        d_skin
            .copy_from_slice_async(0, &k_seq, stream.raw())
            .unwrap();
        d_svin
            .copy_from_slice_async(0, &v_seq, stream.raw())
            .unwrap();
        d_sbt.copy_from_slice_async(0, &bt, stream.raw()).unwrap();
        d_smeta
            .copy_from_slice_async(0, &step_meta, stream.raw())
            .unwrap();

        kernels
            .launch_kv_append_bf16(
                stream.raw(),
                Sm89KvAppendParams {
                    k_in: d_skin.dev_ptr(),
                    v_in: d_svin.dev_ptr(),
                    k_cache: d_kc_bf16.dev_ptr(),
                    v_cache: d_vc_bf16.dev_ptr(),
                    block_table: Some(d_sbt.dev_ptr()),
                    num_tokens: seq_len as u32,
                    num_kv_heads: sk_kvh as u32,
                    head_dim: sk_hd as u32,
                    page_size: sk_page as u32,
                    start_pos: 0,
                },
            )
            .unwrap();
        kernels
            .launch_kv_append_fp8(
                stream.raw(),
                Sm89KvAppendFp8Params {
                    k_in: d_skin.dev_ptr(),
                    v_in: d_svin.dev_ptr(),
                    k_cache: d_kc_fp8.dev_ptr(),
                    v_cache: d_vc_fp8.dev_ptr(),
                    block_table: Some(d_sbt.dev_ptr()),
                    step_meta: None,
                    num_tokens: seq_len as u32,
                    num_kv_heads: sk_kvh as u32,
                    head_dim: sk_hd as u32,
                    page_size: sk_page as u32,
                    start_pos: 0,
                    k_scale: 1.0,
                    v_scale: 1.0,
                },
            )
            .unwrap();

        kernels
            .launch_flash_attn_decode_splitk_bf16(
                stream.raw(),
                Sm89FlashAttnSplitKParams {
                    q: d_sq.dev_ptr(),
                    k_cache: d_kc_bf16.dev_ptr(),
                    v_cache: d_vc_bf16.dev_ptr(),
                    block_table: Some(d_sbt.dev_ptr()),
                    step_meta: Some(d_smeta.dev_ptr()),
                    partial_ml: Some(d_pml.dev_ptr()),
                    partial_o: Some(d_po.dev_ptr()),
                    out: d_sout_bf16.dev_ptr(),
                    q_len: 1,
                    past_len: 0,
                    total_kv_len: 0,
                    num_q_heads: sk_qh as u32,
                    num_kv_heads: sk_kvh as u32,
                    head_dim: sk_hd as u32,
                    page_size: sk_page as u32,
                    num_splits: splits,
                    scale: sk_scale,
                    k_scale: 1.0,
                    v_scale: 1.0,
                    causal: true,
                },
            )
            .unwrap();
        kernels
            .launch_flash_attn_decode_splitk_fp8(
                stream.raw(),
                Sm89FlashAttnSplitKParams {
                    q: d_sq.dev_ptr(),
                    k_cache: d_kc_fp8.dev_ptr(),
                    v_cache: d_vc_fp8.dev_ptr(),
                    block_table: Some(d_sbt.dev_ptr()),
                    step_meta: Some(d_smeta.dev_ptr()),
                    partial_ml: Some(d_pml.dev_ptr()),
                    partial_o: Some(d_po.dev_ptr()),
                    out: d_sout_fp8.dev_ptr(),
                    q_len: 1,
                    past_len: 0,
                    total_kv_len: 0,
                    num_q_heads: sk_qh as u32,
                    num_kv_heads: sk_kvh as u32,
                    head_dim: sk_hd as u32,
                    page_size: sk_page as u32,
                    num_splits: splits,
                    scale: sk_scale,
                    k_scale: 1.0,
                    v_scale: 1.0,
                    causal: true,
                },
            )
            .unwrap();

        let mut got_sk_bf16 = vec![0u16; q_dec.len()];
        let mut got_sk_fp8 = vec![0u16; q_dec.len()];
        d_sout_bf16
            .copy_to_slice_async(0, &mut got_sk_bf16, stream.raw())
            .unwrap();
        d_sout_fp8
            .copy_to_slice_async(0, &mut got_sk_fp8, stream.raw())
            .unwrap();
        stream.synchronize().unwrap();
        let (cos_sk_bf, err_sk_bf) = cos_sim_and_max_abs(
            &exp_dec,
            &got_sk_bf16.into_iter().map(bf16_to_f32).collect::<Vec<_>>(),
        );
        let (cos_sk_fp8, err_sk_fp8) = cos_sim_and_max_abs(
            &exp_dec,
            &got_sk_fp8.into_iter().map(bf16_to_f32).collect::<Vec<_>>(),
        );
        eprintln!(
            "sm89_splitk_attn (seq={seq_len} splits={splits}): bf16_cos={cos_sk_bf:.7} fp8_cos={cos_sk_fp8:.7} fp8_max_abs={err_sk_fp8:.3e}"
        );
        assert!(cos_sk_bf >= 0.9999 && err_sk_bf < 1e-2);
        assert!(cos_sk_fp8 >= 0.999 && err_sk_fp8 < 5e-2);

        if seq_len == 16 {
            let q_pre_fp8: Vec<u16> = (0..seq_len * sk_qh * sk_hd)
                .map(|_| f32_to_bf16(lcg_next(&mut rng) * 0.5))
                .collect();
            let d_qp_fp8 = GpuBuffer::alloc(&rt, q_pre_fp8.len() * 2).unwrap();
            let d_op_fp8 = GpuBuffer::alloc_zeroed(&rt, q_pre_fp8.len() * 2, stream.raw()).unwrap();
            let d_op_bf = GpuBuffer::alloc_zeroed(&rt, q_pre_fp8.len() * 2, stream.raw()).unwrap();
            d_qp_fp8
                .copy_from_slice_async(0, &q_pre_fp8, stream.raw())
                .unwrap();
            kernels
                .launch_flash_attn_prefill_bf16(
                    stream.raw(),
                    Sm89FlashAttnParams {
                        q: d_qp_fp8.dev_ptr(),
                        k_cache: d_kc_bf16.dev_ptr(),
                        v_cache: d_vc_bf16.dev_ptr(),
                        block_table: Some(d_sbt.dev_ptr()),
                        out: d_op_bf.dev_ptr(),
                        q_len: seq_len as u32,
                        past_len: 0,
                        total_kv_len: seq_len as u32,
                        num_q_heads: sk_qh as u32,
                        num_kv_heads: sk_kvh as u32,
                        head_dim: sk_hd as u32,
                        page_size: sk_page as u32,
                        scale: sk_scale,
                        causal: true,
                    },
                )
                .unwrap();
            kernels
                .launch_flash_attn_prefill_fp8(
                    stream.raw(),
                    Sm89FlashAttnFp8PrefillParams {
                        q: d_qp_fp8.dev_ptr(),
                        k_cache: d_kc_fp8.dev_ptr(),
                        v_cache: d_vc_fp8.dev_ptr(),
                        block_table: Some(d_sbt.dev_ptr()),
                        out: d_op_fp8.dev_ptr(),
                        q_len: seq_len as u32,
                        past_len: 0,
                        total_kv_len: seq_len as u32,
                        num_q_heads: sk_qh as u32,
                        num_kv_heads: sk_kvh as u32,
                        head_dim: sk_hd as u32,
                        page_size: sk_page as u32,
                        scale: sk_scale,
                        k_scale: 1.0,
                        v_scale: 1.0,
                        causal: true,
                    },
                )
                .unwrap();
            let mut got_pbf = vec![0u16; q_pre_fp8.len()];
            let mut got_pf8 = vec![0u16; q_pre_fp8.len()];
            d_op_bf
                .copy_to_slice_async(0, &mut got_pbf, stream.raw())
                .unwrap();
            d_op_fp8
                .copy_to_slice_async(0, &mut got_pf8, stream.raw())
                .unwrap();
            stream.synchronize().unwrap();
            let (cos_pf8, _) = cos_sim_and_max_abs(
                &got_pbf.into_iter().map(bf16_to_f32).collect::<Vec<_>>(),
                &got_pf8.into_iter().map(bf16_to_f32).collect::<Vec<_>>(),
            );
            eprintln!("sm89_flash_attn_prefill_fp8: cos={cos_pf8:.7}");
            assert!(cos_pf8 >= 0.999);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn cpu_ref_sliding_window_attn(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    q_len: usize,
    past_len: usize,
    total_kv_len: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    causal: bool,
    sliding_window: usize,
) -> Vec<f32> {
    let gqa_ratio = num_q_heads / num_kv_heads;
    let mut out = vec![0.0f32; q_len * num_q_heads * head_dim];
    for tq in 0..q_len {
        let kv_end = if causal {
            (past_len + tq + 1).min(total_kv_len)
        } else {
            total_kv_len
        };
        let kv_start = if sliding_window > 0 {
            kv_end.saturating_sub(sliding_window)
        } else {
            0
        };
        for qh in 0..num_q_heads {
            let kvh = qh / gqa_ratio;
            let qr = &q[(tq * num_q_heads + qh) * head_dim..(tq * num_q_heads + qh + 1) * head_dim];
            let mut scores = Vec::with_capacity(kv_end.saturating_sub(kv_start));
            let mut m = f32::NEG_INFINITY;
            for kt in kv_start..kv_end {
                let kr = &k[(kt * num_kv_heads + kvh) * head_dim
                    ..(kt * num_kv_heads + kvh + 1) * head_dim];
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += qr[d] * kr[d];
                }
                let sc = dot * scale;
                m = m.max(sc);
                scores.push(sc);
            }
            let mut sum = 0.0f32;
            for sc in &mut scores {
                *sc = (*sc - m).exp();
                sum += *sc;
            }
            let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            let dst = &mut out
                [(tq * num_q_heads + qh) * head_dim..(tq * num_q_heads + qh + 1) * head_dim];
            for (idx, kt) in (kv_start..kv_end).enumerate() {
                let p = scores[idx] * inv;
                let vr = &v[(kt * num_kv_heads + kvh) * head_dim
                    ..(kt * num_kv_heads + kvh + 1) * head_dim];
                for d in 0..head_dim {
                    dst[d] += p * vr[d];
                }
            }
        }
    }
    out
}

#[test]
fn sm89_and_sm120_flash_attn_sliding_window_parity_and_zero_local() {
    let Ok(rt) = CudaRuntime::new(0) else {
        eprintln!("skipping sliding_window parity: no CUDA GPU available");
        return;
    };
    let kernels = Sm89Kernels::load_ptx_compute89(&rt, None).unwrap();
    let sm89_stats = kernels.verify_zero_local_memory().unwrap();
    assert_eq!(sm89_stats.len(), SM89_KERNEL_COUNT);
    for (name, local) in &sm89_stats {
        assert_eq!(*local, 0, "sm89 kernel {name} spilled {local}B local mem");
    }

    let kl = if rt.info.is_sm120() {
        let lib = KernelLibrary::load(&rt, None).unwrap();
        let mut checked_paged = 0usize;
        for (name, regs, local, smem) in lib.kernel_resource_stats() {
            if name.starts_with("paged_gqa_attention_") {
                eprintln!("sm120 {name}: regs={regs} local={local} smem={smem}");
                assert_eq!(local, 0, "{name} spilled {local}B local memory");
                checked_paged += 1;
            }
        }
        assert_eq!(checked_paged, 4);
        Some(lib)
    } else {
        None
    };

    let stream = OwnedCuStream::new_non_blocking(&rt).unwrap();
    let mut rng = 0x51a7_d109_2026_u64;
    let num_q_heads = 8usize;
    let num_kv_heads = 2usize;
    let head_dim = 64usize;
    let page_size = 8usize;
    let total_kv = 31usize;
    let num_pages = total_kv.div_ceil(page_size);
    let block_table: Vec<u32> = (0..num_pages as u32).rev().collect();
    let scale = 1.0f32 / (head_dim as f32).sqrt();

    let k_raw: Vec<u16> = (0..total_kv * num_kv_heads * head_dim)
        .map(|_| f32_to_bf16(lcg_next(&mut rng) * 1.1))
        .collect();
    let v_raw: Vec<u16> = (0..total_kv * num_kv_heads * head_dim)
        .map(|_| f32_to_bf16(lcg_next(&mut rng) * 1.1))
        .collect();
    let k_bf16_f32: Vec<f32> = k_raw.iter().copied().map(bf16_to_f32).collect();
    let v_bf16_f32: Vec<f32> = v_raw.iter().copied().map(bf16_to_f32).collect();

    let cache_elems = num_pages * num_kv_heads * page_size * head_dim;
    let d_kin = GpuBuffer::alloc(&rt, k_raw.len() * 2).unwrap();
    let d_vin = GpuBuffer::alloc(&rt, v_raw.len() * 2).unwrap();
    let d_bt = GpuBuffer::alloc(&rt, block_table.len() * 4).unwrap();
    let d_kc_bf16 = GpuBuffer::alloc_zeroed(&rt, cache_elems * 2, stream.raw()).unwrap();
    let d_vc_bf16 = GpuBuffer::alloc_zeroed(&rt, cache_elems * 2, stream.raw()).unwrap();
    let d_kc_fp8 = GpuBuffer::alloc_zeroed(&rt, cache_elems, stream.raw()).unwrap();
    let d_vc_fp8 = GpuBuffer::alloc_zeroed(&rt, cache_elems, stream.raw()).unwrap();
    d_kin
        .copy_from_slice_async(0, &k_raw, stream.raw())
        .unwrap();
    d_vin
        .copy_from_slice_async(0, &v_raw, stream.raw())
        .unwrap();
    d_bt.copy_from_slice_async(0, &block_table, stream.raw())
        .unwrap();

    kernels
        .launch_kv_append_bf16(
            stream.raw(),
            Sm89KvAppendParams {
                k_in: d_kin.dev_ptr(),
                v_in: d_vin.dev_ptr(),
                k_cache: d_kc_bf16.dev_ptr(),
                v_cache: d_vc_bf16.dev_ptr(),
                block_table: Some(d_bt.dev_ptr()),
                num_tokens: total_kv as u32,
                num_kv_heads: num_kv_heads as u32,
                head_dim: head_dim as u32,
                page_size: page_size as u32,
                start_pos: 0,
            },
        )
        .unwrap();
    kernels
        .launch_kv_append_fp8(
            stream.raw(),
            Sm89KvAppendFp8Params {
                k_in: d_kin.dev_ptr(),
                v_in: d_vin.dev_ptr(),
                k_cache: d_kc_fp8.dev_ptr(),
                v_cache: d_vc_fp8.dev_ptr(),
                block_table: Some(d_bt.dev_ptr()),
                step_meta: None,
                num_tokens: total_kv as u32,
                num_kv_heads: num_kv_heads as u32,
                head_dim: head_dim as u32,
                page_size: page_size as u32,
                start_pos: 0,
                k_scale: 1.0,
                v_scale: 1.0,
            },
        )
        .unwrap();

    let mut kc_fp8_host = vec![0u8; cache_elems];
    let mut vc_fp8_host = vec![0u8; cache_elems];
    d_kc_fp8
        .copy_to_slice_async(0, &mut kc_fp8_host, stream.raw())
        .unwrap();
    d_vc_fp8
        .copy_to_slice_async(0, &mut vc_fp8_host, stream.raw())
        .unwrap();
    stream.synchronize().unwrap();
    let mut k_fp8_f32 = vec![0.0f32; total_kv * num_kv_heads * head_dim];
    let mut v_fp8_f32 = vec![0.0f32; total_kv * num_kv_heads * head_dim];
    for t in 0..total_kv {
        let pid = block_table[t / page_size] as usize;
        let poff = t % page_size;
        for kvh in 0..num_kv_heads {
            let src_base = ((pid * num_kv_heads + kvh) * page_size + poff) * head_dim;
            let dst_base = (t * num_kv_heads + kvh) * head_dim;
            for d in 0..head_dim {
                k_fp8_f32[dst_base + d] = fp8_e4m3_to_f32_host(kc_fp8_host[src_base + d]);
                v_fp8_f32[dst_base + d] = fp8_e4m3_to_f32_host(vc_fp8_host[src_base + d]);
            }
        }
    }

    for &(window, q_len, past_len, splits) in &[
        (5usize, 20usize, 11usize, 1u32),
        (1usize, 12usize, 19usize, 1u32),
        (5usize, 1usize, 30usize, 4u32),
        (2usize, 1usize, 30usize, 4u32),
    ] {
        let q_bf16: Vec<u16> = (0..q_len * num_q_heads * head_dim)
            .map(|_| f32_to_bf16(lcg_next(&mut rng) * 1.1))
            .collect();
        let q_f32: Vec<f32> = q_bf16.iter().copied().map(bf16_to_f32).collect();
        let exp_bf16 = cpu_ref_sliding_window_attn(
            &q_f32,
            &k_bf16_f32,
            &v_bf16_f32,
            q_len,
            past_len,
            total_kv,
            num_q_heads,
            num_kv_heads,
            head_dim,
            scale,
            true,
            window,
        );
        let exp_fp8 = cpu_ref_sliding_window_attn(
            &q_f32,
            &k_fp8_f32,
            &v_fp8_f32,
            q_len,
            past_len,
            total_kv,
            num_q_heads,
            num_kv_heads,
            head_dim,
            scale,
            true,
            window,
        );
        let exp_full = cpu_ref_sliding_window_attn(
            &q_f32,
            &k_bf16_f32,
            &v_bf16_f32,
            q_len,
            past_len,
            total_kv,
            num_q_heads,
            num_kv_heads,
            head_dim,
            scale,
            true,
            0,
        );
        let (full_diff_cos, _) = cos_sim_and_max_abs(&exp_bf16, &exp_full);
        assert!(
            full_diff_cos < 0.99,
            "window={window} test degenerate vs full causal cos={full_diff_cos}"
        );

        let d_q_bf16 = GpuBuffer::alloc(&rt, q_bf16.len() * 2).unwrap();
        let d_q_f32 = GpuBuffer::alloc(&rt, q_f32.len() * 4).unwrap();
        d_q_bf16
            .copy_from_slice_async(0, &q_bf16, stream.raw())
            .unwrap();
        d_q_f32
            .copy_from_slice_async(0, &q_f32, stream.raw())
            .unwrap();

        let d_o_pre_bf16 = GpuBuffer::alloc_zeroed(&rt, q_bf16.len() * 2, stream.raw()).unwrap();
        let d_o_pre_fp8 = GpuBuffer::alloc_zeroed(&rt, q_bf16.len() * 2, stream.raw()).unwrap();
        let d_o_dec_bf16 = GpuBuffer::alloc_zeroed(&rt, q_bf16.len() * 2, stream.raw()).unwrap();
        let d_o_dec_fp8 = GpuBuffer::alloc_zeroed(&rt, q_bf16.len() * 2, stream.raw()).unwrap();
        let d_pml = GpuBuffer::alloc_zeroed(
            &rt,
            q_len * num_q_heads * (splits as usize) * 8,
            stream.raw(),
        )
        .unwrap();
        let d_po = GpuBuffer::alloc_zeroed(
            &rt,
            q_len * num_q_heads * (splits as usize) * head_dim * 4,
            stream.raw(),
        )
        .unwrap();
        let step_meta = [0u32, past_len as u32, total_kv as u32, num_pages as u32];
        let d_meta = GpuBuffer::alloc(&rt, 16).unwrap();
        d_meta
            .copy_from_slice_async(0, &step_meta, stream.raw())
            .unwrap();

        kernels
            .launch_flash_attn_prefill_bf16_window(
                stream.raw(),
                Sm89FlashAttnParams {
                    q: d_q_bf16.dev_ptr(),
                    k_cache: d_kc_bf16.dev_ptr(),
                    v_cache: d_vc_bf16.dev_ptr(),
                    block_table: Some(d_bt.dev_ptr()),
                    out: d_o_pre_bf16.dev_ptr(),
                    q_len: q_len as u32,
                    past_len: past_len as u32,
                    total_kv_len: total_kv as u32,
                    num_q_heads: num_q_heads as u32,
                    num_kv_heads: num_kv_heads as u32,
                    head_dim: head_dim as u32,
                    page_size: page_size as u32,
                    scale,
                    causal: true,
                },
                window as u32,
            )
            .unwrap();
        kernels
            .launch_flash_attn_prefill_fp8_window(
                stream.raw(),
                Sm89FlashAttnFp8PrefillParams {
                    q: d_q_bf16.dev_ptr(),
                    k_cache: d_kc_fp8.dev_ptr(),
                    v_cache: d_vc_fp8.dev_ptr(),
                    block_table: Some(d_bt.dev_ptr()),
                    out: d_o_pre_fp8.dev_ptr(),
                    q_len: q_len as u32,
                    past_len: past_len as u32,
                    total_kv_len: total_kv as u32,
                    num_q_heads: num_q_heads as u32,
                    num_kv_heads: num_kv_heads as u32,
                    head_dim: head_dim as u32,
                    page_size: page_size as u32,
                    scale,
                    k_scale: 1.0,
                    v_scale: 1.0,
                    causal: true,
                },
                window as u32,
            )
            .unwrap();
        kernels
            .launch_flash_attn_decode_splitk_bf16_window(
                stream.raw(),
                Sm89FlashAttnSplitKParams {
                    q: d_q_bf16.dev_ptr(),
                    k_cache: d_kc_bf16.dev_ptr(),
                    v_cache: d_vc_bf16.dev_ptr(),
                    block_table: Some(d_bt.dev_ptr()),
                    step_meta: (q_len == 1).then_some(d_meta.dev_ptr()),
                    partial_ml: (splits > 1).then_some(d_pml.dev_ptr()),
                    partial_o: (splits > 1).then_some(d_po.dev_ptr()),
                    out: d_o_dec_bf16.dev_ptr(),
                    q_len: q_len as u32,
                    past_len: if q_len == 1 { 0 } else { past_len as u32 },
                    total_kv_len: if q_len == 1 { 0 } else { total_kv as u32 },
                    num_q_heads: num_q_heads as u32,
                    num_kv_heads: num_kv_heads as u32,
                    head_dim: head_dim as u32,
                    page_size: page_size as u32,
                    num_splits: splits,
                    scale,
                    k_scale: 1.0,
                    v_scale: 1.0,
                    causal: true,
                },
                window as u32,
            )
            .unwrap();
        kernels
            .launch_flash_attn_decode_splitk_fp8_window(
                stream.raw(),
                Sm89FlashAttnSplitKParams {
                    q: d_q_bf16.dev_ptr(),
                    k_cache: d_kc_fp8.dev_ptr(),
                    v_cache: d_vc_fp8.dev_ptr(),
                    block_table: Some(d_bt.dev_ptr()),
                    step_meta: (q_len == 1).then_some(d_meta.dev_ptr()),
                    partial_ml: (splits > 1).then_some(d_pml.dev_ptr()),
                    partial_o: (splits > 1).then_some(d_po.dev_ptr()),
                    out: d_o_dec_fp8.dev_ptr(),
                    q_len: q_len as u32,
                    past_len: if q_len == 1 { 0 } else { past_len as u32 },
                    total_kv_len: if q_len == 1 { 0 } else { total_kv as u32 },
                    num_q_heads: num_q_heads as u32,
                    num_kv_heads: num_kv_heads as u32,
                    head_dim: head_dim as u32,
                    page_size: page_size as u32,
                    num_splits: splits,
                    scale,
                    k_scale: 1.0,
                    v_scale: 1.0,
                    causal: true,
                },
                window as u32,
            )
            .unwrap();

        let mut o_pre_bf16 = vec![0u16; q_bf16.len()];
        let mut o_pre_fp8 = vec![0u16; q_bf16.len()];
        let mut o_dec_bf16 = vec![0u16; q_bf16.len()];
        let mut o_dec_fp8 = vec![0u16; q_bf16.len()];
        d_o_pre_bf16
            .copy_to_slice_async(0, &mut o_pre_bf16, stream.raw())
            .unwrap();
        d_o_pre_fp8
            .copy_to_slice_async(0, &mut o_pre_fp8, stream.raw())
            .unwrap();
        d_o_dec_bf16
            .copy_to_slice_async(0, &mut o_dec_bf16, stream.raw())
            .unwrap();
        d_o_dec_fp8
            .copy_to_slice_async(0, &mut o_dec_fp8, stream.raw())
            .unwrap();
        stream.synchronize().unwrap();

        let (c_p_bf, e_p_bf) = cos_sim_and_max_abs(
            &exp_bf16,
            &o_pre_bf16.into_iter().map(bf16_to_f32).collect::<Vec<_>>(),
        );
        let (c_p_fp, e_p_fp) = cos_sim_and_max_abs(
            &exp_fp8,
            &o_pre_fp8.into_iter().map(bf16_to_f32).collect::<Vec<_>>(),
        );
        let (c_d_bf, e_d_bf) = cos_sim_and_max_abs(
            &exp_bf16,
            &o_dec_bf16.into_iter().map(bf16_to_f32).collect::<Vec<_>>(),
        );
        let (c_d_fp, e_d_fp) = cos_sim_and_max_abs(
            &exp_fp8,
            &o_dec_fp8.into_iter().map(bf16_to_f32).collect::<Vec<_>>(),
        );
        assert!(c_p_bf >= 0.9999 && e_p_bf < 1e-2);
        assert!(c_p_fp >= 0.9999 && e_p_fp < 1e-2);
        assert!(c_d_bf >= 0.9999 && e_d_bf < 1e-2);
        assert!(c_d_fp >= 0.9999 && e_d_fp < 1e-2);

        if let Some(ref kl) = kl {
            let d_kl_f32_bf16 =
                GpuBuffer::alloc_zeroed(&rt, q_f32.len() * 4, stream.raw()).unwrap();
            let d_kl_bf16_bf16 =
                GpuBuffer::alloc_zeroed(&rt, q_bf16.len() * 2, stream.raw()).unwrap();
            let d_kl_f32_fp8 = GpuBuffer::alloc_zeroed(&rt, q_f32.len() * 4, stream.raw()).unwrap();
            let d_kl_bf16_fp8 =
                GpuBuffer::alloc_zeroed(&rt, q_bf16.len() * 2, stream.raw()).unwrap();
            for &(qo_dt, kv_dt, q_ptr, kc_ptr, vc_ptr, out_ptr) in &[
                (
                    DType::F32,
                    DType::Bf16,
                    d_q_f32.dev_ptr(),
                    d_kc_bf16.dev_ptr(),
                    d_vc_bf16.dev_ptr(),
                    d_kl_f32_bf16.dev_ptr(),
                ),
                (
                    DType::Bf16,
                    DType::Bf16,
                    d_q_bf16.dev_ptr(),
                    d_kc_bf16.dev_ptr(),
                    d_vc_bf16.dev_ptr(),
                    d_kl_bf16_bf16.dev_ptr(),
                ),
                (
                    DType::F32,
                    DType::Fp8E4m3,
                    d_q_f32.dev_ptr(),
                    d_kc_fp8.dev_ptr(),
                    d_vc_fp8.dev_ptr(),
                    d_kl_f32_fp8.dev_ptr(),
                ),
                (
                    DType::Bf16,
                    DType::Fp8E4m3,
                    d_q_bf16.dev_ptr(),
                    d_kc_fp8.dev_ptr(),
                    d_vc_fp8.dev_ptr(),
                    d_kl_bf16_fp8.dev_ptr(),
                ),
            ] {
                kl.paged_gqa_attention(
                    stream.raw(),
                    PagedAttentionParams {
                        q: q_ptr,
                        k_cache: kc_ptr,
                        v_cache: vc_ptr,
                        block_table: d_bt.dev_ptr(),
                        out: out_ptr,
                        q_len: q_len as u32,
                        past_len: past_len as u32,
                        total_kv_len: total_kv as u32,
                        num_q_heads: num_q_heads as u32,
                        num_kv_heads: num_kv_heads as u32,
                        head_dim: head_dim as u32,
                        page_size: page_size as u32,
                        scale,
                        k_scale: 1.0,
                        v_scale: 1.0,
                        causal: true,
                        sliding_window: window as u32,
                        qo_dtype: qo_dt,
                        kv_dtype: kv_dt,
                        enable_pdl: false,
                    },
                )
                .unwrap();
            }

            let mut o_kl_f32_bf16 = vec![0.0f32; q_f32.len()];
            let mut o_kl_bf16_bf16 = vec![0u16; q_bf16.len()];
            let mut o_kl_f32_fp8 = vec![0.0f32; q_f32.len()];
            let mut o_kl_bf16_fp8 = vec![0u16; q_bf16.len()];
            d_kl_f32_bf16
                .copy_to_slice_async(0, &mut o_kl_f32_bf16, stream.raw())
                .unwrap();
            d_kl_bf16_bf16
                .copy_to_slice_async(0, &mut o_kl_bf16_bf16, stream.raw())
                .unwrap();
            d_kl_f32_fp8
                .copy_to_slice_async(0, &mut o_kl_f32_fp8, stream.raw())
                .unwrap();
            d_kl_bf16_fp8
                .copy_to_slice_async(0, &mut o_kl_bf16_fp8, stream.raw())
                .unwrap();
            stream.synchronize().unwrap();

            let (c_k_fb, e_k_fb) = cos_sim_and_max_abs(&exp_bf16, &o_kl_f32_bf16);
            let (c_k_bb, e_k_bb) = cos_sim_and_max_abs(
                &exp_bf16,
                &o_kl_bf16_bf16
                    .into_iter()
                    .map(bf16_to_f32)
                    .collect::<Vec<_>>(),
            );
            let (c_k_ff, e_k_ff) = cos_sim_and_max_abs(&exp_fp8, &o_kl_f32_fp8);
            let (c_k_bf, e_k_bf) = cos_sim_and_max_abs(
                &exp_fp8,
                &o_kl_bf16_fp8
                    .into_iter()
                    .map(bf16_to_f32)
                    .collect::<Vec<_>>(),
            );
            eprintln!(
                "sliding_window(w={window} q={q_len} past={past_len} splits={splits}): sm89_pre_bf16={c_p_bf:.7} sm89_pre_fp8={c_p_fp:.7} sm89_dec_bf16={c_d_bf:.7} sm89_dec_fp8={c_d_fp:.7} sm120_f32_bf16={c_k_fb:.7} sm120_bf16_bf16={c_k_bb:.7} sm120_f32_fp8={c_k_ff:.7} sm120_bf16_fp8={c_k_bf:.7}"
            );
            assert!(c_k_fb >= 0.999999 && e_k_fb < 1e-4);
            assert!(c_k_bb >= 0.9999 && e_k_bb < 1e-2);
            assert!(c_k_ff >= 0.999999 && e_k_ff < 1e-4);
            assert!(c_k_bf >= 0.9999 && e_k_bf < 1e-2);
        }
    }
}

fn encode_x_for_dtype(x_f32: &[f32], dt: DType) -> (Vec<u8>, Vec<f32>) {
    match dt {
        DType::F32 => {
            let mut raw = Vec::with_capacity(x_f32.len() * 4);
            for &v in x_f32 {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            (raw, x_f32.to_vec())
        }
        DType::Bf16 => {
            let mut raw = Vec::with_capacity(x_f32.len() * 2);
            let mut deq = Vec::with_capacity(x_f32.len());
            for &v in x_f32 {
                let b = f32_to_bf16(v);
                raw.extend_from_slice(&b.to_le_bytes());
                deq.push(bf16_to_f32(b));
            }
            (raw, deq)
        }
        DType::F16 => {
            let mut raw = Vec::with_capacity(x_f32.len() * 2);
            let mut deq = Vec::with_capacity(x_f32.len());
            for &v in x_f32 {
                let h = f32_to_f16(v);
                raw.extend_from_slice(&h.to_le_bytes());
                deq.push(f16_to_f32(h));
            }
            (raw, deq)
        }
        DType::Fp8E4m3 => {
            let mut raw = Vec::with_capacity(x_f32.len());
            let mut deq = Vec::with_capacity(x_f32.len());
            for &v in x_f32 {
                let c = f32_to_fp8_e4m3_host(v);
                raw.push(c);
                deq.push(fp8_e4m3_to_f32_host(c));
            }
            (raw, deq)
        }
        _ => unreachable!(),
    }
}

#[test]
fn sm89_vectorized_fp4_dp4a_multitoken_and_fp8_prefill_parity() {
    let Ok(rt) = CudaRuntime::new(0) else {
        return;
    };
    let stream = OwnedCuStream::new_non_blocking(&rt).unwrap();
    let kernels = Sm89Kernels::load_ptx_compute89(&rt, None).unwrap();
    let stats = kernels.kernel_resource_stats().unwrap();
    assert_eq!(stats.len(), SM89_KERNEL_COUNT);
    for (name, regs, local, smem) in &stats {
        assert_eq!(*local, 0, "sm89 kernel {name} spilled local={local}B");
        assert!(
            *smem <= 49152,
            "sm89 kernel {name} exceeded static smem limit: {smem}B"
        );
        eprintln!("sm89_live_attr [{name}]: regs={regs} local={local}B smem={smem}B");
    }

    let mut rng = 0x89ad_a406_0407_2026u64;

    for &(ggml_interleaved, k, n) in &[(false, 48usize, 17usize), (true, 192usize, 23usize)] {
        let nv_row_bytes = (k / 16) * 9;
        let w_scale = 0.03125f32;
        let special_scales: [u8; 10] = [0x00, 0x01, 0x38, 0x7e, 0x7f, 0x80, 0x81, 0xb8, 0xfe, 0xff];
        let mut w_gate = vec![0u8; n * nv_row_bytes];
        let mut w_up = vec![0u8; n * nv_row_bytes];
        let mut deq_gate = vec![0.0f32; n * k];
        let mut deq_up = vec![0.0f32; n * k];

        for r in 0..n {
            if ggml_interleaved {
                for c64 in 0..(k / 64) {
                    let blk = r * nv_row_bytes + c64 * 36;
                    for s in 0..4 {
                        let sbg = special_scales[(r * 3 + c64 * 5 + s) % special_scales.len()];
                        let sbu = special_scales[(r * 7 + c64 * 2 + s + 3) % special_scales.len()];
                        w_gate[blk + s] = sbg;
                        w_up[blk + s] = sbu;
                        let sc_g = ue4m3_to_f32_host(sbg) * w_scale;
                        let sc_u = ue4m3_to_f32_host(sbu) * w_scale;
                        for j in 0..8 {
                            let lg = ((r + c64 * 3 + s * 5 + j) & 0x0f) as u8;
                            let hg = ((r * 3 + c64 + s * 7 + j * 2 + 1) & 0x0f) as u8;
                            w_gate[blk + 4 + s * 8 + j] = lg | (hg << 4);
                            deq_gate[r * k + (c64 * 4 + s) * 16 + j] = sc_g * e2m1_to_f32_host(lg);
                            deq_gate[r * k + (c64 * 4 + s) * 16 + 8 + j] =
                                sc_g * e2m1_to_f32_host(hg);

                            let lu = ((r * 5 + c64 + s * 3 + j * 3) & 0x0f) as u8;
                            let hu = ((r + c64 * 7 + s * 2 + j * 5) & 0x0f) as u8;
                            w_up[blk + 4 + s * 8 + j] = lu | (hu << 4);
                            deq_up[r * k + (c64 * 4 + s) * 16 + j] = sc_u * e2m1_to_f32_host(lu);
                            deq_up[r * k + (c64 * 4 + s) * 16 + 8 + j] =
                                sc_u * e2m1_to_f32_host(hu);
                        }
                    }
                }
            } else {
                for g16 in 0..(k / 16) {
                    let blk = r * nv_row_bytes + g16 * 9;
                    let sbg = special_scales[(r + g16) % special_scales.len()];
                    let sbu = special_scales[(r * 3 + g16 + 1) % special_scales.len()];
                    w_gate[blk] = sbg;
                    w_up[blk] = sbu;
                    let sc_g = ue4m3_to_f32_host(sbg) * w_scale;
                    let sc_u = ue4m3_to_f32_host(sbu) * w_scale;
                    for j in 0..8 {
                        let lg = ((r + g16 * 2 + j) & 0x0f) as u8;
                        let hg = ((r * 2 + g16 + j + 8) & 0x0f) as u8;
                        w_gate[blk + 1 + j] = lg | (hg << 4);
                        deq_gate[r * k + g16 * 16 + 2 * j] = sc_g * e2m1_to_f32_host(lg);
                        deq_gate[r * k + g16 * 16 + 2 * j + 1] = sc_g * e2m1_to_f32_host(hg);

                        let lu = ((r * 3 + g16 + j * 3) & 0x0f) as u8;
                        let hu = ((r + g16 * 5 + j * 7) & 0x0f) as u8;
                        w_up[blk + 1 + j] = lu | (hu << 4);
                        deq_up[r * k + g16 * 16 + 2 * j] = sc_u * e2m1_to_f32_host(lu);
                        deq_up[r * k + g16 * 16 + 2 * j + 1] = sc_u * e2m1_to_f32_host(hu);
                    }
                }
            }
        }

        let d_wg = GpuBuffer::alloc(&rt, w_gate.len() + 4).unwrap();
        let d_wu = GpuBuffer::alloc(&rt, w_up.len() + 4).unwrap();
        d_wg.copy_from_slice_async(1, &w_gate, stream.raw())
            .unwrap();
        d_wu.copy_from_slice_async(1, &w_up, stream.raw()).unwrap();

        for x_dt in [DType::F32, DType::Bf16, DType::F16, DType::Fp8E4m3] {
            for &m in &[1usize, 4usize, 8usize] {
                let x_src: Vec<f32> = (0..m * k).map(|_| lcg_next(&mut rng) * 0.25).collect();
                let (x_raw, x_deq) = encode_x_for_dtype(&x_src, x_dt);
                let d_x = GpuBuffer::alloc(&rt, x_raw.len()).unwrap();
                let d_y = GpuBuffer::alloc_zeroed(&rt, m * n * 4, stream.raw()).unwrap();
                d_x.copy_from_slice_async(0, &x_raw, stream.raw()).unwrap();

                kernels
                    .launch_gemv_nvfp4(
                        stream.raw(),
                        Sm89NvFp4GemvParams {
                            x: d_x.dev_ptr(),
                            w: d_wg.dev_ptr() + 1,
                            y: d_y.dev_ptr(),
                            m: m as u32,
                            n: n as u32,
                            k: k as u32,
                            x_dtype: x_dt,
                            y_dtype: DType::F32,
                            ggml_interleaved,
                            w_scale,
                        },
                    )
                    .unwrap();

                let mut got_y = vec![0.0f32; m * n];
                d_y.copy_to_slice_async(0, &mut got_y, stream.raw())
                    .unwrap();
                stream.synchronize().unwrap();

                let mut exp_y = vec![0.0f32; m * n];
                for mi in 0..m {
                    for r in 0..n {
                        let mut acc = 0.0f64;
                        for c in 0..k {
                            acc += (deq_gate[r * k + c] as f64) * (x_deq[mi * k + c] as f64);
                        }
                        exp_y[mi * n + r] = acc as f32;
                    }
                }
                let (cos, max_err) = cos_sim_and_max_abs(&exp_y, &got_y);
                assert!(
                    cos >= 0.999999 && max_err < 1e-4,
                    "nvfp4 gemv ggml={ggml_interleaved} dt={x_dt:?} m={m}: cos={cos} err={max_err}"
                );

                if m == 1 {
                    let d_sw = GpuBuffer::alloc_zeroed(&rt, n * 2, stream.raw()).unwrap();
                    kernels
                        .launch_gemv_gate_up_swiglu_nvfp4(
                            stream.raw(),
                            Sm89NvFp4GateUpSwigluParams {
                                x: d_x.dev_ptr(),
                                w_gate: d_wg.dev_ptr() + 1,
                                w_up: d_wu.dev_ptr() + 1,
                                out: d_sw.dev_ptr(),
                                n: n as u32,
                                k: k as u32,
                                x_dtype: x_dt,
                                ggml_interleaved,
                                w_scale,
                            },
                        )
                        .unwrap();
                    let mut got_sw = vec![0u16; n];
                    d_sw.copy_to_slice_async(0, &mut got_sw, stream.raw())
                        .unwrap();
                    stream.synchronize().unwrap();
                    let got_sw_f: Vec<f32> = got_sw.into_iter().map(bf16_to_f32).collect();
                    let mut exp_sw = vec![0.0f32; n];
                    for r in 0..n {
                        let g: f64 = (0..k)
                            .map(|c| (deq_gate[r * k + c] as f64) * (x_deq[c] as f64))
                            .sum();
                        let u: f64 = (0..k)
                            .map(|c| (deq_up[r * k + c] as f64) * (x_deq[c] as f64))
                            .sum();
                        let gf = g as f32;
                        let uf = u as f32;
                        exp_sw[r] = bf16_to_f32(f32_to_bf16((gf / (1.0 + (-gf).exp())) * uf));
                    }
                    let (cs, es) = cos_sim_and_max_abs(&exp_sw, &got_sw_f);
                    assert!(cs >= 0.99999 && es < 5e-2);
                }
            }
        }
    }

    {
        let k = 96usize;
        let n = 19usize;
        let mx_rb = (k / 32) * 17;
        let mut w_mx = vec![0u8; n * mx_rb];
        for r in 0..n {
            for b in 0..(k / 32) {
                let off = r * mx_rb + b * 17;
                w_mx[off] = 121u8 + ((r + b) % 6) as u8;
                for i in 0..16 {
                    let lo = ((r * 3 + b * 5 + i) & 0x0f) as u8;
                    let hi = ((r * 7 + b * 2 + i * 3 + 1) & 0x0f) as u8;
                    w_mx[off + 1 + i] = lo | (hi << 4);
                }
            }
        }
        let d_wmx = GpuBuffer::alloc(&rt, w_mx.len() + 4).unwrap();
        d_wmx.copy_from_slice_async(1, &w_mx, stream.raw()).unwrap();

        for x_dt in [DType::F32, DType::Bf16, DType::F16, DType::Fp8E4m3] {
            for &m in &[1usize, 3usize, 8usize] {
                let x_src: Vec<f32> = (0..m * k).map(|_| lcg_next(&mut rng) * 0.4).collect();
                let (x_raw, x_deq) = encode_x_for_dtype(&x_src, x_dt);
                let d_x = GpuBuffer::alloc(&rt, x_raw.len()).unwrap();
                let d_y = GpuBuffer::alloc_zeroed(&rt, m * n * 4, stream.raw()).unwrap();
                d_x.copy_from_slice_async(0, &x_raw, stream.raw()).unwrap();
                kernels
                    .launch_gemv_mxfp4(
                        stream.raw(),
                        Sm89GemvParams {
                            x: d_x.dev_ptr(),
                            w: d_wmx.dev_ptr() + 1,
                            y: d_y.dev_ptr(),
                            m: m as u32,
                            n: n as u32,
                            k: k as u32,
                            x_dtype: x_dt,
                            y_dtype: DType::F32,
                        },
                    )
                    .unwrap();
                let mut got_y = vec![0.0f32; m * n];
                d_y.copy_to_slice_async(0, &mut got_y, stream.raw())
                    .unwrap();
                stream.synchronize().unwrap();

                let mut exp_y = vec![0.0f32; m * n];
                for mi in 0..m {
                    for r in 0..n {
                        exp_y[mi * n + r] = mxfp4_dot(
                            &w_mx[r * mx_rb..(r + 1) * mx_rb],
                            &x_deq[mi * k..(mi + 1) * k],
                        );
                    }
                }
                let (cos, max_err) = cos_sim_and_max_abs(&exp_y, &got_y);
                assert!(
                    cos >= 0.999999 && max_err < 1e-4,
                    "mxfp4 gemv dt={x_dt:?} m={m}: cos={cos} err={max_err}"
                );
            }
        }
    }

    {
        let k = 768usize;
        let n = 29usize;
        let q8_rb = (k / 32) * 34;
        let q4_rb = (k / 256) * 144;
        let q5_rb = (k / 256) * 176;
        let q6_rb = (k / 256) * 210;

        let mut w_q8 = vec![0u8; n * q8_rb];
        let mut w_q4 = vec![0u8; n * q4_rb];
        let mut w_q5 = vec![0u8; n * q5_rb];
        let mut w_q6 = vec![0u8; n * q6_rb];

        for r in 0..n {
            for b in 0..(k / 32) {
                let off = r * q8_rb + b * 34;
                w_q8[off..off + 2].copy_from_slice(&f32_to_f16(0.008).to_le_bytes());
                for i in 0..32 {
                    w_q8[off + 2 + i] =
                        ((((r * 17 + b * 13 + i * 7) % 251) as i32 - 125) as i8) as u8;
                }
            }
            for b in 0..(k / 256) {
                let o4 = r * q4_rb + b * 144;
                w_q4[o4..o4 + 2].copy_from_slice(&f32_to_f16(0.009).to_le_bytes());
                w_q4[o4 + 2..o4 + 4].copy_from_slice(&f32_to_f16(0.004).to_le_bytes());
                let mut sc = [0u8; 8];
                let mut mn = [0u8; 8];
                for j in 0..8 {
                    sc[j] = ((r * 3 + b * 5 + j * 7) % 63 + 1) as u8;
                    mn[j] = ((r * 7 + b * 11 + j * 3) % 63) as u8;
                }
                w_q4[o4 + 4..o4 + 16].copy_from_slice(&pack_k4_scales(sc, mn));
                for i in 0..128 {
                    w_q4[o4 + 16 + i] = ((r * 13 + b * 29 + i * 19) & 0xff) as u8;
                }

                let o5 = r * q5_rb + b * 176;
                w_q5[o5..o5 + 16].copy_from_slice(&w_q4[o4..o4 + 16]);
                for i in 0..160 {
                    w_q5[o5 + 16 + i] = ((r * 23 + b * 17 + i * 31) & 0xff) as u8;
                }

                let o6 = r * q6_rb + b * 210;
                for i in 0..192 {
                    w_q6[o6 + i] = ((r * 19 + b * 23 + i * 11) & 0xff) as u8;
                }
                for i in 0..16 {
                    w_q6[o6 + 192 + i] =
                        ((((r * 7 + b * 5 + i * 13) % 61) as i32 - 30) as i8) as u8;
                }
                w_q6[o6 + 208..o6 + 210].copy_from_slice(&f32_to_f16(0.007).to_le_bytes());
            }
        }

        let d_wq8 = GpuBuffer::alloc(&rt, w_q8.len() + 4).unwrap();
        let d_wq4 = GpuBuffer::alloc(&rt, w_q4.len() + 4).unwrap();
        let d_wq5 = GpuBuffer::alloc(&rt, w_q5.len() + 4).unwrap();
        let d_wq6 = GpuBuffer::alloc(&rt, w_q6.len() + 4).unwrap();
        d_wq8.copy_from_slice_async(1, &w_q8, stream.raw()).unwrap();
        d_wq4.copy_from_slice_async(2, &w_q4, stream.raw()).unwrap();
        d_wq5.copy_from_slice_async(2, &w_q5, stream.raw()).unwrap();
        d_wq6.copy_from_slice_async(1, &w_q6, stream.raw()).unwrap();

        for &(x_dt, m) in &[
            (DType::F32, 8usize),
            (DType::Bf16, 7usize),
            (DType::F16, 2usize),
            (DType::Fp8E4m3, 4usize),
        ] {
            let x_src: Vec<f32> = (0..m * k).map(|_| lcg_next(&mut rng) * 0.5).collect();
            let (x_raw, x_deq) = encode_x_for_dtype(&x_src, x_dt);
            let d_x = GpuBuffer::alloc(&rt, x_raw.len()).unwrap();
            let d_y = GpuBuffer::alloc_zeroed(&rt, m * n * 4, stream.raw()).unwrap();
            d_x.copy_from_slice_async(0, &x_raw, stream.raw()).unwrap();

            for (tag, w_ptr, rb, w_host) in [
                ("q8_0", d_wq8.dev_ptr() + 1, q8_rb, &w_q8[..]),
                ("q4_k", d_wq4.dev_ptr() + 2, q4_rb, &w_q4[..]),
                ("q5_k", d_wq5.dev_ptr() + 2, q5_rb, &w_q5[..]),
                ("q6_k", d_wq6.dev_ptr() + 1, q6_rb, &w_q6[..]),
            ] {
                let p = Sm89GemvParams {
                    x: d_x.dev_ptr(),
                    w: w_ptr,
                    y: d_y.dev_ptr(),
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    x_dtype: x_dt,
                    y_dtype: DType::F32,
                };
                match tag {
                    "q8_0" => kernels.launch_gemv_q8_0(stream.raw(), p).unwrap(),
                    "q4_k" => kernels.launch_gemv_q4_k(stream.raw(), p).unwrap(),
                    "q5_k" => kernels.launch_gemv_q5_k(stream.raw(), p).unwrap(),
                    _ => kernels.launch_gemv_q6_k(stream.raw(), p).unwrap(),
                }
                let mut got = vec![0.0f32; m * n];
                d_y.copy_to_slice_async(0, &mut got, stream.raw()).unwrap();
                stream.synchronize().unwrap();

                let mut exp = vec![0.0f32; m * n];
                for mi in 0..m {
                    let xm = &x_deq[mi * k..(mi + 1) * k];
                    for r in 0..n {
                        let wr = &w_host[r * rb..(r + 1) * rb];
                        exp[mi * n + r] = match tag {
                            "q8_0" => q8_0_dot(wr, xm),
                            "q4_k" => q4_k_dot(wr, xm),
                            "q5_k" => q5_k_dot(wr, xm),
                            _ => q6_k_dot(wr, xm),
                        };
                    }
                }
                let (cos, max_err) = cos_sim_and_max_abs(&exp, &got);
                eprintln!(
                    "sm89_dp4a_multitoken_{tag} (m={m}, dt={x_dt:?}): cos={cos:.7} max_abs={max_err:.3e}"
                );
                assert!(
                    cos >= 0.999999 && max_err < 1e-4,
                    "{tag} m={m} dt={x_dt:?}: cos={cos} err={max_err}"
                );
            }
        }
    }
}
