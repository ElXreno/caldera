#![forbid(unsafe_code)]

use caldera_cpu::{
    MXFP4_BLOCK_BYTES, MXFP4_BLOCK_ELEMS, Q4_K_BLOCK_BYTES, Q4_K_BLOCK_ELEMS, Q5_K_BLOCK_BYTES,
    Q5_K_BLOCK_ELEMS, Q6_K_BLOCK_BYTES, Q6_K_BLOCK_ELEMS, Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMS,
    bf16_to_f32, e8m0_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, mxfp4_dot, q4_k_dot, q5_k_dot,
    q6_k_dot, q8_0_dot,
};
use caldera_cuda::sm89_moe::{Sm89NextnEhConcatParams, Sm89QsaFullAttnParams};
use caldera_cuda::{
    CudaRuntime, GpuBuffer, HostMmapBuffer, KernelPackId, NvrtcApi, OwnedCuStream, PinnedHostMmap,
    SM89_MOE_KERNEL_COUNT, SharedDeviceRuntime, Sm89GdnAlphaBetaParams, Sm89GdnConv1dSiluParams,
    Sm89GdnRecurrentStepParams, Sm89HcReadParams, Sm89HcWriteParams, Sm89MoeCombineParams,
    Sm89MoeDownAccumParams, Sm89MoeGateUpSwigluParams, Sm89MoeKernels, Sm89MoeNvFp4ScaleParams,
    Sm89MoeRouterTopkParams, Sm89MoeWeightFormat, Sm89PleGateConvParams, Sm89PleNgramGatherParams,
    Sm89QsaIndexedAttnParams, Sm89QsaIndexerSelectParams, Sm89QsaKvFormat,
    Sm89QsaPrepKvAppendParams, Sm89ShexpGateSigmoidParams, VRAM_BROKER_SLAB_BYTES,
    VramBrokerConfig, compile_sm89_moe_ptx_and_cubin,
};
use caldera_hal::DType;
use std::fs;
use std::process::Command;
use std::sync::Arc;

fn lcg_u32(state: &mut u64) -> u32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*state >> 32) as u32
}

fn lcg_f32(state: &mut u64) -> f32 {
    let u = (lcg_u32(state) >> 8) as f32 / ((1u32 << 24) as f32);
    u * 2.0 - 1.0
}

fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        x.exp().ln_1p()
    }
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

fn rms_norm_cpu(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut sq = 0.0f64;
    for &v in x {
        sq += (v as f64) * (v as f64);
    }
    let inv = (((sq / (x.len() as f64)) as f32) + eps).sqrt().recip();
    x.iter()
        .zip(w.iter())
        .map(|(&xi, &wi)| xi * inv * wi)
        .collect()
}

fn mrope_axis_cpu(pair: usize, sec: [u32; 3], interleaved: bool) -> usize {
    let p = pair as u32;
    if interleaved {
        let rem = p % 3;
        if rem == 1 && (sec[1] == 0 || p < 3 * sec[1]) {
            return 1;
        }
        if rem == 2 && (sec[2] == 0 || p < 3 * sec[2]) {
            return 2;
        }
        return 0;
    }
    if p < sec[0] {
        0
    } else if p < sec[0] + sec[1] {
        1
    } else {
        2
    }
}

fn apply_mrope_cpu(
    vec: &mut [f32],
    rotary_dim: usize,
    pos3: [i32; 3],
    sec: [u32; 3],
    interleaved: bool,
    theta: f32,
) {
    let half = rotary_dim / 2;
    for pair in 0..half {
        let axis = mrope_axis_cpu(pair, sec, interleaved);
        let rpos = pos3[axis] as f32;
        let inv_freq = theta.powf(-(2.0 * (pair as f32)) / (rotary_dim as f32));
        let angle = (rpos * inv_freq) as f64;
        let (sn, cs) = angle.sin_cos();
        let x0 = vec[pair] as f64;
        let x1 = vec[pair + half] as f64;
        vec[pair] = (x0 * cs - x1 * sn) as f32;
        vec[pair + half] = (x1 * cs + x0 * sn) as f32;
    }
}

fn quantize_q8_0_vec_cpu(vec: &[f32]) -> (Vec<u8>, Vec<f32>) {
    assert!(vec.len().is_multiple_of(32));
    let nb = vec.len() / 32;
    let mut raw = vec![0u8; nb * 34];
    let mut deq = vec![0.0f32; vec.len()];
    for b in 0..nb {
        let sl = &vec[b * 32..(b + 1) * 32];
        let amax = sl.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let d16 = f32_to_f16(if amax > 0.0 { amax / 127.0 } else { 0.0 });
        let d_rt = f16_to_f32(d16);
        let inv = if d_rt > 0.0 { 1.0 / d_rt } else { 0.0 };
        let db = d16.to_le_bytes();
        raw[b * 34] = db[0];
        raw[b * 34 + 1] = db[1];
        for j in 0..32 {
            let qi = (sl[j] * inv).clamp(-127.0, 127.0).round_ties_even() as i8;
            raw[b * 34 + 2 + j] = qi as u8;
            deq[b * 32 + j] = d_rt * (qi as f32);
        }
    }
    (raw, deq)
}

fn verify_cubin_zero_local_with_cuobjdump(cubin_bytes: &[u8], tag: &str) {
    assert_eq!(&cubin_bytes[..4], b"\x7fELF", "{tag} is not an ELF CUBIN");
    let path = std::env::temp_dir().join(format!("caldera_{tag}_{}.cubin", std::process::id()));
    fs::write(&path, cubin_bytes).unwrap();
    let out = Command::new("cuobjdump")
        .arg("--dump-resource-usage")
        .arg(&path)
        .output()
        .expect("cuobjdump must be available in nix develop");
    let _ = fs::remove_file(&path);
    assert!(
        out.status.success(),
        "cuobjdump failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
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
    assert_eq!(
        checked, SM89_MOE_KERNEL_COUNT,
        "{tag} cuobjdump kernel count {checked} != expected {SM89_MOE_KERNEL_COUNT}\n{stdout}"
    );
    eprintln!(
        "sm89_moe_cubin_check [{tag}]: size={}B kernels_checked={checked} local=0B",
        cubin_bytes.len()
    );
}

#[test]
fn sm89_moe_native_cubin_zero_local_ptx_and_d3cold_pack_lifecycle() {
    let nvrtc = NvrtcApi::load().unwrap();
    let (ptx_bytes, cubin_bytes) = compile_sm89_moe_ptx_and_cubin(&nvrtc).unwrap();
    let ptx_text = String::from_utf8_lossy(&ptx_bytes);
    assert!(
        !ptx_text.contains(".local"),
        "SM89 MoE PTX contains .local spill declaration"
    );
    assert!(
        !ptx_text.contains("griddepcontrol"),
        "SM89 MoE PTX contains forbidden griddepcontrol"
    );
    assert!(
        !ptx_text.contains("tcgen05"),
        "SM89 MoE PTX contains forbidden tcgen05"
    );
    verify_cubin_zero_local_with_cuobjdump(&cubin_bytes, "sm89_moe_kernels");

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
    assert!(!shared_rt.is_sm89_moe_kernels_loaded());
    assert!(!shared_rt.is_kernel_pack_loaded(KernelPackId::Sm89Moe));

    let Ok(rt) = shared_rt.runtime() else {
        return;
    };
    assert!(shared_rt.is_context_retained());
    drop(rt);
    assert!(shared_rt.release_if_idle().unwrap());
    assert!(!shared_rt.is_context_retained());

    let k1 = shared_rt.sm89_moe_kernels().unwrap();
    let k2 = shared_rt.sm89_moe_kernels().unwrap();
    assert!(Arc::ptr_eq(&k1, &k2));
    assert!(shared_rt.is_sm89_moe_kernels_loaded());
    let stats = k1.kernel_resource_stats().unwrap();
    assert_eq!(stats.len(), SM89_MOE_KERNEL_COUNT);
    for (name, regs, local, smem) in &stats {
        assert_eq!(*local, 0, "live kernel {name} spilled local={local}B");
        eprintln!("sm89_moe_live_attr [{name}]: regs={regs} local={local}B smem={smem}B");
    }
    assert!(!shared_rt.release_if_idle().unwrap());
    drop(k1);
    drop(k2);
    assert!(shared_rt.release_if_idle().unwrap());
    assert!(!shared_rt.is_context_retained());
    assert!(!shared_rt.is_sm89_moe_kernels_loaded());

    let pack = shared_rt.kernel_pack(KernelPackId::Sm89Moe).unwrap();
    assert_eq!(pack.id(), KernelPackId::Sm89Moe);
    assert_eq!(pack.id().as_str(), "sm89_moe");
    assert!(shared_rt.is_kernel_pack_loaded(KernelPackId::Sm89Moe));
    let f_rtr = pack.get_function("sm89_moe_router_topk_f32").unwrap();
    assert_eq!(f_rtr.local_size_bytes().unwrap(), 0);
    drop(f_rtr);
    drop(pack);
    assert!(shared_rt.release_if_idle().unwrap());
    assert!(!shared_rt.is_context_retained());
}

fn gen_quant_matrix_and_dot_rows(
    fmt: Sm89MoeWeightFormat,
    rows: usize,
    cols: usize,
    ggml_interleaved: bool,
    nv_scale: f32,
    rng: &mut u64,
) -> (Vec<u8>, Vec<f32>) {
    let rb = fmt.row_bytes(cols);
    let mut raw = vec![0u8; rows * rb];
    let mut deq = vec![0.0f32; rows * cols];

    match fmt {
        Sm89MoeWeightFormat::Bf16 => {
            for r in 0..rows {
                for c in 0..cols {
                    let b = f32_to_bf16(lcg_f32(rng) * 0.25);
                    let off = r * rb + c * 2;
                    raw[off..off + 2].copy_from_slice(&b.to_le_bytes());
                    deq[r * cols + c] = bf16_to_f32(b);
                }
            }
        }
        Sm89MoeWeightFormat::F16 => {
            for r in 0..rows {
                for c in 0..cols {
                    let h = f32_to_f16(lcg_f32(rng) * 0.25);
                    let off = r * rb + c * 2;
                    raw[off..off + 2].copy_from_slice(&h.to_le_bytes());
                    deq[r * cols + c] = f16_to_f32(h);
                }
            }
        }
        Sm89MoeWeightFormat::Q8_0 => {
            let nb = cols / Q8_0_BLOCK_ELEMS;
            for r in 0..rows {
                for b in 0..nb {
                    let off = r * rb + b * Q8_0_BLOCK_BYTES;
                    let d16 = f32_to_f16(0.001 + (lcg_f32(rng).abs() * 0.0015));
                    raw[off..off + 2].copy_from_slice(&d16.to_le_bytes());
                    for i in 0..32 {
                        let qi = ((lcg_u32(rng) % 241) as i32 - 120) as i8;
                        raw[off + 2 + i] = qi as u8;
                    }
                }
                let mut unit = vec![0.0f32; cols];
                for c in 0..cols {
                    unit[c] = 1.0;
                    deq[r * cols + c] = q8_0_dot(&raw[r * rb..(r + 1) * rb], &unit);
                    unit[c] = 0.0;
                }
            }
        }
        Sm89MoeWeightFormat::Q4K => {
            let nb = cols / Q4_K_BLOCK_ELEMS;
            for r in 0..rows {
                for b in 0..nb {
                    let off = r * rb + b * Q4_K_BLOCK_BYTES;
                    let d = f32_to_f16(0.0012).to_le_bytes();
                    let dm = f32_to_f16(0.0005).to_le_bytes();
                    raw[off..off + 2].copy_from_slice(&d);
                    raw[off + 2..off + 4].copy_from_slice(&dm);
                    let mut sc = [0u8; 8];
                    let mut mn = [0u8; 8];
                    for j in 0..8 {
                        sc[j] = ((lcg_u32(rng) % 31) + 1) as u8;
                        mn[j] = (lcg_u32(rng) % 19) as u8;
                    }
                    raw[off + 4..off + 16].copy_from_slice(&pack_k4_scales(sc, mn));
                    for i in 0..128 {
                        raw[off + 16 + i] = (lcg_u32(rng) & 0xff) as u8;
                    }
                }
            }
        }
        Sm89MoeWeightFormat::Q5K => {
            let nb = cols / Q5_K_BLOCK_ELEMS;
            for r in 0..rows {
                for b in 0..nb {
                    let off = r * rb + b * Q5_K_BLOCK_BYTES;
                    let d = f32_to_f16(0.0007).to_le_bytes();
                    let dm = f32_to_f16(0.0004).to_le_bytes();
                    raw[off..off + 2].copy_from_slice(&d);
                    raw[off + 2..off + 4].copy_from_slice(&dm);
                    let mut sc = [0u8; 8];
                    let mut mn = [0u8; 8];
                    for j in 0..8 {
                        sc[j] = ((lcg_u32(rng) % 31) + 1) as u8;
                        mn[j] = (lcg_u32(rng) % 19) as u8;
                    }
                    raw[off + 4..off + 16].copy_from_slice(&pack_k4_scales(sc, mn));
                    for i in 0..160 {
                        raw[off + 16 + i] = (lcg_u32(rng) & 0xff) as u8;
                    }
                }
            }
        }
        Sm89MoeWeightFormat::Q6K => {
            let nb = cols / Q6_K_BLOCK_ELEMS;
            for r in 0..rows {
                for b in 0..nb {
                    let off = r * rb + b * Q6_K_BLOCK_BYTES;
                    for i in 0..192 {
                        raw[off + i] = (lcg_u32(rng) & 0xff) as u8;
                    }
                    for i in 0..16 {
                        raw[off + 192 + i] = (((lcg_u32(rng) % 31) as i32 - 15) as i8) as u8;
                    }
                    let d = f32_to_f16(0.0008).to_le_bytes();
                    raw[off + 208..off + 210].copy_from_slice(&d);
                }
            }
        }
        Sm89MoeWeightFormat::MxFp4 => {
            let nb = cols / MXFP4_BLOCK_ELEMS;
            for r in 0..rows {
                for b in 0..nb {
                    let off = r * rb + b * MXFP4_BLOCK_BYTES;
                    let exp_u = 119u8 + (lcg_u32(rng) % 4) as u8;
                    raw[off] = exp_u;
                    let sc = e8m0_to_f32(exp_u);
                    for i in 0..16 {
                        let lo = (lcg_u32(rng) & 0x0f) as u8;
                        let hi = (lcg_u32(rng) & 0x0f) as u8;
                        raw[off + 1 + i] = lo | (hi << 4);
                        deq[r * cols + b * 32 + i] = sc * e2m1_to_f32_host(lo);
                        deq[r * cols + b * 32 + 16 + i] = sc * e2m1_to_f32_host(hi);
                    }
                }
            }
        }
        Sm89MoeWeightFormat::NvFp4 => {
            if ggml_interleaved {
                for r in 0..rows {
                    for c64 in 0..(cols / 64) {
                        let blk = r * rb + c64 * 36;
                        for s in 0..4 {
                            let sb = 0x22u8 + (lcg_u32(rng) % 6) as u8;
                            raw[blk + s] = sb;
                            let sc = ue4m3_to_f32_host(sb) * nv_scale;
                            for j in 0..8 {
                                let lo = (lcg_u32(rng) & 0x0f) as u8;
                                let hi = (lcg_u32(rng) & 0x0f) as u8;
                                raw[blk + 4 + s * 8 + j] = lo | (hi << 4);
                                deq[r * cols + c64 * 64 + s * 16 + j] = sc * e2m1_to_f32_host(lo);
                                deq[r * cols + c64 * 64 + s * 16 + 8 + j] =
                                    sc * e2m1_to_f32_host(hi);
                            }
                        }
                    }
                }
            } else {
                for r in 0..rows {
                    for g16 in 0..(cols / 16) {
                        let blk = r * rb + g16 * 9;
                        let sb = 0x2eu8 + (lcg_u32(rng) % 6) as u8;
                        raw[blk] = sb;
                        let sc = ue4m3_to_f32_host(sb) * nv_scale;
                        for j in 0..8 {
                            let lo = (lcg_u32(rng) & 0x0f) as u8;
                            let hi = (lcg_u32(rng) & 0x0f) as u8;
                            raw[blk + 1 + j] = lo | (hi << 4);
                            deq[r * cols + g16 * 16 + 2 * j] = sc * e2m1_to_f32_host(lo);
                            deq[r * cols + g16 * 16 + 2 * j + 1] = sc * e2m1_to_f32_host(hi);
                        }
                    }
                }
            }
        }
    }
    (raw, deq)
}

fn cpu_quant_row_dot(
    fmt: Sm89MoeWeightFormat,
    raw: &[u8],
    deq: &[f32],
    row: usize,
    cols: usize,
    x: &[f32],
) -> f32 {
    let rb = fmt.row_bytes(cols);
    let r_raw = &raw[row * rb..(row + 1) * rb];
    match fmt {
        Sm89MoeWeightFormat::Q8_0 => q8_0_dot(r_raw, x),
        Sm89MoeWeightFormat::Q4K => q4_k_dot(r_raw, x),
        Sm89MoeWeightFormat::Q5K => q5_k_dot(r_raw, x),
        Sm89MoeWeightFormat::Q6K => q6_k_dot(r_raw, x),
        Sm89MoeWeightFormat::MxFp4 => mxfp4_dot(r_raw, x),
        Sm89MoeWeightFormat::Bf16 | Sm89MoeWeightFormat::F16 | Sm89MoeWeightFormat::NvFp4 => {
            let r_deq = &deq[row * cols..(row + 1) * cols];
            let mut acc = 0.0f64;
            for c in 0..cols {
                acc += (r_deq[c] as f64) * (x[c] as f64);
            }
            acc as f32
        }
    }
}

#[test]
fn sm89_moe_router_shexp_combine_and_all_8_quant_formats_hot_cold_parity() {
    let Ok(rt) = CudaRuntime::new(0) else {
        return;
    };
    let stream = OwnedCuStream::new_non_blocking(&rt).unwrap();
    let kernels = Sm89MoeKernels::load_ptx_compute89(&rt, None).unwrap();
    kernels.verify_zero_local_memory().unwrap();

    let mut rng = 0x89ab_cdef_2026_002au64;

    {
        let m = 6usize;
        let e = 512usize;
        let top_k = 10usize;
        let mut logits: Vec<f32> = (0..m * e).map(|_| lcg_f32(&mut rng) * 3.0).collect();
        logits[17] = 4.25;
        logits[83] = 4.25;
        logits[e + 5] = f32::NAN;
        logits[e + 129] = f32::NAN;
        logits[3 * e] = f32::NAN;

        let d_logits = GpuBuffer::alloc(&rt, logits.len() * 4).unwrap();
        let d_ids = GpuBuffer::alloc_zeroed(&rt, m * top_k * 4, stream.raw()).unwrap();
        let d_wts = GpuBuffer::alloc_zeroed(&rt, m * top_k * 4, stream.raw()).unwrap();
        d_logits
            .copy_from_slice_async(0, &logits, stream.raw())
            .unwrap();

        for &(use_sigmoid, norm_weights) in
            &[(false, true), (false, false), (true, true), (true, false)]
        {
            kernels
                .launch_moe_router_topk_f32(
                    stream.raw(),
                    Sm89MoeRouterTopkParams {
                        logits: d_logits.dev_ptr(),
                        top_ids: d_ids.dev_ptr(),
                        top_weights: d_wts.dev_ptr(),
                        num_tokens: m as u32,
                        num_experts: e as u32,
                        top_k: top_k as u32,
                        use_sigmoid,
                        norm_weights,
                    },
                )
                .unwrap();

            let mut got_ids = vec![0u32; m * top_k];
            let mut got_wts = vec![0.0f32; m * top_k];
            d_ids
                .copy_to_slice_async(0, &mut got_ids, stream.raw())
                .unwrap();
            d_wts
                .copy_to_slice_async(0, &mut got_wts, stream.raw())
                .unwrap();
            stream.synchronize().unwrap();

            let mut exp_ids = vec![0u32; m * top_k];
            let mut exp_wts = vec![0.0f32; m * top_k];
            for t in 0..m {
                let row = &logits[t * e..(t + 1) * e];
                let mut scores = vec![-2.0f32; e];
                if use_sigmoid {
                    for (idx, &v) in row.iter().enumerate() {
                        if !v.is_nan() {
                            scores[idx] = sigmoid_f32(v);
                        }
                    }
                } else {
                    let mut mx = f32::NEG_INFINITY;
                    for &v in row {
                        if !v.is_nan() && v > mx {
                            mx = v;
                        }
                    }
                    let mut sum_e = 0.0f32;
                    let mut exps = vec![0.0f32; e];
                    for (idx, &v) in row.iter().enumerate() {
                        if !v.is_nan() {
                            exps[idx] = (v - mx).exp();
                            sum_e += exps[idx];
                        }
                    }
                    for idx in 0..e {
                        if !row[idx].is_nan() {
                            scores[idx] = exps[idx] / sum_e;
                        }
                    }
                }
                let mut order: Vec<(usize, f32)> = scores
                    .into_iter()
                    .enumerate()
                    .filter(|&(_, s)| s >= 0.0)
                    .collect();
                order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let mut top: Vec<(usize, f32)> = order[..top_k].to_vec();
                if norm_weights {
                    let s: f32 = top.iter().map(|x| x.1).sum();
                    for x in &mut top {
                        x.1 /= s;
                    }
                }
                for k in 0..top_k {
                    exp_ids[t * top_k + k] = top[k].0 as u32;
                    exp_wts[t * top_k + k] = top[k].1;
                    assert!(!row[top[k].0].is_nan(), "router selected a NaN expert");
                }
            }
            assert_eq!(
                got_ids, exp_ids,
                "router ids mismatch sig={use_sigmoid} norm={norm_weights}"
            );
            let (cos, max_err) = cos_sim_and_max_abs(&exp_wts, &got_wts);
            eprintln!(
                "sm89_moe_router_topk_f32 (sig={use_sigmoid}, norm={norm_weights}): cos={cos:.7} max_abs={max_err:.3e}"
            );
            assert!(cos >= 0.999999 && max_err < 1e-5);
        }
    }

    {
        let m = 5usize;
        let h = 256usize;
        let top_k = 4usize;
        let x_bf16: Vec<u16> = (0..m * h).map(|_| f32_to_bf16(lcg_f32(&mut rng))).collect();
        let w_sh_bf16: Vec<u16> = (0..h)
            .map(|_| f32_to_bf16(lcg_f32(&mut rng) * 0.4))
            .collect();
        let expert_outs: Vec<f32> = (0..m * top_k * h)
            .map(|_| lcg_f32(&mut rng) * 0.5)
            .collect();
        let top_w: Vec<f32> = (0..m * top_k)
            .map(|_| 0.1 + 0.3 * lcg_f32(&mut rng).abs())
            .collect();
        let routed_pre: Vec<f32> = (0..m * h).map(|_| lcg_f32(&mut rng) * 0.2).collect();
        let shexp_out: Vec<f32> = (0..m * h).map(|_| lcg_f32(&mut rng) * 0.5).collect();

        let d_x = GpuBuffer::alloc(&rt, x_bf16.len() * 2).unwrap();
        let d_wsh = GpuBuffer::alloc(&rt, w_sh_bf16.len() * 2).unwrap();
        let d_gate = GpuBuffer::alloc_zeroed(&rt, m * 4, stream.raw()).unwrap();
        let d_eo = GpuBuffer::alloc(&rt, expert_outs.len() * 4).unwrap();
        let d_tw = GpuBuffer::alloc(&rt, top_w.len() * 4).unwrap();
        let d_rp = GpuBuffer::alloc(&rt, routed_pre.len() * 4).unwrap();
        let d_sho = GpuBuffer::alloc(&rt, shexp_out.len() * 4).unwrap();
        let d_out = GpuBuffer::alloc_zeroed(&rt, m * h * 4, stream.raw()).unwrap();

        d_x.copy_from_slice_async(0, &x_bf16, stream.raw()).unwrap();
        d_wsh
            .copy_from_slice_async(0, &w_sh_bf16, stream.raw())
            .unwrap();
        d_eo.copy_from_slice_async(0, &expert_outs, stream.raw())
            .unwrap();
        d_tw.copy_from_slice_async(0, &top_w, stream.raw()).unwrap();
        d_rp.copy_from_slice_async(0, &routed_pre, stream.raw())
            .unwrap();
        d_sho
            .copy_from_slice_async(0, &shexp_out, stream.raw())
            .unwrap();

        kernels
            .launch_shexp_gate_sigmoid_f32(
                stream.raw(),
                Sm89ShexpGateSigmoidParams {
                    x: d_x.dev_ptr(),
                    w_shexp: d_wsh.dev_ptr(),
                    out_gate: d_gate.dev_ptr(),
                    num_tokens: m as u32,
                    hidden_size: h as u32,
                    x_dtype: DType::Bf16,
                    w_dtype: DType::Bf16,
                },
            )
            .unwrap();

        kernels
            .launch_moe_combine_f32(
                stream.raw(),
                Sm89MoeCombineParams {
                    expert_outs: Some(d_eo.dev_ptr()),
                    top_weights: Some(d_tw.dev_ptr()),
                    routed_out: Some(d_rp.dev_ptr()),
                    shexp_out: Some(d_sho.dev_ptr()),
                    shexp_gate: Some(d_gate.dev_ptr()),
                    out: d_out.dev_ptr(),
                    num_tokens: m as u32,
                    hidden_size: h as u32,
                    top_k: top_k as u32,
                    shexp_dtype: DType::F32,
                },
            )
            .unwrap();

        let mut got_gate = vec![0.0f32; m];
        let mut got_comb = vec![0.0f32; m * h];
        d_gate
            .copy_to_slice_async(0, &mut got_gate, stream.raw())
            .unwrap();
        d_out
            .copy_to_slice_async(0, &mut got_comb, stream.raw())
            .unwrap();
        stream.synchronize().unwrap();

        let mut exp_gate = vec![0.0f32; m];
        let mut exp_comb = vec![0.0f32; m * h];
        for t in 0..m {
            let mut dot = 0.0f64;
            for d in 0..h {
                dot += (bf16_to_f32(x_bf16[t * h + d]) as f64) * (bf16_to_f32(w_sh_bf16[d]) as f64);
            }
            let g = sigmoid_f32(dot as f32);
            exp_gate[t] = g;
            for d in 0..h {
                let mut acc = routed_pre[t * h + d] as f64;
                for k in 0..top_k {
                    acc += (top_w[t * top_k + k] as f64)
                        * (expert_outs[(t * top_k + k) * h + d] as f64);
                }
                acc += (shexp_out[t * h + d] as f64) * (g as f64);
                exp_comb[t * h + d] = acc as f32;
            }
        }
        let (cg, eg) = cos_sim_and_max_abs(&exp_gate, &got_gate);
        let (cc, ec) = cos_sim_and_max_abs(&exp_comb, &got_comb);
        eprintln!("sm89_shexp_gate_sigmoid_f32: cos={cg:.7} max_abs={eg:.3e}");
        eprintln!("sm89_moe_combine_f32: cos={cc:.7} max_abs={ec:.3e}");
        assert!(cg >= 0.999999 && eg < 1e-5);
        assert!(cc >= 0.999999 && ec < 1e-5);
    }

    let m = 5usize;
    let num_experts = 6usize;
    let top_k = 4usize;
    let h = 256usize;
    let ff = 256usize;
    let x_f32: Vec<f32> = (0..m * h).map(|_| lcg_f32(&mut rng) * 0.6).collect();
    let top_ids: Vec<u32> = vec![0, 1, 2, 4, 3, 5, 1, 0, 2, 3, 4, 5, 1, 4, 0, 2, 5, 2, 3, 1];
    let top_weights: Vec<f32> = (0..m * top_k)
        .map(|i| 0.15 + 0.1 * ((i % 4) as f32))
        .collect();
    let is_hot = [true, false, true, true, false, true];

    let d_x = GpuBuffer::alloc(&rt, x_f32.len() * 4).unwrap();
    let d_ids = GpuBuffer::alloc(&rt, top_ids.len() * 4).unwrap();
    let d_tw = GpuBuffer::alloc(&rt, top_weights.len() * 4).unwrap();
    let d_inter = GpuBuffer::alloc_zeroed(&rt, m * top_k * ff * 4, stream.raw()).unwrap();
    let d_out = GpuBuffer::alloc_zeroed(&rt, m * h * 4, stream.raw()).unwrap();
    let d_out_det = GpuBuffer::alloc_zeroed(&rt, m * h * 4, stream.raw()).unwrap();

    d_x.copy_from_slice_async(0, &x_f32, stream.raw()).unwrap();
    d_ids
        .copy_from_slice_async(0, &top_ids, stream.raw())
        .unwrap();
    d_tw.copy_from_slice_async(0, &top_weights, stream.raw())
        .unwrap();

    let mut format_cases = Vec::new();
    for fmt in Sm89MoeWeightFormat::ALL {
        format_cases.push((fmt, false, 0usize));
        if fmt == Sm89MoeWeightFormat::NvFp4 {
            format_cases.push((fmt, true, 256usize));
        }
    }

    for (fmt, ggml_interleaved, pad_bytes) in format_cases {
        let gu_mat_bytes = ff * fmt.row_bytes(h);
        let dn_mat_bytes = h * fmt.row_bytes(ff);
        let up_off = gu_mat_bytes + pad_bytes;
        let dn_off = up_off + gu_mat_bytes + pad_bytes;
        let blob_bytes = dn_off + dn_mat_bytes;

        let g_sc = 0.125f32;
        let u_sc = 0.25f32;
        let d_sc = 0.1875f32;

        let mut expert_bufs: Vec<Option<GpuBuffer>> = Vec::with_capacity(num_experts);
        let mut ptrs_host = vec![0u64; num_experts];
        let mut gates_raw = Vec::with_capacity(num_experts);
        let mut gates_deq = Vec::with_capacity(num_experts);
        let mut ups_raw = Vec::with_capacity(num_experts);
        let mut ups_deq = Vec::with_capacity(num_experts);
        let mut dns_raw = Vec::with_capacity(num_experts);
        let mut dns_deq = Vec::with_capacity(num_experts);

        for &hot in &is_hot {
            let (gr, gd) =
                gen_quant_matrix_and_dot_rows(fmt, ff, h, ggml_interleaved, g_sc, &mut rng);
            let (ur, ud) =
                gen_quant_matrix_and_dot_rows(fmt, ff, h, ggml_interleaved, u_sc, &mut rng);
            let (dr, dd) =
                gen_quant_matrix_and_dot_rows(fmt, h, ff, ggml_interleaved, d_sc, &mut rng);
            if hot {
                let mut blob = vec![0u8; blob_bytes];
                blob[..gu_mat_bytes].copy_from_slice(&gr);
                blob[up_off..up_off + gu_mat_bytes].copy_from_slice(&ur);
                blob[dn_off..dn_off + dn_mat_bytes].copy_from_slice(&dr);
                let gbuf = GpuBuffer::alloc(&rt, blob.len()).unwrap();
                gbuf.copy_from_slice_async(0, &blob, stream.raw()).unwrap();
                ptrs_host[expert_bufs.len()] = gbuf.dev_ptr();
                expert_bufs.push(Some(gbuf));
            } else {
                ptrs_host[expert_bufs.len()] = 0;
                expert_bufs.push(None);
            }
            gates_raw.push(gr);
            gates_deq.push(gd);
            ups_raw.push(ur);
            ups_deq.push(ud);
            dns_raw.push(dr);
            dns_deq.push(dd);
        }

        let d_ptrs = GpuBuffer::alloc(&rt, ptrs_host.len() * 8).unwrap();
        d_ptrs
            .copy_from_slice_async(0, &ptrs_host, stream.raw())
            .unwrap();

        let mut cold_cpu_out = vec![0.0f32; m * h];
        let mut expected_total = vec![0.0f32; m * h];
        for t in 0..m {
            let xt = &x_f32[t * h..(t + 1) * h];
            let mut hot_acc = vec![0.0f64; h];
            let mut cold_acc = vec![0.0f64; h];
            for ks in 0..top_k {
                let eid = top_ids[t * top_k + ks] as usize;
                let wk = top_weights[t * top_k + ks] as f64;
                let mut inter_e = vec![0.0f32; ff];
                for (r, dst) in inter_e.iter_mut().enumerate() {
                    let gv = cpu_quant_row_dot(fmt, &gates_raw[eid], &gates_deq[eid], r, h, xt);
                    let uv = cpu_quant_row_dot(fmt, &ups_raw[eid], &ups_deq[eid], r, h, xt);
                    *dst = silu_f32(gv) * uv;
                }
                for r in 0..h {
                    let dv = cpu_quant_row_dot(fmt, &dns_raw[eid], &dns_deq[eid], r, ff, &inter_e);
                    if is_hot[eid] {
                        hot_acc[r] += wk * (dv as f64);
                    } else {
                        cold_acc[r] += wk * (dv as f64);
                    }
                }
            }
            for r in 0..h {
                cold_cpu_out[t * h + r] = cold_acc[r] as f32;
                expected_total[t * h + r] = ((cold_cpu_out[t * h + r] as f64) + hot_acc[r]) as f32;
            }
        }

        d_out
            .copy_from_slice_async(0, &cold_cpu_out, stream.raw())
            .unwrap();
        d_out_det
            .copy_from_slice_async(0, &cold_cpu_out, stream.raw())
            .unwrap();

        let nv_params = Sm89MoeNvFp4ScaleParams {
            ggml_interleaved,
            gate_scale: g_sc,
            up_scale: u_sc,
            down_scale: d_sc,
            expert_gate_scales: None,
            expert_up_scales: None,
            expert_down_scales: None,
        };

        kernels
            .launch_moe_gate_up_swiglu(
                stream.raw(),
                fmt,
                Sm89MoeGateUpSwigluParams {
                    x: d_x.dev_ptr(),
                    expert_ptrs: d_ptrs.dev_ptr(),
                    top_ids: d_ids.dev_ptr(),
                    inter_out: d_inter.dev_ptr(),
                    up_offset_bytes: up_off as u64,
                    num_tokens: m as u32,
                    top_k: top_k as u32,
                    num_experts: num_experts as u32,
                    hidden_size: h as u32,
                    ff_size: ff as u32,
                    x_dtype: DType::F32,
                    nvfp4: nv_params,
                },
            )
            .unwrap();

        kernels
            .launch_moe_down_accum(
                stream.raw(),
                fmt,
                Sm89MoeDownAccumParams {
                    inter: d_inter.dev_ptr(),
                    expert_ptrs: d_ptrs.dev_ptr(),
                    top_ids: d_ids.dev_ptr(),
                    top_weights: d_tw.dev_ptr(),
                    out: d_out.dev_ptr(),
                    down_offset_bytes: dn_off as u64,
                    num_tokens: m as u32,
                    top_k: top_k as u32,
                    num_experts: num_experts as u32,
                    hidden_size: h as u32,
                    ff_size: ff as u32,
                    accumulate: true,
                    nvfp4: nv_params,
                },
            )
            .unwrap();

        kernels
            .launch_moe_down_accum(
                stream.raw(),
                fmt,
                Sm89MoeDownAccumParams {
                    inter: d_inter.dev_ptr(),
                    expert_ptrs: d_ptrs.dev_ptr(),
                    top_ids: d_ids.dev_ptr(),
                    top_weights: d_tw.dev_ptr(),
                    out: d_out_det.dev_ptr(),
                    down_offset_bytes: dn_off as u64,
                    num_tokens: m as u32,
                    top_k: top_k as u32,
                    num_experts: num_experts as u32,
                    hidden_size: h as u32,
                    ff_size: ff as u32,
                    accumulate: true,
                    nvfp4: nv_params,
                },
            )
            .unwrap();

        let mut got = vec![0.0f32; m * h];
        let mut got_det = vec![0.0f32; m * h];
        d_out
            .copy_to_slice_async(0, &mut got, stream.raw())
            .unwrap();
        d_out_det
            .copy_to_slice_async(0, &mut got_det, stream.raw())
            .unwrap();
        stream.synchronize().unwrap();

        for idx in 0..got.len() {
            assert_eq!(
                got[idx].to_bits(),
                got_det[idx].to_bits(),
                "non-deterministic MoE down_accum for {}",
                fmt.as_str()
            );
        }
        let (cos, max_err) = cos_sim_and_max_abs(&expected_total, &got);
        eprintln!(
            "sm89_moe_swiglu_{} (interleaved={ggml_interleaved}, pad={pad_bytes}): cos={cos:.7} max_abs={max_err:.3e}",
            fmt.as_str()
        );
        assert!(
            cos >= 0.99999 && max_err < 1e-3,
            "MoE SwiGLU {} parity failed: cos={cos} max_err={max_err}",
            fmt.as_str()
        );
        drop(expert_bufs);
    }
}

#[test]
fn sm89_moe_hc_gdn_qsa_ple_parity() {
    let Ok(rt) = CudaRuntime::new(0) else {
        return;
    };
    let stream = OwnedCuStream::new_non_blocking(&rt).unwrap();
    let kernels = Sm89MoeKernels::load_ptx_compute89(&rt, None).unwrap();
    let mut rng = 0x51a0_7788_2026_8989u64;

    {
        let m = 7usize;
        let hc = 4usize;
        let h = 256usize;
        let hc_dim = hc * h;
        let lr = 64usize;
        let eps = 1e-6f32;

        let r_in: Vec<f32> = (0..m * hc_dim).map(|_| lcg_f32(&mut rng)).collect();
        let norm_w: Vec<f32> = (0..hc_dim)
            .map(|_| 0.8 + 0.4 * lcg_f32(&mut rng).abs())
            .collect();
        let down_codes: Vec<u8> = (0..lr * hc_dim)
            .map(|_| f32_to_fp8_e4m3_host(lcg_f32(&mut rng) * 1.5))
            .collect();
        let down_sc_bf16: Vec<u16> = (0..lr)
            .map(|_| f32_to_bf16(0.02 + 0.03 * lcg_f32(&mut rng).abs()))
            .collect();
        let up_codes: Vec<u8> = (0..hc_dim * lr)
            .map(|_| f32_to_fp8_e4m3_host(lcg_f32(&mut rng) * 1.5))
            .collect();
        let up_sc_bf16: Vec<u16> = (0..hc_dim)
            .map(|_| f32_to_bf16(0.02 + 0.03 * lcg_f32(&mut rng).abs()))
            .collect();
        let inj_bf16: Vec<u16> = (0..hc * hc_dim)
            .map(|_| f32_to_bf16(lcg_f32(&mut rng) * 0.15))
            .collect();
        let r_mix: [f32; 16] = [
            0.85, 0.05, 0.05, 0.05, 0.05, 0.85, 0.05, 0.05, 0.05, 0.05, 0.85, 0.05, 0.05, 0.05,
            0.05, 0.85,
        ];
        let block_out: Vec<f32> = (0..m * h).map(|_| lcg_f32(&mut rng) * 0.4).collect();

        let d_r = GpuBuffer::alloc(&rt, r_in.len() * 4).unwrap();
        let d_nw = GpuBuffer::alloc(&rt, norm_w.len() * 4).unwrap();
        let d_dc = GpuBuffer::alloc(&rt, down_codes.len()).unwrap();
        let d_ds = GpuBuffer::alloc(&rt, down_sc_bf16.len() * 2).unwrap();
        let d_uc = GpuBuffer::alloc(&rt, up_codes.len()).unwrap();
        let d_us = GpuBuffer::alloc(&rt, up_sc_bf16.len() * 2).unwrap();
        let d_iw = GpuBuffer::alloc(&rt, inj_bf16.len() * 2).unwrap();
        let d_rmw = GpuBuffer::alloc(&rt, r_mix.len() * 4).unwrap();
        let d_rmixed = GpuBuffer::alloc_zeroed(&rt, r_in.len() * 4, stream.raw()).unwrap();
        let d_xin = GpuBuffer::alloc_zeroed(&rt, m * h * 4, stream.raw()).unwrap();
        let d_isc = GpuBuffer::alloc_zeroed(&rt, m * hc * 4, stream.raw()).unwrap();
        let d_bo = GpuBuffer::alloc(&rt, block_out.len() * 4).unwrap();
        let d_rout = GpuBuffer::alloc_zeroed(&rt, r_in.len() * 4, stream.raw()).unwrap();

        d_r.copy_from_slice_async(0, &r_in, stream.raw()).unwrap();
        d_nw.copy_from_slice_async(0, &norm_w, stream.raw())
            .unwrap();
        d_dc.copy_from_slice_async(0, &down_codes, stream.raw())
            .unwrap();
        d_ds.copy_from_slice_async(0, &down_sc_bf16, stream.raw())
            .unwrap();
        d_uc.copy_from_slice_async(0, &up_codes, stream.raw())
            .unwrap();
        d_us.copy_from_slice_async(0, &up_sc_bf16, stream.raw())
            .unwrap();
        d_iw.copy_from_slice_async(0, &inj_bf16, stream.raw())
            .unwrap();
        d_rmw
            .copy_from_slice_async(0, &r_mix, stream.raw())
            .unwrap();
        d_bo.copy_from_slice_async(0, &block_out, stream.raw())
            .unwrap();

        kernels
            .launch_hc_read_f32(
                stream.raw(),
                Sm89HcReadParams {
                    r_streams: d_r.dev_ptr(),
                    norm_w: d_nw.dev_ptr(),
                    down_w: Some(d_dc.dev_ptr()),
                    down_scales: Some(d_ds.dev_ptr()),
                    up_w: Some(d_uc.dev_ptr()),
                    up_scales: Some(d_us.dev_ptr()),
                    inject_w: Some(d_iw.dev_ptr()),
                    pre_gates: None,
                    pre_inject: None,
                    r_mix_w: Some(d_rmw.dev_ptr()),
                    r_mixed_out: Some(d_rmixed.dev_ptr()),
                    x_in_out: Some(d_xin.dev_ptr()),
                    inject_scale_out: Some(d_isc.dev_ptr()),
                    num_tokens: m as u32,
                    hidden_size: h as u32,
                    hc_count: hc as u32,
                    hc_lr: lr as u32,
                    norm_w_dtype: DType::F32,
                    down_w_dtype: DType::Fp8E4m3,
                    down_scale_dtype: DType::Bf16,
                    up_w_dtype: DType::Fp8E4m3,
                    up_scale_dtype: DType::Bf16,
                    inject_w_dtype: DType::Bf16,
                    r_mix_per_token: false,
                    eps,
                },
            )
            .unwrap();

        kernels
            .launch_hc_write_f32(
                stream.raw(),
                Sm89HcWriteParams {
                    r_mixed: d_rmixed.dev_ptr(),
                    inject_scale: Some(d_isc.dev_ptr()),
                    block_out: d_bo.dev_ptr(),
                    r_out: d_rout.dev_ptr(),
                    num_tokens: m as u32,
                    hidden_size: h as u32,
                    hc_count: hc as u32,
                    block_out_dtype: DType::F32,
                },
            )
            .unwrap();

        let mut got_rm = vec![0.0f32; m * hc_dim];
        let mut got_xin = vec![0.0f32; m * h];
        let mut got_isc = vec![0.0f32; m * hc];
        let mut got_rout = vec![0.0f32; m * hc_dim];
        d_rmixed
            .copy_to_slice_async(0, &mut got_rm, stream.raw())
            .unwrap();
        d_xin
            .copy_to_slice_async(0, &mut got_xin, stream.raw())
            .unwrap();
        d_isc
            .copy_to_slice_async(0, &mut got_isc, stream.raw())
            .unwrap();
        d_rout
            .copy_to_slice_async(0, &mut got_rout, stream.raw())
            .unwrap();
        stream.synchronize().unwrap();

        let inv_hc = 1.0f32 / (hc as f32);
        let mut exp_rm = vec![0.0f32; m * hc_dim];
        let mut exp_xin = vec![0.0f32; m * h];
        let mut exp_isc = vec![0.0f32; m * hc];
        let mut exp_rout = vec![0.0f32; m * hc_dim];

        for t in 0..m {
            let mut xn = vec![0.0f32; hc_dim];
            for c in 0..hc {
                let sl = &r_in[t * hc_dim + c * h..t * hc_dim + (c + 1) * h];
                let wn = &norm_w[c * h..(c + 1) * h];
                xn[c * h..(c + 1) * h].copy_from_slice(&rms_norm_cpu(sl, wn, eps));
            }
            for s in 0..hc {
                for d in 0..h {
                    let mut acc = 0.0f32;
                    for c in 0..hc {
                        acc += r_mix[s * hc + c] * r_in[t * hc_dim + c * h + d];
                    }
                    exp_rm[t * hc_dim + s * h + d] = acc;
                }
            }
            let mut lo = vec![0.0f32; lr];
            for r in 0..lr {
                let mut acc = 0.0f64;
                for col in 0..hc_dim {
                    acc += (fp8_e4m3_to_f32_host(down_codes[r * hc_dim + col]) as f64)
                        * (xn[col] as f64);
                }
                lo[r] = silu_f32((acc as f32) * bf16_to_f32(down_sc_bf16[r]) * inv_hc);
            }
            for c in 0..hc {
                let mut iacc = 0.0f64;
                for col in 0..hc_dim {
                    iacc += (bf16_to_f32(inj_bf16[c * hc_dim + col]) as f64) * (xn[col] as f64);
                }
                exp_isc[t * hc + c] = 2.0 * sigmoid_f32((iacc as f32) * inv_hc);
                for d in 0..h {
                    let col_idx = c * h + d;
                    let mut uacc = 0.0f64;
                    for r in 0..lr {
                        uacc += (fp8_e4m3_to_f32_host(up_codes[col_idx * lr + r]) as f64)
                            * (lo[r] as f64);
                    }
                    let gate = sigmoid_f32((uacc as f32) * bf16_to_f32(up_sc_bf16[col_idx]));
                    exp_xin[t * h + d] += xn[col_idx] * gate * inv_hc;
                }
            }
            for s in 0..hc {
                for d in 0..h {
                    exp_rout[t * hc_dim + s * h + d] =
                        exp_rm[t * hc_dim + s * h + d] + exp_isc[t * hc + s] * block_out[t * h + d];
                }
            }
        }

        let (c_xin, e_xin) = cos_sim_and_max_abs(&exp_xin, &got_xin);
        let (c_isc, e_isc) = cos_sim_and_max_abs(&exp_isc, &got_isc);
        let (c_rout, e_rout) = cos_sim_and_max_abs(&exp_rout, &got_rout);
        eprintln!("sm89_hc_read_f32 (x_in): cos={c_xin:.7} max_abs={e_xin:.3e}");
        eprintln!("sm89_hc_read_f32 (inject_scale): cos={c_isc:.7} max_abs={e_isc:.3e}");
        eprintln!("sm89_hc_write_f32 (r_out): cos={c_rout:.7} max_abs={e_rout:.3e}");
        assert!(c_xin >= 0.99999 && e_xin < 1e-4);
        assert!(c_isc >= 0.99999 && e_isc < 1e-4);
        assert!(c_rout >= 0.99999 && e_rout < 1e-4);
    }

    {
        let nk = 2usize;
        let nv = 4usize;
        let hd = 128usize;
        let conv_ch = (2 * nk + nv) * hd;
        let inner = nv * hd;
        let total_m = 17usize;
        let m1 = 1usize;
        let m2 = 16usize;
        let k_conv = 4usize;
        let eps = 1e-6f32;

        let qkv_raw: Vec<f32> = (0..total_m * conv_ch).map(|_| lcg_f32(&mut rng)).collect();
        let conv_w: Vec<f32> = (0..conv_ch * k_conv)
            .map(|_| lcg_f32(&mut rng) * 0.35)
            .collect();
        let init_hist: Vec<f32> = (0..conv_ch * (k_conv - 1))
            .map(|_| lcg_f32(&mut rng) * 0.25)
            .collect();
        let alpha_in: Vec<f32> = (0..total_m * nv).map(|_| lcg_f32(&mut rng) * 0.8).collect();
        let beta_raw_in: Vec<f32> = (0..total_m * nv).map(|_| lcg_f32(&mut rng) * 0.8).collect();
        let a_log: Vec<f32> = (0..nv).map(|_| -1.2 + 0.5 * lcg_f32(&mut rng)).collect();
        let dt_bias: Vec<f32> = (0..nv).map(|_| lcg_f32(&mut rng) * 0.2).collect();
        let z_in: Vec<f32> = (0..total_m * inner).map(|_| lcg_f32(&mut rng)).collect();
        let ssm_norm: Vec<f32> = (0..hd)
            .map(|_| 0.8 + 0.4 * lcg_f32(&mut rng).abs())
            .collect();
        let init_s: Vec<f32> = (0..nv * hd * hd)
            .map(|_| lcg_f32(&mut rng) * 0.05)
            .collect();

        let d_qkv = GpuBuffer::alloc(&rt, qkv_raw.len() * 4).unwrap();
        let d_cw = GpuBuffer::alloc(&rt, conv_w.len() * 4).unwrap();
        let d_ch = GpuBuffer::alloc(&rt, init_hist.len() * 4).unwrap();
        let d_cout = GpuBuffer::alloc_zeroed(&rt, qkv_raw.len() * 4, stream.raw()).unwrap();
        let d_alpha = GpuBuffer::alloc(&rt, alpha_in.len() * 4).unwrap();
        let d_beta_r = GpuBuffer::alloc(&rt, beta_raw_in.len() * 4).unwrap();
        let d_alog = GpuBuffer::alloc(&rt, a_log.len() * 4).unwrap();
        let d_dtb = GpuBuffer::alloc(&rt, dt_bias.len() * 4).unwrap();
        let d_g = GpuBuffer::alloc_zeroed(&rt, total_m * nv * 4, stream.raw()).unwrap();
        let d_b = GpuBuffer::alloc_zeroed(&rt, total_m * nv * 4, stream.raw()).unwrap();
        let d_z = GpuBuffer::alloc(&rt, z_in.len() * 4).unwrap();
        let d_snorm = GpuBuffer::alloc(&rt, ssm_norm.len() * 4).unwrap();
        let d_s = GpuBuffer::alloc(&rt, init_s.len() * 4).unwrap();
        let d_y = GpuBuffer::alloc_zeroed(&rt, total_m * inner * 4, stream.raw()).unwrap();

        d_qkv
            .copy_from_slice_async(0, &qkv_raw, stream.raw())
            .unwrap();
        d_cw.copy_from_slice_async(0, &conv_w, stream.raw())
            .unwrap();
        d_ch.copy_from_slice_async(0, &init_hist, stream.raw())
            .unwrap();
        d_alpha
            .copy_from_slice_async(0, &alpha_in, stream.raw())
            .unwrap();
        d_beta_r
            .copy_from_slice_async(0, &beta_raw_in, stream.raw())
            .unwrap();
        d_alog
            .copy_from_slice_async(0, &a_log, stream.raw())
            .unwrap();
        d_dtb
            .copy_from_slice_async(0, &dt_bias, stream.raw())
            .unwrap();
        d_z.copy_from_slice_async(0, &z_in, stream.raw()).unwrap();
        d_snorm
            .copy_from_slice_async(0, &ssm_norm, stream.raw())
            .unwrap();
        d_s.copy_from_slice_async(0, &init_s, stream.raw()).unwrap();

        for &(off_t, sub_m) in &[(0usize, m1), (m1, m2)] {
            kernels
                .launch_gdn_conv1d_silu_f32(
                    stream.raw(),
                    Sm89GdnConv1dSiluParams {
                        qkv_in: d_qkv.ptr_at(off_t * conv_ch * 4).unwrap(),
                        conv_w: d_cw.dev_ptr(),
                        conv_bias: None,
                        conv_state: Some(d_ch.dev_ptr()),
                        out: d_cout.ptr_at(off_t * conv_ch * 4).unwrap(),
                        num_tokens: sub_m as u32,
                        channels: conv_ch as u32,
                        kernel_size: k_conv as u32,
                        in_stride: conv_ch as u32,
                        out_stride: conv_ch as u32,
                        in_dtype: DType::F32,
                        w_dtype: DType::F32,
                        bias_dtype: DType::F32,
                    },
                )
                .unwrap();

            kernels
                .launch_gdn_alpha_beta_f32(
                    stream.raw(),
                    Sm89GdnAlphaBetaParams {
                        alpha_in: d_alpha.ptr_at(off_t * nv * 4).unwrap(),
                        beta_raw_in: d_beta_r.ptr_at(off_t * nv * 4).unwrap(),
                        a_log: d_alog.dev_ptr(),
                        dt_bias: Some(d_dtb.dev_ptr()),
                        g_out: d_g.ptr_at(off_t * nv * 4).unwrap(),
                        beta_out: d_b.ptr_at(off_t * nv * 4).unwrap(),
                        num_tokens: sub_m as u32,
                        num_v_heads: nv as u32,
                        alpha_stride: nv as u32,
                        beta_stride: nv as u32,
                        ab_dtype: DType::F32,
                        dt_bias_dtype: DType::F32,
                        a_is_neg_exp: false,
                    },
                )
                .unwrap();

            let base_c = d_cout.ptr_at(off_t * conv_ch * 4).unwrap();
            kernels
                .launch_gdn_recurrent_step_f32(
                    stream.raw(),
                    Sm89GdnRecurrentStepParams {
                        q_in: base_c,
                        k_in: base_c + (nk * hd * 4) as u64,
                        v_in: base_c + (2 * nk * hd * 4) as u64,
                        z_in: Some(d_z.ptr_at(off_t * inner * 4).unwrap()),
                        g_in: d_g.ptr_at(off_t * nv * 4).unwrap(),
                        beta_in: d_b.ptr_at(off_t * nv * 4).unwrap(),
                        ssm_norm_w: Some(d_snorm.dev_ptr()),
                        s_state: d_s.dev_ptr(),
                        out: Some(d_y.ptr_at(off_t * inner * 4).unwrap()),
                        num_tokens: sub_m as u32,
                        num_qk_heads: nk as u32,
                        num_v_heads: nv as u32,
                        d_k: hd as u32,
                        d_v: hd as u32,
                        q_stride: conv_ch as u32,
                        k_stride: conv_ch as u32,
                        v_stride: conv_ch as u32,
                        z_stride: inner as u32,
                        z_dtype: DType::F32,
                        norm_w_dtype: DType::F32,
                        l2_norm_qk: true,
                        gqa_modulo: false,
                        gate_sigmoid: false,
                        l2_eps: eps,
                        rms_eps: eps,
                    },
                )
                .unwrap();
        }

        let mut got_cout = vec![0.0f32; qkv_raw.len()];
        let mut got_ch = vec![0.0f32; init_hist.len()];
        let mut got_g = vec![0.0f32; total_m * nv];
        let mut got_b = vec![0.0f32; total_m * nv];
        let mut got_y = vec![0.0f32; total_m * inner];
        let mut got_s = vec![0.0f32; init_s.len()];

        d_cout
            .copy_to_slice_async(0, &mut got_cout, stream.raw())
            .unwrap();
        d_ch.copy_to_slice_async(0, &mut got_ch, stream.raw())
            .unwrap();
        d_g.copy_to_slice_async(0, &mut got_g, stream.raw())
            .unwrap();
        d_b.copy_to_slice_async(0, &mut got_b, stream.raw())
            .unwrap();
        d_y.copy_to_slice_async(0, &mut got_y, stream.raw())
            .unwrap();
        d_s.copy_to_slice_async(0, &mut got_s, stream.raw())
            .unwrap();
        stream.synchronize().unwrap();

        let mut ref_hist = init_hist.clone();
        let mut ref_cout = vec![0.0f32; qkv_raw.len()];
        let mut ref_g = vec![0.0f32; total_m * nv];
        let mut ref_b = vec![0.0f32; total_m * nv];
        let mut ref_s = init_s.clone();
        let mut ref_y = vec![0.0f32; total_m * inner];
        let gqa_ratio = nv / nk;

        for t in 0..total_m {
            for ch in 0..conv_ch {
                let x = qkv_raw[t * conv_ch + ch];
                let sum = ref_hist[ch * 3] * conv_w[ch * 4]
                    + ref_hist[ch * 3 + 1] * conv_w[ch * 4 + 1]
                    + ref_hist[ch * 3 + 2] * conv_w[ch * 4 + 2]
                    + x * conv_w[ch * 4 + 3];
                ref_hist[ch * 3] = ref_hist[ch * 3 + 1];
                ref_hist[ch * 3 + 1] = ref_hist[ch * 3 + 2];
                ref_hist[ch * 3 + 2] = x;
                ref_cout[t * conv_ch + ch] = silu_f32(sum);
            }

            for hv in 0..nv {
                let g = -a_log[hv].exp() * softplus_f32(alpha_in[t * nv + hv] + dt_bias[hv]);
                let beta = sigmoid_f32(beta_raw_in[t * nv + hv]);
                ref_g[t * nv + hv] = g;
                ref_b[t * nv + hv] = beta;

                let hk = hv / gqa_ratio;
                let q_raw = &ref_cout[t * conv_ch + hk * hd..t * conv_ch + (hk + 1) * hd];
                let k_raw = &ref_cout
                    [t * conv_ch + nk * hd + hk * hd..t * conv_ch + nk * hd + (hk + 1) * hd];
                let v_vec = &ref_cout[t * conv_ch + 2 * nk * hd + hv * hd
                    ..t * conv_ch + 2 * nk * hd + (hv + 1) * hd];

                let q_sq: f32 = q_raw.iter().map(|v| v * v).sum();
                let k_sq: f32 = k_raw.iter().map(|v| v * v).sum();
                let q_mult = (q_sq + eps).sqrt().recip() * (hd as f32).sqrt().recip();
                let k_mult = (k_sq + eps).sqrt().recip();
                let q_norm: Vec<f32> = q_raw.iter().map(|&v| v * q_mult).collect();
                let k_norm: Vec<f32> = k_raw.iter().map(|&v| v * k_mult).collect();

                let decay = g.exp();
                let st = &mut ref_s[hv * hd * hd..(hv + 1) * hd * hd];
                let mut o_vec = vec![0.0f32; hd];
                for col in 0..hd {
                    let mut vp = 0.0f64;
                    for r in 0..hd {
                        st[r * hd + col] *= decay;
                        vp += (st[r * hd + col] as f64) * (k_norm[r] as f64);
                    }
                    let delta = (v_vec[col] - (vp as f32)) * beta;
                    let mut o = 0.0f64;
                    for r in 0..hd {
                        st[r * hd + col] += k_norm[r] * delta;
                        o += (st[r * hd + col] as f64) * (q_norm[r] as f64);
                    }
                    o_vec[col] = o as f32;
                }
                let o_norm = rms_norm_cpu(&o_vec, &ssm_norm, eps);
                for col in 0..hd {
                    let zz = z_in[t * inner + hv * hd + col];
                    ref_y[t * inner + hv * hd + col] = o_norm[col] * silu_f32(zz);
                }
            }
        }

        let (c_cv, e_cv) = cos_sim_and_max_abs(&ref_cout, &got_cout);
        let (c_ch, e_ch) = cos_sim_and_max_abs(&ref_hist, &got_ch);
        let (c_g, e_g) = cos_sim_and_max_abs(&ref_g, &got_g);
        let (c_b, e_b) = cos_sim_and_max_abs(&ref_b, &got_b);
        let (c_y1, e_y1) = cos_sim_and_max_abs(&ref_y[..inner], &got_y[..inner]);
        let (c_y16, e_y16) = cos_sim_and_max_abs(&ref_y[inner..], &got_y[inner..]);
        let (c_s, e_s) = cos_sim_and_max_abs(&ref_s, &got_s);
        eprintln!("sm89_gdn_conv1d_silu_f32: cos={c_cv:.7} max_abs={e_cv:.3e} hist_cos={c_ch:.7}");
        eprintln!(
            "sm89_gdn_alpha_beta_f32: g_cos={c_g:.7} g_err={e_g:.3e} b_cos={c_b:.7} b_err={e_b:.3e}"
        );
        eprintln!(
            "sm89_gdn_recurrent_step_f32 (M=1 -> M=16): m1_cos={c_y1:.7} m1_err={e_y1:.3e} m16_cos={c_y16:.7} m16_err={e_y16:.3e} state_cos={c_s:.7} state_err={e_s:.3e}"
        );
        assert!(c_cv >= 0.999999 && e_cv < 1e-5 && c_ch >= 0.999999 && e_ch < 1e-5);
        assert!(c_g >= 0.999999 && e_g < 1e-5 && c_b >= 0.999999 && e_b < 1e-5);
        assert!(c_y1 >= 0.999999 && e_y1 < 1e-4);
        assert!(c_y16 >= 0.999999 && e_y16 < 1e-4);
        assert!(c_s >= 0.999999 && e_s < 1e-4);
    }

    for kv_fmt in [Sm89QsaKvFormat::Bf16, Sm89QsaKvFormat::Q8_0] {
        let total_m = 26usize;
        let m_step1 = 19usize;
        let m_step2 = 7usize;
        let nq = 4usize;
        let nkv = 1usize;
        let hd = 256usize;
        let idx_h = 2usize;
        let idx_d = 128usize;
        let rot = 64usize;
        let mrope_sec = [11u32, 11, 10];
        let block_size = 4usize;
        let page_size = 8usize;
        let num_pages = 5usize;
        let block_table: [u32; 4] = [3, 1, 4, 0];
        let eps = 1e-6f32;
        let theta = 10_000_000.0f32;

        let q_gate_in: Vec<f32> = (0..total_m * nq * 2 * hd)
            .map(|_| lcg_f32(&mut rng))
            .collect();
        let k_in: Vec<f32> = (0..total_m * nkv * hd).map(|_| lcg_f32(&mut rng)).collect();
        let v_in: Vec<f32> = (0..total_m * nkv * hd).map(|_| lcg_f32(&mut rng)).collect();
        let idx_q_in: Vec<f32> = (0..total_m * idx_h * idx_d)
            .map(|_| lcg_f32(&mut rng))
            .collect();
        let idx_k_in: Vec<f32> = (0..total_m * idx_d).map(|_| lcg_f32(&mut rng)).collect();

        let q_norm: Vec<f32> = (0..hd)
            .map(|_| 0.8 + 0.4 * lcg_f32(&mut rng).abs())
            .collect();
        let k_norm: Vec<f32> = (0..hd)
            .map(|_| 0.8 + 0.4 * lcg_f32(&mut rng).abs())
            .collect();
        let iq_norm: Vec<f32> = (0..idx_d)
            .map(|_| 0.8 + 0.4 * lcg_f32(&mut rng).abs())
            .collect();
        let ik_norm: Vec<f32> = (0..idx_d)
            .map(|_| 0.8 + 0.4 * lcg_f32(&mut rng).abs())
            .collect();

        let mut pos3 = Vec::with_capacity(total_m * 3);
        for p in 0..total_m {
            pos3.push(p as i32);
            pos3.push((p + 3) as i32);
            pos3.push((p + 7) as i32);
        }

        let kv_bytes = num_pages * page_size * nkv * kv_fmt.slot_bytes(hd);
        let d_qg = GpuBuffer::alloc(&rt, q_gate_in.len() * 4).unwrap();
        let d_ki = GpuBuffer::alloc(&rt, k_in.len() * 4).unwrap();
        let d_vi = GpuBuffer::alloc(&rt, v_in.len() * 4).unwrap();
        let d_iqi = GpuBuffer::alloc(&rt, idx_q_in.len() * 4).unwrap();
        let d_iki = GpuBuffer::alloc(&rt, idx_k_in.len() * 4).unwrap();
        let d_qn = GpuBuffer::alloc(&rt, q_norm.len() * 4).unwrap();
        let d_kn = GpuBuffer::alloc(&rt, k_norm.len() * 4).unwrap();
        let d_iqn = GpuBuffer::alloc(&rt, iq_norm.len() * 4).unwrap();
        let d_ikn = GpuBuffer::alloc(&rt, ik_norm.len() * 4).unwrap();
        let d_pos3 = GpuBuffer::alloc(&rt, pos3.len() * 4).unwrap();
        let d_bt = GpuBuffer::alloc(&rt, block_table.len() * 4).unwrap();
        let d_qout = GpuBuffer::alloc_zeroed(&rt, total_m * nq * hd * 4, stream.raw()).unwrap();
        let d_gout = GpuBuffer::alloc_zeroed(&rt, total_m * nq * hd * 4, stream.raw()).unwrap();
        let d_kc = GpuBuffer::alloc_zeroed(&rt, kv_bytes, stream.raw()).unwrap();
        let d_vc = GpuBuffer::alloc_zeroed(&rt, kv_bytes, stream.raw()).unwrap();
        let d_itail =
            GpuBuffer::alloc_zeroed(&rt, (block_size - 1) * idx_d * 4, stream.raw()).unwrap();
        let d_ipool = GpuBuffer::alloc_zeroed(&rt, 16 * idx_d * 4, stream.raw()).unwrap();

        d_qg.copy_from_slice_async(0, &q_gate_in, stream.raw())
            .unwrap();
        d_ki.copy_from_slice_async(0, &k_in, stream.raw()).unwrap();
        d_vi.copy_from_slice_async(0, &v_in, stream.raw()).unwrap();
        d_iqi
            .copy_from_slice_async(0, &idx_q_in, stream.raw())
            .unwrap();
        d_iki
            .copy_from_slice_async(0, &idx_k_in, stream.raw())
            .unwrap();
        d_qn.copy_from_slice_async(0, &q_norm, stream.raw())
            .unwrap();
        d_kn.copy_from_slice_async(0, &k_norm, stream.raw())
            .unwrap();
        d_iqn
            .copy_from_slice_async(0, &iq_norm, stream.raw())
            .unwrap();
        d_ikn
            .copy_from_slice_async(0, &ik_norm, stream.raw())
            .unwrap();
        d_pos3
            .copy_from_slice_async(0, &pos3, stream.raw())
            .unwrap();
        d_bt.copy_from_slice_async(0, &block_table, stream.raw())
            .unwrap();

        for &(off_t, sub_m) in &[(0usize, m_step1), (m_step1, m_step2)] {
            kernels
                .launch_qsa_prep_kv_append_f32(
                    stream.raw(),
                    Sm89QsaPrepKvAppendParams {
                        q_gate_in: d_qg.ptr_at(off_t * nq * 2 * hd * 4).unwrap(),
                        k_in: d_ki.ptr_at(off_t * nkv * hd * 4).unwrap(),
                        v_in: d_vi.ptr_at(off_t * nkv * hd * 4).unwrap(),
                        idx_k_in: Some(d_iki.ptr_at(off_t * idx_d * 4).unwrap()),
                        q_norm_w: Some(d_qn.dev_ptr()),
                        k_norm_w: Some(d_kn.dev_ptr()),
                        idx_k_norm_w: Some(d_ikn.dev_ptr()),
                        positions: None,
                        mrope_pos3: Some(d_pos3.ptr_at(off_t * 3 * 4).unwrap()),
                        block_table: Some(d_bt.dev_ptr()),
                        q_out: d_qout.ptr_at(off_t * nq * hd * 4).unwrap(),
                        gate_out: Some(d_gout.ptr_at(off_t * nq * hd * 4).unwrap()),
                        k_cache: d_kc.dev_ptr(),
                        v_cache: d_vc.dev_ptr(),
                        idx_k_tail: Some(d_itail.dev_ptr()),
                        idx_pooled_k: Some(d_ipool.dev_ptr()),
                        num_tokens: sub_m as u32,
                        num_q_heads: nq as u32,
                        num_kv_heads: nkv as u32,
                        head_dim: hd as u32,
                        idx_dim: idx_d as u32,
                        rotary_dim: rot as u32,
                        mrope_sections: mrope_sec,
                        mrope_interleaved: true,
                        page_size: page_size as u32,
                        block_size: block_size as u32,
                        start_pos: off_t as u32,
                        q_gate_stride: (nq * 2 * hd) as u32,
                        k_stride: (nkv * hd) as u32,
                        v_stride: (nkv * hd) as u32,
                        idx_k_stride: idx_d as u32,
                        in_dtype: DType::F32,
                        norm_w_dtype: DType::F32,
                        q_out_dtype: DType::F32,
                        gate_out_dtype: DType::F32,
                        kv_format: kv_fmt,
                        eps,
                        rope_theta: theta,
                    },
                )
                .unwrap();
        }

        let mut ref_q = vec![0.0f32; total_m * nq * hd];
        let mut ref_g = vec![0.0f32; total_m * nq * hd];
        let mut ref_k_deq = vec![0.0f32; total_m * nkv * hd];
        let mut ref_v_deq = vec![0.0f32; total_m * nkv * hd];
        let mut ref_iq = vec![0.0f32; total_m * idx_h * idx_d];
        let n_full_b = total_m / block_size;
        let mut ref_pooled = vec![0.0f32; n_full_b * idx_d];

        for t in 0..total_m {
            let p3 = [pos3[t * 3], pos3[t * 3 + 1], pos3[t * 3 + 2]];
            for qh in 0..nq {
                let base = (t * nq + qh) * 2 * hd;
                let mut qv = rms_norm_cpu(&q_gate_in[base..base + hd], &q_norm, eps);
                apply_mrope_cpu(&mut qv, rot, p3, mrope_sec, true, theta);
                ref_q[(t * nq + qh) * hd..(t * nq + qh + 1) * hd].copy_from_slice(&qv);
                ref_g[(t * nq + qh) * hd..(t * nq + qh + 1) * hd]
                    .copy_from_slice(&q_gate_in[base + hd..base + 2 * hd]);
            }
            for kh in 0..nkv {
                let base = (t * nkv + kh) * hd;
                let mut kv = rms_norm_cpu(&k_in[base..base + hd], &k_norm, eps);
                apply_mrope_cpu(&mut kv, rot, p3, mrope_sec, true, theta);
                let vv = &v_in[base..base + hd];
                match kv_fmt {
                    Sm89QsaKvFormat::Bf16 => {
                        for d in 0..hd {
                            ref_k_deq[base + d] = bf16_to_f32(f32_to_bf16(kv[d]));
                            ref_v_deq[base + d] = bf16_to_f32(f32_to_bf16(vv[d]));
                        }
                    }
                    Sm89QsaKvFormat::Q8_0 => {
                        let (_, kd) = quantize_q8_0_vec_cpu(&kv);
                        let (_, vd) = quantize_q8_0_vec_cpu(vv);
                        ref_k_deq[base..base + hd].copy_from_slice(&kd);
                        ref_v_deq[base..base + hd].copy_from_slice(&vd);
                    }
                }
            }
            for ih in 0..idx_h {
                let base = (t * idx_h + ih) * idx_d;
                let mut iqv = rms_norm_cpu(&idx_q_in[base..base + idx_d], &iq_norm, eps);
                apply_mrope_cpu(&mut iqv, rot, p3, mrope_sec, true, theta);
                ref_iq[base..base + idx_d].copy_from_slice(&iqv);
            }
        }
        for b in 0..n_full_b {
            let mut mean_k = vec![0.0f32; idx_d];
            for j in 0..block_size {
                for d in 0..idx_d {
                    mean_k[d] += idx_k_in[(b * block_size + j) * idx_d + d] / (block_size as f32);
                }
            }
            let mut pk = rms_norm_cpu(&mean_k, &ik_norm, eps);
            let bp = b * block_size;
            let p3 = [pos3[bp * 3], pos3[bp * 3 + 1], pos3[bp * 3 + 2]];
            apply_mrope_cpu(&mut pk, rot, p3, mrope_sec, true, theta);
            ref_pooled[b * idx_d..(b + 1) * idx_d].copy_from_slice(&pk);
        }

        for &emit_tokens in &[true, false] {
            let top_budget = if emit_tokens { 12u32 } else { 3u32 };
            let max_sel = 20u32;
            let d_sel =
                GpuBuffer::alloc_zeroed(&rt, total_m * (max_sel as usize) * 4, stream.raw())
                    .unwrap();
            let d_cnt = GpuBuffer::alloc_zeroed(&rt, total_m * 4, stream.raw()).unwrap();
            let d_aout = GpuBuffer::alloc_zeroed(&rt, total_m * nq * hd * 4, stream.raw()).unwrap();

            kernels
                .launch_qsa_indexer_select_f32(
                    stream.raw(),
                    Sm89QsaIndexerSelectParams {
                        idx_q_in: d_iqi.dev_ptr(),
                        idx_q_norm_w: Some(d_iqn.dev_ptr()),
                        idx_pooled_k: d_ipool.dev_ptr(),
                        positions: None,
                        mrope_pos3: Some(d_pos3.dev_ptr()),
                        scores_scratch: None,
                        selected_blocks: d_sel.dev_ptr(),
                        selected_counts: d_cnt.dev_ptr(),
                        num_queries: total_m as u32,
                        idx_heads: idx_h as u32,
                        idx_dim: idx_d as u32,
                        rotary_dim: rot as u32,
                        mrope_sections: mrope_sec,
                        mrope_interleaved: true,
                        start_pos: 0,
                        block_size: block_size as u32,
                        top_k_budget: top_budget,
                        max_sel,
                        idx_q_stride: (idx_h * idx_d) as u32,
                        max_blocks_stride: 0,
                        emit_token_indices: emit_tokens,
                        idx_q_dtype: DType::F32,
                        norm_w_dtype: DType::F32,
                        eps,
                        rope_theta: theta,
                    },
                )
                .unwrap();

            let scale = (hd as f32).sqrt().recip();
            kernels
                .launch_qsa_indexed_attn_f32(
                    stream.raw(),
                    Sm89QsaIndexedAttnParams {
                        q: d_qout.dev_ptr(),
                        gate: Some(d_gout.dev_ptr()),
                        k_cache: d_kc.dev_ptr(),
                        v_cache: d_vc.dev_ptr(),
                        block_table: Some(d_bt.dev_ptr()),
                        selected_blocks: d_sel.dev_ptr(),
                        selected_counts: d_cnt.dev_ptr(),
                        positions: None,
                        out: d_aout.dev_ptr(),
                        num_queries: total_m as u32,
                        num_q_heads: nq as u32,
                        num_kv_heads: nkv as u32,
                        head_dim: hd as u32,
                        page_size: page_size as u32,
                        sel_block_size: if emit_tokens { 1 } else { block_size as u32 },
                        max_sel,
                        start_pos: 0,
                        total_kv_len: total_m as u32,
                        q_dtype: DType::F32,
                        gate_dtype: DType::F32,
                        out_dtype: DType::F32,
                        kv_format: kv_fmt,
                        causal: true,
                        scale,
                    },
                )
                .unwrap();

            let mut got_sel = vec![0u32; total_m * (max_sel as usize)];
            let mut got_cnt = vec![0u32; total_m];
            let mut got_attn = vec![0.0f32; total_m * nq * hd];
            d_sel
                .copy_to_slice_async(0, &mut got_sel, stream.raw())
                .unwrap();
            d_cnt
                .copy_to_slice_async(0, &mut got_cnt, stream.raw())
                .unwrap();
            d_aout
                .copy_to_slice_async(0, &mut got_attn, stream.raw())
                .unwrap();
            stream.synchronize().unwrap();

            let mut exp_attn = vec![0.0f32; total_m * nq * hd];
            for q_i in 0..total_m {
                let n_kv = q_i + 1;
                let nb = n_kv / block_size;
                let tail_s = nb * block_size;
                let tail_c = n_kv - tail_s;

                let mut b_sc: Vec<(f32, usize)> = (0..nb)
                    .map(|b| {
                        let mut tot = 0.0f32;
                        for ih in 0..idx_h {
                            let qv =
                                &ref_iq[(q_i * idx_h + ih) * idx_d..(q_i * idx_h + ih + 1) * idx_d];
                            let kv = &ref_pooled[b * idx_d..(b + 1) * idx_d];
                            let dot: f32 = qv.iter().zip(kv.iter()).map(|(a, c)| a * c).sum();
                            tot += dot.max(0.0);
                        }
                        (tot, b)
                    })
                    .collect();
                b_sc.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

                let attended_tokens: Vec<usize> = if emit_tokens {
                    let max_w = (top_budget as usize) + (block_size - 1);
                    let exp_list: Vec<u32> = if n_kv <= max_w {
                        (0..n_kv as u32).collect()
                    } else {
                        let rem = max_w - tail_c;
                        let need_b = rem.div_ceil(block_size);
                        let part_last = rem % block_size;
                        let mut picked: Vec<(usize, bool)> = b_sc[..need_b]
                            .iter()
                            .enumerate()
                            .map(|(i, &(_, b))| (b, i + 1 == need_b && part_last != 0))
                            .collect();
                        picked.sort_by_key(|x| x.0);
                        let mut cells = Vec::with_capacity(max_w);
                        for (b, is_part) in picked {
                            let take = if is_part { part_last } else { block_size };
                            for j in 0..take {
                                cells.push((b * block_size + j) as u32);
                            }
                        }
                        for j in 0..tail_c {
                            cells.push((tail_s + j) as u32);
                        }
                        cells
                    };
                    assert_eq!(got_cnt[q_i] as usize, exp_list.len());
                    assert_eq!(
                        &got_sel
                            [q_i * (max_sel as usize)..q_i * (max_sel as usize) + exp_list.len()],
                        exp_list.as_slice(),
                        "QSA token selection mismatch at q_i={q_i}"
                    );
                    exp_list.into_iter().map(|c| c as usize).collect()
                } else {
                    let mut exp_blks: Vec<u32> = if nb <= (top_budget as usize) {
                        (0..nb as u32).collect()
                    } else {
                        let mut pb: Vec<u32> = b_sc[..top_budget as usize]
                            .iter()
                            .map(|&(_, b)| b as u32)
                            .collect();
                        pb.sort_unstable();
                        pb
                    };
                    if tail_c > 0 {
                        exp_blks.push(nb as u32);
                    }
                    assert_eq!(got_cnt[q_i] as usize, exp_blks.len());
                    assert_eq!(
                        &got_sel
                            [q_i * (max_sel as usize)..q_i * (max_sel as usize) + exp_blks.len()],
                        exp_blks.as_slice(),
                        "QSA block selection mismatch at q_i={q_i}"
                    );
                    let mut cells = Vec::new();
                    for &b in &exp_blks {
                        for j in 0..block_size {
                            let t_pos = (b as usize) * block_size + j;
                            if t_pos <= q_i {
                                cells.push(t_pos);
                            }
                        }
                    }
                    cells
                };

                for qh in 0..nq {
                    let kvh = qh / (nq / nkv);
                    let qv = &ref_q[(q_i * nq + qh) * hd..(q_i * nq + qh + 1) * hd];
                    let gv = &ref_g[(q_i * nq + qh) * hd..(q_i * nq + qh + 1) * hd];
                    let scores: Vec<f32> = attended_tokens
                        .iter()
                        .map(|&tp| {
                            let kv = &ref_k_deq[(tp * nkv + kvh) * hd..(tp * nkv + kvh + 1) * hd];
                            let dot: f64 = qv
                                .iter()
                                .zip(kv.iter())
                                .map(|(&a, &c)| (a as f64) * (c as f64))
                                .sum();
                            (dot as f32) * scale
                        })
                        .collect();
                    let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let exps: Vec<f64> = scores.iter().map(|&s| ((s - mx) as f64).exp()).collect();
                    let sum_e: f64 = exps.iter().sum();
                    for d in 0..hd {
                        let mut acc = 0.0f64;
                        for (si, &tp) in attended_tokens.iter().enumerate() {
                            acc += exps[si] * (ref_v_deq[(tp * nkv + kvh) * hd + d] as f64);
                        }
                        exp_attn[(q_i * nq + qh) * hd + d] =
                            ((acc / sum_e) as f32) * sigmoid_f32(gv[d]);
                    }
                }
            }

            let (c_at, e_at) = cos_sim_and_max_abs(&exp_attn, &got_attn);
            eprintln!(
                "sm89_qsa_full_pipeline (kv={kv_fmt:?}, emit_tokens={emit_tokens}): cos={c_at:.7} max_abs={e_at:.3e}"
            );
            assert!(c_at >= 0.99999 && e_at < 2e-4);
        }
    }

    {
        let ple_heads = 4usize;
        let ple_hd = 64usize;
        let ple_dim = ple_heads * ple_hd;
        let head_vocabs = [19u64, 23u64, 29u64, 31u64];
        let head_offsets = [0u64, 19u64, 42u64, 71u64];
        let total_rows = 102usize;
        let mults = [42101u64, 57601u64, 72533u64];
        let eos_id = 99i32;

        let base_table_f32: Vec<f32> = (0..total_rows * ple_hd)
            .map(|_| lcg_f32(&mut rng) * 1.5)
            .collect();
        let toks_step1 = [7u32, 99u32, 14u32, 22u32];
        let toks_step2 = [5u32];
        let prev_init = [3i32, 8i32];

        let d_mults = GpuBuffer::alloc(&rt, 24).unwrap();
        let d_hv = GpuBuffer::alloc(&rt, 32).unwrap();
        let d_ho = GpuBuffer::alloc(&rt, 32).unwrap();
        let d_t1 = GpuBuffer::alloc(&rt, 16).unwrap();
        let d_t2 = GpuBuffer::alloc(&rt, 4).unwrap();
        d_mults
            .copy_from_slice_async(0, &mults, stream.raw())
            .unwrap();
        d_hv.copy_from_slice_async(0, &head_vocabs, stream.raw())
            .unwrap();
        d_ho.copy_from_slice_async(0, &head_offsets, stream.raw())
            .unwrap();
        d_t1.copy_from_slice_async(0, &toks_step1, stream.raw())
            .unwrap();
        d_t2.copy_from_slice_async(0, &toks_step2, stream.raw())
            .unwrap();

        for &(dt, t_scale, use_host_pinned) in &[
            (DType::F16, 1.0f32, true),
            (DType::Bf16, 1.0f32, false),
            (DType::Fp8E4m3, 0.125f32, false),
            (DType::F32, 1.0f32, false),
        ] {
            let (raw_bytes, deq_table): (Vec<u8>, Vec<f32>) = match dt {
                DType::F16 => {
                    let mut b = Vec::with_capacity(base_table_f32.len() * 2);
                    let mut dq = Vec::with_capacity(base_table_f32.len());
                    for &v in &base_table_f32 {
                        let h = f32_to_f16(v);
                        b.extend_from_slice(&h.to_le_bytes());
                        dq.push(f16_to_f32(h) * t_scale);
                    }
                    (b, dq)
                }
                DType::Bf16 => {
                    let mut b = Vec::with_capacity(base_table_f32.len() * 2);
                    let mut dq = Vec::with_capacity(base_table_f32.len());
                    for &v in &base_table_f32 {
                        let h = f32_to_bf16(v);
                        b.extend_from_slice(&h.to_le_bytes());
                        dq.push(bf16_to_f32(h) * t_scale);
                    }
                    (b, dq)
                }
                DType::Fp8E4m3 => {
                    let mut b = Vec::with_capacity(base_table_f32.len());
                    let mut dq = Vec::with_capacity(base_table_f32.len());
                    for &v in &base_table_f32 {
                        let code = f32_to_fp8_e4m3_host(v / t_scale);
                        b.push(code);
                        dq.push(fp8_e4m3_to_f32_host(code) * t_scale);
                    }
                    (b, dq)
                }
                DType::F32 => {
                    let mut b = Vec::with_capacity(base_table_f32.len() * 4);
                    for &v in &base_table_f32 {
                        b.extend_from_slice(&v.to_le_bytes());
                    }
                    (b, base_table_f32.clone())
                }
                _ => unreachable!(),
            };

            let mut pinned_holder: Option<PinnedHostMmap> = None;
            let mut vram_holder: Option<GpuBuffer> = None;
            let table_ptr = if use_host_pinned {
                let mut hbuf = HostMmapBuffer::alloc(raw_bytes.len().max(4096), 0).unwrap();
                hbuf.as_mut_slice()[..raw_bytes.len()].copy_from_slice(&raw_bytes);
                let pinned = PinnedHostMmap::register_existing_mapped(&rt, hbuf).unwrap();
                let ptr = pinned.dev_ptr().unwrap();
                pinned_holder = Some(pinned);
                ptr
            } else {
                let gbuf = GpuBuffer::alloc(&rt, raw_bytes.len()).unwrap();
                gbuf.copy_from_slice_async(0, &raw_bytes, stream.raw())
                    .unwrap();
                let ptr = gbuf.dev_ptr();
                vram_holder = Some(gbuf);
                ptr
            };

            let d_prev = GpuBuffer::alloc(&rt, 8).unwrap();
            d_prev
                .copy_from_slice_async(0, &prev_init, stream.raw())
                .unwrap();
            let d_out = GpuBuffer::alloc_zeroed(&rt, 5 * ple_dim * 4, stream.raw()).unwrap();

            kernels
                .launch_ple_ngram_gather_f32(
                    stream.raw(),
                    Sm89PleNgramGatherParams {
                        ple_table: table_ptr,
                        token_ids: d_t1.dev_ptr(),
                        prev_tokens: Some(d_prev.dev_ptr()),
                        multipliers: d_mults.dev_ptr(),
                        head_vocab_sizes: d_hv.dev_ptr(),
                        head_offsets: d_ho.dev_ptr(),
                        ple_emb_out: d_out.dev_ptr(),
                        token_offset: 0,
                        num_tokens: 4,
                        ple_num_heads: ple_heads as u32,
                        ple_head_dim: ple_hd as u32,
                        eos_token_id: eos_id,
                        table_dtype: dt,
                        table_scale: t_scale,
                        advance_prev: true,
                    },
                )
                .unwrap();

            kernels
                .launch_ple_ngram_gather_f32(
                    stream.raw(),
                    Sm89PleNgramGatherParams {
                        ple_table: table_ptr,
                        token_ids: d_t2.dev_ptr(),
                        prev_tokens: Some(d_prev.dev_ptr()),
                        multipliers: d_mults.dev_ptr(),
                        head_vocab_sizes: d_hv.dev_ptr(),
                        head_offsets: d_ho.dev_ptr(),
                        ple_emb_out: d_out.ptr_at(4 * ple_dim * 4).unwrap(),
                        token_offset: 0,
                        num_tokens: 1,
                        ple_num_heads: ple_heads as u32,
                        ple_head_dim: ple_hd as u32,
                        eos_token_id: eos_id,
                        table_dtype: dt,
                        table_scale: t_scale,
                        advance_prev: true,
                    },
                )
                .unwrap();

            let mut got_emb = vec![0.0f32; 5 * ple_dim];
            let mut got_prev = [0i32; 2];
            d_out
                .copy_to_slice_async(0, &mut got_emb, stream.raw())
                .unwrap();
            d_prev
                .copy_to_slice_async(0, &mut got_prev, stream.raw())
                .unwrap();
            stream.synchronize().unwrap();
            assert_eq!(got_prev, [22i32, 5i32]);

            let all_toks = [7i32, 99, 14, 22, 5];
            let mut exp_emb = vec![0.0f32; 5 * ple_dim];
            for ti in 0..5 {
                let cur = all_toks[ti];
                let p1 = if ti >= 1 {
                    all_toks[ti - 1]
                } else {
                    prev_init[1]
                };
                let p2 = if ti >= 2 {
                    all_toks[ti - 2]
                } else if ti == 1 {
                    prev_init[1]
                } else {
                    prev_init[0]
                };
                let cut1 = p1 < 0 || p1 == eos_id;
                let c1 = if cut1 { eos_id as u64 } else { p1 as u64 };
                let cut2 = cut1 || p2 < 0 || p2 == eos_id;
                let c2 = if cut2 { eos_id as u64 } else { p2 as u64 };
                let mix2 = ((cur as u64).wrapping_mul(mults[0])) ^ (c1.wrapping_mul(mults[1]));
                let mix3 = mix2 ^ (c2.wrapping_mul(mults[2]));
                for h in 0..ple_heads {
                    let mx = if h < ple_heads / 2 { mix2 } else { mix3 };
                    let row = ((mx % head_vocabs[h]) + head_offsets[h]) as usize;
                    exp_emb[ti * ple_dim + h * ple_hd..ti * ple_dim + (h + 1) * ple_hd]
                        .copy_from_slice(&deq_table[row * ple_hd..(row + 1) * ple_hd]);
                }
            }
            let (c_ple, e_ple) = cos_sim_and_max_abs(&exp_emb, &got_emb);
            eprintln!(
                "sm89_ple_ngram_gather_f32 (dtype={dt:?}, pinned={use_host_pinned}): cos={c_ple:.7} max_abs={e_ple:.3e}"
            );
            assert!(c_ple >= 0.999999 && e_ple < 1e-6);
            drop(pinned_holder);
            drop(vram_holder);
        }

        let total_m = 13usize;
        let h = 128usize;
        let hc = 4usize;
        let hc_dim = hc * h;
        let conv_k = 4usize;
        let conv_d = 3usize;
        let hist_len = (conv_k - 1) * conv_d;
        let eps = 1e-6f32;

        let ple_k: Vec<f32> = (0..total_m * hc_dim).map(|_| lcg_f32(&mut rng)).collect();
        let ple_v: Vec<f32> = (0..total_m * h).map(|_| lcg_f32(&mut rng)).collect();
        let nk_w: Vec<f32> = (0..hc_dim)
            .map(|_| 0.8 + 0.4 * lcg_f32(&mut rng).abs())
            .collect();
        let nq_w: Vec<f32> = (0..hc_dim)
            .map(|_| 0.8 + 0.4 * lcg_f32(&mut rng).abs())
            .collect();
        let nc_w: Vec<f32> = (0..hc_dim)
            .map(|_| 0.8 + 0.4 * lcg_f32(&mut rng).abs())
            .collect();
        let cw_f16: Vec<u16> = (0..hc_dim * conv_k)
            .map(|_| f32_to_f16(lcg_f32(&mut rng) * 0.3))
            .collect();
        let mut ref_hist: Vec<f32> = (0..hc_dim * hist_len)
            .map(|_| lcg_f32(&mut rng) * 0.2)
            .collect();
        let mut ref_r: Vec<f32> = (0..total_m * hc_dim).map(|_| lcg_f32(&mut rng)).collect();

        let d_pk = GpuBuffer::alloc(&rt, ple_k.len() * 4).unwrap();
        let d_pv = GpuBuffer::alloc(&rt, ple_v.len() * 4).unwrap();
        let d_nkw = GpuBuffer::alloc(&rt, nk_w.len() * 4).unwrap();
        let d_nqw = GpuBuffer::alloc(&rt, nq_w.len() * 4).unwrap();
        let d_ncw = GpuBuffer::alloc(&rt, nc_w.len() * 4).unwrap();
        let d_cw = GpuBuffer::alloc(&rt, cw_f16.len() * 2).unwrap();
        let d_phist = GpuBuffer::alloc(&rt, ref_hist.len() * 4).unwrap();
        let d_r = GpuBuffer::alloc(&rt, ref_r.len() * 4).unwrap();

        d_pk.copy_from_slice_async(0, &ple_k, stream.raw()).unwrap();
        d_pv.copy_from_slice_async(0, &ple_v, stream.raw()).unwrap();
        d_nkw.copy_from_slice_async(0, &nk_w, stream.raw()).unwrap();
        d_nqw.copy_from_slice_async(0, &nq_w, stream.raw()).unwrap();
        d_ncw.copy_from_slice_async(0, &nc_w, stream.raw()).unwrap();
        d_cw.copy_from_slice_async(0, &cw_f16, stream.raw())
            .unwrap();
        d_phist
            .copy_from_slice_async(0, &ref_hist, stream.raw())
            .unwrap();
        d_r.copy_from_slice_async(0, &ref_r, stream.raw()).unwrap();

        for &(off_t, sub_m) in &[(0usize, 1usize), (1usize, 12usize)] {
            kernels
                .launch_ple_gate_conv_f32(
                    stream.raw(),
                    Sm89PleGateConvParams {
                        ple_key_proj: d_pk.ptr_at(off_t * hc_dim * 4).unwrap(),
                        ple_val_proj: d_pv.ptr_at(off_t * h * 4).unwrap(),
                        norm_key_w: d_nkw.dev_ptr(),
                        norm_query_w: d_nqw.dev_ptr(),
                        norm_conv_w: d_ncw.dev_ptr(),
                        conv_w: d_cw.dev_ptr(),
                        ple_hist: Some(d_phist.dev_ptr()),
                        r_streams: d_r.ptr_at(off_t * hc_dim * 4).unwrap(),
                        num_tokens: sub_m as u32,
                        hidden_size: h as u32,
                        hc_count: hc as u32,
                        conv_kernel: conv_k as u32,
                        conv_dilation: conv_d as u32,
                        norm_w_dtype: DType::F32,
                        conv_w_dtype: DType::F16,
                        eps,
                    },
                )
                .unwrap();
        }

        let mut got_r = vec![0.0f32; ref_r.len()];
        let mut got_hist = vec![0.0f32; ref_hist.len()];
        d_r.copy_to_slice_async(0, &mut got_r, stream.raw())
            .unwrap();
        d_phist
            .copy_to_slice_async(0, &mut got_hist, stream.raw())
            .unwrap();
        stream.synchronize().unwrap();

        for t in 0..total_m {
            for c in 0..hc {
                let w_off = c * h;
                let base = t * hc_dim + w_off;
                let kn = rms_norm_cpu(&ple_k[base..base + h], &nk_w[w_off..w_off + h], eps);
                let qn = rms_norm_cpu(&ref_r[base..base + h], &nq_w[w_off..w_off + h], eps);
                let dot_kq: f32 = kn.iter().zip(qn.iter()).map(|(a, b)| a * b).sum();
                let s = dot_kq / (h as f32).sqrt();
                let mag = s.abs().max(eps).sqrt();
                let gate = sigmoid_f32(if s < 0.0 { -mag } else { mag });
                let gated: Vec<f32> = ple_v[t * h..(t + 1) * h]
                    .iter()
                    .map(|&v| v * gate)
                    .collect();
                let nv = rms_norm_cpu(&gated, &nc_w[w_off..w_off + h], eps);
                for d in 0..h {
                    let ch = w_off + d;
                    let hcol = &mut ref_hist[ch * hist_len..(ch + 1) * hist_len];
                    let cv = hcol[0] * f16_to_f32(cw_f16[ch * 4])
                        + hcol[3] * f16_to_f32(cw_f16[ch * 4 + 1])
                        + hcol[6] * f16_to_f32(cw_f16[ch * 4 + 2])
                        + nv[d] * f16_to_f32(cw_f16[ch * 4 + 3]);
                    for r in 0..(hist_len - 1) {
                        hcol[r] = hcol[r + 1];
                    }
                    hcol[hist_len - 1] = nv[d];
                    ref_r[base + d] += gated[d] + silu_f32(cv);
                }
            }
        }

        let (c_pr, e_pr) = cos_sim_and_max_abs(&ref_r, &got_r);
        let (c_ph, e_ph) = cos_sim_and_max_abs(&ref_hist, &got_hist);
        eprintln!(
            "sm89_ple_gate_conv_f32: r_cos={c_pr:.7} r_err={e_pr:.3e} hist_cos={c_ph:.7} hist_err={e_ph:.3e}"
        );
        assert!(c_pr >= 0.999999 && e_pr < 1e-4);
        assert!(c_ph >= 0.999999 && e_ph < 1e-4);
    }
}

#[test]
fn sm89_moe_qsa_full_attn_nextn_eh_concat_and_scaled_router_parity() {
    let Ok(rt) = CudaRuntime::new(0) else {
        return;
    };
    let stream = OwnedCuStream::new_non_blocking(&rt).unwrap();
    let kernels = Sm89MoeKernels::load_ptx_compute89(&rt, None).unwrap();
    kernels.verify_zero_local_memory().unwrap();

    let mut rng = 0x2026_1226_8901u64;

    {
        let m = 7usize;
        let n_exp = 32usize;
        let top_k = 4usize;
        let w_scale = 2.5f32;
        let logits: Vec<f32> = (0..m * n_exp).map(|_| lcg_f32(&mut rng) * 2.0).collect();
        let d_logits = GpuBuffer::alloc(&rt, logits.len() * 4).unwrap();
        let d_ids = GpuBuffer::alloc_zeroed(&rt, m * top_k * 4, stream.raw()).unwrap();
        let d_w = GpuBuffer::alloc_zeroed(&rt, m * top_k * 4, stream.raw()).unwrap();
        d_logits
            .copy_from_slice_async(0, &logits, stream.raw())
            .unwrap();
        kernels
            .launch_moe_router_topk_scaled_f32(
                stream.raw(),
                Sm89MoeRouterTopkParams {
                    logits: d_logits.dev_ptr(),
                    top_ids: d_ids.dev_ptr(),
                    top_weights: d_w.dev_ptr(),
                    num_tokens: m as u32,
                    num_experts: n_exp as u32,
                    top_k: top_k as u32,
                    use_sigmoid: true,
                    norm_weights: true,
                },
                w_scale,
            )
            .unwrap();
        let mut got_ids = vec![0u32; m * top_k];
        let mut got_w = vec![0.0f32; m * top_k];
        d_ids
            .copy_to_slice_async(0, &mut got_ids, stream.raw())
            .unwrap();
        d_w.copy_to_slice_async(0, &mut got_w, stream.raw())
            .unwrap();
        stream.synchronize().unwrap();

        let mut exp_ids = Vec::with_capacity(m * top_k);
        let mut exp_w = Vec::with_capacity(m * top_k);
        for t in 0..m {
            let row = &logits[t * n_exp..(t + 1) * n_exp];
            let mut ranked: Vec<(usize, f32)> = row
                .iter()
                .enumerate()
                .map(|(i, &v)| (i, sigmoid_f32(v)))
                .collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            ranked.truncate(top_k);
            let sum_w: f32 = ranked.iter().map(|&(_, w)| w).sum();
            for (eid, w) in ranked {
                exp_ids.push(eid as u32);
                exp_w.push((w / sum_w) * w_scale);
            }
        }
        assert_eq!(got_ids, exp_ids);
        let (c_rw, e_rw) = cos_sim_and_max_abs(&exp_w, &got_w);
        eprintln!("sm89_moe_router_topk_scaled_f32: cos={c_rw:.7} max_abs={e_rw:.3e}");
        assert!(c_rw >= 0.999999 && e_rw < 1e-5);
    }

    {
        let m = 5usize;
        let h = 256usize;
        let hc = 4usize;
        let hc_dim = hc * h;
        let eps = 1e-6f32;
        let e_bf16: Vec<u16> = (0..m * h)
            .map(|_| f32_to_bf16(lcg_f32(&mut rng) * 1.2))
            .collect();
        let enorm_w: Vec<f32> = (0..h)
            .map(|_| 0.8 + 0.4 * lcg_f32(&mut rng).abs())
            .collect();
        let h_in: Vec<f32> = (0..m * hc_dim).map(|_| lcg_f32(&mut rng) * 1.5).collect();
        let hnorm_w: Vec<f32> = (0..hc_dim)
            .map(|_| 0.7 + 0.5 * lcg_f32(&mut rng).abs())
            .collect();

        let d_e = GpuBuffer::alloc(&rt, e_bf16.len() * 2).unwrap();
        let d_ew = GpuBuffer::alloc(&rt, enorm_w.len() * 4).unwrap();
        let d_h = GpuBuffer::alloc(&rt, h_in.len() * 4).unwrap();
        let d_hw = GpuBuffer::alloc(&rt, hnorm_w.len() * 4).unwrap();
        let d_out = GpuBuffer::alloc_zeroed(&rt, m * hc * 2 * h * 4, stream.raw()).unwrap();

        d_e.copy_from_slice_async(0, &e_bf16, stream.raw()).unwrap();
        d_ew.copy_from_slice_async(0, &enorm_w, stream.raw())
            .unwrap();
        d_h.copy_from_slice_async(0, &h_in, stream.raw()).unwrap();
        d_hw.copy_from_slice_async(0, &hnorm_w, stream.raw())
            .unwrap();

        kernels
            .launch_nextn_eh_concat_f32(
                stream.raw(),
                Sm89NextnEhConcatParams {
                    e_in: d_e.dev_ptr(),
                    enorm_w: d_ew.dev_ptr(),
                    h_in: d_h.dev_ptr(),
                    hnorm_w: d_hw.dev_ptr(),
                    eh_out: d_out.dev_ptr(),
                    num_tokens: m as u32,
                    hidden_size: h as u32,
                    hc_count: hc as u32,
                    e_dtype: DType::Bf16,
                    enorm_w_dtype: DType::F32,
                    hnorm_w_dtype: DType::F32,
                    out_dtype: DType::F32,
                    eps,
                },
            )
            .unwrap();

        let mut got_eh = vec![0.0f32; m * hc * 2 * h];
        d_out
            .copy_to_slice_async(0, &mut got_eh, stream.raw())
            .unwrap();
        stream.synchronize().unwrap();

        let mut exp_eh = vec![0.0f32; m * hc * 2 * h];
        for t in 0..m {
            let e_f32: Vec<f32> = e_bf16[t * h..(t + 1) * h]
                .iter()
                .map(|&b| bf16_to_f32(b))
                .collect();
            let en = rms_norm_cpu(&e_f32, &enorm_w, eps);
            let hn = rms_norm_cpu(&h_in[t * hc_dim..(t + 1) * hc_dim], &hnorm_w, eps);
            for s in 0..hc {
                let dst = (t * hc + s) * 2 * h;
                exp_eh[dst..dst + h].copy_from_slice(&en);
                exp_eh[dst + h..dst + 2 * h].copy_from_slice(&hn[s * h..(s + 1) * h]);
            }
        }
        let (c_eh, e_eh) = cos_sim_and_max_abs(&exp_eh, &got_eh);
        eprintln!("sm89_nextn_eh_concat_f32: cos={c_eh:.7} max_abs={e_eh:.3e}");
        assert!(c_eh >= 0.999999 && e_eh < 1e-5);
    }

    for kv_fmt in [Sm89QsaKvFormat::Bf16, Sm89QsaKvFormat::Q8_0] {
        let total_m = 21usize;
        let nq = 6usize;
        let nkv = 2usize;
        let hd = 128usize;
        let rot = 64usize;
        let page_size = 8usize;
        let num_pages = 4usize;
        let block_table: [u32; 3] = [2, 0, 3];
        let eps = 1e-6f32;
        let theta = 1_000_000.0f32;
        let scale = (hd as f32).sqrt().recip();

        let q_gate_in: Vec<f32> = (0..total_m * nq * 2 * hd)
            .map(|_| lcg_f32(&mut rng))
            .collect();
        let k_in: Vec<f32> = (0..total_m * nkv * hd).map(|_| lcg_f32(&mut rng)).collect();
        let v_in: Vec<f32> = (0..total_m * nkv * hd).map(|_| lcg_f32(&mut rng)).collect();
        let q_norm: Vec<f32> = (0..hd)
            .map(|_| 0.8 + 0.4 * lcg_f32(&mut rng).abs())
            .collect();
        let k_norm: Vec<f32> = (0..hd)
            .map(|_| 0.8 + 0.4 * lcg_f32(&mut rng).abs())
            .collect();

        let kv_bytes = num_pages * page_size * nkv * kv_fmt.slot_bytes(hd);
        let d_qg = GpuBuffer::alloc(&rt, q_gate_in.len() * 4).unwrap();
        let d_ki = GpuBuffer::alloc(&rt, k_in.len() * 4).unwrap();
        let d_vi = GpuBuffer::alloc(&rt, v_in.len() * 4).unwrap();
        let d_qn = GpuBuffer::alloc(&rt, q_norm.len() * 4).unwrap();
        let d_kn = GpuBuffer::alloc(&rt, k_norm.len() * 4).unwrap();
        let d_bt = GpuBuffer::alloc(&rt, block_table.len() * 4).unwrap();
        let d_qout = GpuBuffer::alloc_zeroed(&rt, total_m * nq * hd * 4, stream.raw()).unwrap();
        let d_gout = GpuBuffer::alloc_zeroed(&rt, total_m * nq * hd * 4, stream.raw()).unwrap();
        let d_kc = GpuBuffer::alloc_zeroed(&rt, kv_bytes, stream.raw()).unwrap();
        let d_vc = GpuBuffer::alloc_zeroed(&rt, kv_bytes, stream.raw()).unwrap();
        let d_aout = GpuBuffer::alloc_zeroed(&rt, total_m * nq * hd * 4, stream.raw()).unwrap();
        let d_pos1 = GpuBuffer::alloc(&rt, 4).unwrap();
        let d_aout1 = GpuBuffer::alloc_zeroed(&rt, nq * hd * 4, stream.raw()).unwrap();

        d_qg.copy_from_slice_async(0, &q_gate_in, stream.raw())
            .unwrap();
        d_ki.copy_from_slice_async(0, &k_in, stream.raw()).unwrap();
        d_vi.copy_from_slice_async(0, &v_in, stream.raw()).unwrap();
        d_qn.copy_from_slice_async(0, &q_norm, stream.raw())
            .unwrap();
        d_kn.copy_from_slice_async(0, &k_norm, stream.raw())
            .unwrap();
        d_bt.copy_from_slice_async(0, &block_table, stream.raw())
            .unwrap();
        let last_pos = [(total_m - 1) as u32];
        d_pos1
            .copy_from_slice_async(0, &last_pos, stream.raw())
            .unwrap();

        kernels
            .launch_qsa_prep_kv_append_f32(
                stream.raw(),
                Sm89QsaPrepKvAppendParams {
                    q_gate_in: d_qg.dev_ptr(),
                    k_in: d_ki.dev_ptr(),
                    v_in: d_vi.dev_ptr(),
                    idx_k_in: None,
                    q_norm_w: Some(d_qn.dev_ptr()),
                    k_norm_w: Some(d_kn.dev_ptr()),
                    idx_k_norm_w: None,
                    positions: None,
                    mrope_pos3: None,
                    block_table: Some(d_bt.dev_ptr()),
                    q_out: d_qout.dev_ptr(),
                    gate_out: Some(d_gout.dev_ptr()),
                    k_cache: d_kc.dev_ptr(),
                    v_cache: d_vc.dev_ptr(),
                    idx_k_tail: None,
                    idx_pooled_k: None,
                    num_tokens: total_m as u32,
                    num_q_heads: nq as u32,
                    num_kv_heads: nkv as u32,
                    head_dim: hd as u32,
                    idx_dim: 0,
                    rotary_dim: rot as u32,
                    mrope_sections: [0, 0, 0],
                    mrope_interleaved: false,
                    page_size: page_size as u32,
                    block_size: 1,
                    start_pos: 0,
                    q_gate_stride: (nq * 2 * hd) as u32,
                    k_stride: (nkv * hd) as u32,
                    v_stride: (nkv * hd) as u32,
                    idx_k_stride: 0,
                    in_dtype: DType::F32,
                    norm_w_dtype: DType::F32,
                    q_out_dtype: DType::F32,
                    gate_out_dtype: DType::F32,
                    kv_format: kv_fmt,
                    eps,
                    rope_theta: theta,
                },
            )
            .unwrap();

        kernels
            .launch_qsa_full_attn_f32(
                stream.raw(),
                Sm89QsaFullAttnParams {
                    q: d_qout.dev_ptr(),
                    gate: Some(d_gout.dev_ptr()),
                    k_cache: d_kc.dev_ptr(),
                    v_cache: d_vc.dev_ptr(),
                    block_table: Some(d_bt.dev_ptr()),
                    positions: None,
                    out: d_aout.dev_ptr(),
                    num_queries: total_m as u32,
                    num_q_heads: nq as u32,
                    num_kv_heads: nkv as u32,
                    head_dim: hd as u32,
                    page_size: page_size as u32,
                    start_pos: 0,
                    total_kv_len: total_m as u32,
                    q_dtype: DType::F32,
                    gate_dtype: DType::F32,
                    out_dtype: DType::F32,
                    kv_format: kv_fmt,
                    causal: true,
                    scale,
                },
            )
            .unwrap();

        kernels
            .launch_qsa_full_attn_f32(
                stream.raw(),
                Sm89QsaFullAttnParams {
                    q: d_qout.ptr_at((total_m - 1) * nq * hd * 4).unwrap(),
                    gate: Some(d_gout.ptr_at((total_m - 1) * nq * hd * 4).unwrap()),
                    k_cache: d_kc.dev_ptr(),
                    v_cache: d_vc.dev_ptr(),
                    block_table: Some(d_bt.dev_ptr()),
                    positions: Some(d_pos1.dev_ptr()),
                    out: d_aout1.dev_ptr(),
                    num_queries: 1,
                    num_q_heads: nq as u32,
                    num_kv_heads: nkv as u32,
                    head_dim: hd as u32,
                    page_size: page_size as u32,
                    start_pos: 0,
                    total_kv_len: 0,
                    q_dtype: DType::F32,
                    gate_dtype: DType::F32,
                    out_dtype: DType::F32,
                    kv_format: kv_fmt,
                    causal: true,
                    scale,
                },
            )
            .unwrap();

        let mut got_attn = vec![0.0f32; total_m * nq * hd];
        let mut got_attn1 = vec![0.0f32; nq * hd];
        d_aout
            .copy_to_slice_async(0, &mut got_attn, stream.raw())
            .unwrap();
        d_aout1
            .copy_to_slice_async(0, &mut got_attn1, stream.raw())
            .unwrap();
        stream.synchronize().unwrap();

        let mut ref_q = vec![0.0f32; total_m * nq * hd];
        let mut ref_g = vec![0.0f32; total_m * nq * hd];
        let mut ref_k = vec![0.0f32; total_m * nkv * hd];
        let mut ref_v = vec![0.0f32; total_m * nkv * hd];
        for t in 0..total_m {
            let p3 = [t as i32, t as i32, t as i32];
            for qh in 0..nq {
                let base = (t * nq + qh) * 2 * hd;
                let mut qv = rms_norm_cpu(&q_gate_in[base..base + hd], &q_norm, eps);
                apply_mrope_cpu(&mut qv, rot, p3, [0, 0, 0], false, theta);
                ref_q[(t * nq + qh) * hd..(t * nq + qh + 1) * hd].copy_from_slice(&qv);
                ref_g[(t * nq + qh) * hd..(t * nq + qh + 1) * hd]
                    .copy_from_slice(&q_gate_in[base + hd..base + 2 * hd]);
            }
            for kh in 0..nkv {
                let base = (t * nkv + kh) * hd;
                let mut kv = rms_norm_cpu(&k_in[base..base + hd], &k_norm, eps);
                apply_mrope_cpu(&mut kv, rot, p3, [0, 0, 0], false, theta);
                let vv = &v_in[base..base + hd];
                match kv_fmt {
                    Sm89QsaKvFormat::Bf16 => {
                        for d in 0..hd {
                            ref_k[base + d] = bf16_to_f32(f32_to_bf16(kv[d]));
                            ref_v[base + d] = bf16_to_f32(f32_to_bf16(vv[d]));
                        }
                    }
                    Sm89QsaKvFormat::Q8_0 => {
                        let (_, kd) = quantize_q8_0_vec_cpu(&kv);
                        let (_, vd) = quantize_q8_0_vec_cpu(vv);
                        ref_k[base..base + hd].copy_from_slice(&kd);
                        ref_v[base..base + hd].copy_from_slice(&vd);
                    }
                }
            }
        }

        let mut exp_attn = vec![0.0f32; total_m * nq * hd];
        for q_i in 0..total_m {
            for qh in 0..nq {
                let kvh = qh / (nq / nkv);
                let qv = &ref_q[(q_i * nq + qh) * hd..(q_i * nq + qh + 1) * hd];
                let gv = &ref_g[(q_i * nq + qh) * hd..(q_i * nq + qh + 1) * hd];
                let scores: Vec<f32> = (0..=q_i)
                    .map(|tp| {
                        let kv = &ref_k[(tp * nkv + kvh) * hd..(tp * nkv + kvh + 1) * hd];
                        let dot: f64 = qv
                            .iter()
                            .zip(kv.iter())
                            .map(|(&a, &c)| (a as f64) * (c as f64))
                            .sum();
                        (dot as f32) * scale
                    })
                    .collect();
                let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f64> = scores.iter().map(|&s| ((s - mx) as f64).exp()).collect();
                let sum_e: f64 = exps.iter().sum();
                for d in 0..hd {
                    let mut acc = 0.0f64;
                    for (tp, &ep) in exps.iter().enumerate() {
                        acc += ep * (ref_v[(tp * nkv + kvh) * hd + d] as f64);
                    }
                    exp_attn[(q_i * nq + qh) * hd + d] =
                        ((acc / sum_e) as f32) * sigmoid_f32(gv[d]);
                }
            }
        }

        let (c_fa, e_fa) = cos_sim_and_max_abs(&exp_attn, &got_attn);
        let (c_g1, e_g1) = cos_sim_and_max_abs(&got_attn[(total_m - 1) * nq * hd..], &got_attn1);
        eprintln!(
            "sm89_qsa_full_attn_f32 (kv={kv_fmt:?}): cos={c_fa:.7} max_abs={e_fa:.3e} dev_pos_cos={c_g1:.7} dev_pos_err={e_g1:.3e}"
        );
        assert!(c_fa >= 0.99999 && e_fa < 2e-4);
        assert_eq!(e_g1, 0.0);
    }
}

fn encode_moe_x_for_dtype(x_f32: &[f32], dt: DType) -> (Vec<u8>, Vec<f32>) {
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
fn sm89_moe_vectorized_fp4_dp4a_gqa_qsa_and_prefill_ple_parity() {
    let Ok(rt) = CudaRuntime::new(0) else {
        return;
    };
    let stream = OwnedCuStream::new_non_blocking(&rt).unwrap();
    let kernels = Sm89MoeKernels::load_ptx_compute89(&rt, None).unwrap();
    let stats = kernels.kernel_resource_stats().unwrap();
    assert_eq!(stats.len(), SM89_MOE_KERNEL_COUNT);
    for (name, _regs, local, smem) in &stats {
        assert_eq!(*local, 0, "sm89_moe kernel {name} spilled local={local}B");
        assert!(
            *smem <= 49152,
            "sm89_moe kernel {name} exceeded static smem limit: {smem}B"
        );
    }

    let mut rng = 0x4060_4070_8989_2026u64;

    for &(fmt, ggml_interleaved, h, ff, pad_bytes) in &[
        (Sm89MoeWeightFormat::NvFp4, false, 48usize, 80usize, 3usize),
        (Sm89MoeWeightFormat::NvFp4, true, 192usize, 128usize, 5usize),
        (Sm89MoeWeightFormat::MxFp4, false, 96usize, 160usize, 3usize),
        (Sm89MoeWeightFormat::Q8_0, false, 96usize, 160usize, 3usize),
        (Sm89MoeWeightFormat::Q4K, false, 256usize, 256usize, 3usize),
        (Sm89MoeWeightFormat::Q5K, false, 256usize, 256usize, 3usize),
        (Sm89MoeWeightFormat::Q6K, false, 256usize, 256usize, 3usize),
        (Sm89MoeWeightFormat::Bf16, false, 66usize, 70usize, 2usize),
        (Sm89MoeWeightFormat::F16, false, 72usize, 80usize, 0usize),
    ] {
        let m = 3usize;
        let num_experts = 3usize;
        let top_k = 2usize;
        let top_ids = [0u32, 2, 1, 0, 2, 1];
        let top_w = [0.6f32, 0.4, 0.35, 0.65, 0.5, 0.5];
        let exp_g_sc = [0.75f32, 1.25, 0.5];
        let exp_u_sc = [1.0f32, 0.625, 1.125];
        let exp_d_sc = [0.875f32, 0.5, 1.0];
        let g_sc = 0.0625f32;
        let u_sc = 0.0625f32;
        let d_sc = 0.0625f32;

        let gu_bytes = ff * fmt.row_bytes(h);
        let dn_bytes = h * fmt.row_bytes(ff);
        let up_off = gu_bytes + pad_bytes;
        let dn_off = up_off + gu_bytes + pad_bytes;
        let blob_bytes = dn_off + dn_bytes;

        let mut ebufs = Vec::with_capacity(num_experts);
        let mut eptrs = vec![0u64; num_experts];
        let mut grs = Vec::with_capacity(num_experts);
        let mut gds = Vec::with_capacity(num_experts);
        let mut urs = Vec::with_capacity(num_experts);
        let mut uds = Vec::with_capacity(num_experts);
        let mut drs = Vec::with_capacity(num_experts);
        let mut dds = Vec::with_capacity(num_experts);

        for e in 0..num_experts {
            let (mut gr, mut gd) = gen_quant_matrix_and_dot_rows(
                fmt,
                ff,
                h,
                ggml_interleaved,
                g_sc * exp_g_sc[e],
                &mut rng,
            );
            let (ur, ud) = gen_quant_matrix_and_dot_rows(
                fmt,
                ff,
                h,
                ggml_interleaved,
                u_sc * exp_u_sc[e],
                &mut rng,
            );
            let (dr, dd) = gen_quant_matrix_and_dot_rows(
                fmt,
                h,
                ff,
                ggml_interleaved,
                d_sc * exp_d_sc[e],
                &mut rng,
            );
            if fmt == Sm89MoeWeightFormat::NvFp4 && !ggml_interleaved && e == 0 {
                gr[0] = 0x7f;
                gd[..16].fill(0.0);
                if h >= 32 {
                    gr[9] = 0xff;
                    gd[16..32].fill(0.0);
                }
            }
            let mut blob = vec![0u8; blob_bytes];
            blob[..gu_bytes].copy_from_slice(&gr);
            blob[up_off..up_off + gu_bytes].copy_from_slice(&ur);
            blob[dn_off..dn_off + dn_bytes].copy_from_slice(&dr);
            let gb = GpuBuffer::alloc(&rt, blob.len() + 4).unwrap();
            gb.copy_from_slice_async(1, &blob, stream.raw()).unwrap();
            eptrs[e] = gb.dev_ptr() + 1;
            ebufs.push(gb);
            grs.push(gr);
            gds.push(gd);
            urs.push(ur);
            uds.push(ud);
            drs.push(dr);
            dds.push(dd);
        }

        let d_ptrs = GpuBuffer::alloc(&rt, eptrs.len() * 8).unwrap();
        let d_ids = GpuBuffer::alloc(&rt, top_ids.len() * 4).unwrap();
        let d_tw = GpuBuffer::alloc(&rt, top_w.len() * 4).unwrap();
        let d_egs = GpuBuffer::alloc(&rt, exp_g_sc.len() * 4).unwrap();
        let d_eus = GpuBuffer::alloc(&rt, exp_u_sc.len() * 4).unwrap();
        let d_eds = GpuBuffer::alloc(&rt, exp_d_sc.len() * 4).unwrap();
        let d_inter = GpuBuffer::alloc_zeroed(&rt, m * top_k * ff * 4, stream.raw()).unwrap();
        let d_out = GpuBuffer::alloc_zeroed(&rt, m * h * 4, stream.raw()).unwrap();

        d_ptrs
            .copy_from_slice_async(0, &eptrs, stream.raw())
            .unwrap();
        d_ids
            .copy_from_slice_async(0, &top_ids, stream.raw())
            .unwrap();
        d_tw.copy_from_slice_async(0, &top_w, stream.raw()).unwrap();
        d_egs
            .copy_from_slice_async(0, &exp_g_sc, stream.raw())
            .unwrap();
        d_eus
            .copy_from_slice_async(0, &exp_u_sc, stream.raw())
            .unwrap();
        d_eds
            .copy_from_slice_async(0, &exp_d_sc, stream.raw())
            .unwrap();

        let nv_params = Sm89MoeNvFp4ScaleParams {
            ggml_interleaved,
            gate_scale: g_sc,
            up_scale: u_sc,
            down_scale: d_sc,
            expert_gate_scales: Some(d_egs.dev_ptr()),
            expert_up_scales: Some(d_eus.dev_ptr()),
            expert_down_scales: Some(d_eds.dev_ptr()),
        };

        for x_dt in [DType::F32, DType::Bf16, DType::F16, DType::Fp8E4m3] {
            let x_src: Vec<f32> = (0..m * h).map(|_| lcg_f32(&mut rng) * 0.4).collect();
            let (x_raw, x_deq) = encode_moe_x_for_dtype(&x_src, x_dt);
            let d_x = GpuBuffer::alloc(&rt, x_raw.len()).unwrap();
            d_x.copy_from_slice_async(0, &x_raw, stream.raw()).unwrap();

            kernels
                .launch_moe_gate_up_swiglu(
                    stream.raw(),
                    fmt,
                    Sm89MoeGateUpSwigluParams {
                        x: d_x.dev_ptr(),
                        expert_ptrs: d_ptrs.dev_ptr(),
                        top_ids: d_ids.dev_ptr(),
                        inter_out: d_inter.dev_ptr(),
                        up_offset_bytes: up_off as u64,
                        num_tokens: m as u32,
                        top_k: top_k as u32,
                        num_experts: num_experts as u32,
                        hidden_size: h as u32,
                        ff_size: ff as u32,
                        x_dtype: x_dt,
                        nvfp4: nv_params,
                    },
                )
                .unwrap();

            kernels
                .launch_moe_down_accum(
                    stream.raw(),
                    fmt,
                    Sm89MoeDownAccumParams {
                        inter: d_inter.dev_ptr(),
                        expert_ptrs: d_ptrs.dev_ptr(),
                        top_ids: d_ids.dev_ptr(),
                        top_weights: d_tw.dev_ptr(),
                        out: d_out.dev_ptr(),
                        down_offset_bytes: dn_off as u64,
                        num_tokens: m as u32,
                        top_k: top_k as u32,
                        num_experts: num_experts as u32,
                        hidden_size: h as u32,
                        ff_size: ff as u32,
                        accumulate: false,
                        nvfp4: nv_params,
                    },
                )
                .unwrap();

            let mut got = vec![0.0f32; m * h];
            d_out
                .copy_to_slice_async(0, &mut got, stream.raw())
                .unwrap();
            stream.synchronize().unwrap();

            let mut exp = vec![0.0f32; m * h];
            for t in 0..m {
                let xt = &x_deq[t * h..(t + 1) * h];
                let mut acc = vec![0.0f64; h];
                for ks in 0..top_k {
                    let eid = top_ids[t * top_k + ks] as usize;
                    let wk = top_w[t * top_k + ks] as f64;
                    let mut inter_e = vec![0.0f32; ff];
                    for (r, dst) in inter_e.iter_mut().enumerate() {
                        let gv = cpu_quant_row_dot(fmt, &grs[eid], &gds[eid], r, h, xt);
                        let uv = cpu_quant_row_dot(fmt, &urs[eid], &uds[eid], r, h, xt);
                        *dst = silu_f32(gv) * uv;
                    }
                    for (r, slot) in acc.iter_mut().enumerate() {
                        let dv = cpu_quant_row_dot(fmt, &drs[eid], &dds[eid], r, ff, &inter_e);
                        *slot += wk * (dv as f64);
                    }
                }
                for r in 0..h {
                    exp[t * h + r] = acc[r] as f32;
                }
            }
            let (cos, max_err) = cos_sim_and_max_abs(&exp, &got);
            eprintln!(
                "sm89_moe_edge_{} (ggml={ggml_interleaved}, h={h}, ff={ff}, dt={x_dt:?}): cos={cos:.7} max_abs={max_err:.3e}",
                fmt.as_str()
            );
            assert!(
                cos >= 0.99999 && max_err < 1e-4,
                "moe edge {} ggml={ggml_interleaved} dt={x_dt:?}: cos={cos} err={max_err}",
                fmt.as_str()
            );
        }
        drop(ebufs);
    }

    for &(nq, nkv, hd, kv_fmt) in &[
        (8usize, 1usize, 128usize, Sm89QsaKvFormat::Bf16),
        (8usize, 1usize, 128usize, Sm89QsaKvFormat::Q8_0),
        (6usize, 2usize, 256usize, Sm89QsaKvFormat::Bf16),
        (6usize, 2usize, 256usize, Sm89QsaKvFormat::Q8_0),
    ] {
        let total_m = 20usize;
        let idx_h = 2usize;
        let idx_d = 128usize;
        let block_size = 4usize;
        let eps = 1e-6f32;
        let theta = 1_000_000.0f32;
        let scale = (hd as f32).sqrt().recip();

        let q_gate_in: Vec<f32> = (0..total_m * nq * 2 * hd)
            .map(|_| lcg_f32(&mut rng))
            .collect();
        let k_in: Vec<f32> = (0..total_m * nkv * hd).map(|_| lcg_f32(&mut rng)).collect();
        let v_in: Vec<f32> = (0..total_m * nkv * hd).map(|_| lcg_f32(&mut rng)).collect();
        let idx_k_in: Vec<f32> = (0..total_m * idx_d).map(|_| lcg_f32(&mut rng)).collect();
        let q_norm: Vec<f32> = (0..hd)
            .map(|_| 0.8 + 0.4 * lcg_f32(&mut rng).abs())
            .collect();
        let k_norm: Vec<f32> = (0..hd)
            .map(|_| 0.8 + 0.4 * lcg_f32(&mut rng).abs())
            .collect();
        let ik_norm: Vec<f32> = (0..idx_d)
            .map(|_| 0.8 + 0.4 * lcg_f32(&mut rng).abs())
            .collect();

        let kv_bytes = total_m * nkv * kv_fmt.slot_bytes(hd);
        let d_qg = GpuBuffer::alloc(&rt, q_gate_in.len() * 4).unwrap();
        let d_ki = GpuBuffer::alloc(&rt, k_in.len() * 4).unwrap();
        let d_vi = GpuBuffer::alloc(&rt, v_in.len() * 4).unwrap();
        let d_iki = GpuBuffer::alloc(&rt, idx_k_in.len() * 4).unwrap();
        let d_qn = GpuBuffer::alloc(&rt, q_norm.len() * 4).unwrap();
        let d_kn = GpuBuffer::alloc(&rt, k_norm.len() * 4).unwrap();
        let d_ikn = GpuBuffer::alloc(&rt, ik_norm.len() * 4).unwrap();
        let d_qout = GpuBuffer::alloc_zeroed(&rt, total_m * nq * hd * 4, stream.raw()).unwrap();
        let d_gout = GpuBuffer::alloc_zeroed(&rt, total_m * nq * hd * 4, stream.raw()).unwrap();
        let d_kc = GpuBuffer::alloc_zeroed(&rt, kv_bytes, stream.raw()).unwrap();
        let d_vc = GpuBuffer::alloc_zeroed(&rt, kv_bytes, stream.raw()).unwrap();
        let d_itail =
            GpuBuffer::alloc_zeroed(&rt, (block_size - 1) * idx_d * 4, stream.raw()).unwrap();
        let d_ipool =
            GpuBuffer::alloc_zeroed(&rt, (total_m / block_size) * idx_d * 4, stream.raw()).unwrap();

        d_qg.copy_from_slice_async(0, &q_gate_in, stream.raw())
            .unwrap();
        d_ki.copy_from_slice_async(0, &k_in, stream.raw()).unwrap();
        d_vi.copy_from_slice_async(0, &v_in, stream.raw()).unwrap();
        d_iki
            .copy_from_slice_async(0, &idx_k_in, stream.raw())
            .unwrap();
        d_qn.copy_from_slice_async(0, &q_norm, stream.raw())
            .unwrap();
        d_kn.copy_from_slice_async(0, &k_norm, stream.raw())
            .unwrap();
        d_ikn
            .copy_from_slice_async(0, &ik_norm, stream.raw())
            .unwrap();

        for &(off_t, sub_m) in &[(0usize, 3usize), (3usize, 10usize), (13usize, 7usize)] {
            kernels
                .launch_qsa_prep_kv_append_f32(
                    stream.raw(),
                    Sm89QsaPrepKvAppendParams {
                        q_gate_in: d_qg.ptr_at(off_t * nq * 2 * hd * 4).unwrap(),
                        k_in: d_ki.ptr_at(off_t * nkv * hd * 4).unwrap(),
                        v_in: d_vi.ptr_at(off_t * nkv * hd * 4).unwrap(),
                        idx_k_in: Some(d_iki.ptr_at(off_t * idx_d * 4).unwrap()),
                        q_norm_w: Some(d_qn.dev_ptr()),
                        k_norm_w: Some(d_kn.dev_ptr()),
                        idx_k_norm_w: Some(d_ikn.dev_ptr()),
                        positions: None,
                        mrope_pos3: None,
                        block_table: None,
                        q_out: d_qout.ptr_at(off_t * nq * hd * 4).unwrap(),
                        gate_out: Some(d_gout.ptr_at(off_t * nq * hd * 4).unwrap()),
                        k_cache: d_kc.dev_ptr(),
                        v_cache: d_vc.dev_ptr(),
                        idx_k_tail: Some(d_itail.dev_ptr()),
                        idx_pooled_k: Some(d_ipool.dev_ptr()),
                        num_tokens: sub_m as u32,
                        num_q_heads: nq as u32,
                        num_kv_heads: nkv as u32,
                        head_dim: hd as u32,
                        idx_dim: idx_d as u32,
                        rotary_dim: 64,
                        mrope_sections: [0, 0, 0],
                        mrope_interleaved: false,
                        page_size: 0,
                        block_size: block_size as u32,
                        start_pos: off_t as u32,
                        q_gate_stride: (nq * 2 * hd) as u32,
                        k_stride: (nkv * hd) as u32,
                        v_stride: (nkv * hd) as u32,
                        idx_k_stride: idx_d as u32,
                        in_dtype: DType::F32,
                        norm_w_dtype: DType::F32,
                        q_out_dtype: DType::F32,
                        gate_out_dtype: DType::F32,
                        kv_format: kv_fmt,
                        eps,
                        rope_theta: theta,
                    },
                )
                .unwrap();
        }

        let mut got_pool = vec![0.0f32; (total_m / block_size) * idx_d];
        d_ipool
            .copy_to_slice_async(0, &mut got_pool, stream.raw())
            .unwrap();
        stream.synchronize().unwrap();

        let mut ref_pool = vec![0.0f32; (total_m / block_size) * idx_d];
        let mut ref_q = vec![0.0f32; total_m * nq * hd];
        let mut ref_g = vec![0.0f32; total_m * nq * hd];
        let mut ref_k = vec![0.0f32; total_m * nkv * hd];
        let mut ref_v = vec![0.0f32; total_m * nkv * hd];
        for b in 0..(total_m / block_size) {
            let mut mean_k = vec![0.0f32; idx_d];
            for j in 0..block_size {
                for d in 0..idx_d {
                    mean_k[d] += idx_k_in[(b * block_size + j) * idx_d + d] / (block_size as f32);
                }
            }
            let mut pk = rms_norm_cpu(&mean_k, &ik_norm, eps);
            let bp = (b * block_size) as i32;
            apply_mrope_cpu(&mut pk, 64, [bp, bp, bp], [0, 0, 0], false, theta);
            ref_pool[b * idx_d..(b + 1) * idx_d].copy_from_slice(&pk);
        }
        for t in 0..total_m {
            let p3 = [t as i32, t as i32, t as i32];
            for qh in 0..nq {
                let base = (t * nq + qh) * 2 * hd;
                let mut qv = rms_norm_cpu(&q_gate_in[base..base + hd], &q_norm, eps);
                apply_mrope_cpu(&mut qv, 64, p3, [0, 0, 0], false, theta);
                ref_q[(t * nq + qh) * hd..(t * nq + qh + 1) * hd].copy_from_slice(&qv);
                ref_g[(t * nq + qh) * hd..(t * nq + qh + 1) * hd]
                    .copy_from_slice(&q_gate_in[base + hd..base + 2 * hd]);
            }
            for kh in 0..nkv {
                let base = (t * nkv + kh) * hd;
                let mut kv = rms_norm_cpu(&k_in[base..base + hd], &k_norm, eps);
                apply_mrope_cpu(&mut kv, 64, p3, [0, 0, 0], false, theta);
                let vv = &v_in[base..base + hd];
                match kv_fmt {
                    Sm89QsaKvFormat::Bf16 => {
                        for d in 0..hd {
                            ref_k[base + d] = bf16_to_f32(f32_to_bf16(kv[d]));
                            ref_v[base + d] = bf16_to_f32(f32_to_bf16(vv[d]));
                        }
                    }
                    Sm89QsaKvFormat::Q8_0 => {
                        let (_, kd) = quantize_q8_0_vec_cpu(&kv);
                        let (_, vd) = quantize_q8_0_vec_cpu(vv);
                        ref_k[base..base + hd].copy_from_slice(&kd);
                        ref_v[base..base + hd].copy_from_slice(&vd);
                    }
                }
            }
        }
        let (c_pl, e_pl) = cos_sim_and_max_abs(&ref_pool, &got_pool);
        assert!(c_pl >= 0.999999 && e_pl < 1e-5);

        let sel_tokens: Vec<u32> = vec![0, 2, 3, 5, 7, 8, 11, 13, 14, 16, 17, 19];
        let sel_cnt = [sel_tokens.len() as u32];
        let d_sel = GpuBuffer::alloc(&rt, sel_tokens.len() * 4).unwrap();
        let d_cnt = GpuBuffer::alloc(&rt, 4).unwrap();
        let d_aout = GpuBuffer::alloc_zeroed(&rt, nq * hd * 4, stream.raw()).unwrap();
        d_sel
            .copy_from_slice_async(0, &sel_tokens, stream.raw())
            .unwrap();
        d_cnt
            .copy_from_slice_async(0, &sel_cnt, stream.raw())
            .unwrap();

        let q_idx = total_m - 1;
        kernels
            .launch_qsa_indexed_attn_f32(
                stream.raw(),
                Sm89QsaIndexedAttnParams {
                    q: d_qout.ptr_at(q_idx * nq * hd * 4).unwrap(),
                    gate: Some(d_gout.ptr_at(q_idx * nq * hd * 4).unwrap()),
                    k_cache: d_kc.dev_ptr(),
                    v_cache: d_vc.dev_ptr(),
                    block_table: None,
                    selected_blocks: d_sel.dev_ptr(),
                    selected_counts: d_cnt.dev_ptr(),
                    positions: None,
                    out: d_aout.dev_ptr(),
                    num_queries: 1,
                    num_q_heads: nq as u32,
                    num_kv_heads: nkv as u32,
                    head_dim: hd as u32,
                    page_size: 0,
                    sel_block_size: 1,
                    max_sel: sel_tokens.len() as u32,
                    start_pos: q_idx as u32,
                    total_kv_len: total_m as u32,
                    q_dtype: DType::F32,
                    gate_dtype: DType::F32,
                    out_dtype: DType::F32,
                    kv_format: kv_fmt,
                    causal: true,
                    scale,
                },
            )
            .unwrap();

        let mut got_a = vec![0.0f32; nq * hd];
        d_aout
            .copy_to_slice_async(0, &mut got_a, stream.raw())
            .unwrap();
        stream.synchronize().unwrap();

        let mut exp_a = vec![0.0f32; nq * hd];
        for qh in 0..nq {
            let kvh = qh / (nq / nkv);
            let qv = &ref_q[(q_idx * nq + qh) * hd..(q_idx * nq + qh + 1) * hd];
            let gv = &ref_g[(q_idx * nq + qh) * hd..(q_idx * nq + qh + 1) * hd];
            let scores: Vec<f32> = sel_tokens
                .iter()
                .map(|&tp| {
                    let kv =
                        &ref_k[(tp as usize * nkv + kvh) * hd..(tp as usize * nkv + kvh + 1) * hd];
                    let dot: f64 = qv
                        .iter()
                        .zip(kv.iter())
                        .map(|(&a, &c)| (a as f64) * (c as f64))
                        .sum();
                    (dot as f32) * scale
                })
                .collect();
            let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f64> = scores.iter().map(|&s| ((s - mx) as f64).exp()).collect();
            let sum_e: f64 = exps.iter().sum();
            for d in 0..hd {
                let mut acc = 0.0f64;
                for (si, &tp) in sel_tokens.iter().enumerate() {
                    acc += exps[si] * (ref_v[(tp as usize * nkv + kvh) * hd + d] as f64);
                }
                exp_a[qh * hd + d] = ((acc / sum_e) as f32) * sigmoid_f32(gv[d]);
            }
        }
        let (ca, ea) = cos_sim_and_max_abs(&exp_a, &got_a);
        eprintln!(
            "sm89_qsa_gqa_grouped (nq={nq}, nkv={nkv}, hd={hd}, kv={kv_fmt:?}): cos={ca:.7} max_abs={ea:.3e}"
        );
        assert!(ca >= 0.999999 && ea < 1e-4);

        if nq == 8 && kv_fmt == Sm89QsaKvFormat::Bf16 {
            let n_blks = 320usize;
            let top_kb = 24usize;
            let mut big_pool = vec![0.0f32; n_blks * idx_d];
            for b in 0..n_blks {
                for d in 0..idx_d {
                    big_pool[b * idx_d + d] = ((b % 37) as f32) * 0.05 - 0.5;
                }
            }
            let iq = vec![0.25f32; idx_h * idx_d];
            let d_bp = GpuBuffer::alloc(&rt, big_pool.len() * 4).unwrap();
            let d_iq = GpuBuffer::alloc(&rt, iq.len() * 4).unwrap();
            let d_bsel = GpuBuffer::alloc_zeroed(&rt, 32 * 4, stream.raw()).unwrap();
            let d_bcnt = GpuBuffer::alloc_zeroed(&rt, 4, stream.raw()).unwrap();
            d_bp.copy_from_slice_async(0, &big_pool, stream.raw())
                .unwrap();
            d_iq.copy_from_slice_async(0, &iq, stream.raw()).unwrap();

            kernels
                .launch_qsa_indexer_select_f32(
                    stream.raw(),
                    Sm89QsaIndexerSelectParams {
                        idx_q_in: d_iq.dev_ptr(),
                        idx_q_norm_w: None,
                        idx_pooled_k: d_bp.dev_ptr(),
                        positions: None,
                        mrope_pos3: None,
                        scores_scratch: None,
                        selected_blocks: d_bsel.dev_ptr(),
                        selected_counts: d_bcnt.dev_ptr(),
                        num_queries: 1,
                        idx_heads: idx_h as u32,
                        idx_dim: idx_d as u32,
                        rotary_dim: 0,
                        mrope_sections: [0, 0, 0],
                        mrope_interleaved: false,
                        start_pos: (n_blks * block_size + 2) as u32,
                        block_size: block_size as u32,
                        top_k_budget: top_kb as u32,
                        max_sel: 32,
                        idx_q_stride: (idx_h * idx_d) as u32,
                        max_blocks_stride: 0,
                        emit_token_indices: false,
                        idx_q_dtype: DType::F32,
                        norm_w_dtype: DType::F32,
                        eps,
                        rope_theta: theta,
                    },
                )
                .unwrap();

            let mut got_bsel = vec![0u32; 32];
            let mut got_bcnt = [0u32; 1];
            d_bsel
                .copy_to_slice_async(0, &mut got_bsel, stream.raw())
                .unwrap();
            d_bcnt
                .copy_to_slice_async(0, &mut got_bcnt, stream.raw())
                .unwrap();
            stream.synchronize().unwrap();
            assert_eq!(got_bcnt[0] as usize, top_kb + 1);
            for w in got_bsel[..top_kb + 1].windows(2) {
                assert!(w[0] < w[1], "selected blocks must be strictly sorted");
            }
        }
    }

    {
        let total_m = 531usize;
        let h = 64usize;
        let hc = 4usize;
        let hc_dim = hc * h;
        let conv_k = 4usize;
        let conv_d = 3usize;
        let hist_len = (conv_k - 1) * conv_d;
        let eps = 1e-6f32;

        let ple_k: Vec<f32> = (0..total_m * hc_dim).map(|_| lcg_f32(&mut rng)).collect();
        let ple_v: Vec<f32> = (0..total_m * h).map(|_| lcg_f32(&mut rng)).collect();
        let nk_w: Vec<f32> = (0..hc_dim)
            .map(|_| 0.8 + 0.4 * lcg_f32(&mut rng).abs())
            .collect();
        let nq_w: Vec<f32> = (0..hc_dim)
            .map(|_| 0.8 + 0.4 * lcg_f32(&mut rng).abs())
            .collect();
        let nc_w: Vec<f32> = (0..hc_dim)
            .map(|_| 0.8 + 0.4 * lcg_f32(&mut rng).abs())
            .collect();
        let cw_f16: Vec<u16> = (0..hc_dim * conv_k)
            .map(|_| f32_to_f16(lcg_f32(&mut rng) * 0.25))
            .collect();
        let mut ref_hist: Vec<f32> = (0..hc_dim * hist_len)
            .map(|_| lcg_f32(&mut rng) * 0.2)
            .collect();
        let mut ref_r: Vec<f32> = (0..total_m * hc_dim).map(|_| lcg_f32(&mut rng)).collect();

        let d_pk = GpuBuffer::alloc(&rt, ple_k.len() * 4).unwrap();
        let d_pv = GpuBuffer::alloc(&rt, ple_v.len() * 4).unwrap();
        let d_nkw = GpuBuffer::alloc(&rt, nk_w.len() * 4).unwrap();
        let d_nqw = GpuBuffer::alloc(&rt, nq_w.len() * 4).unwrap();
        let d_ncw = GpuBuffer::alloc(&rt, nc_w.len() * 4).unwrap();
        let d_cw = GpuBuffer::alloc(&rt, cw_f16.len() * 2).unwrap();
        let d_phist = GpuBuffer::alloc(&rt, ref_hist.len() * 4).unwrap();
        let d_r = GpuBuffer::alloc(&rt, ref_r.len() * 4).unwrap();

        d_pk.copy_from_slice_async(0, &ple_k, stream.raw()).unwrap();
        d_pv.copy_from_slice_async(0, &ple_v, stream.raw()).unwrap();
        d_nkw.copy_from_slice_async(0, &nk_w, stream.raw()).unwrap();
        d_nqw.copy_from_slice_async(0, &nq_w, stream.raw()).unwrap();
        d_ncw.copy_from_slice_async(0, &nc_w, stream.raw()).unwrap();
        d_cw.copy_from_slice_async(0, &cw_f16, stream.raw())
            .unwrap();
        d_phist
            .copy_from_slice_async(0, &ref_hist, stream.raw())
            .unwrap();
        d_r.copy_from_slice_async(0, &ref_r, stream.raw()).unwrap();

        kernels
            .launch_ple_gate_conv_f32(
                stream.raw(),
                Sm89PleGateConvParams {
                    ple_key_proj: d_pk.dev_ptr(),
                    ple_val_proj: d_pv.dev_ptr(),
                    norm_key_w: d_nkw.dev_ptr(),
                    norm_query_w: d_nqw.dev_ptr(),
                    norm_conv_w: d_ncw.dev_ptr(),
                    conv_w: d_cw.dev_ptr(),
                    ple_hist: Some(d_phist.dev_ptr()),
                    r_streams: d_r.dev_ptr(),
                    num_tokens: total_m as u32,
                    hidden_size: h as u32,
                    hc_count: hc as u32,
                    conv_kernel: conv_k as u32,
                    conv_dilation: conv_d as u32,
                    norm_w_dtype: DType::F32,
                    conv_w_dtype: DType::F16,
                    eps,
                },
            )
            .unwrap();

        let mut got_r = vec![0.0f32; ref_r.len()];
        let mut got_hist = vec![0.0f32; ref_hist.len()];
        d_r.copy_to_slice_async(0, &mut got_r, stream.raw())
            .unwrap();
        d_phist
            .copy_to_slice_async(0, &mut got_hist, stream.raw())
            .unwrap();
        stream.synchronize().unwrap();

        for t in 0..total_m {
            for c in 0..hc {
                let w_off = c * h;
                let base = t * hc_dim + w_off;
                let kn = rms_norm_cpu(&ple_k[base..base + h], &nk_w[w_off..w_off + h], eps);
                let qn = rms_norm_cpu(&ref_r[base..base + h], &nq_w[w_off..w_off + h], eps);
                let dot_kq: f32 = kn.iter().zip(qn.iter()).map(|(a, b)| a * b).sum();
                let s = dot_kq / (h as f32).sqrt();
                let mag = s.abs().max(eps).sqrt();
                let gate = sigmoid_f32(if s < 0.0 { -mag } else { mag });
                let gated: Vec<f32> = ple_v[t * h..(t + 1) * h]
                    .iter()
                    .map(|&v| v * gate)
                    .collect();
                let nv = rms_norm_cpu(&gated, &nc_w[w_off..w_off + h], eps);
                for d in 0..h {
                    let ch = w_off + d;
                    let hcol = &mut ref_hist[ch * hist_len..(ch + 1) * hist_len];
                    let cv = hcol[0] * f16_to_f32(cw_f16[ch * 4])
                        + hcol[3] * f16_to_f32(cw_f16[ch * 4 + 1])
                        + hcol[6] * f16_to_f32(cw_f16[ch * 4 + 2])
                        + nv[d] * f16_to_f32(cw_f16[ch * 4 + 3]);
                    for r in 0..(hist_len - 1) {
                        hcol[r] = hcol[r + 1];
                    }
                    hcol[hist_len - 1] = nv[d];
                    ref_r[base + d] += gated[d] + silu_f32(cv);
                }
            }
        }
        let (cr, er) = cos_sim_and_max_abs(&ref_r, &got_r);
        let (ch, eh) = cos_sim_and_max_abs(&ref_hist, &got_hist);
        eprintln!(
            "sm89_ple_gate_conv_531tok: r_cos={cr:.7} r_err={er:.3e} hist_cos={ch:.7} hist_err={eh:.3e}"
        );
        assert!(cr >= 0.999999 && er < 1e-4);
        assert!(ch >= 0.999999 && eh < 1e-4);
    }
}
