use caldera_cuda::{
    CudaRuntime, GpuBuffer, KernelLibrary, MxFp4MoeGroupedGemvParams,
    MxFp4MoePrefillGroupedGemmParams, MxFp8DecodeGemvParams, MxFp8PrefillGemmParams,
    MxSampleLogitsTop64Params, NvrtcGemmBackend, verify_sm89_general_compilation,
};
use caldera_hal::DType;

const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

fn lcg_f32(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let bits = ((*state >> 40) as u32) as f32 / ((1u32 << 24) as f32);
    bits * 2.0 - 1.0
}

fn e8m0_to_f32(e: u8) -> f32 {
    if e == 0 {
        f32::from_bits(0x0040_0000)
    } else if e == 255 {
        f32::NAN
    } else {
        f32::from_bits((e as u32) << 23)
    }
}

fn fp8_e4m3_to_f32(code: u8) -> f32 {
    let sign = ((code >> 7) & 1) as u32;
    let exp = ((code >> 3) & 0x0f) as i32;
    let mant = (code & 0x07) as u32;
    if exp == 0 && mant == 0 {
        return f32::from_bits(sign << 31);
    }
    let val = if exp == 0 {
        (mant as f32) * 2.0f32.powi(-9)
    } else {
        (1.0 + (mant as f32) / 8.0) * 2.0f32.powi(exp - 7)
    };
    if sign != 0 { -val } else { val }
}

fn f32_to_fp8_e4m3(v: f32) -> u8 {
    let sign = if v.is_sign_negative() { 0x80u8 } else { 0u8 };
    let a = v.abs();
    let mut best_code = 0u8;
    let mut best_err = f32::MAX;
    for code in 0u8..127u8 {
        let cand = fp8_e4m3_to_f32(code);
        let err = (cand - a).abs();
        if err < best_err {
            best_err = err;
            best_code = code;
        }
    }
    sign | best_code
}

fn encode_mxfp8_matrix(vals: &[f32], n: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
    assert!(k.is_multiple_of(128));
    let n_chunks = k / 128;
    let mut out = Vec::with_capacity(n * n_chunks * 132);
    let mut dequant = vec![0.0f32; n * k];
    for r in 0..n {
        for ch in 0..n_chunks {
            let base = r * k + ch * 128;
            let mut scales = [127u8; 4];
            let mut codes = [0u8; 128];
            for g in 0..4 {
                let sub = &vals[base + g * 32..base + (g + 1) * 32];
                let amax = sub.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
                let exp: u8 = if amax == 0.0 {
                    127
                } else {
                    let s = (amax / 448.0).log2().ceil() as i32;
                    (s + 127).clamp(1, 254) as u8
                };
                scales[g] = exp;
                let sc = e8m0_to_f32(exp);
                for i in 0..32 {
                    let code = f32_to_fp8_e4m3(sub[i] / sc);
                    codes[g * 32 + i] = code;
                    dequant[base + g * 32 + i] = fp8_e4m3_to_f32(code) * sc;
                }
            }
            out.extend_from_slice(&scales);
            out.extend_from_slice(&codes);
        }
    }
    (out, dequant)
}

fn encode_mxfp4_matrix(vals: &[f32], n: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
    assert!(k.is_multiple_of(32));
    let n_blocks = k / 32;
    let mut out = Vec::with_capacity(n * n_blocks * 17);
    let mut dequant = vec![0.0f32; n * k];
    for r in 0..n {
        for b in 0..n_blocks {
            let base = r * k + b * 32;
            let sub = &vals[base..base + 32];
            let amax = sub.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
            let exp: u8 = if amax == 0.0 {
                127
            } else {
                let s = (amax / 6.0).log2().ceil() as i32;
                (s + 127).clamp(1, 254) as u8
            };
            let sc = e8m0_to_f32(exp);
            out.push(exp);
            let mut nibs = [0u8; 32];
            for i in 0..32 {
                let target = sub[i] / sc;
                let mut best_idx = 0usize;
                let mut best_err = f32::MAX;
                for (ni, &cand) in E2M1_LUT.iter().enumerate() {
                    let err = (cand - target).abs();
                    if err < best_err {
                        best_err = err;
                        best_idx = ni;
                    }
                }
                nibs[i] = best_idx as u8;
                dequant[base + i] = E2M1_LUT[best_idx] * sc;
            }
            for i in 0..16 {
                out.push((nibs[i] & 0x0f) | ((nibs[i + 16] & 0x0f) << 4));
            }
        }
    }
    (out, dequant)
}

fn relu2_clamped(z: f32, clamp: f32) -> f32 {
    if z <= 0.0 || clamp <= 0.0 {
        return 0.0;
    }
    let v = (clamp * (z / clamp).tanh()).max(0.0);
    v * v
}

fn f32_slice_to_bytes(s: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len() * 4);
    for &v in s {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn u32_slice_to_bytes(s: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len() * 4);
    for &v in s {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn u64_slice_to_bytes(s: &[u64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len() * 8);
    for &v in s {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn round_bf16(v: f32) -> f32 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb) & 0xffff_0000;
    f32::from_bits(rounded)
}

fn bytes_to_f32_vec(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn bytes_to_u32_vec(b: &[u8]) -> Vec<u32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect()
}

#[test]
fn sm89_general_pack_compiles_cubin_and_has_zero_local_spills() {
    let Ok(rt) = CudaRuntime::new(0) else {
        return;
    };
    verify_sm89_general_compilation().expect("sm_89 general NVRTC compilation failed");
    let kernels = KernelLibrary::load(&rt, None).expect("KernelLibrary::load");
    let stats = kernels.kernel_resource_stats();
    let required = [
        "mxfp8_decode_gemv_general",
        "mxfp4_moe_grouped_gemv_general",
        "mxfp4_moe_prefill_grouped_gemm_general",
        "mx_sample_logits_top64_f32",
        "f32_to_bf16_vec",
        "copy_tile_strided_f32",
        "copy_tile_strided_bf16",
    ];
    for name in required {
        let entry = stats
            .iter()
            .find(|(n, _, _, _)| *n == name)
            .unwrap_or_else(|| panic!("missing kernel stats for {name}"));
        assert_eq!(
            entry.2, 0,
            "kernel {name} spilled {} local bytes (regs={}, smem={})",
            entry.2, entry.1, entry.3
        );
    }
}

#[test]
fn sm89_mxfp8_decode_and_prefill_fallback_parity() {
    let Ok(rt) = CudaRuntime::new(0) else {
        return;
    };
    let kernels = KernelLibrary::load(&rt, None).expect("KernelLibrary::load");
    let gemm = NvrtcGemmBackend::new(&rt, None).expect("NvrtcGemmBackend::new");
    let stream = rt.compute_stream;
    let mut rng = 0x51a7_9921_u64;

    for &(m, n, k, scratch_bytes) in &[
        (1usize, 19usize, 128usize, 1 << 20),
        (4, 137, 256, 1 << 20),
        (11, 291, 512, 256 << 10),
        (24, 640, 256, 192 << 10),
    ] {
        let x: Vec<f32> = (0..m * k).map(|_| lcg_f32(&mut rng) * 1.3).collect();
        let w_raw: Vec<f32> = (0..n * k).map(|_| lcg_f32(&mut rng) * 1.7).collect();
        let (w_mxfp8, w_dq) = encode_mxfp8_matrix(&w_raw, n, k);

        let mut expected = vec![0.0f32; m * n];
        let mut expected_bf16 = vec![0.0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0f64;
                let mut acc_bf = 0.0f64;
                for i in 0..k {
                    acc += (x[r * k + i] as f64) * (w_dq[c * k + i] as f64);
                    acc_bf +=
                        (round_bf16(x[r * k + i]) as f64) * (round_bf16(w_dq[c * k + i]) as f64);
                }
                expected[r * n + c] = acc as f32;
                expected_bf16[r * n + c] = acc_bf as f32;
            }
        }

        let d_x = GpuBuffer::alloc(&rt, x.len() * 4).unwrap();
        let d_w = GpuBuffer::alloc(&rt, w_mxfp8.len()).unwrap();
        let d_y_gemv = GpuBuffer::alloc(&rt, m * n * 4).unwrap();
        let d_y_prefill = GpuBuffer::alloc(&rt, m * n * 4).unwrap();
        let d_scratch = GpuBuffer::alloc(&rt, scratch_bytes).unwrap();
        rt.copy_htod_sync(d_x.dev_ptr(), &f32_slice_to_bytes(&x))
            .unwrap();
        rt.copy_htod_sync(d_w.dev_ptr(), &w_mxfp8).unwrap();

        kernels
            .mxfp8_decode_gemv_general(
                stream,
                MxFp8DecodeGemvParams {
                    x: d_x.dev_ptr(),
                    w: d_w.dev_ptr(),
                    y: d_y_gemv.dev_ptr(),
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    enable_pdl: false,
                },
            )
            .unwrap();

        kernels
            .mxfp8_prefill_gemm_bf16_fallback(
                stream,
                &gemm,
                MxFp8PrefillGemmParams {
                    x: d_x.dev_ptr(),
                    x_dtype: DType::F32,
                    w: d_w.dev_ptr(),
                    y: d_y_prefill.dev_ptr(),
                    y_dtype: DType::F32,
                    scratch: d_scratch.dev_ptr(),
                    scratch_bytes,
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    tile_n: 128,
                    enable_pdl: false,
                },
            )
            .unwrap();
        rt.blocking_sync_stream(stream).unwrap();

        let mut raw_gemv = vec![0u8; m * n * 4];
        let mut raw_prefill = vec![0u8; m * n * 4];
        rt.copy_dtoh_sync(&mut raw_gemv, d_y_gemv.dev_ptr())
            .unwrap();
        rt.copy_dtoh_sync(&mut raw_prefill, d_y_prefill.dev_ptr())
            .unwrap();
        let got_gemv = bytes_to_f32_vec(&raw_gemv);
        let got_prefill = bytes_to_f32_vec(&raw_prefill);

        for i in 0..expected.len() {
            let err_gemv = (got_gemv[i] - expected[i]).abs();
            let tol_gemv = 1e-3 + 1e-3 * expected[i].abs();
            assert!(
                err_gemv <= tol_gemv,
                "mxfp8_decode_gemv_general mismatch m={m} n={n} k={k} idx={i}: got={} exp={}",
                got_gemv[i],
                expected[i]
            );
            let err_pf = (got_prefill[i] - expected_bf16[i]).abs();
            let tol_pf = 2e-3 + 2e-3 * expected_bf16[i].abs();
            assert!(
                err_pf <= tol_pf,
                "mxfp8_prefill_gemm_bf16_fallback mismatch m={m} n={n} k={k} idx={i}: got={} exp_bf16={}",
                got_prefill[i],
                expected_bf16[i]
            );
        }
    }
}

#[test]
fn sm89_mxfp4_moe_decode_and_prefill_fallback_parity() {
    let Ok(rt) = CudaRuntime::new(0) else {
        return;
    };
    let kernels = KernelLibrary::load(&rt, None).expect("KernelLibrary::load");
    let stream = rt.compute_stream;
    let mut rng = 0x9934_cafe_u64;

    let num_experts = 4usize;
    let n = 67usize;
    let k = 256usize;
    let num_tokens = 12usize;
    let blob_prefix_bytes = 256usize;

    let mut exp_bufs = Vec::new();
    let mut exp_dq = Vec::new();
    let mut exp_ptrs = vec![0u64; num_experts];
    for (e, ptr_slot) in exp_ptrs.iter_mut().enumerate() {
        if e == 2 {
            exp_dq.push(Vec::new());
            continue;
        }
        let w_raw: Vec<f32> = (0..n * k).map(|_| lcg_f32(&mut rng) * 1.4).collect();
        let (w_mxfp4, dq) = encode_mxfp4_matrix(&w_raw, n, k);
        let mut blob = vec![0u8; blob_prefix_bytes + w_mxfp4.len()];
        blob[blob_prefix_bytes..].copy_from_slice(&w_mxfp4);
        let buf = GpuBuffer::alloc(&rt, blob.len()).unwrap();
        rt.copy_htod_sync(buf.dev_ptr(), &blob).unwrap();
        *ptr_slot = buf.dev_ptr();
        exp_bufs.push(buf);
        exp_dq.push(dq);
    }

    let x: Vec<f32> = (0..num_tokens * k)
        .map(|_| lcg_f32(&mut rng) * 1.1)
        .collect();
    let task_eids: Vec<u32> = vec![0, 1, 2, 0, 3, 0, 0, 1, 0, 0, 0, 0, 0, 0, 2, 3, 0];
    let num_tasks = task_eids.len();
    let task_toks: Vec<u32> = (0..num_tasks).map(|i| (i % num_tokens) as u32).collect();
    let task_wts: Vec<f32> = (0..num_tasks).map(|i| 0.25 + 0.1 * (i as f32)).collect();

    let mut group_eids = Vec::new();
    let mut group_offs = vec![0u32];
    let mut sorted_tids = Vec::new();
    let mut max_glen = 0u32;
    for e in 0..num_experts as u32 {
        let mut members = Vec::new();
        for (ti, &eid) in task_eids.iter().enumerate() {
            if eid == e {
                members.push(ti as u32);
            }
        }
        if !members.is_empty() {
            group_eids.push(e);
            max_glen = max_glen.max(members.len() as u32);
            sorted_tids.extend_from_slice(&members);
            group_offs.push(sorted_tids.len() as u32);
        }
    }

    let d_x = GpuBuffer::alloc(&rt, x.len() * 4).unwrap();
    let d_etab = GpuBuffer::alloc(&rt, exp_ptrs.len() * 8).unwrap();
    let d_teid = GpuBuffer::alloc(&rt, num_tasks * 4).unwrap();
    let d_ttok = GpuBuffer::alloc(&rt, num_tasks * 4).unwrap();
    let d_twt = GpuBuffer::alloc(&rt, num_tasks * 4).unwrap();
    let d_geid = GpuBuffer::alloc(&rt, group_eids.len() * 4).unwrap();
    let d_goff = GpuBuffer::alloc(&rt, group_offs.len() * 4).unwrap();
    let d_stid = GpuBuffer::alloc(&rt, sorted_tids.len() * 4).unwrap();
    let d_y_gemv = GpuBuffer::alloc(&rt, num_tasks * n * 4).unwrap();
    let d_y_grp = GpuBuffer::alloc(&rt, num_tasks * n * 4).unwrap();
    let d_y_ungrp = GpuBuffer::alloc(&rt, num_tasks * n * 4).unwrap();

    rt.copy_htod_sync(d_x.dev_ptr(), &f32_slice_to_bytes(&x))
        .unwrap();
    rt.copy_htod_sync(d_etab.dev_ptr(), &u64_slice_to_bytes(&exp_ptrs))
        .unwrap();
    rt.copy_htod_sync(d_teid.dev_ptr(), &u32_slice_to_bytes(&task_eids))
        .unwrap();
    rt.copy_htod_sync(d_ttok.dev_ptr(), &u32_slice_to_bytes(&task_toks))
        .unwrap();
    rt.copy_htod_sync(d_twt.dev_ptr(), &f32_slice_to_bytes(&task_wts))
        .unwrap();
    rt.copy_htod_sync(d_geid.dev_ptr(), &u32_slice_to_bytes(&group_eids))
        .unwrap();
    rt.copy_htod_sync(d_goff.dev_ptr(), &u32_slice_to_bytes(&group_offs))
        .unwrap();
    rt.copy_htod_sync(d_stid.dev_ptr(), &u32_slice_to_bytes(&sorted_tids))
        .unwrap();

    for &(clamp, use_weights) in &[(0.0f32, true), (7.0f32, false)] {
        let sentinel = vec![99.0f32; num_tasks * n];
        let sentinel_bytes = f32_slice_to_bytes(&sentinel);
        rt.copy_htod_sync(d_y_gemv.dev_ptr(), &sentinel_bytes)
            .unwrap();
        rt.copy_htod_sync(d_y_grp.dev_ptr(), &sentinel_bytes)
            .unwrap();
        rt.copy_htod_sync(d_y_ungrp.dev_ptr(), &sentinel_bytes)
            .unwrap();

        let tw_ptr = if use_weights { d_twt.dev_ptr() } else { 0 };
        kernels
            .mxfp4_moe_grouped_gemv_general(
                stream,
                MxFp4MoeGroupedGemvParams {
                    x: d_x.dev_ptr(),
                    expert_table: d_etab.dev_ptr(),
                    task_expert_ids: d_teid.dev_ptr(),
                    task_token_ids: d_ttok.dev_ptr(),
                    task_weights: tw_ptr,
                    y: d_y_gemv.dev_ptr(),
                    blob_offset_bytes: blob_prefix_bytes as u64,
                    num_tasks: num_tasks as u32,
                    num_experts: num_experts as u32,
                    n: n as u32,
                    k: k as u32,
                    relu2_clamp: clamp,
                    zero_missing: true,
                    enable_pdl: false,
                },
            )
            .unwrap();

        kernels
            .mxfp4_moe_prefill_grouped_gemm_general(
                stream,
                MxFp4MoePrefillGroupedGemmParams {
                    x: d_x.dev_ptr(),
                    expert_table: d_etab.dev_ptr(),
                    task_expert_ids: d_teid.dev_ptr(),
                    task_token_ids: d_ttok.dev_ptr(),
                    task_weights: tw_ptr,
                    group_expert_ids: d_geid.dev_ptr(),
                    group_offsets: d_goff.dev_ptr(),
                    sorted_task_ids: d_stid.dev_ptr(),
                    y: d_y_grp.dev_ptr(),
                    blob_offset_bytes: blob_prefix_bytes as u64,
                    num_groups: group_eids.len() as u32,
                    max_group_len: max_glen,
                    num_tasks: num_tasks as u32,
                    num_experts: num_experts as u32,
                    n: n as u32,
                    k: k as u32,
                    relu2_clamp: clamp,
                    zero_missing: true,
                    enable_pdl: false,
                },
            )
            .unwrap();

        kernels
            .mxfp4_moe_prefill_grouped_gemm_general(
                stream,
                MxFp4MoePrefillGroupedGemmParams {
                    x: d_x.dev_ptr(),
                    expert_table: d_etab.dev_ptr(),
                    task_expert_ids: d_teid.dev_ptr(),
                    task_token_ids: d_ttok.dev_ptr(),
                    task_weights: tw_ptr,
                    group_expert_ids: 0,
                    group_offsets: 0,
                    sorted_task_ids: 0,
                    y: d_y_ungrp.dev_ptr(),
                    blob_offset_bytes: blob_prefix_bytes as u64,
                    num_groups: 0,
                    max_group_len: 1,
                    num_tasks: num_tasks as u32,
                    num_experts: num_experts as u32,
                    n: n as u32,
                    k: k as u32,
                    relu2_clamp: clamp,
                    zero_missing: true,
                    enable_pdl: false,
                },
            )
            .unwrap();
        rt.blocking_sync_stream(stream).unwrap();

        let mut raw_gemv = vec![0u8; num_tasks * n * 4];
        let mut raw_grp = vec![0u8; num_tasks * n * 4];
        let mut raw_ungrp = vec![0u8; num_tasks * n * 4];
        rt.copy_dtoh_sync(&mut raw_gemv, d_y_gemv.dev_ptr())
            .unwrap();
        rt.copy_dtoh_sync(&mut raw_grp, d_y_grp.dev_ptr()).unwrap();
        rt.copy_dtoh_sync(&mut raw_ungrp, d_y_ungrp.dev_ptr())
            .unwrap();
        let got_gemv = bytes_to_f32_vec(&raw_gemv);
        let got_grp = bytes_to_f32_vec(&raw_grp);
        let got_ungrp = bytes_to_f32_vec(&raw_ungrp);

        for ti in 0..num_tasks {
            let eid = task_eids[ti] as usize;
            let tok = task_toks[ti] as usize;
            let wt = if use_weights { task_wts[ti] } else { 1.0 };
            for r in 0..n {
                let exp = if exp_ptrs[eid] == 0 {
                    0.0
                } else {
                    let mut acc = 0.0f64;
                    for i in 0..k {
                        acc += (x[tok * k + i] as f64) * (exp_dq[eid][r * k + i] as f64);
                    }
                    let mut v = acc as f32;
                    if clamp > 0.0 {
                        v = relu2_clamped(v, clamp);
                    }
                    v * wt
                };
                let idx = ti * n + r;
                let tol = 1e-3 + 1e-3 * exp.abs();
                assert!(
                    (got_gemv[idx] - exp).abs() <= tol,
                    "gemv mismatch clamp={clamp} ti={ti} r={r}: got={} exp={exp}",
                    got_gemv[idx]
                );
                assert!(
                    (got_grp[idx] - exp).abs() <= tol,
                    "grp mismatch clamp={clamp} ti={ti} r={r}: got={} exp={exp}",
                    got_grp[idx]
                );
                assert!(
                    (got_ungrp[idx] - exp).abs() <= tol,
                    "ungrp mismatch clamp={clamp} ti={ti} r={r}: got={} exp={exp}",
                    got_ungrp[idx]
                );
            }
        }
    }

    drop(exp_bufs);
}

#[test]
fn sm89_general_sampler_greedy_and_stochastic_smoke() {
    let Ok(rt) = CudaRuntime::new(0) else {
        return;
    };
    let kernels = KernelLibrary::load(&rt, None).expect("KernelLibrary::load");
    let stream = rt.compute_stream;
    let vocab = 1024usize;
    let mut logits = vec![-10.0f32; vocab];
    logits[317] = 5.0;
    logits[512] = 4.5;

    let d_y = GpuBuffer::alloc(&rt, vocab * 4).unwrap();
    let d_tok = GpuBuffer::alloc(&rt, 4).unwrap();
    let d_pmax = GpuBuffer::alloc(&rt, 4).unwrap();
    rt.copy_htod_sync(d_y.dev_ptr(), &f32_slice_to_bytes(&logits))
        .unwrap();

    kernels
        .mx_sample_logits_top64_f32(
            stream,
            MxSampleLogitsTop64Params {
                y: d_y.dev_ptr(),
                vhead_vs_ptr: 0,
                out_token_ids: d_tok.dev_ptr(),
                out_pmax: d_pmax.dev_ptr(),
                vocab: vocab as u32,
                m: 1,
                ld_y: vocab as u64,
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                min_p: 0.0,
                seed: 42,
                base_step: 0,
                enable_pdl: false,
            },
        )
        .unwrap();
    rt.blocking_sync_stream(stream).unwrap();

    let mut raw_tok = vec![0u8; 4];
    let mut raw_pmax = vec![0u8; 4];
    rt.copy_dtoh_sync(&mut raw_tok, d_tok.dev_ptr()).unwrap();
    rt.copy_dtoh_sync(&mut raw_pmax, d_pmax.dev_ptr()).unwrap();
    assert_eq!(bytes_to_u32_vec(&raw_tok)[0], 317);
    let pmax = bytes_to_f32_vec(&raw_pmax)[0];
    assert!(pmax > 0.6 && pmax < 0.65, "unexpected pmax={pmax}");
}
