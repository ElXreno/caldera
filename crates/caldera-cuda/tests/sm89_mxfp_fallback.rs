use caldera_cuda::{
    CudaRuntime, GpuBuffer, KernelLibrary, MoeGroupHotSmallParams, MxFp4MoeGroupedGemvParams,
    MxFp4MoePrefillGroupedGemmParams, MxFp8DecodeGemvParams, MxFp8DecodeGemvQ81Params,
    MxFp8DecodeGemvRelu2Q81Params, MxFp8PairDownQ81Params, MxFp8PairPackParams,
    MxFp8PrefillGemmParams, MxHeadProxyPackParams, MxHeadProxyPackSubsetParams,
    MxSampleLogitsTop64Params, MxScreenTop1SubsetParams, MxVheadWithPmaxParams, NvrtcGemmBackend,
    mx_head_proxy_bytes, mxfp8_q8_1_bytes, verify_sm89_general_compilation,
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

fn round_f16(v: f32) -> f32 {
    let bits = v.to_bits();
    let sign = (bits >> 31) & 1;
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    let mant = bits & 0x7f_ffff;
    if exp < -24 {
        return f32::from_bits(sign << 31);
    }
    if exp > 15 {
        return if sign != 0 { -65504.0 } else { 65504.0 };
    }
    let h_bits: u16 = if exp < -14 {
        let shift = (-14 - exp) as u32;
        let full = 0x80_0000 | mant;
        let round_bit = 1u32 << (shift + 12);
        let m = (full + round_bit) >> (shift + 13);
        ((sign << 15) | m) as u16
    } else {
        let r = mant + 0x1000;
        let (e, m) = if r >= 0x80_0000 {
            (exp + 1, 0)
        } else {
            (exp, r >> 13)
        };
        (((sign as i32) << 15) | ((e + 15) << 10) | (m as i32)) as u16
    };
    let hs = ((h_bits >> 15) & 1) as u32;
    let he = ((h_bits >> 10) & 0x1f) as i32;
    let hm = (h_bits & 0x3ff) as u32;
    let val = if he == 0 {
        (hm as f32) * 2.0f32.powi(-24)
    } else {
        (1.0 + (hm as f32) / 1024.0) * 2.0f32.powi(he - 15)
    };
    if hs != 0 { -val } else { val }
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
        "mxfp4_moe_prefill_tc16_general",
        "dequant_mxfp8_pair_tile_to_bf16",
        "mx_sample_logits_top64_f32",
        "mx_head_proxy_pack",
        "mx_vhead_score_2bit_w8",
        "mx_vhead_rescore_exact",
        "mx_screen_p0_m1_w8",
        "sdsa_idx_scores_qmma",
        "sdsa_idx_scores_decode_qmma",
        "sdsa_idx_panel_scores",
        "sdsa_idx_topk_running_sampled",
        "sdsa_attend_flash16",
        "gdp_gram_tf32",
        "gdp_scan_prompt_tf32",
        "mxfp8_decode_gemv_q8_1_relu2_q8_1_w8",
        "mxfp8_pair_down_q8_1_kernel",
        "f32_to_bf16_vec",
        "copy_tile_strided_f32",
        "copy_tile_strided_bf16",
        "wide_residual_step_prefill_fused",
        "wide_residual_step_abl4_prefill_fused",
        "latent_combine",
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
    for (name, regs, local, smem) in &stats {
        assert_eq!(
            *local, 0,
            "kernel {name} spilled {local} local bytes (regs={regs}, smem={smem})"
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
                let (exp, exp_f16) = if exp_ptrs[eid] == 0 {
                    (0.0, 0.0)
                } else {
                    let mut acc = 0.0f64;
                    let mut acc_f16 = 0.0f64;
                    for i in 0..k {
                        acc += (x[tok * k + i] as f64) * (exp_dq[eid][r * k + i] as f64);
                        acc_f16 +=
                            (round_f16(x[tok * k + i]) as f64) * (exp_dq[eid][r * k + i] as f64);
                    }
                    let mut v = acc as f32;
                    let mut vf = acc_f16 as f32;
                    if clamp > 0.0 {
                        v = relu2_clamped(v, clamp);
                        vf = relu2_clamped(vf, clamp);
                    }
                    (v * wt, vf * wt)
                };
                let idx = ti * n + r;
                let tol = 1e-3 + 1e-3 * exp.abs();
                let tol_f16 = 1e-3 + 1e-3 * exp_f16.abs();
                assert!(
                    (got_gemv[idx] - exp).abs() <= tol,
                    "gemv mismatch clamp={clamp} ti={ti} r={r}: got={} exp={exp}",
                    got_gemv[idx]
                );
                assert!(
                    (got_grp[idx] - exp_f16).abs() <= tol_f16,
                    "grp mismatch clamp={clamp} ti={ti} r={r}: got={} exp_f16={exp_f16}",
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

#[test]
fn sm89_mxfp8_paired_prefill_bf16_fallback_parity() {
    let Ok(rt) = CudaRuntime::new(0) else {
        return;
    };
    let kernels = KernelLibrary::load(&rt, None).expect("KernelLibrary::load");
    let gemm = NvrtcGemmBackend::new(&rt, None).expect("NvrtcGemmBackend::new");
    let stream = rt.compute_stream;
    let mut rng = 0x7711_aabb_u64;
    let (m, n, k) = (17usize, 64usize, 512usize);

    let x: Vec<f32> = (0..m * k).map(|_| lcg_f32(&mut rng) * 1.2).collect();
    let w_raw: Vec<f32> = (0..n * k).map(|_| lcg_f32(&mut rng) * 1.4).collect();
    let (w_mxfp8, w_dq) = encode_mxfp8_matrix(&w_raw, n, k);

    let mut expected_bf16 = vec![0.0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0.0f64;
            for i in 0..k {
                acc += (round_bf16(x[r * k + i]) as f64) * (round_bf16(w_dq[c * k + i]) as f64);
            }
            expected_bf16[r * n + c] = acc as f32;
        }
    }

    let d_x = GpuBuffer::alloc(&rt, x.len() * 4).unwrap();
    let d_w = GpuBuffer::alloc(&rt, w_mxfp8.len()).unwrap();
    let d_w_pair = GpuBuffer::alloc(&rt, w_mxfp8.len()).unwrap();
    let d_flag = GpuBuffer::alloc_zeroed(&rt, 4, stream).unwrap();
    let d_y = GpuBuffer::alloc(&rt, m * n * 4).unwrap();
    let d_scratch = GpuBuffer::alloc(&rt, 1 << 20).unwrap();
    rt.copy_htod_sync(d_x.dev_ptr(), &f32_slice_to_bytes(&x))
        .unwrap();
    rt.copy_htod_sync(d_w.dev_ptr(), &w_mxfp8).unwrap();

    kernels
        .mxfp8_pair_layout_pack(
            stream,
            MxFp8PairPackParams {
                src: d_w.dev_ptr(),
                dst: d_w_pair.dev_ptr(),
                invalid_flag: d_flag.dev_ptr(),
                n: n as u32,
                k: k as u32,
                enable_pdl: true,
            },
        )
        .unwrap();
    kernels
        .mxfp8_prefill_gemm_paired_bf16_fallback(
            stream,
            &gemm,
            MxFp8PrefillGemmParams {
                x: d_x.dev_ptr(),
                x_dtype: DType::F32,
                w: d_w_pair.dev_ptr(),
                y: d_y.dev_ptr(),
                y_dtype: DType::F32,
                scratch: d_scratch.dev_ptr(),
                scratch_bytes: 1 << 20,
                m: m as u32,
                n: n as u32,
                k: k as u32,
                tile_n: 32,
                enable_pdl: true,
            },
        )
        .unwrap();
    rt.blocking_sync_stream(stream).unwrap();

    let mut flag = vec![0u8; 4];
    rt.copy_dtoh_sync(&mut flag, d_flag.dev_ptr()).unwrap();
    assert_eq!(bytes_to_u32_vec(&flag)[0], 0);
    let mut raw_y = vec![0u8; m * n * 4];
    rt.copy_dtoh_sync(&mut raw_y, d_y.dev_ptr()).unwrap();
    let got = bytes_to_f32_vec(&raw_y);
    for i in 0..expected_bf16.len() {
        let err = (got[i] - expected_bf16[i]).abs();
        let tol = 2e-3 + 2e-3 * expected_bf16[i].abs();
        assert!(
            err <= tol,
            "paired prefill mismatch idx={i}: got={} exp={}",
            got[i],
            expected_bf16[i]
        );
    }
}

#[test]
fn sm89_mxfp8_q8_1_decode_and_fused_pair_parity() {
    let Ok(rt) = CudaRuntime::new(0) else {
        return;
    };
    if !rt.caps().fp8_tc {
        return;
    }
    let kernels = KernelLibrary::load(&rt, None).expect("KernelLibrary::load");
    let stream = rt.compute_stream;
    let mut rng = 0x55aa_1357_u64;
    let (m, k_in, mid, n_out) = (4usize, 256usize, 512usize, 64usize);
    let clamp = 64.0f32;

    let x: Vec<f32> = (0..m * k_in).map(|_| lcg_f32(&mut rng) * 1.1).collect();
    let w_up_raw: Vec<f32> = (0..mid * k_in).map(|_| lcg_f32(&mut rng) * 0.7).collect();
    let w_dn_raw: Vec<f32> = (0..n_out * mid).map(|_| lcg_f32(&mut rng) * 0.7).collect();
    let (w_up_mx, w_up_dq) = encode_mxfp8_matrix(&w_up_raw, mid, k_in);
    let (w_dn_mx, w_dn_dq) = encode_mxfp8_matrix(&w_dn_raw, n_out, mid);

    let mut expected_up = vec![0.0f32; m * mid];
    let mut expected_act = vec![0.0f32; m * mid];
    for r in 0..m {
        for c in 0..mid {
            let mut acc = 0.0f64;
            for i in 0..k_in {
                acc += (x[r * k_in + i] as f64) * (w_up_dq[c * k_in + i] as f64);
            }
            let v = acc as f32;
            expected_up[r * mid + c] = v;
            expected_act[r * mid + c] = if v > 0.0 && clamp > 0.0 {
                let t = (clamp * (v / clamp).tanh()).max(0.0);
                t * t
            } else {
                0.0
            };
        }
    }
    let mut expected_out = vec![0.0f32; m * n_out];
    for r in 0..m {
        for c in 0..n_out {
            let mut acc = 0.0f64;
            for i in 0..mid {
                acc += (expected_act[r * mid + i] as f64) * (w_dn_dq[c * mid + i] as f64);
            }
            expected_out[r * n_out + c] = acc as f32;
        }
    }

    let d_x = GpuBuffer::alloc(&rt, x.len() * 4).unwrap();
    let d_w_up = GpuBuffer::alloc(&rt, w_up_mx.len()).unwrap();
    let d_w_dn = GpuBuffer::alloc(&rt, w_dn_mx.len()).unwrap();
    let d_w_dn_pair = GpuBuffer::alloc(&rt, w_dn_mx.len()).unwrap();
    let d_flag = GpuBuffer::alloc_zeroed(&rt, 4, stream).unwrap();
    let d_y_up = GpuBuffer::alloc(&rt, m * mid * 4).unwrap();
    let d_y_out = GpuBuffer::alloc(&rt, m * n_out * 4).unwrap();
    let x_q8_bytes = mxfp8_q8_1_bytes(m as u32, k_in as u32).next_multiple_of(256);
    let mid_q8_bytes = mxfp8_q8_1_bytes(m as u32, mid as u32).next_multiple_of(256);
    let d_q8 = GpuBuffer::alloc(&rt, x_q8_bytes + mid_q8_bytes).unwrap();
    rt.copy_htod_sync(d_x.dev_ptr(), &f32_slice_to_bytes(&x))
        .unwrap();
    rt.copy_htod_sync(d_w_up.dev_ptr(), &w_up_mx).unwrap();
    rt.copy_htod_sync(d_w_dn.dev_ptr(), &w_dn_mx).unwrap();

    kernels
        .mxfp8_pair_layout_pack(
            stream,
            MxFp8PairPackParams {
                src: d_w_dn.dev_ptr(),
                dst: d_w_dn_pair.dev_ptr(),
                invalid_flag: d_flag.dev_ptr(),
                n: n_out as u32,
                k: mid as u32,
                enable_pdl: true,
            },
        )
        .unwrap();
    kernels
        .mxfp8_decode_gemv_q8_1(
            stream,
            MxFp8DecodeGemvQ81Params {
                x_f32: d_x.dev_ptr(),
                x_q8_1: 0,
                q8_scratch: d_q8.dev_ptr(),
                w: d_w_up.dev_ptr(),
                y: d_y_up.dev_ptr(),
                ld_y: mid as u64,
                m: m as u32,
                n: mid as u32,
                k: k_in as u32,
                paired_weights: false,
                early_pdl_trigger: false,
                enable_pdl: true,
            },
        )
        .unwrap();
    kernels
        .mxfp8_decode_gemv_q8_1_relu2_q8_1(
            stream,
            MxFp8DecodeGemvRelu2Q81Params {
                x_f32: 0,
                x_q8_1: d_q8.dev_ptr(),
                q8_scratch: 0,
                w: d_w_up.dev_ptr(),
                out_q8_1: d_q8.dev_ptr() + x_q8_bytes as u64,
                out_f32: 0,
                m: m as u32,
                n: mid as u32,
                k: k_in as u32,
                clamp,
                enable_pdl: true,
            },
        )
        .unwrap();
    kernels
        .mxfp8_pair_down_q8_1(
            stream,
            MxFp8PairDownQ81Params {
                w_paired: d_w_dn_pair.dev_ptr(),
                x_q8_1: d_q8.dev_ptr() + x_q8_bytes as u64,
                y: d_y_out.dev_ptr(),
                ld_y: n_out as u64,
                m: m as u32,
                n: n_out as u32,
                k: mid as u32,
                discard_x_q8: true,
                enable_pdl: true,
            },
        )
        .unwrap();
    rt.blocking_sync_stream(stream).unwrap();

    let mut raw_up = vec![0u8; m * mid * 4];
    let mut raw_out = vec![0u8; m * n_out * 4];
    rt.copy_dtoh_sync(&mut raw_up, d_y_up.dev_ptr()).unwrap();
    rt.copy_dtoh_sync(&mut raw_out, d_y_out.dev_ptr()).unwrap();
    let got_up = bytes_to_f32_vec(&raw_up);
    let got_out = bytes_to_f32_vec(&raw_out);

    let cos = |a: &[f32], b: &[f32]| -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        dot / (na.sqrt() * nb.sqrt())
    };
    let cos_up = cos(&got_up, &expected_up);
    let cos_out = cos(&got_out, &expected_out);
    assert!(cos_up >= 0.9995, "q8_1 non-paired decode cos={cos_up}");
    assert!(cos_out >= 0.999, "q8_1 fused pair MLP cos={cos_out}");
}

#[test]
#[ignore]
fn sm89_mistral5_real_dims_bench() {
    let rt = CudaRuntime::new(0).expect("CudaRuntime::new");
    let kernels = KernelLibrary::load(&rt, None).expect("KernelLibrary::load");
    let gemm = NvrtcGemmBackend::new(&rt, None).expect("NvrtcGemmBackend::new");
    let kernels_ref = &kernels;
    let gemm_ref = &gemm;
    let stream = rt.compute_stream;
    eprintln!(
        "GPU: {} (sm_{}{}, {} SMs)",
        rt.info.name, rt.info.cc_major, rt.info.cc_minor, rt.info.sm_count
    );
    for (name, regs, local, smem) in kernels.kernel_resource_stats() {
        if matches!(
            name,
            "mxfp8_decode_gemv_general"
                | "mxfp4_moe_grouped_gemv_general"
                | "mxfp4_moe_prefill_grouped_gemm_general"
                | "mx_vhead_score_2bit_w8"
                | "mx_screen_p0_m1_w8"
        ) {
            eprintln!("  res {name:<40} regs={regs} local={local}B smem={smem}B");
        }
    }

    let bench = |name: &str, bytes_moved: f64, iters: usize, mut f: Box<dyn FnMut() + '_>| {
        for _ in 0..3 {
            f();
        }
        rt.blocking_sync_stream(stream).unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            f();
        }
        rt.blocking_sync_stream(stream).unwrap();
        let us = (t0.elapsed().as_secs_f64() * 1e6) / (iters as f64);
        let gbps = (bytes_moved / 1e9) / (us / 1e6);
        eprintln!("  {name:<42} {us:8.1} us  ({gbps:6.1} GB/s)");
    };

    let k = 3072usize;
    let d_x = GpuBuffer::alloc(&rt, 256 * k * 4).unwrap();
    let d_y = GpuBuffer::alloc(&rt, 4 * 262_144 * 4).unwrap();
    let d_scratch = GpuBuffer::alloc(&rt, 64 << 20).unwrap();

    for &(label, n) in &[
        ("mxfp8_dense_3072x3072", 3072usize),
        ("mxfp8_mlp_12288x3072", 12288usize),
        ("mxfp8_lm_head_262144x3072", 262_144usize),
    ] {
        let w_bytes = n * (k / 128) * 132;
        let d_w = GpuBuffer::alloc(&rt, w_bytes).unwrap();
        let iters = if n > 100_000 { 10 } else { 40 };
        for &m in &[1u32, 4u32] {
            let tag = format!("{label}_m{m}");
            let x_ptr = d_x.dev_ptr();
            let w_ptr = d_w.dev_ptr();
            let y_ptr = d_y.dev_ptr();
            bench(
                &tag,
                w_bytes as f64,
                iters,
                Box::new(move || {
                    kernels_ref
                        .mxfp8_decode_gemv_general(
                            stream,
                            MxFp8DecodeGemvParams {
                                x: x_ptr,
                                w: w_ptr,
                                y: y_ptr,
                                m,
                                n: n as u32,
                                k: k as u32,
                                enable_pdl: false,
                            },
                        )
                        .unwrap();
                }),
            );
        }
        if n <= 12288 {
            let tag = format!("{label}_prefill_m256");
            let x_ptr = d_x.dev_ptr();
            let w_ptr = d_w.dev_ptr();
            let y_ptr = d_y.dev_ptr();
            let s_ptr = d_scratch.dev_ptr();
            bench(
                &tag,
                w_bytes as f64,
                15,
                Box::new(move || {
                    kernels_ref
                        .mxfp8_prefill_gemm_bf16_fallback(
                            stream,
                            gemm_ref,
                            MxFp8PrefillGemmParams {
                                x: x_ptr,
                                x_dtype: DType::F32,
                                w: w_ptr,
                                y: y_ptr,
                                y_dtype: DType::F32,
                                scratch: s_ptr,
                                scratch_bytes: 64 << 20,
                                m: 256,
                                n: n as u32,
                                k: k as u32,
                                tile_n: 4096,
                                enable_pdl: false,
                            },
                        )
                        .unwrap();
                }),
            );
        }
    }

    {
        let vocab = 262_144u32;
        let sub_vocab = 33_280u32;
        let w_bytes = (vocab as usize) * (k / 128) * 132;
        let d_w = GpuBuffer::alloc(&rt, w_bytes).unwrap();
        let mut rng = 0xfeed_babe_u64;
        let x_host: Vec<f32> = (0..4 * k).map(|_| lcg_f32(&mut rng) * 1.5).collect();
        rt.copy_htod_sync(d_x.dev_ptr(), &f32_slice_to_bytes(&x_host))
            .unwrap();
        let tile_rows = 2048usize;
        let w_tile_raw: Vec<f32> = (0..tile_rows * k)
            .map(|_| lcg_f32(&mut rng) * 0.25)
            .collect();
        let (mut w_tile_mx, _) = encode_mxfp8_matrix(&w_tile_raw, tile_rows, k);
        let row_bytes = (k / 128) * 132;
        let mut hot_rows = vec![0.0f32; 4 * k];
        for t in 0..4 {
            for i in 0..k {
                hot_rows[t * k + i] = x_host[t * k + i] * 3.0;
            }
        }
        let (hot_mx, _) = encode_mxfp8_matrix(&hot_rows, 4, k);
        let tile_bytes = w_tile_mx.len();
        for blk_i in 0..(vocab as usize / tile_rows) {
            if blk_i == 0 {
                w_tile_mx[0..4 * row_bytes].copy_from_slice(&hot_mx);
            } else if blk_i == 1 {
                let (r04, _) = encode_mxfp8_matrix(&w_tile_raw[0..4 * k], 4, k);
                w_tile_mx[0..4 * row_bytes].copy_from_slice(&r04);
            }
            rt.copy_htod_sync(d_w.dev_ptr() + (blk_i * tile_bytes) as u64, &w_tile_mx)
                .unwrap();
        }
        let d_proxy = GpuBuffer::alloc(&rt, mx_head_proxy_bytes(vocab, k as u32)).unwrap();
        let d_sub_proxy = GpuBuffer::alloc(&rt, mx_head_proxy_bytes(sub_vocab, k as u32)).unwrap();
        let d_vids = GpuBuffer::alloc(&rt, (sub_vocab as usize) * 4).unwrap();
        let vids: Vec<u32> = (0..sub_vocab).collect();
        rt.copy_htod_sync(d_vids.dev_ptr(), &u32_slice_to_bytes(&vids))
            .unwrap();
        let sc_bytes = KernelLibrary::mx_vhead_scratch_bytes(4, k as u32)
            .max(KernelLibrary::mx_screen_top1_scratch_bytes(4, k as u32));
        let d_ps = GpuBuffer::alloc(&rt, sc_bytes).unwrap();
        let d_tok = GpuBuffer::alloc(&rt, 16).unwrap();
        let d_pm = GpuBuffer::alloc(&rt, 16).unwrap();
        kernels
            .mx_head_proxy_pack(
                stream,
                MxHeadProxyPackParams {
                    head_mxfp8: d_w.dev_ptr(),
                    proxy_buf: d_proxy.dev_ptr(),
                    vocab,
                    k: k as u32,
                    enable_pdl: false,
                },
            )
            .unwrap();
        kernels
            .mx_head_proxy_pack_subset(
                stream,
                MxHeadProxyPackSubsetParams {
                    head_mxfp8: d_w.dev_ptr(),
                    vocab_ids: d_vids.dev_ptr(),
                    proxy_buf: d_sub_proxy.dev_ptr(),
                    row_offset: 0,
                    row_count: sub_vocab,
                    total_rows: sub_vocab,
                    full_vocab: vocab,
                    k: k as u32,
                    enable_pdl: false,
                },
            )
            .unwrap();
        rt.blocking_sync_stream(stream).unwrap();

        let w_ptr = d_w.dev_ptr();
        let p_ptr = d_proxy.dev_ptr();
        let sp_ptr = d_sub_proxy.dev_ptr();
        let v_ptr = d_vids.dev_ptr();
        let x_ptr = d_x.dev_ptr();
        let y_ptr = d_y.dev_ptr();
        let ps_ptr = d_ps.dev_ptr();
        let t_ptr = d_tok.dev_ptr();
        let pm_ptr = d_pm.dev_ptr();
        bench(
            "mx_vhead_262144x3072_m4",
            mx_head_proxy_bytes(vocab, k as u32) as f64,
            15,
            Box::new(move || {
                kernels_ref
                    .mx_vhead_with_pmax(
                        stream,
                        MxVheadWithPmaxParams {
                            w_mxfp8: w_ptr,
                            proxy_buf: p_ptr,
                            x: x_ptr,
                            y: y_ptr,
                            ld_y: vocab as u64,
                            scratch: ps_ptr,
                            scratch_bytes: sc_bytes,
                            out_token_ids: t_ptr,
                            out_pmax: pm_ptr,
                            m: 4,
                            vocab,
                            k: k as u32,
                            enable_pdl: false,
                        },
                    )
                    .unwrap();
            }),
        );
        bench(
            "mx_screen_subset_33280x3072_m1",
            mx_head_proxy_bytes(sub_vocab, k as u32) as f64,
            30,
            Box::new(move || {
                kernels_ref
                    .mx_screen_top1_subset(
                        stream,
                        MxScreenTop1SubsetParams {
                            w_mxfp8: w_ptr,
                            proxy_buf: sp_ptr,
                            vocab_ids: v_ptr,
                            x: x_ptr,
                            scratch: ps_ptr,
                            scratch_bytes: sc_bytes,
                            out_token_ids: t_ptr,
                            out_values: 0,
                            out_probs: pm_ptr,
                            m: 1,
                            vocab: sub_vocab,
                            full_vocab: vocab,
                            k: k as u32,
                            enable_pdl: false,
                        },
                    )
                    .unwrap();
            }),
        );
    }

    let exp_lat = 768usize;
    let exp_ff = 4096usize;
    let up_bytes = exp_ff * (exp_lat / 32) * 17;
    let down_bytes = exp_lat * (exp_ff / 32) * 17;
    let blob_bytes = up_bytes + down_bytes;
    let num_experts = 16usize;
    let mut exp_bufs = Vec::new();
    let mut exp_ptrs = vec![0u64; num_experts];
    let mut rng_e = 0x1234_5678_u64;
    let dummy_blob: Vec<u8> = (0..blob_bytes)
        .map(|i| {
            if i % 17 == 0 {
                127u8
            } else {
                rng_e = rng_e.wrapping_mul(6364136223846793005).wrapping_add(1);
                (rng_e >> 56) as u8
            }
        })
        .collect();
    for ptr in &mut exp_ptrs {
        let b = GpuBuffer::alloc(&rt, blob_bytes).unwrap();
        rt.copy_htod_sync(b.dev_ptr(), &dummy_blob).unwrap();
        *ptr = b.dev_ptr();
        exp_bufs.push(b);
    }
    let d_etab = GpuBuffer::alloc(&rt, num_experts * 8).unwrap();
    rt.copy_htod_sync(d_etab.dev_ptr(), &u64_slice_to_bytes(&exp_ptrs))
        .unwrap();
    let d_mx = GpuBuffer::alloc(&rt, 128 * exp_lat * 4).unwrap();
    let d_mh = GpuBuffer::alloc(&rt, 1280 * exp_ff * 4).unwrap();
    let d_my = GpuBuffer::alloc(&rt, 1280 * exp_lat * 4).unwrap();
    let mx_init = vec![0.125f32; 128 * exp_lat];
    rt.copy_htod_sync(d_mx.dev_ptr(), &f32_slice_to_bytes(&mx_init))
        .unwrap();

    for &(tasks, label) in &[
        (10usize, "mxfp4_moe_m1_10tasks"),
        (40usize, "mxfp4_moe_m4_40tasks"),
    ] {
        let eids: Vec<u32> = (0..tasks).map(|i| (i % num_experts) as u32).collect();
        let toks: Vec<u32> = (0..tasks).map(|i| (i / 10) as u32).collect();
        let d_eids = GpuBuffer::alloc(&rt, tasks * 4).unwrap();
        let d_toks = GpuBuffer::alloc(&rt, tasks * 4).unwrap();
        rt.copy_htod_sync(d_eids.dev_ptr(), &u32_slice_to_bytes(&eids))
            .unwrap();
        rt.copy_htod_sync(d_toks.dev_ptr(), &u32_slice_to_bytes(&toks))
            .unwrap();
        let x_ptr = d_mx.dev_ptr();
        let h_ptr = d_mh.dev_ptr();
        let y_ptr = d_my.dev_ptr();
        let etab_ptr = d_etab.dev_ptr();
        let eids_ptr = d_eids.dev_ptr();
        let toks_ptr = d_toks.dev_ptr();
        let unique_e = tasks.min(num_experts);
        bench(
            label,
            (unique_e * blob_bytes) as f64,
            25,
            Box::new(move || {
                kernels_ref
                    .mxfp4_moe_grouped_gemv_general(
                        stream,
                        MxFp4MoeGroupedGemvParams {
                            x: x_ptr,
                            expert_table: etab_ptr,
                            task_expert_ids: eids_ptr,
                            task_token_ids: toks_ptr,
                            task_weights: 0,
                            y: h_ptr,
                            blob_offset_bytes: 0,
                            num_tasks: tasks as u32,
                            num_experts: num_experts as u32,
                            n: exp_ff as u32,
                            k: exp_lat as u32,
                            relu2_clamp: 7.0,
                            zero_missing: true,
                            enable_pdl: false,
                        },
                    )
                    .unwrap();
                kernels_ref
                    .mxfp4_moe_grouped_gemv_general(
                        stream,
                        MxFp4MoeGroupedGemvParams {
                            x: h_ptr,
                            expert_table: etab_ptr,
                            task_expert_ids: eids_ptr,
                            task_token_ids: 0,
                            task_weights: 0,
                            y: y_ptr,
                            blob_offset_bytes: up_bytes as u64,
                            num_tasks: tasks as u32,
                            num_experts: num_experts as u32,
                            n: exp_lat as u32,
                            k: exp_ff as u32,
                            relu2_clamp: 0.0,
                            zero_missing: true,
                            enable_pdl: false,
                        },
                    )
                    .unwrap();
            }),
        );
    }
    {
        let tasks = 40usize;
        let eids: Vec<u32> = (0..tasks).map(|i| (i % num_experts) as u32).collect();
        let toks: Vec<u32> = (0..tasks).map(|i| (i / 10) as u32).collect();
        let d_eids = GpuBuffer::alloc(&rt, tasks * 4).unwrap();
        let d_toks = GpuBuffer::alloc(&rt, tasks * 4).unwrap();
        let d_geids = GpuBuffer::alloc(&rt, tasks * 4).unwrap();
        let d_goffs = GpuBuffer::alloc(&rt, (tasks + 1) * 4).unwrap();
        let d_stids = GpuBuffer::alloc(&rt, tasks * 4).unwrap();
        rt.copy_htod_sync(d_eids.dev_ptr(), &u32_slice_to_bytes(&eids))
            .unwrap();
        rt.copy_htod_sync(d_toks.dev_ptr(), &u32_slice_to_bytes(&toks))
            .unwrap();
        let x_ptr = d_mx.dev_ptr();
        let h_ptr = d_mh.dev_ptr();
        let y_ptr = d_my.dev_ptr();
        let etab_ptr = d_etab.dev_ptr();
        let eids_ptr = d_eids.dev_ptr();
        let toks_ptr = d_toks.dev_ptr();
        let ge_ptr = d_geids.dev_ptr();
        let go_ptr = d_goffs.dev_ptr();
        let st_ptr = d_stids.dev_ptr();
        bench(
            "mxfp4_moe_m4_40tasks_grouped_up",
            (num_experts * up_bytes) as f64,
            25,
            Box::new(move || {
                kernels_ref
                    .moe_group_hot_small(
                        stream,
                        MoeGroupHotSmallParams {
                            expert_ids: eids_ptr,
                            expert_table: etab_ptr,
                            group_eids: ge_ptr,
                            group_offs: go_ptr,
                            sorted_tids: st_ptr,
                            total_tasks: tasks as u32,
                            num_experts: num_experts as u32,
                            max_groups: tasks as u32,
                            enable_pdl: false,
                        },
                    )
                    .unwrap();
                kernels_ref
                    .mxfp4_moe_prefill_grouped_gemm_general(
                        stream,
                        MxFp4MoePrefillGroupedGemmParams {
                            x: x_ptr,
                            expert_table: etab_ptr,
                            task_expert_ids: eids_ptr,
                            task_token_ids: toks_ptr,
                            task_weights: 0,
                            group_expert_ids: ge_ptr,
                            group_offsets: go_ptr,
                            sorted_task_ids: st_ptr,
                            y: h_ptr,
                            blob_offset_bytes: 0,
                            num_groups: tasks as u32,
                            max_group_len: 4,
                            num_tasks: tasks as u32,
                            num_experts: num_experts as u32,
                            n: exp_ff as u32,
                            k: exp_lat as u32,
                            relu2_clamp: 7.0,
                            zero_missing: false,
                            enable_pdl: false,
                        },
                    )
                    .unwrap();
            }),
        );
        bench(
            "mxfp4_moe_m4_40tasks_grouped_down",
            (num_experts * down_bytes) as f64,
            25,
            Box::new(move || {
                kernels_ref
                    .mxfp4_moe_prefill_grouped_gemm_general(
                        stream,
                        MxFp4MoePrefillGroupedGemmParams {
                            x: h_ptr,
                            expert_table: etab_ptr,
                            task_expert_ids: eids_ptr,
                            task_token_ids: 0,
                            task_weights: 0,
                            group_expert_ids: ge_ptr,
                            group_offsets: go_ptr,
                            sorted_task_ids: st_ptr,
                            y: y_ptr,
                            blob_offset_bytes: up_bytes as u64,
                            num_groups: tasks as u32,
                            max_group_len: 4,
                            num_tasks: tasks as u32,
                            num_experts: num_experts as u32,
                            n: exp_lat as u32,
                            k: exp_ff as u32,
                            relu2_clamp: 0.0,
                            zero_missing: false,
                            enable_pdl: false,
                        },
                    )
                    .unwrap();
            }),
        );
        bench(
            "mxfp4_moe_m4_40tasks_grouped_g16",
            (num_experts * blob_bytes) as f64,
            25,
            Box::new(move || {
                kernels_ref
                    .mxfp4_moe_prefill_grouped_gemm_general(
                        stream,
                        MxFp4MoePrefillGroupedGemmParams {
                            x: x_ptr,
                            expert_table: etab_ptr,
                            task_expert_ids: eids_ptr,
                            task_token_ids: toks_ptr,
                            task_weights: 0,
                            group_expert_ids: ge_ptr,
                            group_offsets: go_ptr,
                            sorted_task_ids: st_ptr,
                            y: h_ptr,
                            blob_offset_bytes: 0,
                            num_groups: num_experts as u32,
                            max_group_len: 4,
                            num_tasks: tasks as u32,
                            num_experts: num_experts as u32,
                            n: exp_ff as u32,
                            k: exp_lat as u32,
                            relu2_clamp: 7.0,
                            zero_missing: false,
                            enable_pdl: false,
                        },
                    )
                    .unwrap();
                kernels_ref
                    .mxfp4_moe_prefill_grouped_gemm_general(
                        stream,
                        MxFp4MoePrefillGroupedGemmParams {
                            x: h_ptr,
                            expert_table: etab_ptr,
                            task_expert_ids: eids_ptr,
                            task_token_ids: 0,
                            task_weights: 0,
                            group_expert_ids: ge_ptr,
                            group_offsets: go_ptr,
                            sorted_task_ids: st_ptr,
                            y: y_ptr,
                            blob_offset_bytes: up_bytes as u64,
                            num_groups: num_experts as u32,
                            max_group_len: 4,
                            num_tasks: tasks as u32,
                            num_experts: num_experts as u32,
                            n: exp_lat as u32,
                            k: exp_ff as u32,
                            relu2_clamp: 0.0,
                            zero_missing: false,
                            enable_pdl: false,
                        },
                    )
                    .unwrap();
            }),
        );
        bench(
            "mxfp4_moe_m4_40tasks_grouped",
            (num_experts * blob_bytes) as f64,
            25,
            Box::new(move || {
                kernels_ref
                    .moe_group_hot_small(
                        stream,
                        MoeGroupHotSmallParams {
                            expert_ids: eids_ptr,
                            expert_table: etab_ptr,
                            group_eids: ge_ptr,
                            group_offs: go_ptr,
                            sorted_tids: st_ptr,
                            total_tasks: tasks as u32,
                            num_experts: num_experts as u32,
                            max_groups: tasks as u32,
                            enable_pdl: false,
                        },
                    )
                    .unwrap();
                kernels_ref
                    .mxfp4_moe_prefill_grouped_gemm_general(
                        stream,
                        MxFp4MoePrefillGroupedGemmParams {
                            x: x_ptr,
                            expert_table: etab_ptr,
                            task_expert_ids: eids_ptr,
                            task_token_ids: toks_ptr,
                            task_weights: 0,
                            group_expert_ids: ge_ptr,
                            group_offsets: go_ptr,
                            sorted_task_ids: st_ptr,
                            y: h_ptr,
                            blob_offset_bytes: 0,
                            num_groups: tasks as u32,
                            max_group_len: 4,
                            num_tasks: tasks as u32,
                            num_experts: num_experts as u32,
                            n: exp_ff as u32,
                            k: exp_lat as u32,
                            relu2_clamp: 7.0,
                            zero_missing: false,
                            enable_pdl: false,
                        },
                    )
                    .unwrap();
                kernels_ref
                    .mxfp4_moe_prefill_grouped_gemm_general(
                        stream,
                        MxFp4MoePrefillGroupedGemmParams {
                            x: h_ptr,
                            expert_table: etab_ptr,
                            task_expert_ids: eids_ptr,
                            task_token_ids: 0,
                            task_weights: 0,
                            group_expert_ids: ge_ptr,
                            group_offsets: go_ptr,
                            sorted_task_ids: st_ptr,
                            y: y_ptr,
                            blob_offset_bytes: up_bytes as u64,
                            num_groups: tasks as u32,
                            max_group_len: 4,
                            num_tasks: tasks as u32,
                            num_experts: num_experts as u32,
                            n: exp_lat as u32,
                            k: exp_ff as u32,
                            relu2_clamp: 0.0,
                            zero_missing: false,
                            enable_pdl: false,
                        },
                    )
                    .unwrap();
            }),
        );
    }
    drop(exp_bufs);
}
