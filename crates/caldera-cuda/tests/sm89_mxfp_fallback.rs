use caldera_cuda::{
    CudaRuntime, GdpGateNormParams, GemmExOp, GpuBuffer, KernelLibrary, MoeGroupHotSmallParams,
    MxFp4MoeGroupedGemvParams, MxFp4MoePrefillGroupedGemmParams, MxFp4MoeW4A8Params,
    MxFp4W4A8PlanBlocksParams, MxFp8DecodeGemvParams, MxFp8DecodeGemvQ81Params,
    MxFp8DecodeGemvRelu2Q81Params, MxFp8DensePlanesParams, MxFp8DenseRelu2Params,
    MxFp8PairDownQ81Params, MxFp8PairPackParams, MxFp8PrefillGemmParams, MxFp8QuantizePlanesParams,
    MxHeadProxyPackParams, MxHeadProxyPackSubsetParams, MxSampleLogitsTop64Params,
    MxScreenTop1SubsetParams, MxVheadWithPmaxParams, NvrtcGemmBackend,
    compile_arch_verification_cubins, mx_head_proxy_bytes, mxfp8_planes_bytes,
    mxfp8_planes_scale_offset, mxfp8_q8_1_bytes, verify_sm89_general_compilation,
};
use caldera_hal::DType;
use std::fs;
use std::process::Command;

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

fn assert_cubin_zero_local_cuobjdump(cubin: &[u8], tag: &str, check_stack: bool) -> usize {
    assert!(
        cubin.len() > 4 && &cubin[..4] == b"\x7fELF",
        "{tag} not ELF"
    );
    let path =
        std::env::temp_dir().join(format!("caldera_verify_{tag}_{}.cubin", std::process::id()));
    fs::write(&path, cubin).unwrap();
    let out = Command::new("cuobjdump")
        .arg("--dump-resource-usage")
        .arg(&path)
        .output()
        .expect("cuobjdump must be available in nix develop");
    let _ = fs::remove_file(&path);
    assert!(
        out.status.success(),
        "cuobjdump failed for {tag}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut kernels = 0usize;
    for line in stdout.lines() {
        for key in ["LOCAL:", "STACK:"] {
            if key == "STACK:" && !check_stack {
                continue;
            }
            if let Some(pos) = line.find(key) {
                let tail = line[pos + key.len()..].trim_start();
                let digits: String = tail.chars().take_while(|c| c.is_ascii_digit()).collect();
                let bytes: usize = digits.parse().unwrap_or(usize::MAX);
                assert_eq!(
                    bytes, 0,
                    "{tag} spilled {key} memory in cuobjdump line: {line}"
                );
                if key == "LOCAL:" {
                    kernels += 1;
                }
            }
        }
    }
    assert!(
        kernels > 0,
        "{tag} had 0 LOCAL lines in cuobjdump: {stdout}"
    );
    kernels
}

fn cos_and_max_err(exp: &[f32], got: &[f32]) -> (f64, f32) {
    assert_eq!(exp.len(), got.len());
    let mut dot = 0.0f64;
    let mut ne = 0.0f64;
    let mut ng = 0.0f64;
    let mut max_err = 0.0f32;
    for (&e, &g) in exp.iter().zip(got.iter()) {
        assert!(e.is_finite() && g.is_finite(), "non-finite {e} vs {g}");
        dot += (e as f64) * (g as f64);
        ne += (e as f64) * (e as f64);
        ng += (g as f64) * (g as f64);
        let d = (e - g).abs();
        if d > max_err {
            max_err = d;
        }
    }
    let denom = (ne * ng).sqrt();
    let cos = if denom > 0.0 { dot / denom } else { 1.0 };
    (cos, max_err)
}

fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7fff + lsb) >> 16) as u16
}

fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

fn u16_slice_to_bytes(s: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len() * 2);
    for &v in s {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn bytes_to_u16_vec(b: &[u8]) -> Vec<u16> {
    b.as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect()
}

#[test]
fn all_four_arches_cubins_have_zero_local_spills() {
    for arch in ["sm_120f", "sm_120a", "sm_89", "sm_86"] {
        let cubins = compile_arch_verification_cubins(arch)
            .unwrap_or_else(|e| panic!("compile_arch_verification_cubins({arch}) failed: {e}"));
        let mut total_kernels = 0usize;
        for (name, image) in &cubins {
            let tag = format!("{arch}_{name}");
            let check_stack = name.starts_with("sm120_prefill") || name.starts_with("nvrtc_gemm");
            let count = assert_cubin_zero_local_cuobjdump(image, &tag, check_stack);
            total_kernels += count;
            eprintln!(
                "cuobjdump_zero_local [{arch}::{name}]: bytes={} kernels={count} LOCAL=0B",
                image.len()
            );
        }
        assert!(total_kernels > 0);
    }
}

#[test]
fn sm89_mxfp8_dense_planes_split_exp_and_paired_relu2_parity() {
    let Ok(rt) = CudaRuntime::new(0) else {
        return;
    };
    if !rt.caps().fp8_tc {
        return;
    }
    let sm89_lib =
        KernelLibrary::load_with_sm89_prefill_ptx(&rt, None).expect("load_with_sm89_prefill_ptx");
    for (name, regs, local, smem) in sm89_lib.kernel_resource_stats() {
        assert_eq!(
            local, 0,
            "sm89 prefill PTX kernel {name} spilled {local}B (regs={regs}, smem={smem})"
        );
    }
    let native_lib = KernelLibrary::load(&rt, None).expect("KernelLibrary::load");
    let stream = rt.compute_stream;
    let mut rng = 0x7a31_c9b5_4412_88ef_u64;

    for &(m, n, k) in &[(33usize, 144usize, 512usize), (145, 272, 512)] {
        let mut x: Vec<f32> = (0..m * k).map(|_| lcg_f32(&mut rng) * 1.4).collect();
        for i in 0..32 {
            x[i] = 0.0;
            x[32 + i] = lcg_f32(&mut rng) * 1e-18;
            x[64 + i] = lcg_f32(&mut rng) * 1e12;
        }
        let mut w_raw: Vec<f32> = (0..n * k).map(|_| lcg_f32(&mut rng) * 1.2).collect();
        for i in 0..32 {
            w_raw[32 + i] = lcg_f32(&mut rng) * 1e-18;
            w_raw[64 + i] = lcg_f32(&mut rng) * 1e-12;
        }
        let (w_mxfp8, w_dq) = encode_mxfp8_matrix(&w_raw, n, k);

        let sc_off = mxfp8_planes_scale_offset(m as u32, k as u32);
        let scratch_bytes = mxfp8_planes_bytes(m as u32, k as u32) + 1024;
        let d_x = GpuBuffer::alloc(&rt, m * k * 4).unwrap();
        let d_w = GpuBuffer::alloc(&rt, w_mxfp8.len()).unwrap();
        let d_w_paired = GpuBuffer::alloc(&rt, w_mxfp8.len()).unwrap();
        let d_flag = GpuBuffer::alloc_zeroed(&rt, 4, stream).unwrap();
        let d_planes = GpuBuffer::alloc_zeroed(&rt, scratch_bytes, stream).unwrap();
        let d_y_sm89 = GpuBuffer::alloc_zeroed(&rt, m * n * 4, stream).unwrap();
        let d_y_pair_sm89 = GpuBuffer::alloc_zeroed(&rt, m * n * 4, stream).unwrap();
        let d_y_native = GpuBuffer::alloc_zeroed(&rt, m * n * 4, stream).unwrap();
        let d_y_bf16 = GpuBuffer::alloc_zeroed(&rt, m * n * 2, stream).unwrap();

        d_x.copy_from_slice_async(0, &f32_slice_to_bytes(&x), stream)
            .unwrap();
        d_w.copy_from_slice_async(0, &w_mxfp8, stream).unwrap();

        sm89_lib
            .mxfp8_pair_layout_pack(
                stream,
                MxFp8PairPackParams {
                    src: d_w.dev_ptr(),
                    dst: d_w_paired.dev_ptr(),
                    invalid_flag: d_flag.dev_ptr(),
                    n: n as u32,
                    k: k as u32,
                    enable_pdl: false,
                },
            )
            .unwrap();

        sm89_lib
            .mxfp8_quantize_planes(
                stream,
                MxFp8QuantizePlanesParams {
                    x: d_x.dev_ptr(),
                    row_ids: 0,
                    x_dtype: DType::F32,
                    out_codes: d_planes.dev_ptr(),
                    out_scales: d_planes.dev_ptr() + sc_off as u64,
                    rows: m as u32,
                    cols: k as u32,
                    enable_pdl: false,
                },
            )
            .unwrap();

        let mut host_codes = vec![0u8; m * k];
        let mut host_scales = vec![0u8; m * (k / 32)];
        d_planes
            .copy_to_slice_async(0, &mut host_codes, stream)
            .unwrap();
        d_planes
            .copy_to_slice_async(sc_off, &mut host_scales, stream)
            .unwrap();

        sm89_lib
            .mxfp8_dense_planes(
                stream,
                MxFp8DensePlanesParams {
                    a_codes: d_planes.dev_ptr(),
                    a_scales: d_planes.dev_ptr() + sc_off as u64,
                    w: d_w.dev_ptr(),
                    y: d_y_sm89.dev_ptr(),
                    y_dtype: DType::F32,
                    ld_y: n as u64,
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    enable_pdl: false,
                },
            )
            .unwrap();

        sm89_lib
            .mxfp8_dense_planes(
                stream,
                MxFp8DensePlanesParams {
                    a_codes: d_planes.dev_ptr(),
                    a_scales: d_planes.dev_ptr() + sc_off as u64,
                    w: d_w.dev_ptr(),
                    y: d_y_bf16.dev_ptr(),
                    y_dtype: DType::Bf16,
                    ld_y: n as u64,
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    enable_pdl: false,
                },
            )
            .unwrap();

        sm89_lib
            .mxfp8_dense_planes_paired(
                stream,
                MxFp8DensePlanesParams {
                    a_codes: d_planes.dev_ptr(),
                    a_scales: d_planes.dev_ptr() + sc_off as u64,
                    w: d_w_paired.dev_ptr(),
                    y: d_y_pair_sm89.dev_ptr(),
                    y_dtype: DType::F32,
                    ld_y: n as u64,
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    enable_pdl: false,
                },
            )
            .unwrap();

        native_lib
            .mxfp8_dense_planes(
                stream,
                MxFp8DensePlanesParams {
                    a_codes: d_planes.dev_ptr(),
                    a_scales: d_planes.dev_ptr() + sc_off as u64,
                    w: d_w.dev_ptr(),
                    y: d_y_native.dev_ptr(),
                    y_dtype: DType::F32,
                    ld_y: n as u64,
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    enable_pdl: false,
                },
            )
            .unwrap();

        let mut raw_sm89 = vec![0u8; m * n * 4];
        let mut raw_pair = vec![0u8; m * n * 4];
        let mut raw_native = vec![0u8; m * n * 4];
        let mut raw_bf16 = vec![0u8; m * n * 2];
        d_y_sm89
            .copy_to_slice_async(0, &mut raw_sm89, stream)
            .unwrap();
        d_y_pair_sm89
            .copy_to_slice_async(0, &mut raw_pair, stream)
            .unwrap();
        d_y_native
            .copy_to_slice_async(0, &mut raw_native, stream)
            .unwrap();
        d_y_bf16
            .copy_to_slice_async(0, &mut raw_bf16, stream)
            .unwrap();
        rt.blocking_sync_compute().unwrap();

        let got_sm89 = bytes_to_f32_vec(&raw_sm89);
        let got_pair = bytes_to_f32_vec(&raw_pair);
        let got_native = bytes_to_f32_vec(&raw_native);
        let got_bf16: Vec<f32> = bytes_to_u16_vec(&raw_bf16)
            .into_iter()
            .map(bf16_bits_to_f32)
            .collect();

        let mut cpu_ref = vec![0.0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0f64;
                for blk in 0..(k / 32) {
                    let sa = e8m0_to_f32(host_scales[r * (k / 32) + blk]) as f64;
                    let mut sub = 0.0f64;
                    for i in 0..32 {
                        let idx = blk * 32 + i;
                        let av = (fp8_e4m3_to_f32(host_codes[r * k + idx]) as f64) * sa;
                        sub += av * (w_dq[c * k + idx] as f64);
                    }
                    acc += sub;
                }
                cpu_ref[r * n + c] = acc as f32;
            }
        }

        let (cos_cpu, err_cpu) = cos_and_max_err(&cpu_ref, &got_sm89);
        let (cos_pair, err_pair) = cos_and_max_err(&got_sm89, &got_pair);
        let (cos_nat, err_nat) = cos_and_max_err(&got_native, &got_sm89);
        let exp_bf16: Vec<f32> = got_sm89.iter().copied().map(round_bf16).collect();
        let (cos_bf, err_bf) = cos_and_max_err(&exp_bf16, &got_bf16);
        eprintln!(
            "sm89_mx8_dense_planes ({m}x{n}x{k}): vs_cpu=({cos_cpu:.8}, {err_cpu:.3e}) vs_native=({cos_nat:.8}, {err_nat:.3e}) paired=({cos_pair:.8}, {err_pair:.3e}) bf16=({cos_bf:.8}, {err_bf:.3e})"
        );
        assert!(cos_cpu >= 0.999999, "cos_cpu={cos_cpu}");
        assert!(
            cos_pair >= 0.999999 && err_pair < 1e-4,
            "paired err={err_pair}"
        );
        assert!(cos_nat >= 0.999999, "cos_nat={cos_nat}");
        assert_eq!(err_bf, 0.0);
    }

    {
        let m = 41usize;
        let k_in = 256usize;
        let mid = 512usize;
        let n_out = 192usize;
        let clamp = 7.0f32;
        let x: Vec<f32> = (0..m * k_in).map(|_| lcg_f32(&mut rng) * 1.1).collect();
        let w_up_raw: Vec<f32> = (0..mid * k_in).map(|_| lcg_f32(&mut rng) * 0.12).collect();
        let w_dn_raw: Vec<f32> = (0..n_out * mid).map(|_| lcg_f32(&mut rng) * 0.08).collect();
        let (w_up_mx, _) = encode_mxfp8_matrix(&w_up_raw, mid, k_in);
        let (w_dn_mx, _) = encode_mxfp8_matrix(&w_dn_raw, n_out, mid);

        let d_x = GpuBuffer::alloc(&rt, m * k_in * 4).unwrap();
        let d_w_up = GpuBuffer::alloc(&rt, w_up_mx.len()).unwrap();
        let d_w_dn = GpuBuffer::alloc(&rt, w_dn_mx.len()).unwrap();
        let d_w_dn_pair = GpuBuffer::alloc(&rt, w_dn_mx.len()).unwrap();
        let d_flag = GpuBuffer::alloc_zeroed(&rt, 4, stream).unwrap();
        let in_sc_off = mxfp8_planes_scale_offset(m as u32, k_in as u32);
        let mid_sc_off = mxfp8_planes_scale_offset(m as u32, mid as u32);
        let d_in_pl =
            GpuBuffer::alloc_zeroed(&rt, mxfp8_planes_bytes(m as u32, k_in as u32) + 512, stream)
                .unwrap();
        let d_mid_pl_89 =
            GpuBuffer::alloc_zeroed(&rt, mxfp8_planes_bytes(m as u32, mid as u32) + 512, stream)
                .unwrap();
        let d_mid_pl_nat =
            GpuBuffer::alloc_zeroed(&rt, mxfp8_planes_bytes(m as u32, mid as u32) + 512, stream)
                .unwrap();
        let d_out_89 = GpuBuffer::alloc_zeroed(&rt, m * n_out * 4, stream).unwrap();
        let d_out_nat = GpuBuffer::alloc_zeroed(&rt, m * n_out * 4, stream).unwrap();

        d_x.copy_from_slice_async(0, &f32_slice_to_bytes(&x), stream)
            .unwrap();
        d_w_up.copy_from_slice_async(0, &w_up_mx, stream).unwrap();
        d_w_dn.copy_from_slice_async(0, &w_dn_mx, stream).unwrap();

        sm89_lib
            .mxfp8_pair_layout_pack(
                stream,
                MxFp8PairPackParams {
                    src: d_w_dn.dev_ptr(),
                    dst: d_w_dn_pair.dev_ptr(),
                    invalid_flag: d_flag.dev_ptr(),
                    n: n_out as u32,
                    k: mid as u32,
                    enable_pdl: false,
                },
            )
            .unwrap();
        sm89_lib
            .mxfp8_quantize_planes(
                stream,
                MxFp8QuantizePlanesParams {
                    x: d_x.dev_ptr(),
                    row_ids: 0,
                    x_dtype: DType::F32,
                    out_codes: d_in_pl.dev_ptr(),
                    out_scales: d_in_pl.dev_ptr() + in_sc_off as u64,
                    rows: m as u32,
                    cols: k_in as u32,
                    enable_pdl: false,
                },
            )
            .unwrap();

        for (lib, d_mid, d_out) in [
            (&sm89_lib, &d_mid_pl_89, &d_out_89),
            (&native_lib, &d_mid_pl_nat, &d_out_nat),
        ] {
            lib.mxfp8_dense_planes_relu2(
                stream,
                MxFp8DenseRelu2Params {
                    a_codes: d_in_pl.dev_ptr(),
                    a_scales: d_in_pl.dev_ptr() + in_sc_off as u64,
                    w: d_w_up.dev_ptr(),
                    out_codes: d_mid.dev_ptr(),
                    out_scales: d_mid.dev_ptr() + mid_sc_off as u64,
                    relu2_cap: clamp,
                    m: m as u32,
                    n: mid as u32,
                    k: k_in as u32,
                    enable_pdl: false,
                },
            )
            .unwrap();
            lib.mxfp8_dense_planes_paired(
                stream,
                MxFp8DensePlanesParams {
                    a_codes: d_mid.dev_ptr(),
                    a_scales: d_mid.dev_ptr() + mid_sc_off as u64,
                    w: d_w_dn_pair.dev_ptr(),
                    y: d_out.dev_ptr(),
                    y_dtype: DType::F32,
                    ld_y: n_out as u64,
                    m: m as u32,
                    n: n_out as u32,
                    k: mid as u32,
                    enable_pdl: false,
                },
            )
            .unwrap();
        }

        let mut raw_89 = vec![0u8; m * n_out * 4];
        let mut raw_nat = vec![0u8; m * n_out * 4];
        d_out_89
            .copy_to_slice_async(0, &mut raw_89, stream)
            .unwrap();
        d_out_nat
            .copy_to_slice_async(0, &mut raw_nat, stream)
            .unwrap();
        rt.blocking_sync_compute().unwrap();
        let got_89 = bytes_to_f32_vec(&raw_89);
        let got_nat = bytes_to_f32_vec(&raw_nat);
        let (cos_r2, err_r2) = cos_and_max_err(&got_nat, &got_89);
        eprintln!(
            "sm89_mx8_relu2_paired ({m}x{mid}x{n_out}): cos={cos_r2:.8} max_err={err_r2:.3e}"
        );
        assert!(
            cos_r2 >= 0.999999 && err_r2 < 1e-4,
            "relu2->paired cos={cos_r2} err={err_r2}"
        );
    }

    {
        let m = 29usize;
        let n_heads = 4usize;
        let cols = n_heads * 64;
        let o: Vec<f32> = (0..m * cols).map(|_| lcg_f32(&mut rng) * 1.5).collect();
        let z: Vec<f32> = (0..m * cols).map(|_| lcg_f32(&mut rng) * 1.2).collect();
        let nw: Vec<f32> = (0..cols).map(|_| 0.75 + 0.5 * lcg_f32(&mut rng)).collect();
        let sc_off = mxfp8_planes_scale_offset(m as u32, cols as u32);
        let pl_bytes = mxfp8_planes_bytes(m as u32, cols as u32);
        let d_o = GpuBuffer::alloc(&rt, o.len() * 4).unwrap();
        let d_z = GpuBuffer::alloc(&rt, z.len() * 4).unwrap();
        let d_nw = GpuBuffer::alloc(&rt, nw.len() * 4).unwrap();
        let d_pl_89 = GpuBuffer::alloc_zeroed(&rt, pl_bytes, stream).unwrap();
        let d_pl_nat = GpuBuffer::alloc_zeroed(&rt, pl_bytes, stream).unwrap();
        d_o.copy_from_slice_async(0, &f32_slice_to_bytes(&o), stream)
            .unwrap();
        d_z.copy_from_slice_async(0, &f32_slice_to_bytes(&z), stream)
            .unwrap();
        d_nw.copy_from_slice_async(0, &f32_slice_to_bytes(&nw), stream)
            .unwrap();

        for (lib, d_pl) in [(&sm89_lib, &d_pl_89), (&native_lib, &d_pl_nat)] {
            lib.gdp_gate_norm_planes(
                stream,
                GdpGateNormParams {
                    o: d_o.dev_ptr(),
                    z: d_z.dev_ptr(),
                    norm_weight: d_nw.dev_ptr(),
                    out: 0,
                    num_tokens: m as u32,
                    n_heads: n_heads as u32,
                    head_dim: 64,
                    z_stride: cols as u32,
                    eps: 1e-5,
                    enable_pdl: false,
                },
                d_pl.dev_ptr(),
                d_pl.dev_ptr() + sc_off as u64,
                0,
            )
            .unwrap();
        }
        let mut b89 = vec![0u8; pl_bytes];
        let mut bnat = vec![0u8; pl_bytes];
        d_pl_89.copy_to_slice_async(0, &mut b89, stream).unwrap();
        d_pl_nat.copy_to_slice_async(0, &mut bnat, stream).unwrap();
        rt.blocking_sync_compute().unwrap();
        assert_eq!(
            b89, bnat,
            "gdp_gate_norm_planes sm89 vs native bit mismatch"
        );
    }
}

#[test]
fn sm89_and_sm80_hmma_128_gemm_parity_and_zero_local() {
    let Ok(rt) = CudaRuntime::new(0) else {
        return;
    };
    let gemm_89 = NvrtcGemmBackend::new_sm89_ptx(&rt, None).expect("new_sm89_ptx");
    let gemm_80 = NvrtcGemmBackend::new_sm80_ptx(&rt, None).expect("new_sm80_ptx");
    for (tag, gemm) in [("sm89_ptx", &gemm_89), ("sm80_ptx", &gemm_80)] {
        for (name, regs, local, smem) in gemm.kernel_resource_stats() {
            assert_eq!(
                local, 0,
                "{tag} {name} spilled {local}B (regs={regs}, smem={smem})"
            );
        }
    }

    let stream = rt.compute_stream;
    let dummy = GpuBuffer::alloc_zeroed(&rt, 4096, stream).unwrap();
    let fp8_err = gemm_80.matmul_ex(
        stream,
        GemmExOp {
            m: 64,
            n: 64,
            k: 64,
            a: dummy.dev_ptr(),
            b: dummy.dev_ptr(),
            c: 0,
            d: dummy.dev_ptr(),
            a_dtype: DType::Fp8E4m3,
            b_dtype: DType::Fp8E4m3,
            c_dtype: DType::F32,
            d_dtype: DType::F32,
            trans_a: false,
            trans_b: true,
            alpha: 1.0,
            beta: 0.0,
            a_scale: None,
            b_scale: None,
            d_scale: None,
        },
    );
    assert!(fp8_err.is_err());

    let mut rng = 0x9912_3344_5566_7788_u64;
    for &(m, n, k, d_dtype, beta) in &[
        (1792usize, 1536usize, 128usize, DType::Bf16, 0.0f32),
        (1669, 1540, 88, DType::Bf16, 0.0),
        (1667, 1539, 72, DType::F32, 0.25),
    ] {
        let a_bf16: Vec<u16> = (0..m * k)
            .map(|_| f32_to_bf16_bits(lcg_f32(&mut rng) * 0.5))
            .collect();
        let b_bf16: Vec<u16> = (0..n * k)
            .map(|_| f32_to_bf16_bits(lcg_f32(&mut rng) * 0.5))
            .collect();
        let c_f32: Vec<f32> = (0..m * n).map(|_| lcg_f32(&mut rng) * 0.3).collect();
        let alpha = 1.125f32;

        let mut exp_f32 = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f64;
                for p in 0..k {
                    acc += (bf16_bits_to_f32(a_bf16[i * k + p]) as f64)
                        * (bf16_bits_to_f32(b_bf16[j * k + p]) as f64);
                }
                let mut v = alpha * (acc as f32);
                if beta != 0.0 {
                    v += beta * c_f32[i * n + j];
                }
                exp_f32[i * n + j] = if d_dtype == DType::Bf16 {
                    round_bf16(v)
                } else {
                    v
                };
            }
        }

        let d_a = GpuBuffer::alloc(&rt, a_bf16.len() * 2).unwrap();
        let d_b = GpuBuffer::alloc(&rt, b_bf16.len() * 2).unwrap();
        let d_c = GpuBuffer::alloc(&rt, c_f32.len() * 4).unwrap();
        let out_bytes = m * n * if d_dtype == DType::Bf16 { 2 } else { 4 };
        let d_out89 = GpuBuffer::alloc_zeroed(&rt, out_bytes, stream).unwrap();
        let d_out80 = GpuBuffer::alloc_zeroed(&rt, out_bytes, stream).unwrap();
        d_a.copy_from_slice_async(0, &u16_slice_to_bytes(&a_bf16), stream)
            .unwrap();
        d_b.copy_from_slice_async(0, &u16_slice_to_bytes(&b_bf16), stream)
            .unwrap();
        d_c.copy_from_slice_async(0, &f32_slice_to_bytes(&c_f32), stream)
            .unwrap();

        for (gemm, d_out) in [(&gemm_89, &d_out89), (&gemm_80, &d_out80)] {
            gemm.matmul_ex(
                stream,
                GemmExOp {
                    m,
                    n,
                    k,
                    a: d_a.dev_ptr(),
                    b: d_b.dev_ptr(),
                    c: d_c.dev_ptr(),
                    d: d_out.dev_ptr(),
                    a_dtype: DType::Bf16,
                    b_dtype: DType::Bf16,
                    c_dtype: DType::F32,
                    d_dtype,
                    trans_a: false,
                    trans_b: true,
                    alpha,
                    beta,
                    a_scale: None,
                    b_scale: None,
                    d_scale: None,
                },
            )
            .unwrap();
        }

        let mut raw89 = vec![0u8; out_bytes];
        let mut raw80 = vec![0u8; out_bytes];
        d_out89.copy_to_slice_async(0, &mut raw89, stream).unwrap();
        d_out80.copy_to_slice_async(0, &mut raw80, stream).unwrap();
        rt.blocking_sync_compute().unwrap();
        assert_eq!(raw89, raw80, "sm89_ptx vs sm80_ptx hmma_128 bit mismatch");

        let got: Vec<f32> = if d_dtype == DType::Bf16 {
            bytes_to_u16_vec(&raw89)
                .into_iter()
                .map(bf16_bits_to_f32)
                .collect()
        } else {
            bytes_to_f32_vec(&raw89)
        };
        let (cos, err) = cos_and_max_err(&exp_f32, &got);
        eprintln!(
            "sm8x_hmma_128 ({m}x{n}x{k} {d_dtype:?} beta={beta}): cos={cos:.8} max_err={err:.3e}"
        );
        let tol = if d_dtype == DType::Bf16 { 5e-2 } else { 2e-3 };
        assert!(cos >= 0.99999 && err < tol, "cos={cos} err={err}");
    }
}

fn permute_mxfp4_row_to_colmajor_test(src: &[u8], n: usize, k: usize) -> Vec<u8> {
    assert!(n.is_multiple_of(128) && k.is_multiple_of(32));
    let n_groups = k / 32;
    let g_bytes = n * 17;
    let c_stride = n / 2;
    let mut dst = vec![0u8; n_groups * g_bytes];
    for g in 0..n_groups {
        let g_base = g * g_bytes;
        for row in 0..n {
            let s_off = (row * n_groups + g) * 17;
            dst[g_base + row] = src[s_off];
        }
        let c_base = g_base + n;
        for col in 0..32 {
            let nib_byte = col & 15;
            let nib_shift = if col < 16 { 0 } else { 4 };
            let col_off = c_base + col * c_stride;
            for ch in 0..(n / 64) {
                for r in 0..32 {
                    let row_lo = ch * 64 + r;
                    let row_hi = row_lo + 32;
                    let q_lo =
                        (src[(row_lo * n_groups + g) * 17 + 1 + nib_byte] >> nib_shift) & 0x0f;
                    let q_hi =
                        (src[(row_hi * n_groups + g) * 17 + 1 + nib_byte] >> nib_shift) & 0x0f;
                    dst[col_off + ch * 32 + r] = q_lo | (q_hi << 4);
                }
            }
        }
    }
    dst
}

fn dequant_mxfp4_blob_cpu(blob: &[u8], n: usize, k: usize) -> Vec<f32> {
    let nb = k / 32;
    let mut out = vec![0.0f32; n * k];
    for r in 0..n {
        for b in 0..nb {
            let off = (r * nb + b) * 17;
            let u = blob[off];
            let sc = if u == 255 { 0.0 } else { e8m0_to_f32(u) };
            for i in 0..16 {
                let byte = blob[off + 1 + i];
                out[r * k + b * 32 + i] = E2M1_LUT[(byte & 0x0f) as usize] * sc;
                out[r * k + b * 32 + 16 + i] = E2M1_LUT[(byte >> 4) as usize] * sc;
            }
        }
    }
    out
}

fn dequant_mxfp8_planes_host(codes: &[u8], scales: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let nb = cols / 32;
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for b in 0..nb {
            let u = scales[r * nb + b];
            let sc = if u == 255 { 0.0 } else { e8m0_to_f32(u) };
            for i in 0..32 {
                let c = codes[r * cols + b * 32 + i];
                out[r * cols + b * 32 + i] = fp8_e4m3_to_f32(c) * sc;
            }
        }
    }
    out
}

#[test]
fn sm89_e2m1x4_to_e4m3x4_all_16_nibbles_bit_exact() {
    let Ok(rt) = CudaRuntime::new(0) else {
        return;
    };
    let expected_codes: [u8; 16] = [
        0x00, 0x30, 0x38, 0x3c, 0x40, 0x44, 0x48, 0x4c, 0x80, 0xb0, 0xb8, 0xbc, 0xc0, 0xc4, 0xc8,
        0xcc,
    ];
    for (nib, &code) in expected_codes.iter().enumerate() {
        let val = fp8_e4m3_to_f32(code);
        assert_eq!(
            val.to_bits(),
            E2M1_LUT[nib].to_bits(),
            "E4M3 table mismatch at nib={nib}: got_bits={:#x} exp_bits={:#x}",
            val.to_bits(),
            E2M1_LUT[nib].to_bits()
        );
    }

    let n = 65_536usize;
    let inputs: Vec<u32> = (0..n as u32).collect();
    let d_in = GpuBuffer::alloc(&rt, n * 4).unwrap();
    let d_out = GpuBuffer::alloc_zeroed(&rt, n * 4, rt.compute_stream).unwrap();
    d_in.copy_from_slice_async(0, &u32_slice_to_bytes(&inputs), rt.compute_stream)
        .unwrap();

    let sm89_lib =
        KernelLibrary::load_with_sm89_prefill_ptx(&rt, None).expect("load_with_sm89_prefill_ptx");
    let sm86_lib =
        KernelLibrary::load_with_sm86_prefill_ptx(&rt, None).expect("load_with_sm86_prefill_ptx");
    for (tag, lib) in [("compute_89", &sm89_lib), ("compute_86", &sm86_lib)] {
        rt.memset_async(d_out.dev_ptr(), 0, n * 4, rt.compute_stream)
            .unwrap();
        lib.verify_e2m1x4_to_e4m3x4(rt.compute_stream, d_in.dev_ptr(), d_out.dev_ptr(), n as u32)
            .unwrap();
        let mut raw = vec![0u8; n * 4];
        d_out
            .copy_to_slice_async(0, &mut raw, rt.compute_stream)
            .unwrap();
        rt.blocking_sync_compute().unwrap();
        let got = bytes_to_u32_vec(&raw);
        for (raw16, &got_val) in got.iter().enumerate().take(n) {
            let n0 = raw16 & 0xf;
            let n1 = (raw16 >> 4) & 0xf;
            let n2 = (raw16 >> 8) & 0xf;
            let n3 = (raw16 >> 12) & 0xf;
            let exp = (expected_codes[n0] as u32)
                | ((expected_codes[n1] as u32) << 8)
                | ((expected_codes[n2] as u32) << 16)
                | ((expected_codes[n3] as u32) << 24);
            assert_eq!(
                got_val, exp,
                "{tag} e2m1x4_to_e4m3x4 bit mismatch for raw16={raw16:#06x}: got={got_val:#010x} exp={exp:#010x}"
            );
        }
    }
}

#[test]
fn sm89_and_sm86_w4a8_moe_grouped_up_down_colmajor_atomic_parity() {
    let Ok(rt) = CudaRuntime::new(0) else {
        return;
    };
    if !rt.caps().tc_sm80 {
        return;
    }
    let sm89_lib =
        KernelLibrary::load_with_sm89_prefill_ptx(&rt, None).expect("load_with_sm89_prefill_ptx");
    let sm86_lib =
        KernelLibrary::load_with_sm86_prefill_ptx(&rt, None).expect("load_with_sm86_prefill_ptx");
    for (tag, lib) in [("sm89_ptx", &sm89_lib), ("sm86_ptx", &sm86_lib)] {
        for (name, regs, local, smem) in lib.kernel_resource_stats() {
            assert_eq!(
                local, 0,
                "{tag} {name} spilled {local}B (regs={regs}, smem={smem})"
            );
        }
    }
    let native_lib = if rt.caps().mxfp_block_tc {
        Some(KernelLibrary::load(&rt, None).expect("KernelLibrary::load"))
    } else {
        None
    };

    let stream = rt.compute_stream;
    let mut rng = 0x42c0_ffee_9911_7733_u64;

    for (case_idx, &(ref group_cnts, k_in, mid, clamp)) in [
        (
            vec![1usize, 2, 3, 5, 11, 27, 64],
            256usize,
            512usize,
            7.0f32,
        ),
        (vec![7usize, 19, 64, 97], 768usize, 512usize, 7.0f32),
    ]
    .iter()
    .enumerate()
    {
        let num_groups = group_cnts.len();
        let num_experts = num_groups + 2;
        let total_tasks: usize = group_cnts.iter().sum();
        let num_tokens = 48usize;
        let up_bytes = mid * (k_in / 32) * 17;
        let dn_bytes = k_in * (mid / 32) * 17;

        let mut exp_bufs = Vec::new();
        let mut exp_ptrs = vec![0u64; num_experts];
        let mut up_dq_all = vec![Vec::new(); num_experts];
        let mut dn_dq_all = vec![Vec::new(); num_experts];

        for e in 0..num_experts {
            if e == 2 {
                continue;
            }
            let mut w_up_raw: Vec<f32> =
                (0..mid * k_in).map(|_| lcg_f32(&mut rng) * 0.45).collect();
            let mut w_dn_raw: Vec<f32> =
                (0..k_in * mid).map(|_| lcg_f32(&mut rng) * 0.35).collect();
            if case_idx == 0 && e == 0 {
                for i in 0..32 {
                    w_up_raw[i] = 0.0;
                    w_up_raw[32 + i] = lcg_f32(&mut rng) * 1e-18;
                    w_up_raw[64 + i] = lcg_f32(&mut rng) * 1e-12;
                    w_dn_raw[32 + i] = lcg_f32(&mut rng) * 1e-18;
                }
            }
            let (mut b_up, _) = encode_mxfp4_matrix(&w_up_raw, mid, k_in);
            let (mut b_dn_rm, _) = encode_mxfp4_matrix(&w_dn_raw, k_in, mid);
            if case_idx == 0 && e == 1 {
                b_up[0] = 255;
                b_up[17] = 0;
                b_dn_rm[0] = 255;
                b_dn_rm[17] = 0;
            }
            let up_dq = dequant_mxfp4_blob_cpu(&b_up, mid, k_in);
            let dn_dq = dequant_mxfp4_blob_cpu(&b_dn_rm, k_in, mid);
            let b_dn_cm = permute_mxfp4_row_to_colmajor_test(&b_dn_rm, k_in, mid);
            assert_eq!(b_up.len(), up_bytes);
            assert_eq!(b_dn_cm.len(), dn_bytes);

            let mut blob = Vec::with_capacity(up_bytes + dn_bytes);
            blob.extend_from_slice(&b_up);
            blob.extend_from_slice(&b_dn_cm);
            let buf = GpuBuffer::alloc(&rt, blob.len()).unwrap();
            buf.copy_from_slice_async(0, &blob, stream).unwrap();
            exp_ptrs[e] = buf.dev_ptr();
            exp_bufs.push(buf);
            up_dq_all[e] = up_dq;
            dn_dq_all[e] = dn_dq;
        }

        let group_eids: Vec<u32> = (0..num_groups).map(|g| g as u32).collect();
        let mut group_offs = vec![0u32; num_groups + 1];
        for (i, &c) in group_cnts.iter().enumerate() {
            group_offs[i + 1] = group_offs[i] + c as u32;
        }
        let sorted_tids: Vec<u32> = (0..total_tasks as u32).rev().collect();
        let task_toks: Vec<u32> = (0..total_tasks)
            .map(|t| ((t * 11 + 5) % num_tokens) as u32)
            .collect();
        let task_wts: Vec<f32> = (0..total_tasks)
            .map(|t| 0.05 + ((t % 10) as f32) * 0.09)
            .collect();

        let mut x: Vec<f32> = (0..num_tokens * k_in)
            .map(|_| lcg_f32(&mut rng) * 1.1)
            .collect();
        if case_idx == 0 {
            for i in 0..32 {
                x[i] = 0.0;
                x[32 + i] = lcg_f32(&mut rng) * 1e-18;
                x[64 + i] = lcg_f32(&mut rng) * 1e12;
            }
        }

        let d_x = GpuBuffer::alloc(&rt, x.len() * 4).unwrap();
        let d_etab = GpuBuffer::alloc(&rt, exp_ptrs.len() * 8).unwrap();
        let d_geids = GpuBuffer::alloc(&rt, group_eids.len() * 4).unwrap();
        let d_goffs = GpuBuffer::alloc(&rt, group_offs.len() * 4).unwrap();
        let d_stids = GpuBuffer::alloc(&rt, sorted_tids.len() * 4).unwrap();
        let d_ttoks = GpuBuffer::alloc(&rt, task_toks.len() * 4).unwrap();
        let d_twts = GpuBuffer::alloc(&rt, task_wts.len() * 4).unwrap();
        let d_blk_off = GpuBuffer::alloc_zeroed(&rt, (num_groups + 1) * 4, stream).unwrap();

        let x_pl_bytes = mxfp8_planes_bytes(num_tokens as u32, k_in as u32);
        let x_sc_off = mxfp8_planes_scale_offset(num_tokens as u32, k_in as u32);
        let mid_pl_bytes = mxfp8_planes_bytes(total_tasks as u32, mid as u32);
        let mid_sc_off = mxfp8_planes_scale_offset(total_tasks as u32, mid as u32);

        let d_x_pl = GpuBuffer::alloc_zeroed(&rt, x_pl_bytes + 512, stream).unwrap();
        let d_mid_89 = GpuBuffer::alloc_zeroed(&rt, mid_pl_bytes + 512, stream).unwrap();
        let d_mid_86 = GpuBuffer::alloc_zeroed(&rt, mid_pl_bytes + 512, stream).unwrap();
        let d_mid_nat = GpuBuffer::alloc_zeroed(&rt, mid_pl_bytes + 512, stream).unwrap();
        let d_sum_89 = GpuBuffer::alloc_zeroed(&rt, num_tokens * k_in * 4, stream).unwrap();
        let d_sum_86 = GpuBuffer::alloc_zeroed(&rt, num_tokens * k_in * 4, stream).unwrap();
        let d_sum_nat = GpuBuffer::alloc_zeroed(&rt, num_tokens * k_in * 4, stream).unwrap();

        d_x.copy_from_slice_async(0, &f32_slice_to_bytes(&x), stream)
            .unwrap();
        d_etab
            .copy_from_slice_async(0, &u64_slice_to_bytes(&exp_ptrs), stream)
            .unwrap();
        d_geids
            .copy_from_slice_async(0, &u32_slice_to_bytes(&group_eids), stream)
            .unwrap();
        d_goffs
            .copy_from_slice_async(0, &u32_slice_to_bytes(&group_offs), stream)
            .unwrap();
        d_stids
            .copy_from_slice_async(0, &u32_slice_to_bytes(&sorted_tids), stream)
            .unwrap();
        d_ttoks
            .copy_from_slice_async(0, &u32_slice_to_bytes(&task_toks), stream)
            .unwrap();
        d_twts
            .copy_from_slice_async(0, &f32_slice_to_bytes(&task_wts), stream)
            .unwrap();

        sm89_lib
            .mxfp8_quantize_planes(
                stream,
                MxFp8QuantizePlanesParams {
                    x: d_x.dev_ptr(),
                    row_ids: 0,
                    x_dtype: DType::F32,
                    out_codes: d_x_pl.dev_ptr(),
                    out_scales: d_x_pl.dev_ptr() + x_sc_off as u64,
                    rows: num_tokens as u32,
                    cols: k_in as u32,
                    enable_pdl: false,
                },
            )
            .unwrap();

        let bt = if case_idx == 0 { 64u32 } else { 96u32 };
        let run_pipeline = |lib: &KernelLibrary, d_mid: &GpuBuffer, d_sum: &GpuBuffer| {
            lib.mxfp4_w4a8_plan_blocks(
                stream,
                MxFp4W4A8PlanBlocksParams {
                    group_offsets: d_goffs.dev_ptr(),
                    blk_off: d_blk_off.dev_ptr(),
                    num_groups: num_groups as u32,
                    block_tokens: bt,
                    enable_pdl: false,
                },
            )
            .unwrap();
            lib.mxfp4_moe_w4a8_gemm(
                stream,
                MxFp4MoeW4A8Params {
                    a_codes: d_x_pl.dev_ptr(),
                    a_scales: d_x_pl.dev_ptr() + x_sc_off as u64,
                    expert_table: d_etab.dev_ptr(),
                    blob_offset_bytes: 0,
                    group_expert_ids: d_geids.dev_ptr(),
                    group_offsets: d_goffs.dev_ptr(),
                    blk_off: d_blk_off.dev_ptr(),
                    sorted_task_ids: d_stids.dev_ptr(),
                    task_token_ids: d_ttoks.dev_ptr(),
                    scatter_tok_ids: 0,
                    task_weights: 0,
                    dst: 0,
                    relu2_codes: d_mid.dev_ptr(),
                    relu2_scales: d_mid.dev_ptr() + mid_sc_off as u64,
                    ld_dst: 0,
                    relu2_clamp: clamp,
                    total_tasks: total_tasks as u32,
                    num_groups: num_groups as u32,
                    num_experts: num_experts as u32,
                    n: mid as u32,
                    k: k_in as u32,
                    block_tokens: bt,
                    in_sorted_order: false,
                    out_in_sorted_order: true,
                    out_dtype: DType::F32,
                    colmajor_w4: false,
                    zero_missing: true,
                    enable_pdl: false,
                },
            )
            .unwrap();
            rt.memset_async(d_sum.dev_ptr(), 0, num_tokens * k_in * 4, stream)
                .unwrap();
            lib.mxfp4_moe_w4a8_gemm(
                stream,
                MxFp4MoeW4A8Params {
                    a_codes: d_mid.dev_ptr(),
                    a_scales: d_mid.dev_ptr() + mid_sc_off as u64,
                    expert_table: d_etab.dev_ptr(),
                    blob_offset_bytes: up_bytes as u64,
                    group_expert_ids: d_geids.dev_ptr(),
                    group_offsets: d_goffs.dev_ptr(),
                    blk_off: d_blk_off.dev_ptr(),
                    sorted_task_ids: d_stids.dev_ptr(),
                    task_token_ids: 0,
                    scatter_tok_ids: d_ttoks.dev_ptr(),
                    task_weights: d_twts.dev_ptr(),
                    dst: d_sum.dev_ptr(),
                    relu2_codes: 0,
                    relu2_scales: 0,
                    ld_dst: k_in as u64,
                    relu2_clamp: 0.0,
                    total_tasks: total_tasks as u32,
                    num_groups: num_groups as u32,
                    num_experts: num_experts as u32,
                    n: k_in as u32,
                    k: mid as u32,
                    block_tokens: bt,
                    in_sorted_order: true,
                    out_in_sorted_order: false,
                    out_dtype: DType::F32,
                    colmajor_w4: true,
                    zero_missing: true,
                    enable_pdl: false,
                },
            )
            .unwrap();
        };

        run_pipeline(&sm89_lib, &d_mid_89, &d_sum_89);
        run_pipeline(&sm86_lib, &d_mid_86, &d_sum_86);
        if let Some(ref nat) = native_lib {
            run_pipeline(nat, &d_mid_nat, &d_sum_nat);
        }

        let mut x_pl_host = vec![0u8; x_pl_bytes];
        let mut mid_89_host = vec![0u8; mid_pl_bytes];
        let mut raw_sum_89 = vec![0u8; num_tokens * k_in * 4];
        let mut raw_sum_86 = vec![0u8; num_tokens * k_in * 4];
        let mut raw_sum_nat = vec![0u8; num_tokens * k_in * 4];
        d_x_pl
            .copy_to_slice_async(0, &mut x_pl_host, stream)
            .unwrap();
        d_mid_89
            .copy_to_slice_async(0, &mut mid_89_host, stream)
            .unwrap();
        d_sum_89
            .copy_to_slice_async(0, &mut raw_sum_89, stream)
            .unwrap();
        d_sum_86
            .copy_to_slice_async(0, &mut raw_sum_86, stream)
            .unwrap();
        if native_lib.is_some() {
            d_sum_nat
                .copy_to_slice_async(0, &mut raw_sum_nat, stream)
                .unwrap();
        }
        rt.blocking_sync_compute().unwrap();

        let got_sum_89 = bytes_to_f32_vec(&raw_sum_89);
        let got_sum_86 = bytes_to_f32_vec(&raw_sum_86);

        let x_dq = dequant_mxfp8_planes_host(
            &x_pl_host[..num_tokens * k_in],
            &x_pl_host[x_sc_off..x_sc_off + num_tokens * (k_in / 32)],
            num_tokens,
            k_in,
        );
        let mid_89_dq = dequant_mxfp8_planes_host(
            &mid_89_host[..total_tasks * mid],
            &mid_89_host[mid_sc_off..mid_sc_off + total_tasks * (mid / 32)],
            total_tasks,
            mid,
        );

        let mut cpu_up = vec![0.0f32; total_tasks * mid];
        let mut cpu_sum_from_mid = vec![0.0f64; num_tokens * k_in];
        let mut cpu_sum_e2e = vec![0.0f64; num_tokens * k_in];
        for g in 0..num_groups {
            let eid = group_eids[g] as usize;
            let s = group_offs[g] as usize;
            let e = group_offs[g + 1] as usize;
            if exp_ptrs[eid] == 0 {
                continue;
            }
            for slot in s..e {
                let tid = sorted_tids[slot] as usize;
                let tok = task_toks[tid] as usize;
                let wt = task_wts[tid] as f64;
                for r in 0..mid {
                    let mut acc = 0.0f64;
                    for c in 0..k_in {
                        acc +=
                            (x_dq[tok * k_in + c] as f64) * (up_dq_all[eid][r * k_in + c] as f64);
                    }
                    cpu_up[slot * mid + r] = relu2_clamped(acc as f32, clamp);
                }
                for r in 0..k_in {
                    let mut acc_mid = 0.0f64;
                    let mut acc_e2e = 0.0f64;
                    for c in 0..mid {
                        let wv = dn_dq_all[eid][r * mid + c] as f64;
                        acc_mid += (mid_89_dq[slot * mid + c] as f64) * wv;
                        acc_e2e += (cpu_up[slot * mid + c] as f64) * wv;
                    }
                    cpu_sum_from_mid[tok * k_in + r] += acc_mid * wt;
                    cpu_sum_e2e[tok * k_in + r] += acc_e2e * wt;
                }
            }
        }
        let cpu_sum_mid_f32: Vec<f32> = cpu_sum_from_mid.iter().map(|&v| v as f32).collect();
        let cpu_sum_e2e_f32: Vec<f32> = cpu_sum_e2e.iter().map(|&v| v as f32).collect();

        let (cos_up, err_up) = cos_and_max_err(&cpu_up, &mid_89_dq);
        let (cos_dn, err_dn) = cos_and_max_err(&cpu_sum_mid_f32, &got_sum_89);
        let (cos_e2e, err_e2e) = cos_and_max_err(&cpu_sum_e2e_f32, &got_sum_89);
        let (cos_86, err_86) = cos_and_max_err(&got_sum_89, &got_sum_86);
        eprintln!(
            "sm89_w4a8_moe_case{case_idx} (bt={bt}, tasks={total_tasks}, {k_in}->{mid}->{k_in}): up=({cos_up:.7}, {err_up:.3e}) down_cm=({cos_dn:.7}, {err_dn:.3e}) e2e=({cos_e2e:.7}, {err_e2e:.3e}) vs_sm86=({cos_86:.7}, {err_86:.3e})"
        );
        assert!(cos_up >= 0.9995, "cos_up={cos_up}");
        assert!(
            cos_dn >= 0.99999 && err_dn < 2e-3,
            "cos_dn={cos_dn} err_dn={err_dn}"
        );
        assert!(cos_e2e >= 0.9995, "cos_e2e={cos_e2e}");
        assert!(
            cos_86 >= 0.99999 && err_86 < 1e-4,
            "cos_86={cos_86} err_86={err_86}"
        );

        if native_lib.is_some() {
            let got_sum_nat = bytes_to_f32_vec(&raw_sum_nat);
            let (cos_nat, err_nat) = cos_and_max_err(&got_sum_nat, &got_sum_89);
            eprintln!(
                "sm89_w4a8_moe_case{case_idx} vs_sm120_native: cos={cos_nat:.7} max_err={err_nat:.3e}"
            );
            assert!(cos_nat >= 0.9999, "cos_nat={cos_nat} err_nat={err_nat}");
        }
        drop(exp_bufs);
    }
}

#[test]
#[ignore]
fn sm89_dense_mxfp8_2048x18432x3072_ab_bench() {
    let Ok(rt) = CudaRuntime::new(0) else {
        return;
    };
    let sm89_lib =
        KernelLibrary::load_with_sm89_prefill_ptx(&rt, None).expect("load_with_sm89_prefill_ptx");
    let gemm_89 = NvrtcGemmBackend::new_sm89_ptx(&rt, None).expect("new_sm89_ptx");
    let stream = rt.compute_stream;

    let m = 2048usize;
    let n = 18432usize;
    let k = 3072usize;
    let w_bytes = n * (k / 128) * 132;
    let pl_bytes = mxfp8_planes_bytes(m as u32, k as u32);
    let sc_off = mxfp8_planes_scale_offset(m as u32, k as u32);

    let d_x = GpuBuffer::alloc_zeroed(&rt, m * k * 4, stream).unwrap();
    let d_w = GpuBuffer::alloc_zeroed(&rt, w_bytes, stream).unwrap();
    let d_pl = GpuBuffer::alloc_zeroed(&rt, pl_bytes + 1024, stream).unwrap();
    let d_scratch64 = GpuBuffer::alloc_zeroed(&rt, 64 << 20, stream).unwrap();
    let d_y = GpuBuffer::alloc_zeroed(&rt, m * n * 4, stream).unwrap();

    sm89_lib
        .mxfp8_quantize_planes(
            stream,
            MxFp8QuantizePlanesParams {
                x: d_x.dev_ptr(),
                row_ids: 0,
                x_dtype: DType::F32,
                out_codes: d_pl.dev_ptr(),
                out_scales: d_pl.dev_ptr() + sc_off as u64,
                rows: m as u32,
                cols: k as u32,
                enable_pdl: false,
            },
        )
        .unwrap();

    for _ in 0..2 {
        sm89_lib
            .mxfp8_dense_planes(
                stream,
                MxFp8DensePlanesParams {
                    a_codes: d_pl.dev_ptr(),
                    a_scales: d_pl.dev_ptr() + sc_off as u64,
                    w: d_w.dev_ptr(),
                    y: d_y.dev_ptr(),
                    y_dtype: DType::F32,
                    ld_y: n as u64,
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    enable_pdl: false,
                },
            )
            .unwrap();
        sm89_lib
            .mxfp8_prefill_gemm_bf16_fallback(
                stream,
                &gemm_89,
                MxFp8PrefillGemmParams {
                    x: d_x.dev_ptr(),
                    x_dtype: DType::F32,
                    w: d_w.dev_ptr(),
                    y: d_y.dev_ptr(),
                    y_dtype: DType::F32,
                    scratch: d_scratch64.dev_ptr(),
                    scratch_bytes: 64 << 20,
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    tile_n: 4096,
                    enable_pdl: false,
                },
            )
            .unwrap();
    }
    rt.blocking_sync_compute().unwrap();

    let iters = 8usize;
    let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);

    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        sm89_lib
            .mxfp8_dense_planes(
                stream,
                MxFp8DensePlanesParams {
                    a_codes: d_pl.dev_ptr(),
                    a_scales: d_pl.dev_ptr() + sc_off as u64,
                    w: d_w.dev_ptr(),
                    y: d_y.dev_ptr(),
                    y_dtype: DType::F32,
                    ld_y: n as u64,
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    enable_pdl: false,
                },
            )
            .unwrap();
    }
    rt.blocking_sync_compute().unwrap();
    let ms_fused = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
    let tflops_fused = (flops / (ms_fused * 1e-3)) * 1e-12;

    let t1 = std::time::Instant::now();
    for _ in 0..iters {
        sm89_lib
            .mxfp8_prefill_gemm_bf16_fallback(
                stream,
                &gemm_89,
                MxFp8PrefillGemmParams {
                    x: d_x.dev_ptr(),
                    x_dtype: DType::F32,
                    w: d_w.dev_ptr(),
                    y: d_y.dev_ptr(),
                    y_dtype: DType::F32,
                    scratch: d_scratch64.dev_ptr(),
                    scratch_bytes: 64 << 20,
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    tile_n: 4096,
                    enable_pdl: false,
                },
            )
            .unwrap();
    }
    rt.blocking_sync_compute().unwrap();
    let ms_bf16_fb = t1.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
    let tflops_bf16_fb = (flops / (ms_bf16_fb * 1e-3)) * 1e-12;

    eprintln!(
        "sm89_ab_2048x18432x3072: fused_mx8_bf16tc={ms_fused:.3}ms ({tflops_fused:.1} TFLOPS) vs bf16_hmma128_fallback={ms_bf16_fb:.3}ms ({tflops_bf16_fb:.1} TFLOPS)"
    );
}
