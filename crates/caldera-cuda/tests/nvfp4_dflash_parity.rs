use caldera_cuda::{
    Abl4VramHeader, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL, CapturedGraph, CuDevicePtr, CudaRuntime,
    DFlash2BlockAttnParams, DFlash2DynConv2Params, DFlash2EmbedFormat,
    DFlash2GatherDraftRowsParams, DFlash2MaskMode, DFlash2PrepareBlockInputsParams,
    DFlash2QkPrepParams, DFlash2WindowGatherParams, FarKvDoubleBufferDecodeParams, FarKvHostSpan,
    HYBRID_ATTN_PASS_FINALIZE, HYBRID_ATTN_PASS_INIT, HYBRID_ATTN_PASS_SINGLE,
    HybridDecodeAttnParams, HybridKvAppendParams, HybridKvFormat, HybridPromptAttnParams,
    KernelLibrary, NvFp4BlocksToPlanesParams, NvFp4DecodeGemvParams, NvFp4Epilogue,
    NvFp4PrefillGemmParams, PinnedHostMmap, hybrid_attn_accum_bytes,
    hybrid_decode_attn_scratch_bytes, hybrid_kv_cell_bytes, hybrid_swa_ring_cells,
    nvfp4_decode_scratch_bytes, nvfp4_planes_bytes, nvfp4_planes_scale_offset,
    nvfp4_prefill_scratch_bytes,
};
use caldera_hal::DType;

struct DevBuf<'a> {
    rt: &'a CudaRuntime,
    ptr: CuDevicePtr,
}

impl<'a> DevBuf<'a> {
    fn alloc(rt: &'a CudaRuntime, bytes: usize) -> Self {
        let sz = bytes.max(256);
        let ptr = rt.alloc_bytes(sz).unwrap();
        rt.memset_async(ptr, 0, sz, rt.compute_stream).unwrap();
        rt.blocking_sync_compute().unwrap();
        Self { rt, ptr }
    }

    fn from_slice<T>(rt: &'a CudaRuntime, data: &[T]) -> Self {
        let bytes = std::mem::size_of_val(data).max(256);
        let ptr = rt.alloc_bytes(bytes).unwrap();
        rt.memset_async(ptr, 0, bytes, rt.compute_stream).unwrap();
        rt.blocking_sync_compute().unwrap();
        if !data.is_empty() {
            rt.copy_htod_sync(ptr, data).unwrap();
        }
        Self { rt, ptr }
    }

    fn to_vec<T: Clone + Default>(&self, len: usize) -> Vec<T> {
        let mut out = vec![T::default(); len];
        if len > 0 {
            self.rt.copy_dtoh_sync(&mut out, self.ptr).unwrap();
        }
        out
    }
}

impl Drop for DevBuf<'_> {
    fn drop(&mut self) {
        let _ = self.rt.free_bytes(self.ptr);
    }
}

fn lcg_f32(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let u = ((*state >> 40) as u32) as f32 / ((1u32 << 24) as f32);
    u * 2.0 - 1.0
}

fn f32_to_bf16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7fff + lsb) >> 16) as u16
}

fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

fn e2m1_to_f32(nibble: u8) -> f32 {
    const MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let v = MAG[(nibble & 7) as usize];
    if (nibble & 8) != 0 { -v } else { v }
}

fn ue4m3_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((b >> 3) & 0x0f) as i32;
    let mant = (b & 0x07) as f32;
    let mag = if exp == 0 {
        mant * 2.0f32.powi(-9)
    } else if exp == 15 && (b & 0x07) == 7 {
        0.0
    } else {
        (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
    };
    sign * mag
}

fn f32_to_ue4m3(x: f32) -> u8 {
    let v = x.clamp(0.0, 448.0);
    let mut best_code = 0u8;
    let mut best_err = f32::INFINITY;
    for code in 0u8..=0x7eu8 {
        let d = ue4m3_to_f32(code);
        let err = (d - v).abs();
        if err < best_err {
            best_err = err;
            best_code = code;
        }
    }
    best_code
}

fn f32_to_e2m1(x: f32) -> u8 {
    let v = x.clamp(-6.0, 6.0);
    let mut best = 0u8;
    let mut best_err = f32::INFINITY;
    for c in 0u8..16u8 {
        let d = e2m1_to_f32(c);
        let err = (d - v).abs();
        if err < best_err {
            best_err = err;
            best = c;
        }
    }
    best
}

fn nvfp4_scale_index(row: usize, g16: usize, k: usize) -> usize {
    let n_k64 = k / 64;
    let k64 = g16 / 4;
    ((row / 128) * n_k64 + k64) * 512 + (row & 31) * 16 + ((row & 127) >> 5) * 4 + (g16 & 3)
}

fn pack_nvfp4_ggml_blocks(w_f32: &[f32], rows: usize, k: usize) -> (Vec<u8>, f32, Vec<f32>) {
    let mut amax = 0.0f32;
    for &v in w_f32 {
        amax = amax.max(v.abs());
    }
    let w_scale = if amax > 0.0 {
        amax / (6.0 * 448.0)
    } else {
        1.0
    };
    let n_k64 = k / 64;
    let mut blocks = vec![0u8; rows * n_k64 * 36];
    let mut deq = vec![0.0f32; rows * k];

    for r in 0..rows {
        for c64 in 0..n_k64 {
            let blk_off = (r * n_k64 + c64) * 36;
            for s in 0..4 {
                let g16 = c64 * 4 + s;
                let base = r * k + g16 * 16;
                let mut sub_max = 0.0f32;
                for i in 0..16 {
                    sub_max = sub_max.max(w_f32[base + i].abs());
                }
                let sb = f32_to_ue4m3((sub_max / w_scale) / 6.0);
                blocks[blk_off + s] = sb;
                let sd = ue4m3_to_f32(sb) * w_scale;
                let inv = if sd > 0.0 { 1.0 / sd } else { 0.0 };
                let mut nibs = [0u8; 16];
                for i in 0..16 {
                    let nib = f32_to_e2m1(w_f32[base + i] * inv);
                    nibs[i] = nib;
                    deq[base + i] = e2m1_to_f32(nib) * sd;
                }
                for j in 0..8 {
                    blocks[blk_off + 4 + s * 8 + j] =
                        (nibs[j] & 0x0f) | ((nibs[8 + j] & 0x0f) << 4);
                }
            }
        }
    }
    (blocks, w_scale, deq)
}

fn pack_nvfp4_planes_host(w_f32: &[f32], rows: usize, k: usize) -> (Vec<u8>, f32, Vec<f32>) {
    let mut amax = 0.0f32;
    for &v in w_f32 {
        amax = amax.max(v.abs());
    }
    let w_scale = if amax > 0.0 {
        amax / (6.0 * 448.0)
    } else {
        1.0
    };
    let total_bytes = nvfp4_planes_bytes(rows as u32, k as u32);
    let sc_off = nvfp4_planes_scale_offset(rows as u32, k as u32);
    let mut planes = vec![0u8; total_bytes];
    let mut deq = vec![0.0f32; rows * k];

    for r in 0..rows {
        for g16 in 0..(k / 16) {
            let base = r * k + g16 * 16;
            let mut sub_max = 0.0f32;
            for i in 0..16 {
                sub_max = sub_max.max(w_f32[base + i].abs());
            }
            let sb = f32_to_ue4m3((sub_max / w_scale) / 6.0);
            planes[sc_off + nvfp4_scale_index(r, g16, k)] = sb;
            let sd = ue4m3_to_f32(sb) * w_scale;
            let inv = if sd > 0.0 { 1.0 / sd } else { 0.0 };
            for j in 0..8 {
                let c0 = f32_to_e2m1(w_f32[base + 2 * j] * inv);
                let c1 = f32_to_e2m1(w_f32[base + 2 * j + 1] * inv);
                planes[r * (k / 2) + g16 * 8 + j] = (c0 & 0x0f) | ((c1 & 0x0f) << 4);
                deq[base + 2 * j] = e2m1_to_f32(c0) * sd;
                deq[base + 2 * j + 1] = e2m1_to_f32(c1) * sd;
            }
        }
    }
    (planes, w_scale, deq)
}

fn cos_sim_and_rel_rms(got: &[f32], expected: &[f32]) -> (f64, f64) {
    assert_eq!(got.len(), expected.len());
    let mut dot = 0.0f64;
    let mut ng = 0.0f64;
    let mut ne = 0.0f64;
    let mut diff_sq = 0.0f64;
    for (&g, &e) in got.iter().zip(expected.iter()) {
        assert!(g.is_finite() && e.is_finite(), "non-finite {g} vs {e}");
        let gf = g as f64;
        let ef = e as f64;
        dot += gf * ef;
        ng += gf * gf;
        ne += ef * ef;
        let d = gf - ef;
        diff_sq += d * d;
    }
    let denom = ng.sqrt() * ne.sqrt();
    let cos = if denom == 0.0 { 1.0 } else { dot / denom };
    let rel_rms = if ne == 0.0 {
        diff_sq.sqrt()
    } else {
        (diff_sq / ne).sqrt()
    };
    (cos, rel_rms)
}

fn silu_f64(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

fn sigmoid_f64(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

#[test]
fn test_wave3_kernels_zero_local_memory() {
    let rt = CudaRuntime::new(0).expect("SM120 GPU required");
    assert!(rt.info.is_sm120(), "SM120 GPU required");
    let lib = KernelLibrary::load(&rt, None).unwrap();
    let stats = lib.kernel_resource_stats();
    let required = [
        "nvfp4_blocks_to_planes",
        "nvfp4_quantize_act_decode",
        "nvfp4_decode_gemv_m1_fused",
        "nvfp4_decode_gemv_m1_splitk",
        "nvfp4_decode_m1_splitk_reduce",
        "nvfp4_decode_gemv_kernel",
        "nvfp4_swiglu_finish",
        "nvfp4_abl4_residual_epilogue",
        "nvfp4_quantize_act_prefill",
        "nvfp4_prefill_tma_2term",
        "nvfp4_prefill_tma_1term",
        "nvfp4_prefill_fallback_gemm",
        "hybrid_kv_append",
        "hybrid_decode_nvfp4_2kv128_chunks",
        "hybrid_decode_general_chunks_128",
        "hybrid_decode_general_chunks_256",
        "hybrid_decode_attn_merge",
        "hybrid_prompt_attn_128",
        "hybrid_prompt_attn_256",
        "dflash2_dyn_conv2",
        "dflash2_window_gather",
        "dflash2_prepare_block_inputs",
        "dflash2_gather_draft_rows",
        "dflash2_qk_prep",
        "dflash2_block_attn_128",
        "dflash2_block_attn_256",
    ];
    for req in required {
        let found = stats.iter().find(|(name, _, _, _)| *name == req);
        let (_, regs, local, _smem) =
            *found.unwrap_or_else(|| panic!("missing kernel stat for {req}"));
        assert_eq!(
            local, 0,
            "kernel {req} spilled to local memory: local={local}B regs={regs}"
        );
    }
    for (name, regs, local, _smem) in stats {
        assert_eq!(
            local, 0,
            "kernel {name} has non-zero local={local}B regs={regs}"
        );
    }
}

#[test]
fn test_nvfp4_decode_gemv_and_epilogues_parity() {
    let rt = CudaRuntime::new(0).expect("SM120 GPU required");
    assert!(rt.info.is_sm120(), "SM120 GPU required");
    let lib = KernelLibrary::load(&rt, None).unwrap();

    let n = 256usize;
    let k = 1024usize;
    let mut seed = 0x1234_5678_9abc_def0u64;
    let mut w0_f32 = vec![0.0f32; n * k];
    let mut w1_f32 = vec![0.0f32; n * k];
    for v in &mut w0_f32 {
        *v = lcg_f32(&mut seed) * 1.3;
    }
    for v in &mut w1_f32 {
        *v = lcg_f32(&mut seed) * 1.1;
    }

    let (ggml_blocks, w0_scale, w0_deq) = pack_nvfp4_ggml_blocks(&w0_f32, n, k);
    let (w0_planes_host, _, _) = pack_nvfp4_planes_host(&w0_f32, n, k);
    let (w1_planes_host, w1_scale, w1_deq) = pack_nvfp4_planes_host(&w1_f32, n, k);

    let d_blocks = DevBuf::from_slice(&rt, &ggml_blocks);
    let d_w0 = DevBuf::alloc(&rt, nvfp4_planes_bytes(n as u32, k as u32));
    lib.nvfp4_blocks_to_planes(
        rt.compute_stream,
        NvFp4BlocksToPlanesParams {
            src_blocks: d_blocks.ptr,
            dst_planes: d_w0.ptr,
            rows: n as u32,
            k: k as u32,
            ggml_interleaved: true,
            enable_pdl: true,
        },
    )
    .unwrap();
    rt.blocking_sync_compute().unwrap();
    let converted = d_w0.to_vec::<u8>(w0_planes_host.len());
    assert_eq!(converted, w0_planes_host);

    let d_w1 = DevBuf::from_slice(&rt, &w1_planes_host);
    let d_w0_sc = DevBuf::from_slice(&rt, &[w0_scale]);
    let d_w1_sc = DevBuf::from_slice(&rt, &[w1_scale]);
    let scratch_bytes = nvfp4_decode_scratch_bytes(16, n as u32, k as u32);
    let d_scratch = DevBuf::alloc(&rt, scratch_bytes);

    for &m in &[1usize, 2, 4, 8, 16] {
        let mut x_bf16 = vec![0u16; m * k];
        let mut x_f32 = vec![0.0f32; m * k];
        let mut res_bf16 = vec![0u16; m * n];
        let mut res_f32 = vec![0.0f32; m * n];
        for i in 0..(m * k) {
            let b = f32_to_bf16_bits(lcg_f32(&mut seed) * 1.7);
            x_bf16[i] = b;
            x_f32[i] = bf16_bits_to_f32(b);
        }
        for i in 0..(m * n) {
            let b = f32_to_bf16_bits(lcg_f32(&mut seed) * 0.6);
            res_bf16[i] = b;
            res_f32[i] = bf16_bits_to_f32(b);
        }

        let mut ref_plain = vec![0.0f32; m * n];
        let mut ref_res = vec![0.0f32; m * n];
        let mut ref_swiglu = vec![0.0f32; m * n];
        for mi in 0..m {
            for ni in 0..n {
                let mut s0 = 0.0f64;
                let mut s1 = 0.0f64;
                for ki in 0..k {
                    let xv = x_f32[mi * k + ki] as f64;
                    s0 += (w0_deq[ni * k + ki] as f64) * xv;
                    s1 += (w1_deq[ni * k + ki] as f64) * xv;
                }
                ref_plain[mi * n + ni] = s0 as f32;
                ref_res[mi * n + ni] = (s0 + res_f32[mi * n + ni] as f64) as f32;
                ref_swiglu[mi * n + ni] = (silu_f64(s0) * s1) as f32;
            }
        }

        let d_x = DevBuf::from_slice(&rt, &x_bf16);
        let d_res = DevBuf::from_slice(&rt, &res_bf16);
        let d_y_f32 = DevBuf::alloc(&rt, m * n * 4);
        let d_y_bf16 = DevBuf::alloc(&rt, m * n * 2);

        lib.nvfp4_decode_gemv(
            rt.compute_stream,
            NvFp4DecodeGemvParams {
                x: d_x.ptr,
                x_dtype: DType::Bf16,
                w: d_w0.ptr,
                w_scale_ptr: d_w0_sc.ptr,
                w_scale: 1.0,
                y: d_y_f32.ptr,
                y_dtype: DType::F32,
                scratch: d_scratch.ptr,
                scratch_bytes,
                m: m as u32,
                n: n as u32,
                k: k as u32,
                epilogue: NvFp4Epilogue::Plain,
                enable_pdl: true,
            },
        )
        .unwrap();
        rt.blocking_sync_compute().unwrap();
        let got_plain = d_y_f32.to_vec::<f32>(m * n);
        let (cos_p, _) = cos_sim_and_rel_rms(&got_plain, &ref_plain);
        assert!(cos_p >= 0.9999, "m={m} plain cos_sim={cos_p}");

        if m == 1 {
            let d_y_fused = DevBuf::alloc(&rt, n * 4);
            lib.nvfp4_decode_gemv(
                rt.compute_stream,
                NvFp4DecodeGemvParams {
                    x: d_x.ptr,
                    x_dtype: DType::Bf16,
                    w: d_w0.ptr,
                    w_scale_ptr: d_w0_sc.ptr,
                    w_scale: 1.0,
                    y: d_y_fused.ptr,
                    y_dtype: DType::F32,
                    scratch: 0,
                    scratch_bytes: 0,
                    m: 1,
                    n: n as u32,
                    k: k as u32,
                    epilogue: NvFp4Epilogue::Plain,
                    enable_pdl: true,
                },
            )
            .unwrap();
            rt.blocking_sync_compute().unwrap();
            let got_fused = d_y_fused.to_vec::<f32>(n);
            let (cos_f, _) = cos_sim_and_rel_rms(&got_fused, &ref_plain);
            assert!(cos_f >= 0.9999, "m=1 fused cos_sim={cos_f}");
        }

        lib.nvfp4_decode_gemv(
            rt.compute_stream,
            NvFp4DecodeGemvParams {
                x: d_x.ptr,
                x_dtype: DType::Bf16,
                w: d_w0.ptr,
                w_scale_ptr: 0,
                w_scale: w0_scale,
                y: d_y_bf16.ptr,
                y_dtype: DType::Bf16,
                scratch: d_scratch.ptr,
                scratch_bytes,
                m: m as u32,
                n: n as u32,
                k: k as u32,
                epilogue: NvFp4Epilogue::ResidualAdd {
                    residual: d_res.ptr,
                    residual_dtype: DType::Bf16,
                },
                enable_pdl: true,
            },
        )
        .unwrap();
        rt.blocking_sync_compute().unwrap();
        let got_res_bf16: Vec<f32> = d_y_bf16
            .to_vec::<u16>(m * n)
            .into_iter()
            .map(bf16_bits_to_f32)
            .collect();
        let (cos_r, _) = cos_sim_and_rel_rms(&got_res_bf16, &ref_res);
        assert!(cos_r >= 0.9999, "m={m} residual cos_sim={cos_r}");

        lib.nvfp4_decode_gemv(
            rt.compute_stream,
            NvFp4DecodeGemvParams {
                x: d_x.ptr,
                x_dtype: DType::Bf16,
                w: d_w0.ptr,
                w_scale_ptr: d_w0_sc.ptr,
                w_scale: 1.0,
                y: d_y_f32.ptr,
                y_dtype: DType::F32,
                scratch: d_scratch.ptr,
                scratch_bytes,
                m: m as u32,
                n: n as u32,
                k: k as u32,
                epilogue: NvFp4Epilogue::SwiGlu {
                    w_up: d_w1.ptr,
                    w_up_scale_ptr: d_w1_sc.ptr,
                    w_up_scale: 1.0,
                },
                enable_pdl: true,
            },
        )
        .unwrap();
        rt.blocking_sync_compute().unwrap();
        let got_sw = d_y_f32.to_vec::<f32>(m * n);
        let (cos_sw, _) = cos_sim_and_rel_rms(&got_sw, &ref_swiglu);
        assert!(cos_sw >= 0.9999, "m={m} swiglu cos_sim={cos_sw}");
    }

    let kmax = 4usize;
    let kl = 3usize;
    let abl_scale = 0.85f32;
    let hdr = Abl4VramHeader {
        hidden_size: n as u32,
        num_layers: 1,
        max_rank: kmax as u32,
        scale: abl_scale,
    };
    let mut attn_mat = vec![0.0f32; kmax * kmax];
    let mut mlp_mat = vec![0.0f32; kmax * kmax];
    let mut basis = vec![0.0f32; n * kmax];
    for v in &mut attn_mat {
        *v = lcg_f32(&mut seed) * 0.3;
    }
    for v in &mut mlp_mat {
        *v = lcg_f32(&mut seed) * 0.3;
    }
    for v in &mut basis {
        *v = lcg_f32(&mut seed) * 0.15;
    }
    let mut abl_blob = Vec::new();
    let hdr_bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(&hdr as *const Abl4VramHeader as *const u8, 16) };
    abl_blob.extend_from_slice(hdr_bytes);
    abl_blob.extend_from_slice(&(kl as u32).to_le_bytes());
    for &v in &attn_mat {
        abl_blob.extend_from_slice(&v.to_le_bytes());
    }
    for &v in &mlp_mat {
        abl_blob.extend_from_slice(&v.to_le_bytes());
    }
    for &v in &basis {
        abl_blob.extend_from_slice(&v.to_le_bytes());
    }
    let d_abl = DevBuf::from_slice(&rt, &abl_blob);

    let m_abl = 4usize;
    let mut x_f32 = vec![0.0f32; m_abl * k];
    let mut res_f32 = vec![0.0f32; m_abl * n];
    for v in &mut x_f32 {
        *v = lcg_f32(&mut seed);
    }
    for v in &mut res_f32 {
        *v = lcg_f32(&mut seed) * 0.4;
    }
    let d_x_f32 = DevBuf::from_slice(&rt, &x_f32);
    let d_res_f32 = DevBuf::from_slice(&rt, &res_f32);
    let d_y_abl = DevBuf::alloc(&rt, m_abl * n * 4);
    lib.nvfp4_decode_gemv(
        rt.compute_stream,
        NvFp4DecodeGemvParams {
            x: d_x_f32.ptr,
            x_dtype: DType::F32,
            w: d_w0.ptr,
            w_scale_ptr: 0,
            w_scale: w0_scale,
            y: d_y_abl.ptr,
            y_dtype: DType::F32,
            scratch: d_scratch.ptr,
            scratch_bytes,
            m: m_abl as u32,
            n: n as u32,
            k: k as u32,
            epilogue: NvFp4Epilogue::Abl4 {
                abl_slot: d_abl.ptr,
                layer_index: 0,
                site: 1,
                scale_override: 0.5,
                residual: d_res_f32.ptr,
                residual_dtype: DType::F32,
            },
            enable_pdl: true,
        },
    )
    .unwrap();
    rt.blocking_sync_compute().unwrap();
    let got_abl = d_y_abl.to_vec::<f32>(m_abl * n);

    let eff_sc = (abl_scale * 0.5) as f64;
    let mut ref_abl = vec![0.0f32; m_abl * n];
    for mi in 0..m_abl {
        let mut proj = vec![0.0f64; n];
        for ni in 0..n {
            let mut s = 0.0f64;
            for ki in 0..k {
                s += (w0_deq[ni * k + ki] as f64) * (x_f32[mi * k + ki] as f64);
            }
            proj[ni] = s;
        }
        let mut dots = vec![0.0f64; kl];
        for q in 0..kl {
            for i in 0..n {
                dots[q] += proj[i] * (basis[i * kmax + q] as f64);
            }
        }
        let mut st = vec![0.0f64; kl];
        for r in 0..kl {
            for q in 0..kl {
                st[r] += (mlp_mat[r * kmax + q] as f64) * eff_sc * dots[q];
            }
        }
        for i in 0..n {
            let mut sub = 0.0f64;
            for j in 0..kl {
                sub += st[j] * (basis[i * kmax + j] as f64);
            }
            ref_abl[mi * n + i] = (proj[i] - sub + res_f32[mi * n + i] as f64) as f32;
        }
    }
    let (cos_abl, _) = cos_sim_and_rel_rms(&got_abl, &ref_abl);
    assert!(cos_abl >= 0.9999, "abl4 cos_sim={cos_abl}");
}

#[test]
fn test_nvfp4_prefill_gemm_tma_and_fallback_parity() {
    let rt = CudaRuntime::new(0).expect("SM120 GPU required");
    assert!(rt.info.is_sm120(), "SM120 GPU required");
    let lib = KernelLibrary::load(&rt, None).unwrap();

    let mut seed = 0x9988_7766_5544_3322u64;
    for &(m, n, k) in &[
        (300usize, 256usize, 512usize),
        (45usize, 192usize, 320usize),
    ] {
        let mut w_f32 = vec![0.0f32; n * k];
        let mut x_bf16 = vec![0u16; m * k];
        let mut x_f32 = vec![0.0f32; m * k];
        let mut res_f32 = vec![0.0f32; m * n];
        for v in &mut w_f32 {
            *v = lcg_f32(&mut seed) * 1.2;
        }
        for i in 0..(m * k) {
            let b = f32_to_bf16_bits(lcg_f32(&mut seed) * 1.5);
            x_bf16[i] = b;
            x_f32[i] = bf16_bits_to_f32(b);
        }
        for v in &mut res_f32 {
            *v = lcg_f32(&mut seed) * 0.5;
        }
        let (planes, w_scale, w_deq) = pack_nvfp4_planes_host(&w_f32, n, k);
        let mut ref_out = vec![0.0f32; m * n];
        let mut ref_res = vec![0.0f32; m * n];
        for mi in 0..m {
            for ni in 0..n {
                let mut s = 0.0f64;
                for ki in 0..k {
                    s += (x_f32[mi * k + ki] as f64) * (w_deq[ni * k + ki] as f64);
                }
                ref_out[mi * n + ni] = s as f32;
                ref_res[mi * n + ni] = (s + res_f32[mi * n + ni] as f64) as f32;
            }
        }

        let d_w = DevBuf::from_slice(&rt, &planes);
        let d_x = DevBuf::from_slice(&rt, &x_bf16);
        let d_res = DevBuf::from_slice(&rt, &res_f32);
        let d_y = DevBuf::alloc(&rt, m * n * 4);
        let scratch_bytes = nvfp4_prefill_scratch_bytes(m as u32, k as u32);
        let d_scratch = DevBuf::alloc(&rt, scratch_bytes);

        lib.nvfp4_prefill_gemm(
            rt.compute_stream,
            NvFp4PrefillGemmParams {
                x: d_x.ptr,
                x_dtype: DType::Bf16,
                ld_x: 0,
                w: d_w.ptr,
                w_scale_ptr: 0,
                w_scale,
                residual: 0,
                residual_dtype: DType::F32,
                add_residual: false,
                y: d_y.ptr,
                y_dtype: DType::F32,
                ld_y: 0,
                scratch: d_scratch.ptr,
                scratch_bytes,
                m: m as u32,
                n: n as u32,
                k: k as u32,
                single_term_fast: false,
                enable_pdl: true,
            },
        )
        .unwrap();
        rt.blocking_sync_compute().unwrap();
        let got = d_y.to_vec::<f32>(m * n);
        let (cos, _) = cos_sim_and_rel_rms(&got, &ref_out);
        assert!(cos >= 0.9999, "prefill ({m},{n},{k}) cos_sim={cos}");

        lib.nvfp4_prefill_gemm(
            rt.compute_stream,
            NvFp4PrefillGemmParams {
                x: d_x.ptr,
                x_dtype: DType::Bf16,
                ld_x: 0,
                w: d_w.ptr,
                w_scale_ptr: 0,
                w_scale,
                residual: d_res.ptr,
                residual_dtype: DType::F32,
                add_residual: true,
                y: d_y.ptr,
                y_dtype: DType::F32,
                ld_y: 0,
                scratch: d_scratch.ptr,
                scratch_bytes,
                m: m as u32,
                n: n as u32,
                k: k as u32,
                single_term_fast: false,
                enable_pdl: true,
            },
        )
        .unwrap();
        rt.blocking_sync_compute().unwrap();
        let got_res = d_y.to_vec::<f32>(m * n);
        let (cos_r, _) = cos_sim_and_rel_rms(&got_res, &ref_res);
        assert!(
            cos_r >= 0.9999,
            "prefill residual ({m},{n},{k}) cos_sim={cos_r}"
        );

        if n.is_multiple_of(128) && k.is_multiple_of(256) {
            lib.nvfp4_prefill_gemm(
                rt.compute_stream,
                NvFp4PrefillGemmParams {
                    x: d_x.ptr,
                    x_dtype: DType::Bf16,
                    ld_x: 0,
                    w: d_w.ptr,
                    w_scale_ptr: 0,
                    w_scale,
                    residual: 0,
                    residual_dtype: DType::F32,
                    add_residual: false,
                    y: d_y.ptr,
                    y_dtype: DType::F32,
                    ld_y: 0,
                    scratch: d_scratch.ptr,
                    scratch_bytes,
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    single_term_fast: true,
                    enable_pdl: true,
                },
            )
            .unwrap();
            rt.blocking_sync_compute().unwrap();
            let got_1t = d_y.to_vec::<f32>(m * n);
            let (cos_1t, _) = cos_sim_and_rel_rms(&got_1t, &ref_out);
            assert!(
                cos_1t >= 0.994,
                "prefill 1term ({m},{n},{k}) cos_sim={cos_1t}"
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn cpu_ref_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    gate: Option<&[f32]>,
    num_q: usize,
    kv_len: usize,
    n_head: usize,
    n_kv: usize,
    hd: usize,
    pos0: usize,
    window: usize,
    scale: f32,
    causal: bool,
) -> Vec<f32> {
    let g = n_head / n_kv;
    let mut out = vec![0.0f32; num_q * n_head * hd];
    for qi in 0..num_q {
        let pos = pos0 + qi;
        let hi = if causal {
            (pos + 1).min(kv_len)
        } else {
            kv_len
        };
        let lo = if window > 0 && pos + 1 > window {
            pos + 1 - window
        } else {
            0
        };
        for h in 0..n_head {
            let kvh = h / g;
            let q_base = (qi * n_head + h) * hd;
            if lo >= hi {
                continue;
            }
            let mut scores = Vec::with_capacity(hi - lo);
            let mut m = f64::NEG_INFINITY;
            for key in lo..hi {
                let k_base = (key * n_kv + kvh) * hd;
                let mut dot = 0.0f64;
                for d in 0..hd {
                    dot += (q[q_base + d] as f64) * (k[k_base + d] as f64);
                }
                let s = dot * (scale as f64);
                m = m.max(s);
                scores.push((key, s));
            }
            let mut l = 0.0f64;
            let mut acc = vec![0.0f64; hd];
            for &(key, s) in &scores {
                let p = (s - m).exp();
                l += p;
                let v_base = (key * n_kv + kvh) * hd;
                for d in 0..hd {
                    acc[d] += p * (v[v_base + d] as f64);
                }
            }
            for d in 0..hd {
                let mut val = acc[d] / l;
                if let Some(gt) = gate {
                    val *= sigmoid_f64(gt[q_base + d] as f64);
                }
                out[q_base + d] = val as f32;
            }
        }
    }
    out
}

#[test]
fn test_hybrid_swa_nvfp4_int8_and_farkv_spill_parity() {
    let rt = CudaRuntime::new(0).expect("SM120 GPU required");
    assert!(rt.info.is_sm120(), "SM120 GPU required");
    let lib = KernelLibrary::load(&rt, None).unwrap();
    let mut seed = 0x55aa_1122_3344_7788u64;

    assert_eq!(hybrid_kv_cell_bytes(HybridKvFormat::NvFp4, 2, 128), 144);

    {
        let n_head = 16usize;
        let n_kv = 2usize;
        let hd = 128usize;
        let window = 2048usize;
        let ring = hybrid_swa_ring_cells(window as u32, 32) as usize;
        let total_ctx = 2400usize;
        let q_len = 8usize;
        let scale = 1.0f32 / (hd as f32).sqrt();

        let mut k_all = vec![0.0f32; total_ctx * n_kv * hd];
        let mut v_all = vec![0.0f32; total_ctx * n_kv * hd];
        let mut q_f32 = vec![0.0f32; q_len * n_head * hd];
        for v in &mut k_all {
            *v = lcg_f32(&mut seed) * 0.7;
        }
        for v in &mut v_all {
            *v = lcg_f32(&mut seed) * 0.7;
        }
        for v in &mut q_f32 {
            *v = lcg_f32(&mut seed) * 0.7;
        }

        let cell_b = hybrid_kv_cell_bytes(HybridKvFormat::Fp16, n_kv as u32, hd as u32);
        let d_kc = DevBuf::alloc(&rt, ring * cell_b);
        let d_vc = DevBuf::alloc(&rt, ring * cell_b);
        let d_kin = DevBuf::from_slice(&rt, &k_all);
        let d_vin = DevBuf::from_slice(&rt, &v_all);

        for chunk_start in (0..total_ctx).step_by(600) {
            let len = (total_ctx - chunk_start).min(600);
            let off_bytes = (chunk_start * n_kv * hd * 4) as u64;
            lib.hybrid_kv_append(
                rt.compute_stream,
                HybridKvAppendParams {
                    k_in: d_kin.ptr + off_bytes,
                    v_in: d_vin.ptr + off_bytes,
                    in_dtype: DType::F32,
                    k_cache: d_kc.ptr,
                    v_cache: d_vc.ptr,
                    positions: 0,
                    num_tokens: len as u32,
                    num_kv_heads: n_kv as u32,
                    head_dim: hd as u32,
                    k_in_stride: 0,
                    v_in_stride: 0,
                    k_cell_stride: 0,
                    v_cell_stride: 0,
                    start_pos: chunk_start as u32,
                    kv_base_pos: 0,
                    ring_cells: ring as u32,
                    kv_format: HybridKvFormat::Fp16,
                    enable_pdl: true,
                },
            )
            .unwrap();
        }

        let pos0 = total_ctx - q_len;
        let d_q = DevBuf::from_slice(&rt, &q_f32);
        let d_out_dec = DevBuf::alloc(&rt, q_len * n_head * hd * 4);
        let d_out_prm = DevBuf::alloc(&rt, q_len * n_head * hd * 4);
        let scratch_b =
            hybrid_decode_attn_scratch_bytes(q_len as u32, n_head as u32, hd as u32, 256);
        let d_scratch = DevBuf::alloc(&rt, scratch_b);

        lib.hybrid_decode_attn(
            rt.compute_stream,
            HybridDecodeAttnParams {
                q: d_q.ptr,
                q_dtype: DType::F32,
                k_cache: d_kc.ptr,
                v_cache: d_vc.ptr,
                positions: 0,
                acc_o: 0,
                acc_ml: 0,
                gate: 0,
                gate_dtype: DType::F32,
                out: d_out_dec.ptr,
                out_dtype: DType::F32,
                scratch: d_scratch.ptr,
                scratch_bytes: scratch_b,
                num_queries: q_len as u32,
                num_q_heads: n_head as u32,
                num_kv_heads: n_kv as u32,
                head_dim: hd as u32,
                q_stride: 0,
                gate_stride: 0,
                k_cell_stride: 0,
                v_cell_stride: 0,
                default_pos0: pos0 as u32,
                kv_base_pos: 0,
                ring_cells: ring as u32,
                window: window as u32,
                key_lo: 0,
                key_hi: total_ctx as u32,
                scale,
                num_splits: 0,
                kv_format: HybridKvFormat::Fp16,
                pass_flags: HYBRID_ATTN_PASS_SINGLE,
                causal: true,
                enable_pdl: true,
            },
        )
        .unwrap();

        lib.hybrid_prompt_attn(
            rt.compute_stream,
            HybridPromptAttnParams {
                q: d_q.ptr,
                q_dtype: DType::F32,
                k_cache: d_kc.ptr,
                v_cache: d_vc.ptr,
                positions: 0,
                acc_o: 0,
                acc_ml: 0,
                gate: 0,
                gate_dtype: DType::F32,
                out: d_out_prm.ptr,
                out_dtype: DType::F32,
                num_queries: q_len as u32,
                num_q_heads: n_head as u32,
                num_kv_heads: n_kv as u32,
                head_dim: hd as u32,
                q_stride: 0,
                gate_stride: 0,
                k_cell_stride: 0,
                v_cell_stride: 0,
                pos0: pos0 as u32,
                kv_base_pos: 0,
                ring_cells: ring as u32,
                window: window as u32,
                key_lo: 0,
                key_hi: total_ctx as u32,
                scale,
                kv_format: HybridKvFormat::Fp16,
                pass_flags: HYBRID_ATTN_PASS_SINGLE,
                causal: true,
                enable_pdl: true,
            },
        )
        .unwrap();
        rt.blocking_sync_compute().unwrap();

        let ref_swa = cpu_ref_attention(
            &q_f32, &k_all, &v_all, None, q_len, total_ctx, n_head, n_kv, hd, pos0, window, scale,
            true,
        );
        let (_, rms_dec) = cos_sim_and_rel_rms(&d_out_dec.to_vec::<f32>(ref_swa.len()), &ref_swa);
        let (_, rms_prm) = cos_sim_and_rel_rms(&d_out_prm.to_vec::<f32>(ref_swa.len()), &ref_swa);
        assert!(rms_dec <= 0.002, "SWA-2048 decode rel_rms={rms_dec}");
        assert!(rms_prm <= 0.002, "SWA-2048 prompt rel_rms={rms_prm}");
    }

    for &(fmt, hd, n_head, n_kv) in &[
        (HybridKvFormat::NvFp4, 128usize, 16usize, 2usize),
        (HybridKvFormat::Int8, 256usize, 16usize, 4usize),
    ] {
        let ctx = 384usize;
        let q_len = 4usize;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut k_f32 = vec![0.0f32; ctx * n_kv * hd];
        let mut v_f32 = vec![0.0f32; ctx * n_kv * hd];
        let mut q_f32 = vec![0.0f32; q_len * n_head * hd];
        let mut gate_f32 = vec![0.0f32; q_len * n_head * hd];
        for v in &mut k_f32 {
            *v = lcg_f32(&mut seed) * 0.45;
        }
        for v in &mut v_f32 {
            *v = lcg_f32(&mut seed) * 0.25;
        }
        for v in &mut q_f32 {
            *v = lcg_f32(&mut seed) * 0.45;
        }
        for v in &mut gate_f32 {
            *v = lcg_f32(&mut seed);
        }

        let cell_b = hybrid_kv_cell_bytes(fmt, n_kv as u32, hd as u32);
        let d_kc = DevBuf::alloc(&rt, ctx * cell_b);
        let d_vc = DevBuf::alloc(&rt, ctx * cell_b);
        let d_kin = DevBuf::from_slice(&rt, &k_f32);
        let d_vin = DevBuf::from_slice(&rt, &v_f32);
        lib.hybrid_kv_append(
            rt.compute_stream,
            HybridKvAppendParams {
                k_in: d_kin.ptr,
                v_in: d_vin.ptr,
                in_dtype: DType::F32,
                k_cache: d_kc.ptr,
                v_cache: d_vc.ptr,
                positions: 0,
                num_tokens: ctx as u32,
                num_kv_heads: n_kv as u32,
                head_dim: hd as u32,
                k_in_stride: 0,
                v_in_stride: 0,
                k_cell_stride: 0,
                v_cell_stride: 0,
                start_pos: 0,
                kv_base_pos: 0,
                ring_cells: 0,
                kv_format: fmt,
                enable_pdl: true,
            },
        )
        .unwrap();

        let pos0 = ctx - q_len;
        let d_q = DevBuf::from_slice(&rt, &q_f32);
        let d_gate = DevBuf::from_slice(&rt, &gate_f32);
        let d_out_single = DevBuf::alloc(&rt, q_len * n_head * hd * 4);
        let d_out_prompt_single = DevBuf::alloc(&rt, q_len * n_head * hd * 4);
        let d_out_prompt_split = DevBuf::alloc(&rt, q_len * n_head * hd * 4);
        let scratch_b =
            hybrid_decode_attn_scratch_bytes(q_len as u32, n_head as u32, hd as u32, 256);
        let d_scratch = DevBuf::alloc(&rt, scratch_b);
        let (acc_o_b, acc_ml_b) = hybrid_attn_accum_bytes(q_len as u32, n_head as u32, hd as u32);
        let d_acc_o = DevBuf::alloc(&rt, acc_o_b);
        let d_acc_ml = DevBuf::alloc(&rt, acc_ml_b);

        let base_dec = HybridDecodeAttnParams {
            q: d_q.ptr,
            q_dtype: DType::F32,
            k_cache: d_kc.ptr,
            v_cache: d_vc.ptr,
            positions: 0,
            acc_o: d_acc_o.ptr,
            acc_ml: d_acc_ml.ptr,
            gate: d_gate.ptr,
            gate_dtype: DType::F32,
            out: d_out_single.ptr,
            out_dtype: DType::F32,
            scratch: d_scratch.ptr,
            scratch_bytes: scratch_b,
            num_queries: q_len as u32,
            num_q_heads: n_head as u32,
            num_kv_heads: n_kv as u32,
            head_dim: hd as u32,
            q_stride: 0,
            gate_stride: 0,
            k_cell_stride: 0,
            v_cell_stride: 0,
            default_pos0: pos0 as u32,
            kv_base_pos: 0,
            ring_cells: 0,
            window: 0,
            key_lo: 0,
            key_hi: ctx as u32,
            scale,
            num_splits: 0,
            kv_format: fmt,
            pass_flags: HYBRID_ATTN_PASS_SINGLE,
            causal: true,
            enable_pdl: true,
        };
        lib.hybrid_decode_attn(rt.compute_stream, base_dec).unwrap();

        let base_prm = HybridPromptAttnParams {
            q: d_q.ptr,
            q_dtype: DType::F32,
            k_cache: d_kc.ptr,
            v_cache: d_vc.ptr,
            positions: 0,
            acc_o: d_acc_o.ptr,
            acc_ml: d_acc_ml.ptr,
            gate: d_gate.ptr,
            gate_dtype: DType::F32,
            out: d_out_prompt_single.ptr,
            out_dtype: DType::F32,
            num_queries: q_len as u32,
            num_q_heads: n_head as u32,
            num_kv_heads: n_kv as u32,
            head_dim: hd as u32,
            q_stride: 0,
            gate_stride: 0,
            k_cell_stride: 0,
            v_cell_stride: 0,
            pos0: pos0 as u32,
            kv_base_pos: 0,
            ring_cells: 0,
            window: 0,
            key_lo: 0,
            key_hi: ctx as u32,
            scale,
            kv_format: fmt,
            pass_flags: HYBRID_ATTN_PASS_SINGLE,
            causal: true,
            enable_pdl: true,
        };
        lib.hybrid_prompt_attn(rt.compute_stream, base_prm).unwrap();

        let ranges = [
            (0u32, 128u32, HYBRID_ATTN_PASS_INIT),
            (128u32, 256u32, 0u32),
            (256u32, 384u32, HYBRID_ATTN_PASS_FINALIZE),
        ];
        for (lo, hi, flags) in ranges {
            let mut p = base_prm;
            p.out = d_out_prompt_split.ptr;
            p.key_lo = lo;
            p.key_hi = hi;
            p.pass_flags = flags;
            lib.hybrid_prompt_attn(rt.compute_stream, p).unwrap();
        }
        rt.blocking_sync_compute().unwrap();

        let got_dec_single = d_out_single.to_vec::<f32>(q_len * n_head * hd);
        let got_prm_single = d_out_prompt_single.to_vec::<f32>(q_len * n_head * hd);
        let got_prm_split = d_out_prompt_split.to_vec::<f32>(q_len * n_head * hd);

        let host_k_packed = d_kc.to_vec::<u8>(ctx * cell_b);
        let host_v_packed = d_vc.to_vec::<u8>(ctx * cell_b);

        let decode_packed_kv = |packed: &[u8]| -> Vec<f32> {
            let mut out = vec![0.0f32; ctx * n_kv * hd];
            for c in 0..ctx {
                let cell = &packed[c * cell_b..(c + 1) * cell_b];
                match fmt {
                    HybridKvFormat::NvFp4 => {
                        let rb = hd / 2;
                        for h in 0..n_kv {
                            for g16 in 0..(hd / 16) {
                                let sb = cell[n_kv * rb + h * (hd / 16) + g16];
                                let sc = ue4m3_to_f32(sb);
                                for j in 0..8 {
                                    let cb = cell[h * rb + g16 * 8 + j];
                                    out[(c * n_kv + h) * hd + g16 * 16 + 2 * j] =
                                        e2m1_to_f32(cb & 0x0f) * sc;
                                    out[(c * n_kv + h) * hd + g16 * 16 + 2 * j + 1] =
                                        e2m1_to_f32(cb >> 4) * sc;
                                }
                            }
                        }
                    }
                    HybridKvFormat::Int8 => {
                        let sc_off = n_kv * hd;
                        for h in 0..n_kv {
                            for g64 in 0..(hd / 64) {
                                let sidx = sc_off + (h * (hd / 64) + g64) * 2;
                                let h16 = u16::from_le_bytes([cell[sidx], cell[sidx + 1]]);
                                let sign = if (h16 & 0x8000) != 0 { -1.0f32 } else { 1.0f32 };
                                let exp = ((h16 >> 10) & 0x1f) as i32;
                                let mant = (h16 & 0x03ff) as f32;
                                let sc = if exp == 0 {
                                    sign * (mant / 1024.0) * 2.0f32.powi(-14)
                                } else {
                                    sign * (1.0 + mant / 1024.0) * 2.0f32.powi(exp - 15)
                                };
                                for j in 0..64 {
                                    let q = cell[h * hd + g64 * 64 + j] as i8;
                                    out[(c * n_kv + h) * hd + g64 * 64 + j] = (q as f32) * sc;
                                }
                            }
                        }
                    }
                    HybridKvFormat::Fp16 => unreachable!(),
                }
            }
            out
        };
        let k_deq = decode_packed_kv(&host_k_packed);
        let v_deq = decode_packed_kv(&host_v_packed);
        let (cos_k_pack, _) = cos_sim_and_rel_rms(&k_deq, &k_f32);
        let (cos_v_pack, _) = cos_sim_and_rel_rms(&v_deq, &v_f32);
        let min_pack_cos = if fmt == HybridKvFormat::NvFp4 {
            0.992
        } else {
            0.9999
        };
        assert!(
            cos_k_pack >= min_pack_cos && cos_v_pack >= min_pack_cos,
            "{fmt:?} pack cos k={cos_k_pack} v={cos_v_pack}"
        );

        let mut pinned_k = PinnedHostMmap::alloc_and_register(&rt, 256 * cell_b, 0).unwrap();
        let mut pinned_v = PinnedHostMmap::alloc_and_register(&rt, 256 * cell_b, 0).unwrap();
        pinned_k.as_mut_slice()[..256 * cell_b].copy_from_slice(&host_k_packed[..256 * cell_b]);
        pinned_v.as_mut_slice()[..256 * cell_b].copy_from_slice(&host_v_packed[..256 * cell_b]);

        let stage_cap = 128 * cell_b;
        let d_sk0 = DevBuf::alloc(&rt, stage_cap);
        let d_sk1 = DevBuf::alloc(&rt, stage_cap);
        let d_sv0 = DevBuf::alloc(&rt, stage_cap);
        let d_sv1 = DevBuf::alloc(&rt, stage_cap);
        let d_res_k = DevBuf::from_slice(&rt, &host_k_packed[256 * cell_b..]);
        let d_res_v = DevBuf::from_slice(&rt, &host_v_packed[256 * cell_b..]);
        let d_out_farkv = DevBuf::alloc(&rt, q_len * n_head * hd * 4);

        let far_spans = [
            FarKvHostSpan {
                k_host: pinned_k.as_slice().as_ptr(),
                v_host: pinned_v.as_slice().as_ptr(),
                kv_base_pos: 0,
                num_cells: 128,
                cell_bytes: cell_b,
            },
            FarKvHostSpan {
                k_host: unsafe { pinned_k.as_slice::<u8>().as_ptr().add(128 * cell_b) },
                v_host: unsafe { pinned_v.as_slice::<u8>().as_ptr().add(128 * cell_b) },
                kv_base_pos: 128,
                num_cells: 128,
                cell_bytes: cell_b,
            },
        ];
        let mut staged_base = base_dec;
        staged_base.out = d_out_farkv.ptr;
        lib.hybrid_farkv_staged_decode_attn(
            FarKvDoubleBufferDecodeParams {
                base: staged_base,
                stage_k: [d_sk0.ptr, d_sk1.ptr],
                stage_v: [d_sv0.ptr, d_sv1.ptr],
                stage_cap_bytes: stage_cap,
                resident_k: d_res_k.ptr,
                resident_v: d_res_v.ptr,
                resident_base_pos: 256,
                resident_key_lo: 256,
                resident_key_hi: 384,
            },
            &far_spans,
        )
        .unwrap();
        rt.blocking_sync_compute().unwrap();
        let got_farkv = d_out_farkv.to_vec::<f32>(q_len * n_head * hd);

        let ref_out = cpu_ref_attention(
            &q_f32,
            &k_deq,
            &v_deq,
            Some(&gate_f32),
            q_len,
            ctx,
            n_head,
            n_kv,
            hd,
            pos0,
            0,
            scale,
            true,
        );

        let (_, rms_dec) = cos_sim_and_rel_rms(&got_dec_single, &ref_out);
        let (_, rms_prm) = cos_sim_and_rel_rms(&got_prm_single, &ref_out);
        let (_, rms_farkv) = cos_sim_and_rel_rms(&got_farkv, &ref_out);
        let (_, rms_farkv_vs_single) = cos_sim_and_rel_rms(&got_farkv, &got_dec_single);
        let (_, rms_psplit_vs_single) = cos_sim_and_rel_rms(&got_prm_split, &got_prm_single);

        assert!(rms_dec <= 0.002, "{fmt:?} hd={hd} decode rel_rms={rms_dec}");
        assert!(rms_prm <= 0.002, "{fmt:?} hd={hd} prompt rel_rms={rms_prm}");
        assert!(
            rms_farkv <= 0.002,
            "{fmt:?} hd={hd} FarKv rel_rms={rms_farkv}"
        );
        assert!(
            rms_farkv_vs_single < 1e-5,
            "{fmt:?} hd={hd} FarKv 3-pass split vs single rel_rms={rms_farkv_vs_single}"
        );
        assert!(
            rms_psplit_vs_single < 5e-4,
            "{fmt:?} hd={hd} prompt 3-pass split vs single rel_rms={rms_psplit_vs_single}"
        );
    }
}

#[test]
fn test_dflash2_primitives_and_single_cuda_graph_capture_parity() {
    let rt = CudaRuntime::new(0).expect("SM120 GPU required");
    assert!(rt.info.is_sm120(), "SM120 GPU required");
    let lib = KernelLibrary::load(&rt, None).unwrap();
    let mut seed = 0x4242_1337_cafe_babeu64;

    for &(w_block, hd) in &[(8usize, 128usize), (16usize, 256usize)] {
        let hidden = 256usize;
        let conv_group = 64usize;
        let groups = hidden / conv_group;
        let n_head = if hd == 128 { 8usize } else { 4usize };
        let n_kv = 2usize;
        let rot = hd / 2;
        let ring_cap = 128usize;
        let window = 64usize;
        let vocab = 128usize;
        let eps = 1e-5f32;
        let theta = 10000.0f32;
        let scale = 1.0f32 / (hd as f32).sqrt();

        let mut embed_bf16 = vec![0u16; vocab * hidden];
        let mut mask_bf16 = vec![0u16; hidden];
        let mut anchor_nw = vec![0.0f32; hidden];
        let mut tap_nw = vec![0.0f32; hidden];
        let mut final_nw = vec![0.0f32; hidden];
        let mut conv_base = vec![0.0f32; 4 * hidden];
        let mut dyn_bf16 = vec![0u16; w_block * 4 * groups];
        let mut q_proj_bf16 = vec![0u16; w_block * n_head * hd];
        let mut k_proj_bf16 = vec![0u16; w_block * n_kv * hd];
        let mut v_proj_bf16 = vec![0u16; w_block * n_kv * hd];
        let mut k_ctx_bf16 = vec![0u16; w_block * n_kv * hd];
        let mut v_ctx_bf16 = vec![0u16; w_block * n_kv * hd];
        let mut q_nw = vec![0.0f32; hd];
        let mut k_nw = vec![0.0f32; hd];
        let mut tap0_bf16 = vec![0u16; w_block * hidden];
        let mut tap1_bf16 = vec![0u16; w_block * hidden];

        for v in &mut embed_bf16 {
            *v = f32_to_bf16_bits(lcg_f32(&mut seed));
        }
        for v in &mut mask_bf16 {
            *v = f32_to_bf16_bits(lcg_f32(&mut seed));
        }
        for v in &mut anchor_nw {
            *v = 0.8 + 0.4 * lcg_f32(&mut seed).abs();
        }
        for v in &mut tap_nw {
            *v = 0.9 + 0.2 * lcg_f32(&mut seed).abs();
        }
        for v in &mut final_nw {
            *v = 0.85 + 0.3 * lcg_f32(&mut seed).abs();
        }
        for v in &mut conv_base {
            *v = lcg_f32(&mut seed) * 0.4;
        }
        for v in &mut dyn_bf16 {
            *v = f32_to_bf16_bits(lcg_f32(&mut seed) * 0.3);
        }
        for v in &mut q_proj_bf16 {
            *v = f32_to_bf16_bits(lcg_f32(&mut seed) * 0.6);
        }
        for v in &mut k_proj_bf16 {
            *v = f32_to_bf16_bits(lcg_f32(&mut seed) * 0.6);
        }
        for v in &mut v_proj_bf16 {
            *v = f32_to_bf16_bits(lcg_f32(&mut seed) * 0.6);
        }
        for v in &mut k_ctx_bf16 {
            *v = f32_to_bf16_bits(lcg_f32(&mut seed) * 0.3);
        }
        for v in &mut v_ctx_bf16 {
            *v = f32_to_bf16_bits(lcg_f32(&mut seed) * 0.3);
        }
        for v in &mut q_nw {
            *v = 0.9 + 0.2 * lcg_f32(&mut seed).abs();
        }
        for v in &mut k_nw {
            *v = 0.9 + 0.2 * lcg_f32(&mut seed).abs();
        }
        for v in &mut tap0_bf16 {
            *v = f32_to_bf16_bits(lcg_f32(&mut seed) * 0.5);
        }
        for v in &mut tap1_bf16 {
            *v = f32_to_bf16_bits(lcg_f32(&mut seed) * 0.5);
        }

        let d_embed = DevBuf::from_slice(&rt, &embed_bf16);
        let d_mask = DevBuf::from_slice(&rt, &mask_bf16);
        let d_anchor_nw = DevBuf::from_slice(&rt, &anchor_nw);
        let d_tap_nw = DevBuf::from_slice(&rt, &tap_nw);
        let d_final_nw = DevBuf::from_slice(&rt, &final_nw);
        let d_conv_base = DevBuf::from_slice(&rt, &conv_base);
        let d_dyn = DevBuf::from_slice(&rt, &dyn_bf16);
        let d_qin = DevBuf::from_slice(&rt, &q_proj_bf16);
        let d_kin = DevBuf::from_slice(&rt, &k_proj_bf16);
        let d_vin = DevBuf::from_slice(&rt, &v_proj_bf16);
        let d_kctx = DevBuf::from_slice(&rt, &k_ctx_bf16);
        let d_vctx = DevBuf::from_slice(&rt, &v_ctx_bf16);
        let d_qnw = DevBuf::from_slice(&rt, &q_nw);
        let d_knw = DevBuf::from_slice(&rt, &k_nw);
        let d_tap0 = DevBuf::from_slice(&rt, &tap0_bf16);
        let d_tap1 = DevBuf::from_slice(&rt, &tap1_bf16);

        let d_anchor_tok = DevBuf::from_slice(&rt, &[5u32]);
        let d_pos0 = DevBuf::from_slice(&rt, &[0u32]);
        let d_min_pos = DevBuf::from_slice(&rt, &[0u32]);

        let d_tap_acc = DevBuf::alloc(&rt, w_block * hidden * 4);
        let d_block_x = DevBuf::alloc(&rt, w_block * hidden * 2);
        let d_positions = DevBuf::alloc(&rt, w_block * 4);
        let d_preconv = DevBuf::alloc(&rt, w_block * hidden * 2);
        let d_q_rot = DevBuf::alloc(&rt, w_block * n_head * hd * 4);
        let d_k_ring = DevBuf::alloc(&rt, ring_cap * n_kv * hd * 2);
        let d_v_ring = DevBuf::alloc(&rt, ring_cap * n_kv * hd * 2);
        let d_attn_out = DevBuf::alloc(&rt, w_block * n_head * hd * 2);
        let d_postconv = DevBuf::alloc(&rt, w_block * hidden * 2);
        let d_draft_out = DevBuf::alloc(&rt, (w_block - 1) * hidden * 4);

        let graph = CapturedGraph::capture(
            &rt,
            rt.compute_stream,
            CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            |s| {
                lib.dflash2_window_gather(
                    s,
                    DFlash2WindowGatherParams {
                        src: d_tap0.ptr,
                        src_dtype: DType::Bf16,
                        row_indices: 0,
                        norm_weight: 0,
                        dst: d_tap_acc.ptr,
                        dst_dtype: DType::F32,
                        num_rows: w_block as u32,
                        hidden_size: hidden as u32,
                        src_row_offset: 0,
                        src_stride: 0,
                        dst_col_offset: 0,
                        dst_stride: 0,
                        eps,
                        apply_norm: false,
                        accumulate: false,
                        enable_pdl: true,
                    },
                )?;
                lib.dflash2_window_gather(
                    s,
                    DFlash2WindowGatherParams {
                        src: d_tap1.ptr,
                        src_dtype: DType::Bf16,
                        row_indices: 0,
                        norm_weight: d_tap_nw.ptr,
                        dst: d_tap_acc.ptr,
                        dst_dtype: DType::F32,
                        num_rows: w_block as u32,
                        hidden_size: hidden as u32,
                        src_row_offset: 0,
                        src_stride: 0,
                        dst_col_offset: 0,
                        dst_stride: 0,
                        eps,
                        apply_norm: true,
                        accumulate: true,
                        enable_pdl: true,
                    },
                )?;
                lib.dflash2_prepare_block_inputs(
                    s,
                    DFlash2PrepareBlockInputsParams {
                        embed_table: d_embed.ptr,
                        embed_format: DFlash2EmbedFormat::Bf16,
                        embed_scale_ptr: 0,
                        embed_scale: 1.0,
                        mask_embed: d_mask.ptr,
                        mask_dtype: DType::Bf16,
                        anchor_tokens_dev: d_anchor_tok.ptr,
                        pos0_dev: d_pos0.ptr,
                        anchor_norm_weight: d_anchor_nw.ptr,
                        out_x: d_block_x.ptr,
                        out_dtype: DType::Bf16,
                        out_positions: d_positions.ptr,
                        num_segments: 1,
                        block_len: w_block as u32,
                        hidden_size: hidden as u32,
                        vocab_size: vocab as u32,
                        default_anchor_token: 0,
                        default_pos0: 0,
                        eps,
                        enable_pdl: true,
                    },
                )?;
                lib.dflash2_dyn_conv2(
                    s,
                    DFlash2DynConv2Params {
                        x: d_block_x.ptr,
                        x_dtype: DType::Bf16,
                        prev_x: 0,
                        base: d_conv_base.ptr,
                        dyn_w: d_dyn.ptr,
                        dyn_dtype: DType::Bf16,
                        residual: 0,
                        residual_dtype: DType::Bf16,
                        out: d_preconv.ptr,
                        out_dtype: DType::Bf16,
                        total_rows: w_block as u32,
                        block_len: w_block as u32,
                        hidden_size: hidden as u32,
                        conv_group: conv_group as u32,
                        ld_x: 0,
                        ld_dyn: (4 * groups) as u32,
                        ld_res: 0,
                        ld_out: 0,
                        base_offset: 0,
                        dyn_col_offset: 0,
                        add_residual: false,
                        enable_pdl: true,
                    },
                )?;
                lib.dflash2_qk_prep(
                    s,
                    DFlash2QkPrepParams {
                        q_in: d_qin.ptr,
                        q_in_dtype: DType::Bf16,
                        k_in: d_kin.ptr,
                        v_in: d_vin.ptr,
                        kv_in_dtype: DType::Bf16,
                        k_add: d_kctx.ptr,
                        v_add: d_vctx.ptr,
                        kv_add_dtype: DType::Bf16,
                        q_norm: d_qnw.ptr,
                        k_norm: d_knw.ptr,
                        inv_freq: 0,
                        pos0_dev: d_pos0.ptr,
                        positions: 0,
                        q_out: d_q_rot.ptr,
                        q_out_dtype: DType::F32,
                        k_cache: d_k_ring.ptr,
                        v_cache: d_v_ring.ptr,
                        num_segments: 1,
                        block_len: w_block as u32,
                        num_q_heads: n_head as u32,
                        num_kv_heads: n_kv as u32,
                        head_dim: hd as u32,
                        rotary_dim: rot as u32,
                        q_in_stride: 0,
                        k_in_stride: 0,
                        v_in_stride: 0,
                        ring_cap: ring_cap as u32,
                        seg_kv_cell_stride: 0,
                        default_pos0: 0,
                        eps,
                        rope_theta: theta,
                        mscale: 1.0,
                        enable_pdl: true,
                    },
                )?;
                lib.dflash2_block_attn(
                    s,
                    DFlash2BlockAttnParams {
                        q: d_q_rot.ptr,
                        q_dtype: DType::F32,
                        k_cache: d_k_ring.ptr,
                        v_cache: d_v_ring.ptr,
                        pos0_dev: d_pos0.ptr,
                        min_pos_dev: d_min_pos.ptr,
                        intra_mask_dev: 0,
                        gate: 0,
                        gate_dtype: DType::Bf16,
                        out: d_attn_out.ptr,
                        out_dtype: DType::Bf16,
                        num_segments: 1,
                        block_len: w_block as u32,
                        num_q_heads: n_head as u32,
                        num_kv_heads: n_kv as u32,
                        head_dim: hd as u32,
                        q_stride: 0,
                        gate_stride: 0,
                        ring_cap: ring_cap as u32,
                        seg_kv_cell_stride: 0,
                        window: window as u32,
                        default_pos0: 0,
                        default_min_pos: 0,
                        scale,
                        mask_mode: DFlash2MaskMode::BlockBidirectional,
                        mask_per_segment: false,
                        shared_block_window: false,
                        enable_pdl: true,
                    },
                )?;
                lib.dflash2_dyn_conv2_add_bf16(
                    s,
                    DFlash2DynConv2Params {
                        x: d_attn_out.ptr,
                        x_dtype: DType::Bf16,
                        prev_x: 0,
                        base: d_conv_base.ptr,
                        dyn_w: d_dyn.ptr,
                        dyn_dtype: DType::Bf16,
                        residual: d_preconv.ptr,
                        residual_dtype: DType::Bf16,
                        out: d_postconv.ptr,
                        out_dtype: DType::Bf16,
                        total_rows: w_block as u32,
                        block_len: w_block as u32,
                        hidden_size: hidden as u32,
                        conv_group: conv_group as u32,
                        ld_x: (n_head * hd) as u32,
                        ld_dyn: (4 * groups) as u32,
                        ld_res: 0,
                        ld_out: 0,
                        base_offset: (2 * hidden) as u32,
                        dyn_col_offset: (2 * groups) as u32,
                        add_residual: true,
                        enable_pdl: true,
                    },
                )?;
                lib.dflash2_gather_draft_rows(
                    s,
                    DFlash2GatherDraftRowsParams {
                        block_hidden: d_postconv.ptr,
                        in_dtype: DType::Bf16,
                        norm_weight: d_final_nw.ptr,
                        out_draft: d_draft_out.ptr,
                        out_dtype: DType::F32,
                        num_segments: 1,
                        block_len: w_block as u32,
                        skip_anchor: 1,
                        hidden_size: hidden as u32,
                        eps,
                        enable_pdl: true,
                    },
                )
            },
        )
        .unwrap();

        let mut cpu_k_ring = vec![0.0f32; ring_cap * n_kv * hd];
        let mut cpu_v_ring = vec![0.0f32; ring_cap * n_kv * hd];

        for &(step_pos0, anchor_id) in
            &[(0usize, 5usize), (w_block, 19usize), (2 * w_block, 43usize)]
        {
            rt.copy_htod_sync(d_pos0.ptr, &[step_pos0 as u32]).unwrap();
            rt.copy_htod_sync(d_anchor_tok.ptr, &[anchor_id as u32])
                .unwrap();
            graph.launch(rt.compute_stream).unwrap();
            rt.blocking_sync_compute().unwrap();

            let got_taps = d_tap_acc.to_vec::<f32>(w_block * hidden);
            let mut ref_taps = vec![0.0f32; w_block * hidden];
            for r in 0..w_block {
                let mut sq = 0.0f64;
                for c in 0..hidden {
                    let v = bf16_bits_to_f32(tap0_bf16[r * hidden + c]) as f64
                        + bf16_bits_to_f32(tap1_bf16[r * hidden + c]) as f64;
                    sq += v * v;
                }
                let inv = 1.0 / (sq / (hidden as f64) + eps as f64).sqrt();
                for c in 0..hidden {
                    let v = bf16_bits_to_f32(tap0_bf16[r * hidden + c]) as f64
                        + bf16_bits_to_f32(tap1_bf16[r * hidden + c]) as f64;
                    ref_taps[r * hidden + c] = (v * inv * tap_nw[c] as f64) as f32;
                }
            }
            let (cos_tap, _) = cos_sim_and_rel_rms(&got_taps, &ref_taps);
            assert!(cos_tap >= 0.99999, "win_tap cos_sim={cos_tap}");

            let mut block_x_bf16 = vec![0u16; w_block * hidden];
            {
                let mut sq = 0.0f64;
                for c in 0..hidden {
                    let v = bf16_bits_to_f32(embed_bf16[anchor_id * hidden + c]) as f64;
                    sq += v * v;
                }
                let inv = 1.0 / (sq / (hidden as f64) + eps as f64).sqrt();
                for c in 0..hidden {
                    let v = bf16_bits_to_f32(embed_bf16[anchor_id * hidden + c]) as f64
                        * inv
                        * (anchor_nw[c] as f64);
                    block_x_bf16[c] = f32_to_bf16_bits(v as f32);
                }
                for t in 1..w_block {
                    for c in 0..hidden {
                        block_x_bf16[t * hidden + c] = mask_bf16[c];
                    }
                }
            }

            let mut preconv_bf16 = vec![0u16; w_block * hidden];
            for t in 0..w_block {
                for c in 0..hidden {
                    let g = c / conv_group;
                    let d0 = bf16_bits_to_f32(dyn_bf16[t * 4 * groups + g]);
                    let w0 = conv_base[c] + d0;
                    let mut acc = w0 * bf16_bits_to_f32(block_x_bf16[t * hidden + c]);
                    if t > 0 {
                        let d1 = bf16_bits_to_f32(dyn_bf16[t * 4 * groups + groups + g]);
                        let w1 = conv_base[hidden + c] + d1;
                        acc += w1 * bf16_bits_to_f32(block_x_bf16[(t - 1) * hidden + c]);
                    }
                    preconv_bf16[t * hidden + c] = f32_to_bf16_bits(acc);
                }
            }

            let mut q_rot = vec![0.0f32; w_block * n_head * hd];
            for t in 0..w_block {
                let pos = step_pos0 + t;
                let cell = pos % ring_cap;
                for h in 0..n_head {
                    let base = (t * n_head + h) * hd;
                    let mut sq = 0.0f64;
                    for d in 0..hd {
                        let v = bf16_bits_to_f32(q_proj_bf16[base + d]) as f64;
                        sq += v * v;
                    }
                    let inv = 1.0 / (sq / (hd as f64) + eps as f64).sqrt();
                    let mut normed = vec![0.0f32; hd];
                    for d in 0..hd {
                        normed[d] = (bf16_bits_to_f32(q_proj_bf16[base + d]) as f64
                            * inv
                            * q_nw[d] as f64) as f32;
                    }
                    let half = rot / 2;
                    for d in 0..hd {
                        if d < rot {
                            let i = if d < half { d } else { d - half };
                            let freq = theta.powf(-2.0 * (i as f32) / (rot as f32));
                            let ang = (pos as f32) * freq;
                            let (sn, cs) = ang.sin_cos();
                            q_rot[base + d] = if d < half {
                                normed[d] * cs - normed[d + half] * sn
                            } else {
                                normed[d] * cs + normed[d - half] * sn
                            };
                        } else {
                            q_rot[base + d] = normed[d];
                        }
                    }
                }
                for kvh in 0..n_kv {
                    let base = (t * n_kv + kvh) * hd;
                    let mut sq = 0.0f64;
                    let mut k_raw = vec![0.0f32; hd];
                    for d in 0..hd {
                        let kv = bf16_bits_to_f32(k_proj_bf16[base + d])
                            + bf16_bits_to_f32(k_ctx_bf16[base + d]);
                        k_raw[d] = kv;
                        sq += (kv as f64) * (kv as f64);
                    }
                    let inv = 1.0 / (sq / (hd as f64) + eps as f64).sqrt();
                    let mut normed = vec![0.0f32; hd];
                    for d in 0..hd {
                        normed[d] = (k_raw[d] as f64 * inv * k_nw[d] as f64) as f32;
                    }
                    let half = rot / 2;
                    for d in 0..hd {
                        let y = if d < rot {
                            let i = if d < half { d } else { d - half };
                            let freq = theta.powf(-2.0 * (i as f32) / (rot as f32));
                            let ang = (pos as f32) * freq;
                            let (sn, cs) = ang.sin_cos();
                            if d < half {
                                normed[d] * cs - normed[d + half] * sn
                            } else {
                                normed[d] * cs + normed[d - half] * sn
                            }
                        } else {
                            normed[d]
                        };
                        let vv = bf16_bits_to_f32(v_proj_bf16[base + d])
                            + bf16_bits_to_f32(v_ctx_bf16[base + d]);
                        cpu_k_ring[(cell * n_kv + kvh) * hd + d] = y;
                        cpu_v_ring[(cell * n_kv + kvh) * hd + d] = vv;
                    }
                }
            }

            let g_heads = n_head / n_kv;
            let mut attn_bf16 = vec![0u16; w_block * n_head * hd];
            let b_end = step_pos0 + w_block;
            for t in 0..w_block {
                let pos = step_pos0 + t;
                let lo = (pos + 1).saturating_sub(window);
                for h in 0..n_head {
                    let kvh = h / g_heads;
                    let q_base = (t * n_head + h) * hd;
                    let mut m = f64::NEG_INFINITY;
                    let mut scores = Vec::with_capacity(b_end - lo);
                    for key in lo..b_end {
                        let cell = key % ring_cap;
                        let k_base = (cell * n_kv + kvh) * hd;
                        let mut dot = 0.0f64;
                        for d in 0..hd {
                            dot += (q_rot[q_base + d] as f64) * (cpu_k_ring[k_base + d] as f64);
                        }
                        let s = dot * (scale as f64);
                        m = m.max(s);
                        scores.push((cell, s));
                    }
                    let mut l = 0.0f64;
                    let mut acc = vec![0.0f64; hd];
                    for &(cell, s) in &scores {
                        let p = (s - m).exp();
                        l += p;
                        let v_base = (cell * n_kv + kvh) * hd;
                        for d in 0..hd {
                            acc[d] += p * (cpu_v_ring[v_base + d] as f64);
                        }
                    }
                    for d in 0..hd {
                        attn_bf16[q_base + d] = f32_to_bf16_bits((acc[d] / l) as f32);
                    }
                }
            }

            let mut postconv_bf16 = vec![0u16; w_block * hidden];
            let ld_attn = n_head * hd;
            for t in 0..w_block {
                for c in 0..hidden {
                    let g = c / conv_group;
                    let d0 = bf16_bits_to_f32(dyn_bf16[t * 4 * groups + 2 * groups + g]);
                    let w0 = conv_base[2 * hidden + c] + d0;
                    let mut acc = w0 * bf16_bits_to_f32(attn_bf16[t * ld_attn + c]);
                    if t > 0 {
                        let d1 = bf16_bits_to_f32(dyn_bf16[t * 4 * groups + 3 * groups + g]);
                        let w1 = conv_base[3 * hidden + c] + d1;
                        acc += w1 * bf16_bits_to_f32(attn_bf16[(t - 1) * ld_attn + c]);
                    }
                    let res = bf16_bits_to_f32(preconv_bf16[t * hidden + c]);
                    postconv_bf16[t * hidden + c] = f32_to_bf16_bits(res + acc);
                }
            }

            let mut ref_draft = vec![0.0f32; (w_block - 1) * hidden];
            for dt in 0..(w_block - 1) {
                let t = dt + 1;
                let mut sq = 0.0f64;
                for c in 0..hidden {
                    let v = bf16_bits_to_f32(postconv_bf16[t * hidden + c]) as f64;
                    sq += v * v;
                }
                let inv = 1.0 / (sq / (hidden as f64) + eps as f64).sqrt();
                for c in 0..hidden {
                    let v = bf16_bits_to_f32(postconv_bf16[t * hidden + c]) as f64;
                    ref_draft[dt * hidden + c] = (v * inv * final_nw[c] as f64) as f32;
                }
            }

            let got_draft = d_draft_out.to_vec::<f32>((w_block - 1) * hidden);
            let (cos_d, _) = cos_sim_and_rel_rms(&got_draft, &ref_draft);
            assert!(
                cos_d >= 0.99995,
                "DFlash-2 graph replay w={w_block} hd={hd} step_pos0={step_pos0} cos_sim={cos_d}"
            );
        }

        if w_block == 8 {
            let tree_masks: [u32; 8] = [
                0b0000_0001,
                0b0000_0011,
                0b0000_0101,
                0b0000_1011,
                0b0001_0011,
                0b0010_0101,
                0b0100_1011,
                0b1001_0011,
            ];
            let d_masks = DevBuf::from_slice(&rt, &tree_masks);
            let d_tree_out = DevBuf::alloc(&rt, w_block * n_head * hd * 4);
            let step_pos0 = 2 * w_block;
            rt.copy_htod_sync(d_pos0.ptr, &[step_pos0 as u32]).unwrap();
            lib.dflash2_block_attn(
                rt.compute_stream,
                DFlash2BlockAttnParams {
                    q: d_q_rot.ptr,
                    q_dtype: DType::F32,
                    k_cache: d_k_ring.ptr,
                    v_cache: d_v_ring.ptr,
                    pos0_dev: d_pos0.ptr,
                    min_pos_dev: d_min_pos.ptr,
                    intra_mask_dev: d_masks.ptr,
                    gate: 0,
                    gate_dtype: DType::F32,
                    out: d_tree_out.ptr,
                    out_dtype: DType::F32,
                    num_segments: 1,
                    block_len: w_block as u32,
                    num_q_heads: n_head as u32,
                    num_kv_heads: n_kv as u32,
                    head_dim: hd as u32,
                    q_stride: 0,
                    gate_stride: 0,
                    ring_cap: ring_cap as u32,
                    seg_kv_cell_stride: 0,
                    window: window as u32,
                    default_pos0: 0,
                    default_min_pos: 0,
                    scale,
                    mask_mode: DFlash2MaskMode::CustomBitmask,
                    mask_per_segment: false,
                    shared_block_window: false,
                    enable_pdl: true,
                },
            )
            .unwrap();
            rt.blocking_sync_compute().unwrap();
            let got_tree = d_tree_out.to_vec::<f32>(w_block * n_head * hd);
            let q_rot_host = d_q_rot.to_vec::<f32>(w_block * n_head * hd);
            let g_heads = n_head / n_kv;
            let mut ref_tree = vec![0.0f32; w_block * n_head * hd];
            for (t, &tmask) in tree_masks.iter().enumerate().take(w_block) {
                let pos = step_pos0 + t;
                let lo = (pos + 1).saturating_sub(window);
                for h in 0..n_head {
                    let kvh = h / g_heads;
                    let q_base = (t * n_head + h) * hd;
                    let mut m = f64::NEG_INFINITY;
                    let mut scores = Vec::new();
                    for key in lo..(step_pos0 + w_block) {
                        let visible = if key < step_pos0 {
                            true
                        } else {
                            ((tmask >> (key - step_pos0)) & 1) != 0
                        };
                        if !visible {
                            continue;
                        }
                        let cell = key % ring_cap;
                        let k_base = (cell * n_kv + kvh) * hd;
                        let mut dot = 0.0f64;
                        for d in 0..hd {
                            dot +=
                                (q_rot_host[q_base + d] as f64) * (cpu_k_ring[k_base + d] as f64);
                        }
                        let s = dot * (scale as f64);
                        m = m.max(s);
                        scores.push((cell, s));
                    }
                    let mut l = 0.0f64;
                    let mut acc = vec![0.0f64; hd];
                    for &(cell, s) in &scores {
                        let p = (s - m).exp();
                        l += p;
                        let v_base = (cell * n_kv + kvh) * hd;
                        for d in 0..hd {
                            acc[d] += p * (cpu_v_ring[v_base + d] as f64);
                        }
                    }
                    for d in 0..hd {
                        ref_tree[q_base + d] = (acc[d] / l) as f32;
                    }
                }
            }
            let (cos_tree, _) = cos_sim_and_rel_rms(&got_tree, &ref_tree);
            assert!(cos_tree >= 0.99995, "DFlash-2 tree mask cos_sim={cos_tree}");
        }
    }
}

#[cfg(not(debug_assertions))]
fn bench_rotating<F>(rt: &CudaRuntime, warmup: usize, iters: usize, mut f: F) -> f64
where
    F: FnMut(usize),
{
    for i in 0..warmup {
        f(i);
    }
    rt.blocking_sync_compute().unwrap();
    let ev_start = rt.create_timing_event().unwrap();
    let ev_end = rt.create_timing_event().unwrap();
    rt.record_event(ev_start, rt.compute_stream).unwrap();
    for i in 0..iters {
        f(warmup + i);
    }
    rt.record_event(ev_end, rt.compute_stream).unwrap();
    rt.synchronize_event(ev_end).unwrap();
    let ms = rt.event_elapsed_ms(ev_start, ev_end).unwrap() as f64;
    rt.destroy_event(ev_start).unwrap();
    rt.destroy_event(ev_end).unwrap();
    (ms * 1000.0) / (iters as f64)
}

#[cfg(not(debug_assertions))]
#[test]
fn test_wave3_roofline_floors_and_microbench() {
    let rt = CudaRuntime::new(0).expect("SM120 GPU required");
    assert!(rt.info.is_sm120(), "SM120 GPU required");
    let lib = KernelLibrary::load(&rt, None).unwrap();

    println!(
        "\nWave 3 SM120 Microbench on {} ({} SMs, L2 {} MiB)",
        rt.info.name,
        rt.info.sm_count,
        rt.info.l2_bytes / (1024 * 1024)
    );
    println!("{}", "-".repeat(86));

    let dec_scratch_b = nvfp4_decode_scratch_bytes(8, 16384, 16384);
    let d_dec_scratch = DevBuf::alloc(&rt, dec_scratch_b);
    let d_x_dec = DevBuf::from_slice(&rt, &vec![0x3c00u16; 8 * 16384]);
    let d_y_dec = DevBuf::alloc(&rt, 8 * 16384 * 2);

    let mut decode_results = Vec::new();
    for &(n, k) in &[
        (4096usize, 4096usize),
        (16384usize, 4096usize),
        (4096usize, 16384usize),
    ] {
        let mat_bytes = nvfp4_planes_bytes(n as u32, k as u32);
        let pool_count = ((144usize << 20) / mat_bytes).max(4);
        let mut w_pool = Vec::with_capacity(pool_count);
        for s in 0..pool_count {
            let b = DevBuf::alloc(&rt, mat_bytes);
            rt.memset_async(
                b.ptr,
                ((s * 37 + 0x29) & 0x7f) as u8,
                mat_bytes,
                rt.compute_stream,
            )
            .unwrap();
            w_pool.push(b);
        }
        rt.blocking_sync_compute().unwrap();

        let us = bench_rotating(&rt, 16, 120, |iter| {
            let w_ptr = w_pool[iter % pool_count].ptr;
            lib.nvfp4_decode_gemv(
                rt.compute_stream,
                NvFp4DecodeGemvParams {
                    x: d_x_dec.ptr,
                    x_dtype: DType::Bf16,
                    w: w_ptr,
                    w_scale_ptr: 0,
                    w_scale: 0.01,
                    y: d_y_dec.ptr,
                    y_dtype: DType::Bf16,
                    scratch: d_dec_scratch.ptr,
                    scratch_bytes: dec_scratch_b,
                    m: 1,
                    n: n as u32,
                    k: k as u32,
                    epilogue: NvFp4Epilogue::Plain,
                    enable_pdl: true,
                },
            )
            .unwrap();
        });
        let total_bytes = (mat_bytes + k * 2 + n * 2) as f64;
        let gbs = total_bytes / (us * 1e3);
        println!("nvfp4_decode_gemv M=1 {n}x{k:<5}            {us:8.2} us | {gbs:7.1} GB/s");
        decode_results.push(((n, k), gbs));
    }

    {
        let n = 4096usize;
        let k = 4096usize;
        let mat_bytes = nvfp4_planes_bytes(n as u32, k as u32);
        let pool_count = ((144usize << 20) / mat_bytes).max(4);
        let mut w_pool = Vec::with_capacity(pool_count);
        for s in 0..pool_count {
            let b = DevBuf::alloc(&rt, mat_bytes);
            rt.memset_async(
                b.ptr,
                ((s * 23 + 0x25) & 0x7f) as u8,
                mat_bytes,
                rt.compute_stream,
            )
            .unwrap();
            w_pool.push(b);
        }
        rt.blocking_sync_compute().unwrap();
        let us_m8 = bench_rotating(&rt, 12, 80, |iter| {
            let w_ptr = w_pool[iter % pool_count].ptr;
            lib.nvfp4_decode_gemv(
                rt.compute_stream,
                NvFp4DecodeGemvParams {
                    x: d_x_dec.ptr,
                    x_dtype: DType::Bf16,
                    w: w_ptr,
                    w_scale_ptr: 0,
                    w_scale: 0.01,
                    y: d_y_dec.ptr,
                    y_dtype: DType::Bf16,
                    scratch: d_dec_scratch.ptr,
                    scratch_bytes: dec_scratch_b,
                    m: 8,
                    n: n as u32,
                    k: k as u32,
                    epilogue: NvFp4Epilogue::Plain,
                    enable_pdl: true,
                },
            )
            .unwrap();
        });
        let gbs_m8 = (mat_bytes + 8 * k * 2 + 8 * n * 2) as f64 / (us_m8 * 1e3);
        println!("nvfp4_decode_gemv M=8 (verify) 4096x4096     {us_m8:8.2} us | {gbs_m8:7.1} GB/s");
    }

    let m_pf = 2048usize;
    let pf_scratch_b = nvfp4_prefill_scratch_bytes(m_pf as u32, 16384);
    let d_pf_scratch = DevBuf::alloc(&rt, pf_scratch_b);
    let d_x_pf = DevBuf::from_slice(&rt, &vec![0x3c00u16; m_pf * 16384]);
    let d_y_pf = DevBuf::alloc(&rt, m_pf * 16384 * 2);

    let mut prefill_results = Vec::new();
    for &(n, k) in &[(4096usize, 4096usize), (16384usize, 4096usize)] {
        let mat_bytes = nvfp4_planes_bytes(n as u32, k as u32);
        let d_w = DevBuf::alloc(&rt, mat_bytes);
        rt.memset_async(d_w.ptr, 0x33, mat_bytes, rt.compute_stream)
            .unwrap();
        rt.blocking_sync_compute().unwrap();

        let us = bench_rotating(&rt, 8, 40, |_| {
            lib.nvfp4_prefill_gemm(
                rt.compute_stream,
                NvFp4PrefillGemmParams {
                    x: d_x_pf.ptr,
                    x_dtype: DType::Bf16,
                    ld_x: 0,
                    w: d_w.ptr,
                    w_scale_ptr: 0,
                    w_scale: 0.01,
                    residual: 0,
                    residual_dtype: DType::Bf16,
                    add_residual: false,
                    y: d_y_pf.ptr,
                    y_dtype: DType::Bf16,
                    ld_y: 0,
                    scratch: d_pf_scratch.ptr,
                    scratch_bytes: pf_scratch_b,
                    m: m_pf as u32,
                    n: n as u32,
                    k: k as u32,
                    single_term_fast: false,
                    enable_pdl: true,
                },
            )
            .unwrap();
        });
        let flops = 2.0 * (m_pf as f64) * (n as f64) * (k as f64);
        let tflops = flops / (us * 1e6);
        println!("nvfp4_prefill_gemm M=2048 {n}x{k:<5}        {us:8.2} us | {tflops:7.2} TFLOPS");
        prefill_results.push(((n, k), tflops));
    }

    let mut attn_32k_gbs = 0.0f64;
    let mut attn_128k_gbs = 0.0f64;
    for &ctx in &[32768usize, 131072usize] {
        let n_head = 16usize;
        let n_kv = 2usize;
        let hd = 128usize;
        let cell_b = hybrid_kv_cell_bytes(HybridKvFormat::NvFp4, n_kv as u32, hd as u32);
        let cache_bytes = ctx * cell_b;
        let pool_count = ((160usize << 20) / (2 * cache_bytes)).max(4);
        let mut kv_pool = Vec::with_capacity(pool_count);
        for s in 0..pool_count {
            let kc = DevBuf::alloc(&rt, cache_bytes);
            let vc = DevBuf::alloc(&rt, cache_bytes);
            rt.memset_async(
                kc.ptr,
                ((s * 19 + 0x22) & 0x3f) as u8,
                cache_bytes,
                rt.compute_stream,
            )
            .unwrap();
            rt.memset_async(
                vc.ptr,
                ((s * 29 + 0x24) & 0x3f) as u8,
                cache_bytes,
                rt.compute_stream,
            )
            .unwrap();
            kv_pool.push((kc, vc));
        }
        let d_q = DevBuf::from_slice(&rt, &vec![0x3c00u16; n_head * hd]);
        let d_out = DevBuf::alloc(&rt, n_head * hd * 2);
        let scratch_b = hybrid_decode_attn_scratch_bytes(1, n_head as u32, hd as u32, 0);
        let d_scratch = DevBuf::alloc(&rt, scratch_b);
        rt.blocking_sync_compute().unwrap();

        let us = bench_rotating(&rt, 12, 80, |iter| {
            let (ref kc, ref vc) = kv_pool[iter % pool_count];
            lib.hybrid_decode_attn(
                rt.compute_stream,
                HybridDecodeAttnParams {
                    q: d_q.ptr,
                    q_dtype: DType::Bf16,
                    k_cache: kc.ptr,
                    v_cache: vc.ptr,
                    positions: 0,
                    acc_o: 0,
                    acc_ml: 0,
                    gate: 0,
                    gate_dtype: DType::Bf16,
                    out: d_out.ptr,
                    out_dtype: DType::Bf16,
                    scratch: d_scratch.ptr,
                    scratch_bytes: scratch_b,
                    num_queries: 1,
                    num_q_heads: n_head as u32,
                    num_kv_heads: n_kv as u32,
                    head_dim: hd as u32,
                    q_stride: 0,
                    gate_stride: 0,
                    k_cell_stride: 0,
                    v_cell_stride: 0,
                    default_pos0: (ctx - 1) as u32,
                    kv_base_pos: 0,
                    ring_cells: 0,
                    window: 0,
                    key_lo: 0,
                    key_hi: ctx as u32,
                    scale: 1.0 / (hd as f32).sqrt(),
                    num_splits: 0,
                    kv_format: HybridKvFormat::NvFp4,
                    pass_flags: HYBRID_ATTN_PASS_SINGLE,
                    causal: true,
                    enable_pdl: true,
                },
            )
            .unwrap();
        });
        let kv_read_bytes = (2 * cache_bytes) as f64;
        let gbs = kv_read_bytes / (us * 1e3);
        println!("hybrid_decode_attn NVFP4 ctx={ctx:<6}          {us:8.2} us | {gbs:7.1} GB/s");
        if ctx == 32768 {
            attn_32k_gbs = gbs;
        } else {
            attn_128k_gbs = gbs;
        }
    }

    let attn_13layer_32k_gbs = {
        let ctx = 32768usize;
        let layers = 13usize;
        let n_head = 16usize;
        let n_kv = 2usize;
        let hd = 128usize;
        let cell_b = hybrid_kv_cell_bytes(HybridKvFormat::NvFp4, n_kv as u32, hd as u32);
        let cache_bytes = ctx * cell_b;
        let mut kv_layers = Vec::with_capacity(layers);
        for l in 0..layers {
            let kc = DevBuf::alloc(&rt, cache_bytes);
            let vc = DevBuf::alloc(&rt, cache_bytes);
            rt.memset_async(
                kc.ptr,
                ((l * 17 + 0x21) & 0x3f) as u8,
                cache_bytes,
                rt.compute_stream,
            )
            .unwrap();
            rt.memset_async(
                vc.ptr,
                ((l * 31 + 0x25) & 0x3f) as u8,
                cache_bytes,
                rt.compute_stream,
            )
            .unwrap();
            kv_layers.push((kc, vc));
        }
        let d_q = DevBuf::from_slice(&rt, &vec![0x3c00u16; n_head * hd]);
        let d_out = DevBuf::alloc(&rt, n_head * hd * 2);
        let scratch_b = hybrid_decode_attn_scratch_bytes(1, n_head as u32, hd as u32, 0);
        let d_scratch = DevBuf::alloc(&rt, scratch_b);
        rt.blocking_sync_compute().unwrap();

        let us_13 = bench_rotating(&rt, 4, 24, |_| {
            for (kc, vc) in &kv_layers {
                lib.hybrid_decode_attn(
                    rt.compute_stream,
                    HybridDecodeAttnParams {
                        q: d_q.ptr,
                        q_dtype: DType::Bf16,
                        k_cache: kc.ptr,
                        v_cache: vc.ptr,
                        positions: 0,
                        acc_o: 0,
                        acc_ml: 0,
                        gate: 0,
                        gate_dtype: DType::Bf16,
                        out: d_out.ptr,
                        out_dtype: DType::Bf16,
                        scratch: d_scratch.ptr,
                        scratch_bytes: scratch_b,
                        num_queries: 1,
                        num_q_heads: n_head as u32,
                        num_kv_heads: n_kv as u32,
                        head_dim: hd as u32,
                        q_stride: 0,
                        gate_stride: 0,
                        k_cell_stride: 0,
                        v_cell_stride: 0,
                        default_pos0: (ctx - 1) as u32,
                        kv_base_pos: 0,
                        ring_cells: 0,
                        window: 0,
                        key_lo: 0,
                        key_hi: ctx as u32,
                        scale: 1.0 / (hd as f32).sqrt(),
                        num_splits: 0,
                        kv_format: HybridKvFormat::NvFp4,
                        pass_flags: HYBRID_ATTN_PASS_SINGLE,
                        causal: true,
                        enable_pdl: true,
                    },
                )
                .unwrap();
            }
        });
        let per_layer_us = us_13 / (layers as f64);
        let gbs = (2 * cache_bytes) as f64 / (per_layer_us * 1e3);
        println!(
            "hybrid_decode_attn NVFP4 13L-PDL ctx=32768   {per_layer_us:8.2} us | {gbs:7.1} GB/s"
        );
        gbs
    };

    {
        let q_len = 512usize;
        let kv_len = 8192usize;
        let n_head = 16usize;
        let n_kv = 2usize;
        let hd = 128usize;
        let cell_b = hybrid_kv_cell_bytes(HybridKvFormat::NvFp4, n_kv as u32, hd as u32);
        let d_kc = DevBuf::alloc(&rt, kv_len * cell_b);
        let d_vc = DevBuf::alloc(&rt, kv_len * cell_b);
        rt.memset_async(d_kc.ptr, 0x24, kv_len * cell_b, rt.compute_stream)
            .unwrap();
        rt.memset_async(d_vc.ptr, 0x24, kv_len * cell_b, rt.compute_stream)
            .unwrap();
        let d_q = DevBuf::from_slice(&rt, &vec![0x3c00u16; q_len * n_head * hd]);
        let d_out = DevBuf::alloc(&rt, q_len * n_head * hd * 2);
        rt.blocking_sync_compute().unwrap();

        let us = bench_rotating(&rt, 8, 40, |_| {
            lib.hybrid_prompt_attn(
                rt.compute_stream,
                HybridPromptAttnParams {
                    q: d_q.ptr,
                    q_dtype: DType::Bf16,
                    k_cache: d_kc.ptr,
                    v_cache: d_vc.ptr,
                    positions: 0,
                    acc_o: 0,
                    acc_ml: 0,
                    gate: 0,
                    gate_dtype: DType::Bf16,
                    out: d_out.ptr,
                    out_dtype: DType::Bf16,
                    num_queries: q_len as u32,
                    num_q_heads: n_head as u32,
                    num_kv_heads: n_kv as u32,
                    head_dim: hd as u32,
                    q_stride: 0,
                    gate_stride: 0,
                    k_cell_stride: 0,
                    v_cell_stride: 0,
                    pos0: (kv_len - q_len) as u32,
                    kv_base_pos: 0,
                    ring_cells: 0,
                    window: 0,
                    key_lo: 0,
                    key_hi: kv_len as u32,
                    scale: 1.0 / (hd as f32).sqrt(),
                    kv_format: HybridKvFormat::NvFp4,
                    pass_flags: HYBRID_ATTN_PASS_SINGLE,
                    causal: true,
                    enable_pdl: true,
                },
            )
            .unwrap();
        });
        let avg_keys = (kv_len - q_len) as f64 + 0.5 * (q_len as f64);
        let flops = 4.0 * (q_len as f64) * (n_head as f64) * avg_keys * (hd as f64);
        let tflops = flops / (us * 1e6);
        println!("hybrid_prompt_attn NVFP4 Q=512 KV=8192       {us:8.2} us | {tflops:7.2} TFLOPS");
    }

    {
        let w_block = 16usize;
        let hidden = 4096usize;
        let conv_group = 128usize;
        let groups = hidden / conv_group;
        let n_head = 32usize;
        let n_kv = 4usize;
        let hd = 128usize;
        let ring_cap = 2048usize;
        let d_x = DevBuf::from_slice(&rt, &vec![0x3c00u16; w_block * hidden]);
        let d_base = DevBuf::from_slice(&rt, &vec![0.1f32; 4 * hidden]);
        let d_dyn = DevBuf::from_slice(&rt, &vec![0x3800u16; w_block * 4 * groups]);
        let d_q = DevBuf::from_slice(&rt, &vec![0x3c00u16; w_block * n_head * hd]);
        let d_k = DevBuf::from_slice(&rt, &vec![0x3c00u16; w_block * n_kv * hd]);
        let d_v = DevBuf::from_slice(&rt, &vec![0x3c00u16; w_block * n_kv * hd]);
        let d_qnw = DevBuf::from_slice(&rt, &vec![1.0f32; hd]);
        let d_knw = DevBuf::from_slice(&rt, &vec![1.0f32; hd]);
        let d_pos0 = DevBuf::from_slice(&rt, &[1024u32]);
        let d_qrot = DevBuf::alloc(&rt, w_block * n_head * hd * 2);
        let d_kc = DevBuf::alloc(&rt, ring_cap * n_kv * hd * 2);
        let d_vc = DevBuf::alloc(&rt, ring_cap * n_kv * hd * 2);
        let d_out = DevBuf::alloc(&rt, w_block * hidden * 2);

        let graph = CapturedGraph::capture(
            &rt,
            rt.compute_stream,
            CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            |s| {
                lib.dflash2_qk_prep(
                    s,
                    DFlash2QkPrepParams {
                        q_in: d_q.ptr,
                        q_in_dtype: DType::Bf16,
                        k_in: d_k.ptr,
                        v_in: d_v.ptr,
                        kv_in_dtype: DType::Bf16,
                        k_add: 0,
                        v_add: 0,
                        kv_add_dtype: DType::Bf16,
                        q_norm: d_qnw.ptr,
                        k_norm: d_knw.ptr,
                        inv_freq: 0,
                        pos0_dev: d_pos0.ptr,
                        positions: 0,
                        q_out: d_qrot.ptr,
                        q_out_dtype: DType::Bf16,
                        k_cache: d_kc.ptr,
                        v_cache: d_vc.ptr,
                        num_segments: 1,
                        block_len: w_block as u32,
                        num_q_heads: n_head as u32,
                        num_kv_heads: n_kv as u32,
                        head_dim: hd as u32,
                        rotary_dim: 64,
                        q_in_stride: 0,
                        k_in_stride: 0,
                        v_in_stride: 0,
                        ring_cap: ring_cap as u32,
                        seg_kv_cell_stride: 0,
                        default_pos0: 1024,
                        eps: 1e-5,
                        rope_theta: 10000.0,
                        mscale: 1.0,
                        enable_pdl: true,
                    },
                )?;
                lib.dflash2_block_attn(
                    s,
                    DFlash2BlockAttnParams {
                        q: d_qrot.ptr,
                        q_dtype: DType::Bf16,
                        k_cache: d_kc.ptr,
                        v_cache: d_vc.ptr,
                        pos0_dev: d_pos0.ptr,
                        min_pos_dev: 0,
                        intra_mask_dev: 0,
                        gate: 0,
                        gate_dtype: DType::Bf16,
                        out: d_out.ptr,
                        out_dtype: DType::Bf16,
                        num_segments: 1,
                        block_len: w_block as u32,
                        num_q_heads: n_head as u32,
                        num_kv_heads: n_kv as u32,
                        head_dim: hd as u32,
                        q_stride: 0,
                        gate_stride: 0,
                        ring_cap: ring_cap as u32,
                        seg_kv_cell_stride: 0,
                        window: 1024,
                        default_pos0: 1024,
                        default_min_pos: 0,
                        scale: 1.0 / (hd as f32).sqrt(),
                        mask_mode: DFlash2MaskMode::BlockBidirectional,
                        mask_per_segment: false,
                        shared_block_window: false,
                        enable_pdl: true,
                    },
                )?;
                lib.dflash2_dyn_conv2_add_bf16(
                    s,
                    DFlash2DynConv2Params {
                        x: d_out.ptr,
                        x_dtype: DType::Bf16,
                        prev_x: 0,
                        base: d_base.ptr,
                        dyn_w: d_dyn.ptr,
                        dyn_dtype: DType::Bf16,
                        residual: d_x.ptr,
                        residual_dtype: DType::Bf16,
                        out: d_out.ptr,
                        out_dtype: DType::Bf16,
                        total_rows: w_block as u32,
                        block_len: w_block as u32,
                        hidden_size: hidden as u32,
                        conv_group: conv_group as u32,
                        ld_x: 0,
                        ld_dyn: (4 * groups) as u32,
                        ld_res: 0,
                        ld_out: 0,
                        base_offset: (2 * hidden) as u32,
                        dyn_col_offset: (2 * groups) as u32,
                        add_residual: true,
                        enable_pdl: true,
                    },
                )
            },
        )
        .unwrap();
        let us_df = bench_rotating(&rt, 20, 200, |_| {
            graph.launch(rt.compute_stream).unwrap();
        });
        println!("dflash2_graph_step (qk+attn+conv W=16 ctx=1K) {us_df:7.2} us");
    }
    println!("{}", "-".repeat(86));

    for ((n, k), gbs) in decode_results {
        assert!(
            gbs >= 600.0,
            "nvfp4_decode_gemv M=1 {n}x{k} missed 600 GB/s floor: {gbs:.1} GB/s"
        );
    }
    for ((n, k), tflops) in prefill_results {
        assert!(
            tflops >= 250.0,
            "nvfp4_prefill_gemm M=2048 {n}x{k} missed 250 TFLOPS floor: {tflops:.2} TFLOPS"
        );
    }
    assert!(
        attn_32k_gbs >= 450.0,
        "hybrid_decode_attn NVFP4 single-layer ctx=32768 missed 450 GB/s floor: {attn_32k_gbs:.1} GB/s"
    );
    assert!(
        attn_13layer_32k_gbs >= 450.0,
        "hybrid_decode_attn NVFP4 13-layer ctx=32768 missed 450 GB/s floor: {attn_13layer_32k_gbs:.1} GB/s"
    );
    assert!(
        attn_128k_gbs >= 550.0,
        "hybrid_decode_attn NVFP4 ctx=131072 missed 550 GB/s floor: {attn_128k_gbs:.1} GB/s"
    );
}
