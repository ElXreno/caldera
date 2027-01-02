use caldera_cuda::{
    Abl4FullRxrRowsParams, Abl4VramHeader, AddBiasParams, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
    CU_STREAM_WAIT_VALUE_EQ, CapturedGraph, ChunkState, CoarseVmmPool, CuDevicePtr, CudaError,
    CudaRuntime, EmbedGatherDevParams, GdpConvPrepParams, GdpGateNormParams, GdpGramParams,
    GdpScanParams, GdpScanPromptParams, HOST_MMAP_ALIGN_BYTES, HostExpertDiskFallback,
    HostMmapBuffer, HostVmmExpertStore, KernelLibrary, LatentCombineParams, LayerNormParams,
    LoraApplyGemvParams, LoraSlotDesc, MISTRAL5_CHUNKS_PER_LAYER, MISTRAL5_EXPERT_BLOB_BYTES,
    MISTRAL5_EXPERT_LAYERS, MISTRAL5_EXPERTS_PER_CHUNK, MISTRAL5_EXPERTS_PER_LAYER,
    MISTRAL5_TOTAL_CHUNKS, MXFP4_QUANT3_BLOCK_BYTES, MXFP8_QUANT2_BLOCK_BYTES, MappedBellBuffer,
    MoeGroupHotSmallParams, MoeMergeParams, MoeRingParams, MoeRouterSigmoidTop10Params,
    MxFp4MoeGroupedGemvParams, MxFp4MoeGroupedGemvPrequantParams, MxFp4MoePrefillGroupedGemmParams,
    MxFp4MoePrefillGroupedGemmPrequantParams, MxFp4MoeW4A8Params, MxFp4QuantizeXParams,
    MxFp4W4A8PlanBlocksParams, MxFp8DecodeGemvParams, MxFp8DecodeGemvPrequantParams,
    MxFp8DensePlanesParams, MxFp8DenseRelu2Params, MxFp8PrefillGemmParams,
    MxFp8PrefillGemmPrequantParams, MxFp8QuantizePlanesParams, MxFp8QuantizeXParams,
    MxFp8SubsetLmHeadArgmaxParams, MxHeadProxyPackParams, MxHeadProxyPackSubsetParams,
    MxSampleLogitsTop64Params, MxScreenTop1Params, MxScreenTop1SubsetParams, MxVheadParams,
    PinnedHostMmap, Relu2Q81Params, RmsNormParams, SDSA_KEY_PANEL_BYTES, SDSA_KEY_PANEL_KEYS,
    SDSA_QUERY_PANEL_ROW_BYTES, SdsaAttendParams, SdsaIdxKeyPanelsSliceParams,
    SdsaIdxPanelScoresParams, SdsaIdxPrepareParams, SdsaIdxQueryPanelsParams, SdsaIdxScoresParams,
    SdsaIdxTopkParams, SdsaIdxTopkRunningSampledParams, SdsaKvStoreParams, SegmentedCudaGraph,
    WideResidualStepAbl4Params, WideResidualStepParams, WideResidualStepPrefillFusedParams,
    mx_head_proxy_bytes, mxfp4_w4a8_block_tokens, mxfp4_w4a8_max_blocks, mxfp8_planes_bytes,
    mxfp8_planes_scale_offset,
};
use caldera_hal::DType;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};

struct DevBuf<'a> {
    rt: &'a CudaRuntime,
    ptr: CuDevicePtr,
}

impl<'a> DevBuf<'a> {
    fn alloc(rt: &'a CudaRuntime, bytes: usize) -> Self {
        let ptr = rt.alloc_bytes(bytes).unwrap();
        Self { rt, ptr }
    }

    fn from_slice<T>(rt: &'a CudaRuntime, data: &[T]) -> Self {
        let bytes = std::mem::size_of_val(data).max(1);
        let buf = Self::alloc(rt, bytes);
        rt.copy_htod_sync(buf.ptr, data).unwrap();
        buf
    }

    fn to_vec<T: Clone + Default>(&self, len: usize) -> Vec<T> {
        let mut out = vec![T::default(); len];
        self.rt.copy_dtoh_sync(&mut out, self.ptr).unwrap();
        out
    }
}

impl Drop for DevBuf<'_> {
    fn drop(&mut self) {
        let _ = self.rt.free_bytes(self.ptr);
    }
}

fn lcg_next(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let u = ((*state >> 40) as u32) as f32 / ((1u32 << 24) as f32);
    u * 2.0 - 1.0
}

fn lcg_u32(state: &mut u64) -> u32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*state >> 32) as u32
}

fn cos_sim_and_max_err(a: &[f32], b: &[f32]) -> (f64, f32) {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut max_err = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        assert!(
            x.is_finite() && y.is_finite(),
            "non-finite value: {x} vs {y}"
        );
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
        max_err = max_err.max((x - y).abs());
    }
    let denom = na.sqrt() * nb.sqrt();
    let cos = if denom == 0.0 { 1.0 } else { dot / denom };
    (cos, max_err)
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

fn softplus(x: f64) -> f64 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

fn relu2_clamped(z: f32, clamp: f32) -> f32 {
    if z <= 0.0 || clamp <= 0.0 {
        return 0.0;
    }
    let v = (clamp * (z / clamp).tanh()).max(0.0);
    v * v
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

fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = ((b & 0x80) as u32) << 24;
    let exp = ((b >> 3) & 0x0f) as u32;
    let mant = (b & 0x07) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let v = (mant as f32) / 512.0;
        return if sign != 0 { -v } else { v };
    }
    if exp == 15 && mant == 7 {
        return f32::from_bits(sign | 0x7fc0_0000);
    }
    f32::from_bits(sign | ((exp + 120) << 23) | (mant << 20))
}

fn f32_to_fp8_e4m3(x: f32) -> u8 {
    let bits = x.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let abs_bits = bits & 0x7fff_ffff;
    if abs_bits > 0x7f80_0000 {
        return sign | 0x7f;
    }
    let ax = f32::from_bits(abs_bits);
    if ax >= 448.0 {
        return sign | 0x7e;
    }
    if ax < (1.0 / 1024.0) {
        return sign;
    }
    if ax < (1.0 / 64.0) {
        let m = (ax * 512.0).round() as u32;
        if m >= 8 {
            return sign | 0x08;
        }
        return sign | (m as u8);
    }
    let mut exp = ((abs_bits >> 23) & 0xff) as i32 - 127;
    let mant23 = abs_bits & 0x007f_ffff;
    let mut rounded = mant23 + 0x0008_0000;
    if (mant23 & 0x000f_ffff) == 0x0008_0000 && ((mant23 >> 20) & 1) == 0 {
        rounded = mant23;
    }
    if rounded >= 0x0080_0000 {
        rounded = 0;
        exp += 1;
    }
    let e4 = exp + 7;
    let m3 = (rounded >> 20) & 0x7;
    if e4 > 15 || (e4 == 15 && m3 == 7) {
        return sign | 0x7e;
    }
    sign | (((e4 as u8) << 3) | (m3 as u8))
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x03ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let v = (mant as f32) / 16_777_216.0;
        return if sign != 0 { -v } else { v };
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

fn pow2_scale_amax(amax: f32) -> f32 {
    if amax <= 0.0 {
        return 0.0;
    }
    let q = amax / 448.0;
    let bits = q.to_bits();
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    let mant = bits & 0x007f_ffff;
    let target_exp = if mant == 0 { exp } else { exp + 1 };
    2.0f32.powi(target_exp)
}

const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

fn mxfp4_dot_cpu(blocks: &[u8], x: &[f32]) -> f32 {
    let n_blocks = blocks.len() / 17;
    let mut acc = 0.0f64;
    for b in 0..n_blocks {
        let base = b * 17;
        let scale = e8m0_to_f32(blocks[base]) as f64;
        let xb = &x[b * 32..(b + 1) * 32];
        for i in 0..16 {
            let byte = blocks[base + 1 + i];
            let lo = E2M1_LUT[(byte & 0x0f) as usize] as f64;
            let hi = E2M1_LUT[(byte >> 4) as usize] as f64;
            acc += (lo * scale) * (xb[i] as f64);
            acc += (hi * scale) * (xb[i + 16] as f64);
        }
    }
    acc as f32
}

fn dequant_mxfp8_row(row_bytes: &[u8], k: usize) -> Vec<f32> {
    let n_chunks = k / 128;
    let mut out = vec![0.0f32; k];
    for c in 0..n_chunks {
        let blk = &row_bytes[c * 132..(c + 1) * 132];
        for g in 0..4 {
            let sc = e8m0_to_f32(blk[g]);
            for j in 0..32 {
                out[c * 128 + g * 32 + j] = fp8_e4m3_to_f32(blk[4 + g * 32 + j]) * sc;
            }
        }
    }
    out
}

#[test]
fn parity_wide_residual_step() {
    let rt = CudaRuntime::new(0).expect("live GPU required");
    let lib = KernelLibrary::load(&rt, None).unwrap();
    let mut rng = 0x1111_2222_3333_4444u64;

    let rows = 2usize;
    let hidden = 3072usize;
    let max_forget = 0.1f32;
    let eps = 1e-5f32;

    let streams: Vec<f32> = (0..rows * 3 * hidden).map(|_| lcg_next(&mut rng)).collect();
    let update: Vec<f32> = (0..rows * hidden).map(|_| lcg_next(&mut rng)).collect();
    let update2: Vec<f32> = (0..rows * hidden).map(|_| lcg_next(&mut rng)).collect();
    let write_logits: Vec<f32> = (0..3).map(|_| lcg_next(&mut rng)).collect();
    let retain_logits: Vec<f32> = (0..3).map(|_| lcg_next(&mut rng)).collect();
    let read1_logits: Vec<f32> = (0..3).map(|_| lcg_next(&mut rng)).collect();
    let read2_logits: Vec<f32> = (0..3).map(|_| lcg_next(&mut rng)).collect();
    let norm1: Vec<f32> = (0..hidden)
        .map(|_| 0.8 + 0.2 * lcg_next(&mut rng))
        .collect();
    let norm2: Vec<f32> = (0..hidden)
        .map(|_| 0.8 + 0.2 * lcg_next(&mut rng))
        .collect();

    let mut ref_streams = streams.clone();
    let mut ref_out1 = vec![0.0f32; rows * hidden];
    let mut ref_out2 = vec![0.0f32; rows * hidden];

    for r in 0..rows {
        for s in 0..3 {
            let wr = 2.0 * sigmoid(write_logits[s] as f64);
            let ret = 1.0 - (max_forget as f64) * sigmoid(-(retain_logits[s] as f64));
            for i in 0..hidden {
                let idx = (r * 3 + s) * hidden + i;
                let u = update[r * hidden + i] as f64 + update2[r * hidden + i] as f64;
                ref_streams[idx] = (ref_streams[idx] as f64 * ret + u * wr) as f32;
            }
        }
        let mut o1 = vec![0.0f64; hidden];
        let mut o2 = vec![0.0f64; hidden];
        let mut sq1 = 0.0f64;
        let mut sq2 = 0.0f64;
        for i in 0..hidden {
            let mut v1 = 0.0f64;
            let mut v2 = 0.0f64;
            for s in 0..3 {
                let sv = ref_streams[(r * 3 + s) * hidden + i] as f64;
                v1 += sigmoid(read1_logits[s] as f64) * sv;
                v2 += sigmoid(read2_logits[s] as f64) * sv;
            }
            o1[i] = v1;
            o2[i] = v2;
            sq1 += v1 * v1;
            sq2 += v2 * v2;
        }
        let inv1 = 1.0 / (sq1 / hidden as f64 + eps as f64).sqrt();
        let inv2 = 1.0 / (sq2 / hidden as f64 + eps as f64).sqrt();
        for i in 0..hidden {
            ref_out1[r * hidden + i] = (o1[i] * inv1 * norm1[i] as f64) as f32;
            ref_out2[r * hidden + i] = (o2[i] * inv2 * norm2[i] as f64) as f32;
        }
    }

    let d_streams = DevBuf::from_slice(&rt, &streams);
    let d_u1 = DevBuf::from_slice(&rt, &update);
    let d_u2 = DevBuf::from_slice(&rt, &update2);
    let d_wl = DevBuf::from_slice(&rt, &write_logits);
    let d_rl = DevBuf::from_slice(&rt, &retain_logits);
    let d_r1 = DevBuf::from_slice(&rt, &read1_logits);
    let d_n1 = DevBuf::from_slice(&rt, &norm1);
    let d_o1 = DevBuf::alloc(&rt, rows * hidden * 4);
    let d_r2 = DevBuf::from_slice(&rt, &read2_logits);
    let d_n2 = DevBuf::from_slice(&rt, &norm2);
    let d_o2 = DevBuf::alloc(&rt, rows * hidden * 4);

    lib.wide_residual_step(
        rt.compute_stream,
        WideResidualStepParams {
            streams: d_streams.ptr,
            update: d_u1.ptr,
            update2: d_u2.ptr,
            write_logits: d_wl.ptr,
            retain_logits: d_rl.ptr,
            read1_logits: d_r1.ptr,
            norm1: d_n1.ptr,
            out1: d_o1.ptr,
            read2_logits: d_r2.ptr,
            norm2: d_n2.ptr,
            out2: d_o2.ptr,
            rows: rows as u32,
            hidden_size: hidden as u32,
            max_forget,
            eps,
            enable_pdl: false,
        },
    )
    .unwrap();

    let gpu_streams: Vec<f32> = d_streams.to_vec(ref_streams.len());
    let gpu_o1: Vec<f32> = d_o1.to_vec(ref_out1.len());
    let gpu_o2: Vec<f32> = d_o2.to_vec(ref_out2.len());
    let (cs, es) = cos_sim_and_max_err(&ref_streams, &gpu_streams);
    let (c1, e1) = cos_sim_and_max_err(&ref_out1, &gpu_o1);
    let (c2, e2) = cos_sim_and_max_err(&ref_out2, &gpu_o2);
    assert!(cs >= 0.999999 && es < 1e-5);
    assert!(c1 >= 0.999999 && e1 < 1e-5);
    assert!(c2 >= 0.999999 && e2 < 1e-5);

    if rt.info.is_sm120() {
        let d_streams_q = DevBuf::from_slice(&rt, &streams);
        let d_o1_q_f32 = DevBuf::alloc(&rt, rows * hidden * 4);
        let d_o2_q_f32 = DevBuf::alloc(&rt, rows * hidden * 4);
        let q_bytes = rows * (hidden / 32) * MXFP8_QUANT2_BLOCK_BYTES;
        let d_o1_q_fused = DevBuf::alloc(&rt, q_bytes);
        let d_o1_q_ref = DevBuf::alloc(&rt, q_bytes);
        lib.wide_residual_step_abl4_q2term(
            rt.compute_stream,
            WideResidualStepAbl4Params {
                streams: d_streams_q.ptr,
                update: d_u1.ptr,
                update2: d_u2.ptr,
                write_logits: d_wl.ptr,
                retain_logits: d_rl.ptr,
                read1_logits: d_r1.ptr,
                norm1: d_n1.ptr,
                out1: d_o1_q_f32.ptr,
                read2_logits: d_r2.ptr,
                norm2: d_n2.ptr,
                out2: d_o2_q_f32.ptr,
                abl_slot: 0,
                abl_layer: 0,
                abl_site: 0,
                abl_scale_override: 1.0,
                rows: rows as u32,
                hidden_size: hidden as u32,
                max_forget,
                eps,
                enable_pdl: true,
            },
            d_o1_q_fused.ptr,
        )
        .unwrap();
        lib.mxfp8_quantize_x_2term(
            rt.compute_stream,
            MxFp8QuantizeXParams {
                x: d_o1_q_f32.ptr,
                x_dtype: DType::F32,
                out_q: d_o1_q_ref.ptr,
                rows: rows as u32,
                k: hidden as u32,
                enable_pdl: false,
            },
        )
        .unwrap();
        let gpu_o1_q: Vec<f32> = d_o1_q_f32.to_vec(ref_out1.len());
        let gpu_o2_q: Vec<f32> = d_o2_q_f32.to_vec(ref_out2.len());
        let q_fused: Vec<u8> = d_o1_q_fused.to_vec(q_bytes);
        let q_ref: Vec<u8> = d_o1_q_ref.to_vec(q_bytes);
        assert!(cos_sim_and_max_err(&ref_out1, &gpu_o1_q).1 < 1e-5);
        assert!(cos_sim_and_max_err(&ref_out2, &gpu_o2_q).1 < 1e-5);
        assert_eq!(q_fused, q_ref);
    }
}

#[test]
fn parity_mxfp8_decode_gemv_and_prefill_gemm() {
    let rt = CudaRuntime::new(0).expect("live GPU required");
    if !rt.info.is_sm120() {
        return;
    }
    let lib = KernelLibrary::load(&rt, None).unwrap();
    let mut rng = 0x2222_4444_6666_8888u64;

    for &(n, k) in &[(131usize, 512usize), (64usize, 3072usize)] {
        let n_chunks = k / 128;
        let mut w_mxfp8 = vec![0u8; n * n_chunks * 132];
        for row in 0..n {
            for c in 0..n_chunks {
                let base = (row * n_chunks + c) * 132;
                for g in 0..4 {
                    w_mxfp8[base + g] = 123 + (((row * 5 + c * 3 + g * 7) % 9) as u8);
                }
                for i in 0..128 {
                    let v = lcg_next(&mut rng) * 3.0;
                    w_mxfp8[base + 4 + i] = f32_to_fp8_e4m3(v);
                }
            }
        }
        let d_w = DevBuf::from_slice(&rt, &w_mxfp8);

        let mut w_deq = Vec::with_capacity(n * k);
        for row in 0..n {
            w_deq.extend_from_slice(&dequant_mxfp8_row(
                &w_mxfp8[row * n_chunks * 132..(row + 1) * n_chunks * 132],
                k,
            ));
        }

        for m in 1..=4usize {
            let x: Vec<f32> = (0..m * k).map(|_| lcg_next(&mut rng) * 2.0).collect();
            let mut ref_y = vec![0.0f32; m * n];
            for mi in 0..m {
                for ni in 0..n {
                    let mut acc = 0.0f64;
                    for ki in 0..k {
                        acc += (x[mi * k + ki] as f64) * (w_deq[ni * k + ki] as f64);
                    }
                    ref_y[mi * n + ni] = acc as f32;
                }
            }
            let d_x = DevBuf::from_slice(&rt, &x);
            let d_y = DevBuf::alloc(&rt, m * n * 4);
            lib.mxfp8_decode_gemv(
                rt.compute_stream,
                MxFp8DecodeGemvParams {
                    x: d_x.ptr,
                    w: d_w.ptr,
                    y: d_y.ptr,
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    enable_pdl: false,
                },
            )
            .unwrap();
            let gpu_y: Vec<f32> = d_y.to_vec(m * n);
            let (cos, err) = cos_sim_and_max_err(&ref_y, &gpu_y);
            let max_ref = ref_y.iter().fold(1.0f32, |a, &v| a.max(v.abs()));
            assert!(
                cos >= 0.99999 && err / max_ref < 2e-3,
                "mxfp8_decode_gemv M={m} N={n} K={k}: cos={cos} rel={}",
                err / max_ref
            );
        }
    }

    let (m_p, n_p, k_p) = (17usize, 5000usize, 512usize);
    let n_chunks_p = k_p / 128;
    let mut w_pref = vec![0u8; n_p * n_chunks_p * 132];
    for row in 0..n_p {
        for c in 0..n_chunks_p {
            let base = (row * n_chunks_p + c) * 132;
            for g in 0..4 {
                w_pref[base + g] = 125 + (((row * 3 + c + g) % 5) as u8);
            }
            for i in 0..128 {
                w_pref[base + 4 + i] = f32_to_fp8_e4m3(lcg_next(&mut rng) * 1.5);
            }
        }
    }
    let x_pref: Vec<f32> = (0..m_p * k_p).map(|_| lcg_next(&mut rng)).collect();
    let mut ref_pref = vec![0.0f32; m_p * n_p];
    for ni in 0..n_p {
        let wr = dequant_mxfp8_row(
            &w_pref[ni * n_chunks_p * 132..(ni + 1) * n_chunks_p * 132],
            k_p,
        );
        for mi in 0..m_p {
            let mut acc = 0.0f64;
            for ki in 0..k_p {
                acc += (x_pref[mi * k_p + ki] as f64) * (wr[ki] as f64);
            }
            ref_pref[mi * n_p + ni] = acc as f32;
        }
    }

    let d_xp = DevBuf::from_slice(&rt, &x_pref);
    let d_wp = DevBuf::from_slice(&rt, &w_pref);
    let d_yp = DevBuf::alloc(&rt, m_p * n_p * 4);
    let scratch_bytes = 8 << 20;
    let d_scratch = DevBuf::alloc(&rt, scratch_bytes);
    lib.mxfp8_prefill_gemm(
        rt.compute_stream,
        MxFp8PrefillGemmParams {
            x: d_xp.ptr,
            x_dtype: DType::F32,
            w: d_wp.ptr,
            y: d_yp.ptr,
            y_dtype: DType::F32,
            scratch: d_scratch.ptr,
            scratch_bytes,
            m: m_p as u32,
            n: n_p as u32,
            k: k_p as u32,
            tile_n: 2048,
            enable_pdl: false,
        },
    )
    .unwrap();
    let gpu_pref: Vec<f32> = d_yp.to_vec(m_p * n_p);
    let (cp, ep) = cos_sim_and_max_err(&ref_pref, &gpu_pref);
    let max_rp = ref_pref.iter().fold(1.0f32, |a, &v| a.max(v.abs()));
    assert!(
        cp >= 0.9995 && ep / max_rp < 6e-2,
        "1-pass mxfp8_prefill_gemm cos={cp} rel={}",
        ep / max_rp
    );
}

#[test]
fn parity_mxfp4_moe_grouped_gemv_and_prefill() {
    let rt = CudaRuntime::new(0).expect("live GPU required");
    if !rt.info.is_sm120() {
        return;
    }
    let lib = KernelLibrary::load(&rt, None).unwrap();
    let mut rng = 0x3333_5555_7777_9999u64;

    let num_experts = 8usize;
    let k = 768usize;
    let n = 128usize;
    let n_blocks = k / 32;
    let blob_bytes = n * n_blocks * 17;

    let mut expert_blobs: Vec<Vec<u8>> = Vec::new();
    let mut d_experts: Vec<DevBuf<'_>> = Vec::new();
    for e in 0..num_experts {
        let mut blob = vec![0u8; blob_bytes];
        for r in 0..n {
            for b in 0..n_blocks {
                let base = (r * n_blocks + b) * 17;
                blob[base] = 124 + (((e + r * 3 + b * 5) % 7) as u8);
                for i in 0..16 {
                    let lo = (lcg_u32(&mut rng) & 0x0f) as u8;
                    let hi = (lcg_u32(&mut rng) & 0x0f) as u8;
                    blob[base + 1 + i] = lo | (hi << 4);
                }
            }
        }
        d_experts.push(DevBuf::from_slice(&rt, &blob));
        expert_blobs.push(blob);
    }

    let mut table = vec![0u64; num_experts];
    for e in 0..num_experts {
        if e != 2 && e != 5 {
            table[e] = d_experts[e].ptr;
        }
    }
    let d_table = DevBuf::from_slice(&rt, &table);

    let m_tokens = 2usize;
    let x: Vec<f32> = (0..m_tokens * k).map(|_| lcg_next(&mut rng)).collect();
    let task_expert_ids: Vec<u32> = vec![0, 2, 1, 3, 4, 5, 1, 7];
    let task_token_ids: Vec<u32> = vec![0, 0, 0, 0, 1, 1, 1, 1];
    let task_weights: Vec<f32> = vec![0.3, 0.2, 0.5, 0.4, 0.25, 0.6, 0.7, 0.15];
    let num_tasks = task_expert_ids.len();
    let clamp = 16.0f32;

    let mut ref_y_linear = vec![0.0f32; num_tasks * n];
    let mut ref_y = vec![0.0f32; num_tasks * n];
    for t in 0..num_tasks {
        let eid = task_expert_ids[t] as usize;
        if table[eid] == 0 {
            continue;
        }
        let tok = task_token_ids[t] as usize;
        let xr = &x[tok * k..(tok + 1) * k];
        for r in 0..n {
            let dot = mxfp4_dot_cpu(
                &expert_blobs[eid][r * n_blocks * 17..(r + 1) * n_blocks * 17],
                xr,
            );
            ref_y_linear[t * n + r] = dot * task_weights[t];
            ref_y[t * n + r] = relu2_clamped(dot, clamp) * task_weights[t];
        }
    }

    let d_x = DevBuf::from_slice(&rt, &x);
    let d_eids = DevBuf::from_slice(&rt, &task_expert_ids);
    let d_tids = DevBuf::from_slice(&rt, &task_token_ids);
    let d_w = DevBuf::from_slice(&rt, &task_weights);
    let d_y = DevBuf::alloc(&rt, num_tasks * n * 4);

    lib.mxfp4_moe_grouped_gemv(
        rt.compute_stream,
        MxFp4MoeGroupedGemvParams {
            x: d_x.ptr,
            expert_table: d_table.ptr,
            task_expert_ids: d_eids.ptr,
            task_token_ids: d_tids.ptr,
            task_weights: d_w.ptr,
            y: d_y.ptr,
            blob_offset_bytes: 0,
            num_tasks: num_tasks as u32,
            num_experts: num_experts as u32,
            n: n as u32,
            k: k as u32,
            relu2_clamp: 0.0,
            zero_missing: true,
            enable_pdl: false,
        },
    )
    .unwrap();
    let gpu_y_lin: Vec<f32> = d_y.to_vec(num_tasks * n);
    let (cos_lin, err_lin) = cos_sim_and_max_err(&ref_y_linear, &gpu_y_lin);
    let max_ref_lin = ref_y_linear.iter().fold(1.0f32, |a, &v| a.max(v.abs()));
    assert!(
        cos_lin >= 0.99999 && err_lin / max_ref_lin < 3e-3,
        "mxfp4_moe_grouped_gemv linear cos={cos_lin} rel={}",
        err_lin / max_ref_lin
    );

    lib.mxfp4_moe_grouped_gemv(
        rt.compute_stream,
        MxFp4MoeGroupedGemvParams {
            x: d_x.ptr,
            expert_table: d_table.ptr,
            task_expert_ids: d_eids.ptr,
            task_token_ids: d_tids.ptr,
            task_weights: d_w.ptr,
            y: d_y.ptr,
            blob_offset_bytes: 0,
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

    let gpu_y: Vec<f32> = d_y.to_vec(num_tasks * n);
    let (cos, err) = cos_sim_and_max_err(&ref_y, &gpu_y);
    let max_ref = ref_y.iter().fold(1.0f32, |a, &v| a.max(v.abs()));
    assert!(
        cos >= 0.9999 && err / max_ref < 2.5e-2,
        "mxfp4_moe_grouped_gemv relu2 cos={cos} err={err} max_ref={max_ref} rel={}",
        err / max_ref
    );

    let p_tokens = 12usize;
    let xp: Vec<f32> = (0..p_tokens * k).map(|_| lcg_next(&mut rng)).collect();
    let p_eids: Vec<u32> = vec![1; 10].into_iter().chain(vec![3u32; 2]).collect();
    let p_tids: Vec<u32> = (0..12).collect();
    let p_weights: Vec<f32> = vec![1.0f32; 12];
    let group_eids: Vec<u32> = vec![1, 3];
    let group_offsets: Vec<u32> = vec![0, 10, 12];
    let sorted_ids: Vec<u32> = (0..12).collect();

    let mut ref_pref = vec![0.0f32; 12 * n];
    for t in 0..12 {
        let eid = p_eids[t] as usize;
        let tok = p_tids[t] as usize;
        let xr = &xp[tok * k..(tok + 1) * k];
        for r in 0..n {
            ref_pref[t * n + r] = mxfp4_dot_cpu(
                &expert_blobs[eid][r * n_blocks * 17..(r + 1) * n_blocks * 17],
                xr,
            );
        }
    }

    let d_xp = DevBuf::from_slice(&rt, &xp);
    let d_peids = DevBuf::from_slice(&rt, &p_eids);
    let d_ptids = DevBuf::from_slice(&rt, &p_tids);
    let d_pw = DevBuf::from_slice(&rt, &p_weights);
    let d_geids = DevBuf::from_slice(&rt, &group_eids);
    let d_goffs = DevBuf::from_slice(&rt, &group_offsets);
    let d_sids = DevBuf::from_slice(&rt, &sorted_ids);
    let d_yp = DevBuf::alloc(&rt, 12 * n * 4);

    lib.mxfp4_moe_prefill_grouped_gemm(
        rt.compute_stream,
        MxFp4MoePrefillGroupedGemmParams {
            x: d_xp.ptr,
            expert_table: d_table.ptr,
            task_expert_ids: d_peids.ptr,
            task_token_ids: d_ptids.ptr,
            task_weights: d_pw.ptr,
            group_expert_ids: d_geids.ptr,
            group_offsets: d_goffs.ptr,
            sorted_task_ids: d_sids.ptr,
            y: d_yp.ptr,
            blob_offset_bytes: 0,
            num_groups: 2,
            max_group_len: 10,
            num_tasks: 12,
            num_experts: num_experts as u32,
            n: n as u32,
            k: k as u32,
            relu2_clamp: 0.0,
            zero_missing: true,
            enable_pdl: false,
        },
    )
    .unwrap();

    let gpu_yp: Vec<f32> = d_yp.to_vec(12 * n);
    let (cp, ep) = cos_sim_and_max_err(&ref_pref, &gpu_yp);
    let max_rp = ref_pref.iter().fold(1.0f32, |a, &v| a.max(v.abs()));
    assert!(cp >= 0.99999 && ep / max_rp < 3e-3);
}

#[test]
fn parity_gdp_conv_scan_gram_prompt_gate_norm() {
    let rt = CudaRuntime::new(0).expect("live GPU required");
    let lib = KernelLibrary::load(&rt, None).unwrap();
    let mut rng = 0x4444_5555_6666_7777u64;

    let batch = 2usize;
    let tokens_per_seq = 21usize;
    let total_t = batch * tokens_per_seq;
    let n_heads = 24usize;
    let qk_dim = 128usize;
    let v_dim = 64usize;
    let hh = 3usize;
    let conv_cols = n_heads * qk_dim + n_heads * hh * qk_dim + n_heads * hh * v_dim;
    let proj_stride = conv_cols + n_heads * v_dim;
    let ab_stride = n_heads * (1 + hh);

    let proj: Vec<f32> = (0..total_t * proj_stride)
        .map(|_| lcg_next(&mut rng) * 0.5)
        .collect();
    let ab: Vec<f32> = (0..total_t * ab_stride)
        .map(|_| lcg_next(&mut rng))
        .collect();
    let conv_w: Vec<f32> = (0..conv_cols * 4)
        .map(|_| lcg_next(&mut rng) * 0.4)
        .collect();
    let conv_state_init: Vec<f32> = (0..batch * 3 * conv_cols)
        .map(|_| lcg_next(&mut rng) * 0.3)
        .collect();
    let a_log: Vec<f32> = (0..n_heads)
        .map(|_| -1.0 + lcg_next(&mut rng) * 0.5)
        .collect();
    let dt_bias: Vec<f32> = (0..n_heads).map(|_| lcg_next(&mut rng) * 0.5).collect();
    let s_init: Vec<f32> = (0..batch * n_heads * v_dim * qk_dim)
        .map(|_| lcg_next(&mut rng) * 0.1)
        .collect();
    let gate_norm_w: Vec<f32> = (0..n_heads * v_dim)
        .map(|_| 0.8 + 0.2 * lcg_next(&mut rng))
        .collect();

    let mut ref_conv_state = conv_state_init.clone();
    let mut ref_conv_y = vec![0.0f32; total_t * conv_cols];
    for seq in 0..batch {
        for c in 0..conv_cols {
            let mut s0 = ref_conv_state[seq * 3 * conv_cols + c];
            let mut s1 = ref_conv_state[(seq * 3 + 1) * conv_cols + c];
            let mut s2 = ref_conv_state[(seq * 3 + 2) * conv_cols + c];
            let w0 = conv_w[c * 4];
            let w1 = conv_w[c * 4 + 1];
            let w2 = conv_w[c * 4 + 2];
            let w3 = conv_w[c * 4 + 3];
            for t in 0..tokens_per_seq {
                let gt = seq * tokens_per_seq + t;
                let x = proj[gt * proj_stride + c];
                let acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
                ref_conv_y[gt * conv_cols + c] = silu(acc as f64) as f32;
                s0 = s1;
                s1 = s2;
                s2 = x;
            }
            ref_conv_state[seq * 3 * conv_cols + c] = s0;
            ref_conv_state[(seq * 3 + 1) * conv_cols + c] = s1;
            ref_conv_state[(seq * 3 + 2) * conv_cols + c] = s2;
        }
    }

    let mut ref_s = s_init.clone();
    let mut ref_scan_out = vec![0.0f32; total_t * n_heads * v_dim];
    let k_off = n_heads * qk_dim;
    let v_off = k_off + n_heads * hh * qk_dim;
    for seq in 0..batch {
        for t in 0..tokens_per_seq {
            let gt = seq * tokens_per_seq + t;
            let cy = &ref_conv_y[gt * conv_cols..(gt + 1) * conv_cols];
            let abr = &ab[gt * ab_stride..(gt + 1) * ab_stride];
            for h in 0..n_heads {
                let q_raw = &cy[h * qk_dim..(h + 1) * qk_dim];
                let q_norm =
                    (q_raw.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() + 1e-6).sqrt();
                let q: Vec<f64> = q_raw.iter().map(|&x| x as f64 / q_norm).collect();
                let decay =
                    (-((a_log[h] as f64).exp() * softplus((abr[h] + dt_bias[h]) as f64))).exp();
                let s_base = ((seq * n_heads + h) * v_dim) * qk_dim;
                for v in 0..v_dim {
                    for d in 0..qk_dim {
                        ref_s[s_base + v * qk_dim + d] =
                            (ref_s[s_base + v * qk_dim + d] as f64 * decay) as f32;
                    }
                }
                for j in 0..hh {
                    let ks = k_off + (h * hh + j) * qk_dim;
                    let k_raw = &cy[ks..ks + qk_dim];
                    let k_norm =
                        (k_raw.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() + 1e-6).sqrt();
                    let k_vec: Vec<f64> = k_raw.iter().map(|&x| x as f64 / k_norm).collect();
                    let beta = sigmoid(abr[n_heads + h * hh + j] as f64);
                    let vs = v_off + (h * hh + j) * v_dim;
                    for v in 0..v_dim {
                        let mut sk = 0.0f64;
                        for d in 0..qk_dim {
                            sk += ref_s[s_base + v * qk_dim + d] as f64 * k_vec[d];
                        }
                        let delta = beta * (cy[vs + v] as f64 - sk);
                        for d in 0..qk_dim {
                            ref_s[s_base + v * qk_dim + d] =
                                (ref_s[s_base + v * qk_dim + d] as f64 + delta * k_vec[d]) as f32;
                        }
                    }
                }
                for v in 0..v_dim {
                    let mut od = 0.0f64;
                    for d in 0..qk_dim {
                        od += ref_s[s_base + v * qk_dim + d] as f64 * q[d];
                    }
                    ref_scan_out[(gt * n_heads + h) * v_dim + v] =
                        (od / (qk_dim as f64).sqrt()) as f32;
                }
            }
        }
    }

    let mut ref_gate_out = vec![0.0f32; total_t * n_heads * v_dim];
    for gt in 0..total_t {
        for h in 0..n_heads {
            let mut tv = [0.0f64; 64];
            let mut sq = 0.0f64;
            for i in 0..v_dim {
                let o_val = ref_scan_out[(gt * n_heads + h) * v_dim + i] as f64;
                let z_val = proj[gt * proj_stride + conv_cols + h * v_dim + i] as f64;
                let t = o_val * silu(z_val);
                tv[i] = t;
                sq += t * t;
            }
            let inv = 1.0 / (sq / v_dim as f64 + 1e-5).sqrt();
            for i in 0..v_dim {
                ref_gate_out[(gt * n_heads + h) * v_dim + i] =
                    (tv[i] * inv * gate_norm_w[h * v_dim + i] as f64) as f32;
            }
        }
    }

    let d_proj = DevBuf::from_slice(&rt, &proj);
    let d_cw = DevBuf::from_slice(&rt, &conv_w);
    let d_cs = DevBuf::from_slice(&rt, &conv_state_init);
    let d_cy = DevBuf::alloc(&rt, ref_conv_y.len() * 4);
    lib.gdp_conv_prep(
        rt.compute_stream,
        GdpConvPrepParams {
            proj: d_proj.ptr,
            conv_w: d_cw.ptr,
            conv_state: d_cs.ptr,
            conv_state_ptrs: 0,
            y_out: d_cy.ptr,
            batch: batch as u32,
            tokens_per_seq: tokens_per_seq as u32,
            conv_cols: conv_cols as u32,
            proj_stride: proj_stride as u32,
            enable_pdl: false,
        },
    )
    .unwrap();
    let gpu_cy: Vec<f32> = d_cy.to_vec(ref_conv_y.len());
    let gpu_cs: Vec<f32> = d_cs.to_vec(ref_conv_state.len());
    assert!(cos_sim_and_max_err(&ref_conv_y, &gpu_cy).1 < 1e-6);
    assert!(cos_sim_and_max_err(&ref_conv_state, &gpu_cs).1 < 1e-6);

    let d_ab = DevBuf::from_slice(&rt, &ab);
    let d_alog = DevBuf::from_slice(&rt, &a_log);
    let d_dt = DevBuf::from_slice(&rt, &dt_bias);
    let d_s_seq = DevBuf::from_slice(&rt, &s_init);
    let d_out_seq = DevBuf::alloc(&rt, ref_scan_out.len() * 4);
    lib.gdp_scan(
        rt.compute_stream,
        GdpScanParams {
            conv_y: d_cy.ptr,
            ab: d_ab.ptr,
            a_log: d_alog.ptr,
            dt_bias: d_dt.ptr,
            s_state: d_s_seq.ptr,
            s_state_ptrs: 0,
            out: d_out_seq.ptr,
            batch: batch as u32,
            tokens_per_seq: tokens_per_seq as u32,
            n_heads: n_heads as u32,
            qk_dim: qk_dim as u32,
            v_dim: v_dim as u32,
            num_householder: hh as u32,
            conv_cols: conv_cols as u32,
            ab_stride: ab_stride as u32,
            enable_pdl: false,
        },
    )
    .unwrap();
    let gpu_out_seq: Vec<f32> = d_out_seq.to_vec(ref_scan_out.len());
    let gpu_s_seq: Vec<f32> = d_s_seq.to_vec(ref_s.len());
    let (co, eo) = cos_sim_and_max_err(&ref_scan_out, &gpu_out_seq);
    let (cs_s, es_s) = cos_sim_and_max_err(&ref_s, &gpu_s_seq);
    assert!(co >= 0.999999 && eo < 1e-5);
    assert!(cs_s >= 0.999999 && es_s < 1e-5);

    let n_chunks = tokens_per_seq.div_ceil(16);
    let d_qn = DevBuf::alloc(&rt, batch * n_heads * tokens_per_seq * qk_dim * 4);
    let d_kn = DevBuf::alloc(&rt, batch * n_heads * tokens_per_seq * 3 * qk_dim * 4);
    let d_vn = DevBuf::alloc(&rt, batch * n_heads * tokens_per_seq * 3 * v_dim * 4);
    let d_dec = DevBuf::alloc(&rt, batch * n_heads * tokens_per_seq * 4);
    let d_beta = DevBuf::alloc(&rt, batch * n_heads * tokens_per_seq * 3 * 4);
    let d_gkk = DevBuf::alloc(&rt, batch * n_heads * n_chunks * 48 * 48 * 4);
    let d_gkq = DevBuf::alloc(&rt, batch * n_heads * n_chunks * 48 * 16 * 4);

    lib.gdp_gram(
        rt.compute_stream,
        GdpGramParams {
            conv_y: d_cy.ptr,
            ab: d_ab.ptr,
            a_log: d_alog.ptr,
            dt_bias: d_dt.ptr,
            q_normed: d_qn.ptr,
            k_normed: d_kn.ptr,
            v_out: d_vn.ptr,
            decay_out: d_dec.ptr,
            beta_out: d_beta.ptr,
            gram_kk: d_gkk.ptr,
            gram_kq: d_gkq.ptr,
            batch: batch as u32,
            tokens_per_seq: tokens_per_seq as u32,
            n_heads: n_heads as u32,
            qk_dim: qk_dim as u32,
            v_dim: v_dim as u32,
            conv_cols: conv_cols as u32,
            ab_stride: ab_stride as u32,
            enable_pdl: false,
        },
    )
    .unwrap();

    let d_s_par = DevBuf::from_slice(&rt, &s_init);
    let d_out_par = DevBuf::alloc(&rt, ref_scan_out.len() * 4);
    lib.gdp_scan_prompt(
        rt.compute_stream,
        GdpScanPromptParams {
            q_normed: d_qn.ptr,
            k_normed: d_kn.ptr,
            v_in: d_vn.ptr,
            decay_in: d_dec.ptr,
            beta_in: d_beta.ptr,
            gram_kk: d_gkk.ptr,
            gram_kq: d_gkq.ptr,
            s_state: d_s_par.ptr,
            s_state_ptrs: 0,
            out: d_out_par.ptr,
            batch: batch as u32,
            tokens_per_seq: tokens_per_seq as u32,
            n_heads: n_heads as u32,
            qk_dim: qk_dim as u32,
            v_dim: v_dim as u32,
            enable_pdl: false,
        },
    )
    .unwrap();
    let gpu_out_par: Vec<f32> = d_out_par.to_vec(ref_scan_out.len());
    let gpu_s_par: Vec<f32> = d_s_par.to_vec(ref_s.len());
    let (_, e_par_vs_seq) = cos_sim_and_max_err(&gpu_out_seq, &gpu_out_par);
    let (_, e_s_par_vs_seq) = cos_sim_and_max_err(&gpu_s_seq, &gpu_s_par);
    let (_, e_par_vs_ref) = cos_sim_and_max_err(&ref_scan_out, &gpu_out_par);
    assert!(e_par_vs_seq < 1e-6, "prompt vs seq err={e_par_vs_seq}");
    assert!(
        e_s_par_vs_seq < 1e-6,
        "prompt state vs seq err={e_s_par_vs_seq}"
    );
    assert!(e_par_vs_ref < 1e-6, "prompt vs cpu err={e_par_vs_ref}");

    if rt.caps().tc_sm80 {
        let d_gkk_tf32 = DevBuf::alloc(&rt, batch * n_heads * n_chunks * 48 * 48 * 4);
        let d_gkq_tf32 = DevBuf::alloc(&rt, batch * n_heads * n_chunks * 48 * 16 * 4);
        lib.gdp_gram_tf32(
            rt.compute_stream,
            GdpGramParams {
                conv_y: d_cy.ptr,
                ab: d_ab.ptr,
                a_log: d_alog.ptr,
                dt_bias: d_dt.ptr,
                q_normed: d_qn.ptr,
                k_normed: d_kn.ptr,
                v_out: d_vn.ptr,
                decay_out: d_dec.ptr,
                beta_out: d_beta.ptr,
                gram_kk: d_gkk_tf32.ptr,
                gram_kq: d_gkq_tf32.ptr,
                batch: batch as u32,
                tokens_per_seq: tokens_per_seq as u32,
                n_heads: n_heads as u32,
                qk_dim: qk_dim as u32,
                v_dim: v_dim as u32,
                conv_cols: conv_cols as u32,
                ab_stride: ab_stride as u32,
                enable_pdl: true,
            },
        )
        .unwrap();
        let d_s_tf32 = DevBuf::from_slice(&rt, &s_init);
        let d_out_tf32 = DevBuf::alloc(&rt, ref_scan_out.len() * 4);
        lib.gdp_scan_prompt_tf32(
            rt.compute_stream,
            GdpScanPromptParams {
                q_normed: d_qn.ptr,
                k_normed: d_kn.ptr,
                v_in: d_vn.ptr,
                decay_in: d_dec.ptr,
                beta_in: d_beta.ptr,
                gram_kk: d_gkk_tf32.ptr,
                gram_kq: d_gkq_tf32.ptr,
                s_state: d_s_tf32.ptr,
                s_state_ptrs: 0,
                out: d_out_tf32.ptr,
                batch: batch as u32,
                tokens_per_seq: tokens_per_seq as u32,
                n_heads: n_heads as u32,
                qk_dim: qk_dim as u32,
                v_dim: v_dim as u32,
                enable_pdl: true,
            },
        )
        .unwrap();
        let gpu_out_tf32: Vec<f32> = d_out_tf32.to_vec(ref_scan_out.len());
        let gpu_s_tf32: Vec<f32> = d_s_tf32.to_vec(ref_s.len());
        let (co_t, eo_t) = cos_sim_and_max_err(&ref_scan_out, &gpu_out_tf32);
        let (cs_t, es_t) = cos_sim_and_max_err(&ref_s, &gpu_s_tf32);
        assert!(
            co_t >= 0.99999 && eo_t < 5e-3,
            "tf32 prompt out cos={co_t} err={eo_t}"
        );
        assert!(
            cs_t >= 0.99999 && es_t < 5e-3,
            "tf32 prompt state cos={cs_t} err={es_t}"
        );
    }

    let d_gw = DevBuf::from_slice(&rt, &gate_norm_w);
    let d_gout = DevBuf::alloc(&rt, ref_gate_out.len() * 4);
    lib.gdp_gate_norm(
        rt.compute_stream,
        GdpGateNormParams {
            o: d_out_par.ptr,
            z: d_proj.ptr + (conv_cols * 4) as u64,
            norm_weight: d_gw.ptr,
            out: d_gout.ptr,
            num_tokens: total_t as u32,
            n_heads: n_heads as u32,
            head_dim: v_dim as u32,
            z_stride: proj_stride as u32,
            eps: 1e-5,
            enable_pdl: false,
        },
    )
    .unwrap();
    let gpu_gout: Vec<f32> = d_gout.to_vec(ref_gate_out.len());
    let (cg, eg) = cos_sim_and_max_err(&ref_gate_out, &gpu_gout);
    assert!(cg >= 0.999999 && eg < 1e-5);

    if rt.info.is_sm120() && v_dim == 64 {
        let q_bytes = total_t * (n_heads * v_dim / 32) * MXFP8_QUANT2_BLOCK_BYTES;
        let d_gq_fused = DevBuf::alloc(&rt, q_bytes);
        let d_gq_ref = DevBuf::alloc(&rt, q_bytes);
        let d_gf32 = DevBuf::alloc(&rt, ref_gate_out.len() * 4);
        lib.gdp_gate_norm_q2term(
            rt.compute_stream,
            GdpGateNormParams {
                o: d_out_par.ptr,
                z: d_proj.ptr + (conv_cols * 4) as u64,
                norm_weight: d_gw.ptr,
                out: d_gq_fused.ptr,
                num_tokens: total_t as u32,
                n_heads: n_heads as u32,
                head_dim: v_dim as u32,
                z_stride: proj_stride as u32,
                eps: 1e-5,
                enable_pdl: true,
            },
            d_gf32.ptr,
        )
        .unwrap();
        lib.mxfp8_quantize_x_2term(
            rt.compute_stream,
            MxFp8QuantizeXParams {
                x: d_gf32.ptr,
                x_dtype: DType::F32,
                out_q: d_gq_ref.ptr,
                rows: total_t as u32,
                k: (n_heads * v_dim) as u32,
                enable_pdl: false,
            },
        )
        .unwrap();
        let gf32: Vec<f32> = d_gf32.to_vec(ref_gate_out.len());
        let q_fused: Vec<u8> = d_gq_fused.to_vec(q_bytes);
        let q_ref: Vec<u8> = d_gq_ref.to_vec(q_bytes);
        assert!(cos_sim_and_max_err(&ref_gate_out, &gf32).1 < 1e-5);
        assert_eq!(q_fused, q_ref);

        if n_heads.is_multiple_of(2) {
            let cols = n_heads * v_dim;
            let pl_bytes = mxfp8_planes_bytes(total_t as u32, cols as u32);
            let sc_off = mxfp8_planes_scale_offset(total_t as u32, cols as u32);
            let d_pl_fused = DevBuf::from_slice(&rt, &vec![0u8; pl_bytes]);
            let d_pl_ref = DevBuf::from_slice(&rt, &vec![0u8; pl_bytes]);
            let d_pf32 = DevBuf::alloc(&rt, ref_gate_out.len() * 4);
            lib.gdp_gate_norm_planes(
                rt.compute_stream,
                GdpGateNormParams {
                    o: d_out_par.ptr,
                    z: d_proj.ptr + (conv_cols * 4) as u64,
                    norm_weight: d_gw.ptr,
                    out: 0,
                    num_tokens: total_t as u32,
                    n_heads: n_heads as u32,
                    head_dim: v_dim as u32,
                    z_stride: proj_stride as u32,
                    eps: 1e-5,
                    enable_pdl: true,
                },
                d_pl_fused.ptr,
                d_pl_fused.ptr + sc_off as u64,
                d_pf32.ptr,
            )
            .unwrap();
            lib.mxfp8_quantize_planes(
                rt.compute_stream,
                MxFp8QuantizePlanesParams {
                    x: d_pf32.ptr,
                    row_ids: 0,
                    x_dtype: DType::F32,
                    out_codes: d_pl_ref.ptr,
                    out_scales: d_pl_ref.ptr + sc_off as u64,
                    rows: total_t as u32,
                    cols: cols as u32,
                    enable_pdl: false,
                },
            )
            .unwrap();
            let pf32: Vec<f32> = d_pf32.to_vec(ref_gate_out.len());
            let pl_fused: Vec<u8> = d_pl_fused.to_vec(pl_bytes);
            let pl_ref: Vec<u8> = d_pl_ref.to_vec(pl_bytes);
            assert!(cos_sim_and_max_err(&ref_gate_out, &pf32).1 < 1e-5);
            assert_eq!(pl_fused, pl_ref);
        }
    }
}

#[test]
fn parity_sdsa_kv_idx_scores_topk_attend() {
    let rt = CudaRuntime::new(0).expect("live GPU required");
    let lib = KernelLibrary::load(&rt, None).unwrap();
    let mut rng = 0x5555_7777_9999_1111u64;

    let ln_rows = 3usize;
    let ln_cols = 128usize;
    let ln_x: Vec<f32> = (0..ln_rows * ln_cols).map(|_| lcg_next(&mut rng)).collect();
    let ln_w: Vec<f32> = (0..ln_cols)
        .map(|_| 0.7 + 0.3 * lcg_next(&mut rng))
        .collect();
    let ln_b: Vec<f32> = (0..ln_cols).map(|_| lcg_next(&mut rng) * 0.2).collect();
    let mut ln_ref = vec![0.0f32; ln_rows * ln_cols];
    for r in 0..ln_rows {
        let row = &ln_x[r * ln_cols..(r + 1) * ln_cols];
        let mean = row.iter().map(|&v| v as f64).sum::<f64>() / ln_cols as f64;
        let var = row.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / ln_cols as f64;
        let inv = 1.0 / (var + 1e-6).sqrt();
        for c in 0..ln_cols {
            ln_ref[r * ln_cols + c] =
                ((row[c] as f64 - mean) * inv * ln_w[c] as f64 + ln_b[c] as f64) as f32;
        }
    }
    let d_lnx = DevBuf::from_slice(&rt, &ln_x);
    let d_lnw = DevBuf::from_slice(&rt, &ln_w);
    let d_lnb = DevBuf::from_slice(&rt, &ln_b);
    let d_lno = DevBuf::alloc(&rt, ln_ref.len() * 4);
    lib.layernorm_f32(
        rt.compute_stream,
        LayerNormParams {
            x: d_lnx.ptr,
            weight: d_lnw.ptr,
            bias: d_lnb.ptr,
            out: d_lno.ptr,
            rows: ln_rows as u32,
            cols: ln_cols as u32,
            eps: 1e-6,
            enable_pdl: false,
        },
    )
    .unwrap();
    let gpu_lno: Vec<f32> = d_lno.to_vec(ln_ref.len());
    assert!(cos_sim_and_max_err(&ln_ref, &gpu_lno).1 < 1e-5);

    let page_bytes = 262_144usize;
    let tokens_per_page = 384usize;
    let kv_off = 0usize;
    let idx_off = 202_752usize;
    let kv_len = 2600usize;
    let n_pages = kv_len.div_ceil(tokens_per_page);
    let block_table: Vec<u32> = (0..n_pages as u32).rev().collect();
    let head_dim = 256usize;
    let num_q_heads = 16usize;
    let idx_heads = 4usize;
    let idx_dim = 128usize;

    let mut k_in = vec![0.0f32; kv_len * head_dim];
    let mut v_in = vec![0.0f32; kv_len * head_dim];
    for t in 0..kv_len {
        if t == 17 {
            continue;
        }
        for d in 0..head_dim {
            k_in[t * head_dim + d] = lcg_next(&mut rng) * 2.0;
            v_in[t * head_dim + d] = lcg_next(&mut rng) * 2.0;
        }
    }
    let positions: Vec<u32> = (0..kv_len as u32).collect();

    let d_pages = DevBuf::alloc(&rt, n_pages * page_bytes);
    rt.memset_async(d_pages.ptr, 0, n_pages * page_bytes, rt.compute_stream)
        .unwrap();
    let d_bt = DevBuf::from_slice(&rt, &block_table);
    let d_pos = DevBuf::from_slice(&rt, &positions);
    let d_kin = DevBuf::from_slice(&rt, &k_in);
    let d_vin = DevBuf::from_slice(&rt, &v_in);

    lib.sdsa_kv_store(
        rt.compute_stream,
        SdsaKvStoreParams {
            k_in: d_kin.ptr,
            v_in: d_vin.ptr,
            kv_pages: d_pages.ptr,
            block_tables: d_bt.ptr,
            positions: d_pos.ptr,
            seq_ids: 0,
            num_tokens: kv_len as u32,
            k_stride: head_dim as u32,
            v_stride: head_dim as u32,
            head_dim: head_dim as u32,
            page_bytes: page_bytes as u32,
            tokens_per_page: tokens_per_page as u32,
            kv_offset_in_page: kv_off as u32,
            block_table_stride: n_pages as u32,
            is_bf16_kv: false,
            enable_pdl: false,
        },
    )
    .unwrap();

    let mut q_idx_raw = vec![0.0f32; kv_len * idx_heads * idx_dim];
    let mut k_idx_raw = vec![0.0f32; kv_len * idx_dim];
    let mut w_raw = vec![0.0f32; kv_len * idx_heads];
    for t in 0..kv_len {
        for h in 0..idx_heads {
            if t == kv_len - 1 && h == 2 {
                w_raw[t * idx_heads + h] = 1.5;
                continue;
            }
            w_raw[t * idx_heads + h] = lcg_next(&mut rng);
            for d in 0..idx_dim {
                q_idx_raw[(t * idx_heads + h) * idx_dim + d] = lcg_next(&mut rng) * 1.5;
            }
        }
        for d in 0..idx_dim {
            k_idx_raw[t * idx_dim + d] = lcg_next(&mut rng) * 1.5;
        }
    }
    let idx_k_norm: Vec<f32> = (0..idx_dim)
        .map(|_| 0.8 + 0.2 * lcg_next(&mut rng))
        .collect();
    let idx_k_norm_b: Vec<f32> = (0..idx_dim).map(|_| lcg_next(&mut rng) * 0.1).collect();

    let d_qidx = DevBuf::from_slice(&rt, &q_idx_raw);
    let d_kidx = DevBuf::from_slice(&rt, &k_idx_raw);
    let d_wraw = DevBuf::from_slice(&rt, &w_raw);
    let d_knw = DevBuf::from_slice(&rt, &idx_k_norm);
    let d_knb = DevBuf::from_slice(&rt, &idx_k_norm_b);
    let d_qf = DevBuf::alloc(&rt, kv_len * idx_heads * idx_dim * 4);
    let d_qw = DevBuf::alloc(&rt, kv_len * idx_heads * 4);

    lib.sdsa_idx_prepare(
        rt.compute_stream,
        SdsaIdxPrepareParams {
            q_idx_raw: d_qidx.ptr,
            k_idx_raw: d_kidx.ptr,
            w_raw: d_wraw.ptr,
            idx_k_norm: d_knw.ptr,
            idx_k_norm_b: d_knb.ptr,
            kv_pages: d_pages.ptr,
            block_tables: d_bt.ptr,
            positions: d_pos.ptr,
            seq_ids: 0,
            qf_out: d_qf.ptr,
            qw_out: d_qw.ptr,
            num_tokens: kv_len as u32,
            idx_heads: idx_heads as u32,
            idx_dim: idx_dim as u32,
            k_stride: idx_dim as u32,
            w_stride: idx_heads as u32,
            page_bytes: page_bytes as u32,
            tokens_per_page: tokens_per_page as u32,
            idx_offset_in_page: idx_off as u32,
            block_table_stride: n_pages as u32,
            eps: 1e-6,
            enable_pdl: false,
        },
    )
    .unwrap();

    let q_tok = kv_len - 1;
    let qf_all: Vec<f32> = d_qf.to_vec(kv_len * idx_heads * idx_dim);
    let qw_all: Vec<f32> = d_qw.to_vec(kv_len * idx_heads);
    for d in 0..idx_dim {
        assert_eq!(qf_all[(q_tok * idx_heads + 2) * idx_dim + d], 0.0);
    }
    assert_eq!(qw_all[q_tok * idx_heads + 2], 0.0);

    let d_kv_lens = DevBuf::from_slice(&rt, &[kv_len as u32]);
    let d_q_pos = DevBuf::from_slice(&rt, &[q_tok as u32]);
    let d_scores = DevBuf::alloc(&rt, kv_len * 4);
    let d_qf_last = DevBuf::from_slice(
        &rt,
        &qf_all[q_tok * idx_heads * idx_dim..(q_tok + 1) * idx_heads * idx_dim],
    );
    let d_qw_last = DevBuf::from_slice(&rt, &qw_all[q_tok * idx_heads..(q_tok + 1) * idx_heads]);

    lib.sdsa_idx_scores(
        rt.compute_stream,
        SdsaIdxScoresParams {
            qf: d_qf_last.ptr,
            qw: d_qw_last.ptr,
            kv_pages: d_pages.ptr,
            block_tables: d_bt.ptr,
            kv_lens: d_kv_lens.ptr,
            q_positions: d_q_pos.ptr,
            seq_ids: 0,
            scores_out: d_scores.ptr,
            num_queries: 1,
            max_kv_len: kv_len as u32,
            scores_stride: kv_len as u32,
            idx_heads: idx_heads as u32,
            idx_dim: idx_dim as u32,
            page_bytes: page_bytes as u32,
            tokens_per_page: tokens_per_page as u32,
            idx_offset_in_page: idx_off as u32,
            block_table_stride: n_pages as u32,
            causal: true,
            enable_pdl: false,
        },
    )
    .unwrap();

    let d_sel_idx = DevBuf::alloc(&rt, 2048 * 4);
    let d_sel_cnt = DevBuf::alloc(&rt, 4);
    lib.sdsa_idx_topk(
        rt.compute_stream,
        SdsaIdxTopkParams {
            scores: d_scores.ptr,
            kv_lens: d_kv_lens.ptr,
            q_positions: d_q_pos.ptr,
            seq_ids: 0,
            out_indices: d_sel_idx.ptr,
            out_counts: d_sel_cnt.ptr,
            num_queries: 1,
            scores_stride: kv_len as u32,
            top_k: 2048,
            causal: true,
            enable_pdl: false,
            scratch: 0,
            scratch_bytes: 0,
        },
    )
    .unwrap();

    let gpu_scores: Vec<f32> = d_scores.to_vec(kv_len);
    let gpu_sel: Vec<u32> = d_sel_idx.to_vec(2048);
    let gpu_cnt: Vec<u32> = d_sel_cnt.to_vec(1);
    assert_eq!(gpu_cnt[0], 2048);

    let mut cpu_scores = vec![0.0f32; kv_len];
    let mut cpu_k_eff = vec![0.0f32; kv_len * head_dim];
    let mut cpu_v_eff = vec![0.0f32; kv_len * head_dim];
    for t in 0..kv_len {
        let row = &k_idx_raw[t * idx_dim..(t + 1) * idx_dim];
        let mean = row.iter().map(|&v| v as f64).sum::<f64>() / idx_dim as f64;
        let var = row.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / idx_dim as f64;
        let inv_std = 1.0 / (var + 1e-6).sqrt();
        let mut kn = vec![0.0f32; idx_dim];
        let mut amax = 0.0f32;
        for d in 0..idx_dim {
            let v = ((row[d] as f64 - mean) * inv_std * idx_k_norm[d] as f64
                + idx_k_norm_b[d] as f64) as f32;
            kn[d] = v;
            amax = amax.max(v.abs());
        }
        let s_k = pow2_scale_amax(amax);
        let inv_k = if s_k > 0.0 { 1.0 / s_k } else { 0.0 };
        let mut k_codes = vec![0.0f32; idx_dim];
        for d in 0..idx_dim {
            k_codes[d] = if s_k > 0.0 {
                fp8_e4m3_to_f32(f32_to_fp8_e4m3(kn[d] * inv_k))
            } else {
                0.0
            };
        }
        let mut tot = 0.0f64;
        for h in 0..idx_heads {
            let mut dot = 0.0f64;
            for d in 0..idx_dim {
                dot += qf_all[(q_tok * idx_heads + h) * idx_dim + d] as f64 * k_codes[d] as f64;
            }
            tot += qw_all[q_tok * idx_heads + h] as f64 * dot.max(0.0);
        }
        cpu_scores[t] = (s_k as f64 * tot) as f32;

        for g in 0..2 {
            let mut kmax = 0.0f32;
            let mut vmax = 0.0f32;
            for d in g * 128..(g + 1) * 128 {
                kmax = kmax.max(k_in[t * head_dim + d].abs());
                vmax = vmax.max(v_in[t * head_dim + d].abs());
            }
            let ks = pow2_scale_amax(kmax);
            let vs = pow2_scale_amax(vmax);
            for d in g * 128..(g + 1) * 128 {
                cpu_k_eff[t * head_dim + d] = if ks > 0.0 {
                    fp8_e4m3_to_f32(f32_to_fp8_e4m3(k_in[t * head_dim + d] / ks)) * ks
                } else {
                    0.0
                };
                cpu_v_eff[t * head_dim + d] = if vs > 0.0 {
                    fp8_e4m3_to_f32(f32_to_fp8_e4m3(v_in[t * head_dim + d] / vs)) * vs
                } else {
                    0.0
                };
            }
        }
    }
    let (csc, esc) = cos_sim_and_max_err(&cpu_scores, &gpu_scores);
    assert!(
        csc >= 0.999999 && esc < 1e-3,
        "sdsa_scores cos={csc} err={esc} cpu0..4={:?} gpu0..4={:?}",
        &cpu_scores[..4],
        &gpu_scores[..4]
    );

    let mut ranked: Vec<(f32, usize)> = cpu_scores
        .iter()
        .copied()
        .enumerate()
        .map(|(i, s)| (s, i))
        .collect();
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let expected_set: std::collections::HashSet<u32> =
        ranked.iter().take(2048).map(|&(_, i)| i as u32).collect();
    let got_set: std::collections::HashSet<u32> = gpu_sel.iter().copied().collect();
    assert_eq!(got_set.len(), 2048);
    assert_eq!(expected_set, got_set);

    let q_attn: Vec<f32> = (0..num_q_heads * head_dim)
        .map(|_| lcg_next(&mut rng))
        .collect();
    let scale = 1.0f32 / 16.0;
    let mut ref_attn = vec![0.0f32; num_q_heads * head_dim];
    for qh in 0..num_q_heads {
        let qv = &q_attn[qh * head_dim..(qh + 1) * head_dim];
        let mut sc = vec![0.0f64; 2048];
        let mut mx = f64::NEG_INFINITY;
        for (j, &t_u32) in gpu_sel.iter().enumerate() {
            let t = t_u32 as usize;
            let mut dot = 0.0f64;
            for d in 0..head_dim {
                dot += qv[d] as f64 * cpu_k_eff[t * head_dim + d] as f64;
            }
            let s = dot * scale as f64;
            sc[j] = s;
            mx = mx.max(s);
        }
        let mut sum_e = 0.0f64;
        for s in &mut sc {
            *s = (*s - mx).exp();
            sum_e += *s;
        }
        for d in 0..head_dim {
            let mut acc = 0.0f64;
            for (j, &t_u32) in gpu_sel.iter().enumerate() {
                acc += (sc[j] / sum_e) * cpu_v_eff[t_u32 as usize * head_dim + d] as f64;
            }
            ref_attn[qh * head_dim + d] = acc as f32;
        }
    }

    let d_qa = DevBuf::from_slice(&rt, &q_attn);
    let d_ao = DevBuf::alloc(&rt, num_q_heads * head_dim * 4);
    lib.sdsa_attend(
        rt.compute_stream,
        SdsaAttendParams {
            q: d_qa.ptr,
            kv_pages: d_pages.ptr,
            block_tables: d_bt.ptr,
            sel_indices: d_sel_idx.ptr,
            sel_counts: d_sel_cnt.ptr,
            seq_ids: 0,
            out: d_ao.ptr,
            num_queries: 1,
            q_stride: (num_q_heads * head_dim) as u32,
            top_k_stride: 2048,
            num_q_heads: num_q_heads as u32,
            head_dim: head_dim as u32,
            page_bytes: page_bytes as u32,
            tokens_per_page: tokens_per_page as u32,
            kv_offset_in_page: kv_off as u32,
            block_table_stride: n_pages as u32,
            scale,
            is_bf16_kv: false,
            enable_pdl: false,
        },
    )
    .unwrap();
    let gpu_ao: Vec<f32> = d_ao.to_vec(num_q_heads * head_dim);
    let (ca, ea) = cos_sim_and_max_err(&ref_attn, &gpu_ao);
    assert!(ca >= 0.999999 && ea < 1e-4);
}

#[test]
fn parity_moe_router_ring_merge_relu2_combine() {
    let rt = CudaRuntime::new(0).expect("live GPU required");
    let lib = KernelLibrary::load(&rt, None).unwrap();
    let mut rng = 0x6666_8888_aaaa_ccccu64;

    let num_tokens = 2usize;
    let num_experts = 512usize;
    let top_k = 10usize;
    let routed_scale = 3.16f32;
    let mut logits: Vec<f32> = (0..num_tokens * num_experts)
        .map(|_| lcg_next(&mut rng) * 2.0)
        .collect();
    let mut bias: Vec<f32> = (0..num_experts)
        .map(|_| lcg_next(&mut rng) * 0.25)
        .collect();
    logits[100] = 5.0;
    logits[200] = 5.0;
    bias[100] = 1.0;
    bias[200] = 1.0;

    let mut ref_ids = vec![0u32; num_tokens * top_k];
    let mut ref_weights = vec![0.0f32; num_tokens * top_k];
    for t in 0..num_tokens {
        let mut s_vals = vec![0.0f64; num_experts];
        let mut sel = vec![(0.0f64, 0usize); num_experts];
        for e in 0..num_experts {
            let s = sigmoid(logits[t * num_experts + e] as f64);
            s_vals[e] = s;
            sel[e] = (s + bias[e] as f64, e);
        }
        sel.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let sum_raw: f64 = sel.iter().take(top_k).map(|&(_, e)| s_vals[e]).sum();
        for j in 0..top_k {
            let e = sel[j].1;
            ref_ids[t * top_k + j] = e as u32;
            ref_weights[t * top_k + j] =
                (s_vals[e] / (sum_raw + 1e-20) * routed_scale as f64) as f32;
        }
    }
    assert_eq!(ref_ids[0], 100);
    assert_eq!(ref_ids[1], 200);

    let d_logits = DevBuf::from_slice(&rt, &logits);
    let d_bias = DevBuf::from_slice(&rt, &bias);
    let d_ids = DevBuf::alloc(&rt, num_tokens * top_k * 4);
    let d_w = DevBuf::alloc(&rt, num_tokens * top_k * 4);
    lib.moe_router_sigmoid_top10(
        rt.compute_stream,
        MoeRouterSigmoidTop10Params {
            logits: d_logits.ptr,
            bias: d_bias.ptr,
            out_ids: d_ids.ptr,
            out_weights: d_w.ptr,
            num_tokens: num_tokens as u32,
            num_experts: num_experts as u32,
            top_k: top_k as u32,
            routed_scale,
            enable_pdl: false,
        },
    )
    .unwrap();
    let gpu_ids: Vec<u32> = d_ids.to_vec(num_tokens * top_k);
    let gpu_w: Vec<f32> = d_w.to_vec(num_tokens * top_k);
    assert_eq!(gpu_ids, ref_ids);
    assert!(cos_sim_and_max_err(&ref_weights, &gpu_w).1 < 1e-5);

    let latent_dim = 768usize;
    let mut ctrl_buf = MappedBellBuffer::allocate(&rt, 4096).unwrap();
    let payload_buf = MappedBellBuffer::allocate(&rt, 64 * latent_dim * 4).unwrap();
    assert!(!ctrl_buf.host_ptr().is_null() && ctrl_buf.dev_ptr() != 0);

    let ring_ids: Vec<u32> = vec![
        0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 1, 11, 20, 31, 41, 51, 61, 71, 81, 91,
    ];
    let ring_weights: Vec<f32> = (0..20).map(|i| 0.1 + 0.05 * (i as f32)).collect();
    let lat: Vec<f32> = (0..2 * latent_dim).map(|_| lcg_next(&mut rng)).collect();
    let mut expert_table = vec![0u64; num_experts];
    expert_table[0] = 0x1000;
    expert_table[1] = 0x2000;

    let d_ring_ids = DevBuf::from_slice(&rt, &ring_ids);
    let d_ring_w = DevBuf::from_slice(&rt, &ring_weights);
    let d_lat = DevBuf::from_slice(&rt, &lat);
    let d_tab = DevBuf::from_slice(&rt, &expert_table);
    let d_cpu_slot = DevBuf::alloc(&rt, 20 * 4);
    let d_seq_cnt = DevBuf::from_slice(&rt, &[0u32]);

    lib.moe_ring(
        rt.compute_stream,
        MoeRingParams {
            lat: d_lat.ptr,
            expert_ids: d_ring_ids.ptr,
            weights: d_ring_w.ptr,
            expert_table: d_tab.ptr,
            ctrl_dev: ctrl_buf.dev_ptr(),
            payload_dev: payload_buf.dev_ptr(),
            task_cpu_slot: d_cpu_slot.ptr,
            seq_counter_dev: d_seq_cnt.ptr,
            batch: 2,
            top_k: 10,
            layer: 7,
            latent_dim: latent_dim as u32,
            hidden_dim: 4096,
            clamp: 16.0,
            ring_even_if_empty: false,
            allow_multi_batch: false,
            dedup_cold: false,
            enable_pdl: false,
        },
    )
    .unwrap();
    rt.blocking_sync_compute().unwrap();

    let cpu_slots: Vec<i32> = d_cpu_slot.to_vec(20);
    assert_eq!(cpu_slots[0], -1);
    assert_eq!(cpu_slots[2], -1);
    assert_eq!(cpu_slots[10], -1);
    assert_eq!(cpu_slots[12], -1);
    assert!(cpu_slots[1] >= 0);

    let ctrl_u32 = unsafe { std::slice::from_raw_parts(ctrl_buf.host_ptr() as *const u32, 272) };
    assert_eq!(ctrl_u32[0], 1);
    assert_eq!(ctrl_u32[3], 7);
    let n_cpu = ctrl_u32[4] as usize;
    assert_eq!(n_cpu, 16);
    for (t, &slot_i32) in cpu_slots.iter().enumerate() {
        if slot_i32 >= 0 {
            let slot = slot_i32 as usize;
            let base = 16 + slot * 8;
            assert_eq!(ctrl_u32[base], ring_ids[t]);
            assert_eq!(ctrl_u32[base + 1], 1);
            assert_eq!(ctrl_u32[base + 2], (slot * latent_dim) as u32);
            assert_eq!(ctrl_u32[base + 3], ((32 + slot) * latent_dim) as u32);
            assert!((f32::from_bits(ctrl_u32[base + 4]) - ring_weights[t]).abs() < 1e-7);
        }
    }

    lib.moe_ring(
        rt.compute_stream,
        MoeRingParams {
            lat: d_lat.ptr,
            expert_ids: d_ring_ids.ptr,
            weights: d_ring_w.ptr,
            expert_table: d_tab.ptr,
            ctrl_dev: ctrl_buf.dev_ptr(),
            payload_dev: payload_buf.dev_ptr(),
            task_cpu_slot: d_cpu_slot.ptr,
            seq_counter_dev: d_seq_cnt.ptr,
            batch: 2,
            top_k: 10,
            layer: 7,
            latent_dim: latent_dim as u32,
            hidden_dim: 4096,
            clamp: 16.0,
            ring_even_if_empty: false,
            allow_multi_batch: true,
            dedup_cold: false,
            enable_pdl: false,
        },
    )
    .unwrap();
    rt.blocking_sync_compute().unwrap();
    let multi_slots: Vec<i32> = d_cpu_slot.to_vec(20);
    assert_eq!(multi_slots[0], -1);
    assert_eq!(multi_slots[10], -1);
    assert!(multi_slots[2] >= 0);
    assert!(multi_slots[12] >= 0);
    let ctrl_multi = unsafe { std::slice::from_raw_parts(ctrl_buf.host_ptr() as *const u32, 272) };
    assert_eq!(ctrl_multi[4], 18);
    assert_eq!(ctrl_multi[16 + (multi_slots[2] as usize) * 8 + 5], 2);
    assert_eq!(ctrl_multi[16 + (multi_slots[12] as usize) * 8 + 5], 2);

    lib.moe_ring(
        rt.compute_stream,
        MoeRingParams {
            lat: d_lat.ptr,
            expert_ids: d_ring_ids.ptr,
            weights: d_ring_w.ptr,
            expert_table: d_tab.ptr,
            ctrl_dev: ctrl_buf.dev_ptr(),
            payload_dev: payload_buf.dev_ptr(),
            task_cpu_slot: d_cpu_slot.ptr,
            seq_counter_dev: d_seq_cnt.ptr,
            batch: 2,
            top_k: 10,
            layer: 7,
            latent_dim: latent_dim as u32,
            hidden_dim: 4096,
            clamp: 16.0,
            ring_even_if_empty: false,
            allow_multi_batch: false,
            dedup_cold: false,
            enable_pdl: false,
        },
    )
    .unwrap();
    rt.blocking_sync_compute().unwrap();

    let mut gpu_out = vec![0.0f32; 20 * latent_dim];
    let mut ref_lat_sum = vec![0.0f32; 2 * latent_dim];
    let payload_f32 = unsafe {
        std::slice::from_raw_parts_mut(payload_buf.host_ptr() as *mut f32, 64 * latent_dim)
    };
    for t in 0..20 {
        let tok = t / 10;
        if cpu_slots[t] >= 0 {
            let slot = cpu_slots[t] as usize;
            let in_off = slot * latent_dim;
            let out_off = (32 + slot) * latent_dim;
            for d in 0..latent_dim {
                assert!((payload_f32[in_off + d] - lat[tok * latent_dim + d]).abs() < 1e-6);
                let val = (t as f32 + 1.0) * 0.01 * lat[tok * latent_dim + d];
                payload_f32[out_off + d] = val;
                ref_lat_sum[tok * latent_dim + d] += val;
            }
        } else {
            for d in 0..latent_dim {
                let val = lcg_next(&mut rng);
                gpu_out[t * latent_dim + d] = val;
                ref_lat_sum[tok * latent_dim + d] += val;
            }
        }
    }

    if rt.can_stream_mem_ops() {
        let done_ptr = ctrl_buf.dev_ptr() + 4;
        unsafe {
            let done_host = (ctrl_buf.host_ptr() as *mut u32).add(1);
            *done_host = 1;
        }
        rt.stream_wait_value32(rt.compute_stream, done_ptr, 1, CU_STREAM_WAIT_VALUE_EQ)
            .unwrap();
    }

    let d_gpu_out = DevBuf::from_slice(&rt, &gpu_out);
    let d_lat_sum = DevBuf::alloc(&rt, 2 * latent_dim * 4);
    lib.moe_merge(
        rt.compute_stream,
        MoeMergeParams {
            gpu_out: d_gpu_out.ptr,
            ctrl_dev: ctrl_buf.dev_ptr(),
            payload_dev: payload_buf.dev_ptr(),
            task_cpu_slot: d_cpu_slot.ptr,
            task_weights: 0,
            lat_sum_out: d_lat_sum.ptr,
            batch: 2,
            top_k: 10,
            latent_dim: latent_dim as u32,
            enable_pdl: false,
        },
    )
    .unwrap();
    let gpu_lat_sum: Vec<f32> = d_lat_sum.to_vec(2 * latent_dim);
    assert!(cos_sim_and_max_err(&ref_lat_sum, &gpu_lat_sum).1 < 1e-5);

    let dedup_payload = MappedBellBuffer::allocate(&rt, 160 * latent_dim * 4).unwrap();
    lib.moe_ring(
        rt.compute_stream,
        MoeRingParams {
            lat: d_lat.ptr,
            expert_ids: d_ring_ids.ptr,
            weights: d_ring_w.ptr,
            expert_table: d_tab.ptr,
            ctrl_dev: ctrl_buf.dev_ptr(),
            payload_dev: dedup_payload.dev_ptr(),
            task_cpu_slot: d_cpu_slot.ptr,
            seq_counter_dev: d_seq_cnt.ptr,
            batch: 2,
            top_k: 10,
            layer: 7,
            latent_dim: latent_dim as u32,
            hidden_dim: 4096,
            clamp: 16.0,
            ring_even_if_empty: false,
            allow_multi_batch: true,
            dedup_cold: true,
            enable_pdl: false,
        },
    )
    .unwrap();
    rt.blocking_sync_compute().unwrap();
    let d_slots: Vec<i32> = d_cpu_slot.to_vec(20);
    assert_eq!(d_slots[0], -1);
    assert_eq!(d_slots[10], -1);
    assert!(d_slots[2] >= 0 && d_slots[12] == d_slots[2] + 1);
    let ctrl_dd = unsafe { std::slice::from_raw_parts(ctrl_buf.host_ptr() as *const u32, 528) };
    assert_eq!(ctrl_dd[4], 17);
    let dp_f32 = unsafe {
        std::slice::from_raw_parts_mut(dedup_payload.host_ptr() as *mut f32, 160 * latent_dim)
    };
    let mut ref_dd_sum = vec![0.0f32; 2 * latent_dim];
    for t in 0..20 {
        let tok = t / 10;
        if d_slots[t] >= 0 {
            let slot = d_slots[t] as usize;
            let in_off = slot * latent_dim;
            let out_off = (80 + slot) * latent_dim;
            for d in 0..latent_dim {
                assert!((dp_f32[in_off + d] - lat[tok * latent_dim + d]).abs() < 1e-6);
                let raw_val = (t as f32 + 1.0) * 0.01 * lat[tok * latent_dim + d];
                dp_f32[out_off + d] = raw_val;
                ref_dd_sum[tok * latent_dim + d] += raw_val * ring_weights[t];
            }
        } else {
            for d in 0..latent_dim {
                ref_dd_sum[tok * latent_dim + d] += gpu_out[t * latent_dim + d];
            }
        }
    }
    let d_dd_sum = DevBuf::alloc(&rt, 2 * latent_dim * 4);
    lib.moe_merge(
        rt.compute_stream,
        MoeMergeParams {
            gpu_out: d_gpu_out.ptr,
            ctrl_dev: ctrl_buf.dev_ptr(),
            payload_dev: dedup_payload.dev_ptr(),
            task_cpu_slot: d_cpu_slot.ptr,
            task_weights: d_ring_w.ptr,
            lat_sum_out: d_dd_sum.ptr,
            batch: 2,
            top_k: 10,
            latent_dim: latent_dim as u32,
            enable_pdl: false,
        },
    )
    .unwrap();
    let gpu_dd_sum: Vec<f32> = d_dd_sum.to_vec(2 * latent_dim);
    assert!(cos_sim_and_max_err(&ref_dd_sum, &gpu_dd_sum).1 < 1e-5);

    let d_ge = DevBuf::alloc(&rt, 20 * 4);
    let d_go = DevBuf::alloc(&rt, 21 * 4);
    let d_st = DevBuf::alloc(&rt, 20 * 4);
    lib.moe_group_hot_small(
        rt.compute_stream,
        MoeGroupHotSmallParams {
            expert_ids: d_ring_ids.ptr,
            expert_table: d_tab.ptr,
            group_eids: d_ge.ptr,
            group_offs: d_go.ptr,
            sorted_tids: d_st.ptr,
            total_tasks: 20,
            num_experts: num_experts as u32,
            max_groups: 20,
            enable_pdl: false,
        },
    )
    .unwrap();
    let go_h: Vec<u32> = d_go.to_vec(21);
    let st_h: Vec<u32> = d_st.to_vec(20);
    assert_eq!(go_h[0], 0);
    assert_eq!(go_h[1], 1);
    assert_eq!(go_h[2], 2);
    assert_eq!(go_h[20], 2);
    assert_eq!(st_h[0], 0);
    assert_eq!(st_h[1], 10);
    assert_eq!(st_h[2], u32::MAX);
    let _ = &mut ctrl_buf;

    let r_rows = 3usize;
    let r_cols = 256usize;
    let r_in: Vec<f32> = (0..r_rows * r_cols)
        .map(|_| lcg_next(&mut rng) * 10.0)
        .collect();
    let r_ref_f32: Vec<f32> = r_in.iter().map(|&v| relu2_clamped(v, 16.0)).collect();
    let d_rin = DevBuf::from_slice(&rt, &r_in);
    let d_rq8 = DevBuf::alloc(&rt, r_rows * (r_cols / 32) * 36);
    let d_rf32 = DevBuf::alloc(&rt, r_rows * r_cols * 4);
    lib.relu2_q8_1(
        rt.compute_stream,
        Relu2Q81Params {
            x: d_rin.ptr,
            out_q8_1: d_rq8.ptr,
            out_f32: d_rf32.ptr,
            rows: r_rows as u32,
            cols: r_cols as u32,
            clamp: 16.0,
            enable_pdl: false,
        },
    )
    .unwrap();
    let gpu_rf32: Vec<f32> = d_rf32.to_vec(r_ref_f32.len());
    let (cr, er) = cos_sim_and_max_err(&r_ref_f32, &gpu_rf32);
    assert!(cr >= 0.999999 && er < 1e-4, "relu2 cos={cr} err={er}");
    let gpu_rq8: Vec<u8> = d_rq8.to_vec(r_rows * (r_cols / 32) * 36);
    let mut deq_q8 = vec![0.0f32; r_rows * r_cols];
    for r in 0..r_rows {
        for b in 0..(r_cols / 32) {
            let base = (r * (r_cols / 32) + b) * 36;
            let d = f16_to_f32(u16::from_le_bytes([gpu_rq8[base], gpu_rq8[base + 1]]));
            for j in 0..32 {
                deq_q8[r * r_cols + b * 32 + j] = d * ((gpu_rq8[base + 4 + j] as i8) as f32);
            }
        }
    }
    assert!(cos_sim_and_max_err(&r_ref_f32, &deq_q8).0 >= 0.9999);

    let norm_w: Vec<f32> = (0..latent_dim)
        .map(|_| 0.8 + 0.2 * lcg_next(&mut rng))
        .collect();
    let mut ref_comb = vec![0.0f32; 2 * latent_dim];
    for r in 0..2 {
        let row = &ref_lat_sum[r * latent_dim..(r + 1) * latent_dim];
        let sq: f64 = row.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let inv = 1.0 / (sq / latent_dim as f64 + 1e-5).sqrt();
        for c in 0..latent_dim {
            ref_comb[r * latent_dim + c] = (row[c] as f64 * inv * norm_w[c] as f64) as f32;
        }
    }
    let d_nw = DevBuf::from_slice(&rt, &norm_w);
    let d_comb = DevBuf::alloc(&rt, 2 * latent_dim * 4);
    lib.latent_combine(
        rt.compute_stream,
        LatentCombineParams {
            inputs: d_lat_sum.ptr,
            weights: 0,
            norm_weight: d_nw.ptr,
            out: d_comb.ptr,
            out_bf16: 0,
            rows: 2,
            num_items: 1,
            cols: latent_dim as u32,
            eps: 1e-5,
            enable_pdl: false,
        },
    )
    .unwrap();
    let gpu_comb: Vec<f32> = d_comb.to_vec(2 * latent_dim);
    assert!(cos_sim_and_max_err(&ref_comb, &gpu_comb).1 < 1e-5);
}

#[test]
fn parity_abl4_and_lora_fixed_slots_and_cuda_graph() {
    let rt = CudaRuntime::new(0).expect("live GPU required");
    let lib = KernelLibrary::load(&rt, None).unwrap();
    let mut rng = 0x7777_9999_bbbb_ddddu64;

    let hidden = 3072usize;
    let num_layers = 32usize;
    let max_rank = 3usize;
    let rows = 2usize;

    let build_abl4_blob =
        |rng: &mut u64, active_layer: usize, rank: usize, scale: f32| -> Vec<u8> {
            let layer_stride = 4 + (2 * max_rank * max_rank + hidden * max_rank) * 4;
            let mut buf = vec![0u8; 16 + num_layers * layer_stride];
            let hdr = Abl4VramHeader {
                hidden_size: hidden as u32,
                num_layers: num_layers as u32,
                max_rank: max_rank as u32,
                scale,
            };
            unsafe {
                std::ptr::copy_nonoverlapping(
                    &hdr as *const Abl4VramHeader as *const u8,
                    buf.as_mut_ptr(),
                    16,
                );
            }
            let off = 16 + active_layer * layer_stride;
            buf[off..off + 4].copy_from_slice(&(rank as u32).to_le_bytes());
            let mut f_off = off + 4;
            for _ in 0..(2 * max_rank * max_rank) {
                let v = lcg_next(rng);
                buf[f_off..f_off + 4].copy_from_slice(&v.to_le_bytes());
                f_off += 4;
            }
            for _ in 0..(hidden * max_rank) {
                let v = lcg_next(rng) * 0.05;
                buf[f_off..f_off + 4].copy_from_slice(&v.to_le_bytes());
                f_off += 4;
            }
            buf
        };

    let apply_abl4_cpu = |blob: &[u8], layer: usize, site: usize, row: &mut [f32]| {
        let scale = f32::from_le_bytes(blob[12..16].try_into().unwrap());
        if scale == 0.0 {
            return;
        }
        let layer_stride = 4 + (2 * max_rank * max_rank + hidden * max_rank) * 4;
        let off = 16 + layer * layer_stride;
        let kl = u32::from_le_bytes(blob[off..off + 4].try_into().unwrap()) as usize;
        if kl == 0 {
            return;
        }
        let mat_off = off + 4 + site * max_rank * max_rank * 4;
        let basis_off = off + 4 + 2 * max_rank * max_rank * 4;
        let mut c = vec![0.0f64; kl];
        for (i, &rv) in row.iter().enumerate().take(hidden) {
            for (q, cv) in c.iter_mut().enumerate() {
                let b_off = basis_off + (i * max_rank + q) * 4;
                let bv = f32::from_le_bytes(blob[b_off..b_off + 4].try_into().unwrap()) as f64;
                *cv += rv as f64 * bv;
            }
        }
        let mut t = vec![0.0f64; kl];
        for (j, tv) in t.iter_mut().enumerate() {
            for (q, &cv) in c.iter().enumerate() {
                let m_off = mat_off + (j * max_rank + q) * 4;
                let mv = f32::from_le_bytes(blob[m_off..m_off + 4].try_into().unwrap()) as f64;
                *tv += (mv * scale as f64) * cv;
            }
        }
        for (i, rv) in row.iter_mut().enumerate().take(hidden) {
            let mut delta = 0.0f64;
            for (j, &tv) in t.iter().enumerate() {
                let b_off = basis_off + (i * max_rank + j) * 4;
                let bv = f32::from_le_bytes(blob[b_off..b_off + 4].try_into().unwrap()) as f64;
                delta += tv * bv;
            }
            *rv = (*rv as f64 - delta) as f32;
        }
    };

    let abl_a = build_abl4_blob(&mut rng, 11, 3, 1.0);
    let abl_b = build_abl4_blob(&mut rng, 11, 2, 0.75);
    let abl_off = build_abl4_blob(&mut rng, 11, 0, 0.0);

    let lora_rank_a = 8usize;
    let lora_rank_b = 4usize;
    let a_mat_a: Vec<f32> = (0..lora_rank_a * hidden)
        .map(|_| lcg_next(&mut rng) * 0.2)
        .collect();
    let b_mat_a: Vec<f32> = (0..hidden * lora_rank_a)
        .map(|_| lcg_next(&mut rng) * 0.2)
        .collect();
    let a_mat_b: Vec<f32> = (0..lora_rank_b * hidden)
        .map(|_| lcg_next(&mut rng) * 0.2)
        .collect();
    let b_mat_b: Vec<f32> = (0..hidden * lora_rank_b)
        .map(|_| lcg_next(&mut rng) * 0.2)
        .collect();

    let d_abl_slot = DevBuf::alloc(&rt, 2 << 20);
    let d_lora_weights = DevBuf::alloc(&rt, 4 << 20);
    let d_lora_descs = DevBuf::alloc(&rt, std::mem::size_of::<LoraSlotDesc>() * 4);
    let x_in: Vec<f32> = (0..rows * hidden).map(|_| lcg_next(&mut rng)).collect();
    let y_init: Vec<f32> = (0..rows * hidden).map(|_| lcg_next(&mut rng)).collect();
    let d_x = DevBuf::from_slice(&rt, &x_in);
    let d_y = DevBuf::alloc(&rt, rows * hidden * 4);

    let mut graph = SegmentedCudaGraph::new();
    graph
        .capture_segment(&rt, rt.compute_stream, |stream| {
            lib.abl4_full_rxr_rows(
                stream,
                Abl4FullRxrRowsParams {
                    y: d_y.ptr,
                    abl_slot: d_abl_slot.ptr,
                    layer_index: 11,
                    site: 1,
                    rows: rows as u32,
                    hidden_size: hidden as u32,
                    scale_override: 1.0,
                    enable_pdl: true,
                },
            )?;
            lib.lora_apply_gemv(
                stream,
                LoraApplyGemvParams {
                    x: d_x.ptr,
                    y: d_y.ptr,
                    descs: d_lora_descs.ptr,
                    slot_idx: 0,
                    rows: rows as u32,
                    in_features: hidden as u32,
                    out_features: hidden as u32,
                    extra_scale: 1.0,
                    enable_pdl: true,
                },
            )
        })
        .unwrap();

    let run_cpu_step =
        |abl_blob: &[u8], a_mat: &[f32], b_mat: &[f32], rank: usize, scale: f32| -> Vec<f32> {
            let mut out = y_init.clone();
            for r in 0..rows {
                apply_abl4_cpu(abl_blob, 11, 1, &mut out[r * hidden..(r + 1) * hidden]);
                if rank > 0 && scale != 0.0 {
                    let mut h = vec![0.0f64; rank];
                    for ri in 0..rank {
                        for k in 0..hidden {
                            h[ri] += a_mat[ri * hidden + k] as f64 * x_in[r * hidden + k] as f64;
                        }
                    }
                    for n in 0..hidden {
                        let mut acc = 0.0f64;
                        for ri in 0..rank {
                            acc += b_mat[n * rank + ri] as f64 * h[ri];
                        }
                        out[r * hidden + n] =
                            (out[r * hidden + n] as f64 + scale as f64 * acc) as f32;
                    }
                }
            }
            out
        };

    let upload_lora = |a_mat: &[f32], b_mat: &[f32], rank: usize, scale: f32| {
        let a_ptr = d_lora_weights.ptr;
        let b_ptr = d_lora_weights.ptr + (a_mat.len() * 4) as u64;
        if !a_mat.is_empty() {
            rt.copy_htod_async(a_ptr, a_mat, rt.compute_stream).unwrap();
            rt.copy_htod_async(b_ptr, b_mat, rt.compute_stream).unwrap();
        }
        let desc = LoraSlotDesc {
            a_ptr,
            b_ptr,
            in_features: hidden as u32,
            out_features: hidden as u32,
            rank: rank as u32,
            scale,
        };
        let bytes = unsafe {
            std::slice::from_raw_parts(
                &desc as *const LoraSlotDesc as *const u8,
                std::mem::size_of::<LoraSlotDesc>(),
            )
        };
        rt.copy_htod_async(d_lora_descs.ptr, bytes, rt.compute_stream)
            .unwrap();
    };

    rt.copy_htod_async(d_abl_slot.ptr, &abl_a, rt.compute_stream)
        .unwrap();
    upload_lora(&a_mat_a, &b_mat_a, lora_rank_a, 1.5);
    rt.copy_htod_async(d_y.ptr, &y_init, rt.compute_stream)
        .unwrap();
    graph.launch_all(rt.compute_stream).unwrap();
    let out_a: Vec<f32> = d_y.to_vec(rows * hidden);
    let ref_a = run_cpu_step(&abl_a, &a_mat_a, &b_mat_a, lora_rank_a, 1.5);
    assert!(cos_sim_and_max_err(&ref_a, &out_a).1 < 1e-4);

    rt.copy_htod_async(d_abl_slot.ptr, &abl_b, rt.compute_stream)
        .unwrap();
    upload_lora(&a_mat_b, &b_mat_b, lora_rank_b, 0.5);
    rt.copy_htod_async(d_y.ptr, &y_init, rt.compute_stream)
        .unwrap();
    graph.launch_all(rt.compute_stream).unwrap();
    let out_b: Vec<f32> = d_y.to_vec(rows * hidden);
    let ref_b = run_cpu_step(&abl_b, &a_mat_b, &b_mat_b, lora_rank_b, 0.5);
    assert!(cos_sim_and_max_err(&ref_b, &out_b).1 < 1e-4);

    rt.copy_htod_async(d_abl_slot.ptr, &abl_off, rt.compute_stream)
        .unwrap();
    upload_lora(&[], &[], 0, 0.0);
    rt.copy_htod_async(d_y.ptr, &y_init, rt.compute_stream)
        .unwrap();
    graph.launch_all(rt.compute_stream).unwrap();
    let out_off: Vec<f32> = d_y.to_vec(rows * hidden);
    assert!(cos_sim_and_max_err(&y_init, &out_off).1 < 1e-6);
}

struct MockDiskFallback {
    blobs: HashMap<(usize, usize), Vec<u8>>,
    calls: AtomicUsize,
}

impl HostExpertDiskFallback for MockDiskFallback {
    fn read_expert(
        &self,
        layer: usize,
        expert_id: usize,
        dst: &mut [u8],
    ) -> Result<usize, CudaError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let src = self
            .blobs
            .get(&(layer, expert_id))
            .ok_or_else(|| CudaError::InvalidArg("missing mock disk expert".to_string()))?;
        dst[..src.len()].copy_from_slice(src);
        Ok(src.len())
    }
}

#[test]
fn host_vmm_expert_store_elastic_pin_and_async_promote() {
    let rt = CudaRuntime::new(0).expect("live GPU required");

    let mistral5_store = HostVmmExpertStore::mistral5(&rt).unwrap();
    assert_eq!(mistral5_store.num_layers(), MISTRAL5_EXPERT_LAYERS);
    assert_eq!(
        mistral5_store.experts_per_layer(),
        MISTRAL5_EXPERTS_PER_LAYER
    );
    assert_eq!(
        mistral5_store.experts_per_chunk(),
        MISTRAL5_EXPERTS_PER_CHUNK
    );
    assert_eq!(mistral5_store.chunks_per_layer(), MISTRAL5_CHUNKS_PER_LAYER);
    assert_eq!(mistral5_store.total_chunks(), MISTRAL5_TOTAL_CHUNKS);
    assert_eq!(
        mistral5_store.reserved_bytes(),
        MISTRAL5_EXPERT_LAYERS * MISTRAL5_EXPERTS_PER_LAYER * MISTRAL5_EXPERT_BLOB_BYTES
    );
    assert_eq!(mistral5_store.mapped_bytes(), 0);
    let c0 = mistral5_store.locate(0, 0).unwrap();
    assert_eq!((c0.chunk_idx, c0.offset_in_chunk), (0, 0));
    let c39 = mistral5_store.locate(0, 39).unwrap();
    assert_eq!(
        (c39.chunk_idx, c39.offset_in_chunk),
        (0, 39 * MISTRAL5_EXPERT_BLOB_BYTES)
    );
    let c40 = mistral5_store.locate(0, 40).unwrap();
    assert_eq!((c40.chunk_idx, c40.offset_in_chunk), (1, 0));
    let c_last = mistral5_store.locate(28, 511).unwrap();
    assert_eq!(
        (c_last.chunk_idx, c_last.offset_in_chunk),
        (376, 31 * MISTRAL5_EXPERT_BLOB_BYTES)
    );
    drop(mistral5_store);

    let chunk_bytes = 128 << 20;
    let store =
        HostVmmExpertStore::new(&rt, 2, 40, MISTRAL5_EXPERT_BLOB_BYTES, chunk_bytes).unwrap();
    let chunk_alloc = store.chunk_alloc_bytes(0);
    assert_eq!(chunk_alloc, 40 * MISTRAL5_EXPERT_BLOB_BYTES);
    assert_eq!(store.total_chunks(), 2);

    let exp0_data: Vec<u8> = (0..MISTRAL5_EXPERT_BLOB_BYTES)
        .map(|i| ((i * 7 + 3) & 0xff) as u8)
        .collect();
    let exp1_data: Vec<u8> = (0..MISTRAL5_EXPERT_BLOB_BYTES)
        .map(|i| ((i * 13 + 11) & 0xff) as u8)
        .collect();
    store.write_expert_bytes(0, 5, &exp0_data).unwrap();
    store.write_expert_bytes(1, 2, &exp1_data).unwrap();
    assert_eq!(store.chunk_state(0), ChunkState::Mapped);
    assert_eq!(store.chunk_state(1), ChunkState::Mapped);
    assert_eq!(store.mapped_bytes(), 2 * chunk_alloc);

    let mut blobs = HashMap::new();
    blobs.insert((0, 5), exp0_data.clone());
    blobs.insert((1, 2), exp1_data.clone());
    let fb = MockDiskFallback {
        blobs,
        calls: AtomicUsize::new(0),
    };

    let pin1 = store.try_pin_expert(1, 2).unwrap().unwrap();
    assert_eq!(store.pin_count(1), 1);
    let (chunk1_addr, _) = store.pin_chunk(1).unwrap();
    assert_eq!((chunk1_addr as usize) % HOST_MMAP_ALIGN_BYTES, 0);
    store.unpin_chunk(1);
    assert_eq!(pin1.as_slice(), exp1_data.as_slice());

    let freed = store.shrink_unpinned(2 * chunk_alloc).unwrap();
    assert_eq!(freed, chunk_alloc);
    assert_eq!(store.chunk_state(0), ChunkState::Unmapped);
    assert_eq!(store.chunk_state(1), ChunkState::Mapped);
    drop(pin1);
    assert_eq!(store.pin_count(1), 0);

    let mut read_buf = vec![0u8; MISTRAL5_EXPERT_BLOB_BYTES];
    let from_ram = store
        .read_expert_with_fallback(0, 5, &mut read_buf, Some(&fb))
        .unwrap();
    assert!(!from_ram);
    assert_eq!(read_buf, exp0_data);
    assert_eq!(fb.calls.load(Ordering::Relaxed), 1);

    let d_vram = DevBuf::alloc(&rt, MISTRAL5_EXPERT_BLOB_BYTES);
    let pending = store
        .promote_expert_async(d_vram.ptr, 1, 2, Some(&fb))
        .unwrap();
    assert!(!pending.used_disk_fallback());
    assert_eq!(store.pin_count(1), 1);
    let freed_during_dma = store.shrink_unpinned(chunk_bytes).unwrap();
    assert_eq!(freed_during_dma, 0);
    pending.sync().unwrap();
    assert_eq!(store.pin_count(1), 0);
    let promoted: Vec<u8> = d_vram.to_vec(MISTRAL5_EXPERT_BLOB_BYTES);
    assert_eq!(promoted, exp1_data);

    let d_vram_fb = DevBuf::alloc(&rt, MISTRAL5_EXPERT_BLOB_BYTES);
    let pending_fb = store
        .promote_expert_async(d_vram_fb.ptr, 0, 5, Some(&fb))
        .unwrap();
    assert!(pending_fb.used_disk_fallback());
    pending_fb.sync().unwrap();
    let promoted_fb: Vec<u8> = d_vram_fb.to_vec(MISTRAL5_EXPERT_BLOB_BYTES);
    assert_eq!(promoted_fb, exp0_data);

    let added = store
        .regrow_chunks(chunk_alloc, |chunk_idx, slice| {
            assert_eq!(chunk_idx, 0);
            let off = 5 * MISTRAL5_EXPERT_BLOB_BYTES;
            slice[off..off + MISTRAL5_EXPERT_BLOB_BYTES].copy_from_slice(&exp0_data);
            Ok(())
        })
        .unwrap();
    assert_eq!(added, chunk_alloc);
    assert_eq!(store.chunk_state(0), ChunkState::Mapped);
    assert!(
        store
            .read_expert_with_fallback(0, 5, &mut read_buf, Some(&fb))
            .unwrap()
    );
    assert_eq!(read_buf, exp0_data);

    let mut pool = CoarseVmmPool::new_host(&rt, 256 << 20, 128 << 20).unwrap();
    assert_eq!(pool.slab_count(), 2);
    assert_eq!(pool.regrow_slabs(128 << 20).unwrap(), 128 << 20);
    assert!(pool.is_slab_mapped(0));
    assert_eq!(
        pool.shrink_slabs_excluding(128 << 20, |_| false).unwrap(),
        128 << 20
    );
    assert_eq!(pool.mapped_bytes(), 0);
}

#[test]
fn parity_mxfp8_prequant_decode_and_prefill() {
    let rt = CudaRuntime::new(0).expect("live GPU required");
    if !rt.info.is_sm120() {
        return;
    }
    let lib = KernelLibrary::load(&rt, None).unwrap();
    let mut rng = 0x9182_7364_5544_3322u64;

    let (n, k) = (131usize, 512usize);
    let n_chunks = k / 128;
    let mut w_mxfp8 = vec![0u8; n * n_chunks * 132];
    for row in 0..n {
        for c in 0..n_chunks {
            let base = (row * n_chunks + c) * 132;
            for g in 0..4 {
                w_mxfp8[base + g] = 123 + (((row * 7 + c * 3 + g * 5) % 9) as u8);
            }
            for i in 0..128 {
                w_mxfp8[base + 4 + i] = f32_to_fp8_e4m3(lcg_next(&mut rng) * 3.0);
            }
        }
    }
    let mut w_deq = Vec::with_capacity(n * k);
    for row in 0..n {
        w_deq.extend_from_slice(&dequant_mxfp8_row(
            &w_mxfp8[row * n_chunks * 132..(row + 1) * n_chunks * 132],
            k,
        ));
    }
    let d_w = DevBuf::from_slice(&rt, &w_mxfp8);

    let d_w_bf16 = DevBuf::alloc(&rt, n * k * 2);
    lib.dequant_mxfp8_tile_to_bf16(
        rt.compute_stream,
        d_w.ptr,
        d_w_bf16.ptr,
        0,
        n as u32,
        k as u32,
        false,
    )
    .unwrap();
    let gpu_w_bf16: Vec<u16> = d_w_bf16.to_vec(n * k);
    let gpu_w_f32: Vec<f32> = gpu_w_bf16.iter().map(|&b| bf16_to_f32(b)).collect();
    let (cw, _) = cos_sim_and_max_err(&w_deq, &gpu_w_f32);
    assert!(cw >= 0.99999, "dequant_mxfp8_tile_to_bf16 cos={cw}");

    for m in 1..=4usize {
        let x: Vec<f32> = (0..m * k).map(|_| lcg_next(&mut rng) * 2.0).collect();
        let x_bf16: Vec<u16> = x.iter().map(|&v| f32_to_bf16(v)).collect();
        let mut ref_y = vec![0.0f32; m * n];
        for mi in 0..m {
            for ni in 0..n {
                let mut acc = 0.0f64;
                for ki in 0..k {
                    acc += (x[mi * k + ki] as f64) * (w_deq[ni * k + ki] as f64);
                }
                ref_y[mi * n + ni] = acc as f32;
            }
        }
        let d_x = DevBuf::from_slice(&rt, &x);
        let d_x_bf16 = DevBuf::from_slice(&rt, &x_bf16);
        let d_qx = DevBuf::alloc(&rt, m * (k / 32) * MXFP8_QUANT2_BLOCK_BYTES);
        let d_y = DevBuf::alloc(&rt, m * n * 4);

        lib.mxfp8_quantize_x_2term(
            rt.compute_stream,
            MxFp8QuantizeXParams {
                x: d_x.ptr,
                x_dtype: DType::F32,
                out_q: d_qx.ptr,
                rows: m as u32,
                k: k as u32,
                enable_pdl: false,
            },
        )
        .unwrap();
        lib.mxfp8_decode_gemv_prequant(
            rt.compute_stream,
            MxFp8DecodeGemvPrequantParams {
                qx: d_qx.ptr,
                w: d_w.ptr,
                y: d_y.ptr,
                m: m as u32,
                n: n as u32,
                k: k as u32,
                enable_pdl: false,
            },
        )
        .unwrap();
        let gpu_y: Vec<f32> = d_y.to_vec(m * n);
        let (cos, err) = cos_sim_and_max_err(&ref_y, &gpu_y);
        let max_ref = ref_y.iter().fold(1.0f32, |a, &v| a.max(v.abs()));
        assert!(
            cos >= 0.99999 && err / max_ref < 2e-3,
            "mxfp8_decode_gemv_prequant F32 M={m}: cos={cos} rel={}",
            err / max_ref
        );

        lib.mxfp8_quantize_x_2term(
            rt.compute_stream,
            MxFp8QuantizeXParams {
                x: d_x_bf16.ptr,
                x_dtype: DType::Bf16,
                out_q: d_qx.ptr,
                rows: m as u32,
                k: k as u32,
                enable_pdl: false,
            },
        )
        .unwrap();
        lib.mxfp8_decode_gemv_prequant(
            rt.compute_stream,
            MxFp8DecodeGemvPrequantParams {
                qx: d_qx.ptr,
                w: d_w.ptr,
                y: d_y.ptr,
                m: m as u32,
                n: n as u32,
                k: k as u32,
                enable_pdl: false,
            },
        )
        .unwrap();
        let gpu_y_bf: Vec<f32> = d_y.to_vec(m * n);
        let (cos_bf, _) = cos_sim_and_max_err(&ref_y, &gpu_y_bf);
        assert!(
            cos_bf >= 0.9999,
            "mxfp8_decode_gemv_prequant BF16 M={m}: cos={cos_bf}"
        );
    }

    for &(n_sk, k_sk) in &[
        (131usize, 1536usize),
        (512usize, 3072usize),
        (2560usize, 1024usize),
        (4112usize, 1024usize),
    ] {
        let nc = k_sk / 128;
        let mut ws = vec![0u8; n_sk * nc * 132];
        for row in 0..n_sk {
            for c in 0..nc {
                let base = (row * nc + c) * 132;
                for g in 0..4 {
                    ws[base + g] = 123 + (((row * 5 + c * 7 + g * 3) % 9) as u8);
                }
                for i in 0..128 {
                    ws[base + 4 + i] = f32_to_fp8_e4m3(lcg_next(&mut rng) * 2.5);
                }
            }
        }
        let mut ws_deq = Vec::with_capacity(n_sk * k_sk);
        for row in 0..n_sk {
            ws_deq.extend_from_slice(&dequant_mxfp8_row(
                &ws[row * nc * 132..(row + 1) * nc * 132],
                k_sk,
            ));
        }
        let d_ws = DevBuf::from_slice(&rt, &ws);
        for &m in &[1usize, 2, 4, 6, 8] {
            let x: Vec<f32> = (0..m * k_sk).map(|_| lcg_next(&mut rng) * 2.0).collect();
            let mut ref_y = vec![0.0f32; m * n_sk];
            for mi in 0..m {
                for ni in 0..n_sk {
                    let mut acc = 0.0f64;
                    for ki in 0..k_sk {
                        acc += (x[mi * k_sk + ki] as f64) * (ws_deq[ni * k_sk + ki] as f64);
                    }
                    ref_y[mi * n_sk + ni] = acc as f32;
                }
            }
            let d_x = DevBuf::from_slice(&rt, &x);
            let d_qx = DevBuf::alloc(&rt, m * (k_sk / 32) * MXFP8_QUANT2_BLOCK_BYTES);
            let d_y = DevBuf::from_slice(&rt, &vec![999.0f32; m * n_sk]);
            lib.mxfp8_quantize_x_2term(
                rt.compute_stream,
                MxFp8QuantizeXParams {
                    x: d_x.ptr,
                    x_dtype: DType::F32,
                    out_q: d_qx.ptr,
                    rows: m as u32,
                    k: k_sk as u32,
                    enable_pdl: false,
                },
            )
            .unwrap();
            lib.mxfp8_decode_gemv_prequant(
                rt.compute_stream,
                MxFp8DecodeGemvPrequantParams {
                    qx: d_qx.ptr,
                    w: d_ws.ptr,
                    y: d_y.ptr,
                    m: m as u32,
                    n: n_sk as u32,
                    k: k_sk as u32,
                    enable_pdl: false,
                },
            )
            .unwrap();
            let got: Vec<f32> = d_y.to_vec(m * n_sk);
            let (cos, err) = cos_sim_and_max_err(&ref_y, &got);
            let max_ref = ref_y.iter().fold(1.0f32, |a, &v| a.max(v.abs()));
            assert!(
                cos >= 0.99999 && err / max_ref < 2e-3,
                "mxfp8_decode_gemv_prequant split-K N={n_sk} K={k_sk} M={m}: cos={cos} rel={}",
                err / max_ref
            );
        }
    }

    for &(m_p, n_p, k_p) in &[
        (19usize, 135usize, 256usize),
        (130usize, 5376usize, 128usize),
    ] {
        let nc = k_p / 128;
        let mut wp = vec![0u8; n_p * nc * 132];
        for row in 0..n_p {
            for c in 0..nc {
                let base = (row * nc + c) * 132;
                for g in 0..4 {
                    wp[base + g] = 125 + (((row + c + g) % 5) as u8);
                }
                for i in 0..128 {
                    wp[base + 4 + i] = f32_to_fp8_e4m3(lcg_next(&mut rng) * 2.0);
                }
            }
        }
        let xp: Vec<f32> = (0..m_p * k_p).map(|_| lcg_next(&mut rng) * 1.5).collect();
        let d_wp = DevBuf::from_slice(&rt, &wp);
        let d_xp = DevBuf::from_slice(&rt, &xp);
        let d_qxp = DevBuf::alloc(&rt, m_p * (k_p / 32) * MXFP8_QUANT2_BLOCK_BYTES);
        let d_yp_f32 = DevBuf::alloc(&rt, m_p * n_p * 4);
        let d_yp_bf16 = DevBuf::alloc(&rt, m_p * n_p * 2);

        lib.mxfp8_quantize_x_2term(
            rt.compute_stream,
            MxFp8QuantizeXParams {
                x: d_xp.ptr,
                x_dtype: DType::F32,
                out_q: d_qxp.ptr,
                rows: m_p as u32,
                k: k_p as u32,
                enable_pdl: false,
            },
        )
        .unwrap();
        lib.mxfp8_prefill_gemm_prequant(
            rt.compute_stream,
            MxFp8PrefillGemmPrequantParams {
                qx: d_qxp.ptr,
                w: d_wp.ptr,
                y: d_yp_f32.ptr,
                y_dtype: DType::F32,
                m: m_p as u32,
                n: n_p as u32,
                k: k_p as u32,
                enable_pdl: false,
            },
        )
        .unwrap();
        lib.mxfp8_prefill_gemm_prequant(
            rt.compute_stream,
            MxFp8PrefillGemmPrequantParams {
                qx: d_qxp.ptr,
                w: d_wp.ptr,
                y: d_yp_bf16.ptr,
                y_dtype: DType::Bf16,
                m: m_p as u32,
                n: n_p as u32,
                k: k_p as u32,
                enable_pdl: false,
            },
        )
        .unwrap();

        let gpu_f32: Vec<f32> = d_yp_f32.to_vec(m_p * n_p);
        let gpu_bf16: Vec<u16> = d_yp_bf16.to_vec(m_p * n_p);
        let gpu_bf16_f32: Vec<f32> = gpu_bf16.iter().map(|&b| bf16_to_f32(b)).collect();

        let sample_rows = [0usize, 1, m_p / 2, m_p - 1];
        let sample_cols = [0usize, 15, 63, n_p / 2, n_p - 1];
        let mut ref_sample = Vec::new();
        let mut gpu_sample = Vec::new();
        let mut bf_sample = Vec::new();
        for &ni in &sample_cols {
            let wrow = dequant_mxfp8_row(&wp[ni * nc * 132..(ni + 1) * nc * 132], k_p);
            for &mi in &sample_rows {
                let mut acc = 0.0f64;
                for ki in 0..k_p {
                    acc += (xp[mi * k_p + ki] as f64) * (wrow[ki] as f64);
                }
                ref_sample.push(acc as f32);
                gpu_sample.push(gpu_f32[mi * n_p + ni]);
                bf_sample.push(gpu_bf16_f32[mi * n_p + ni]);
            }
        }
        let (c_f32, _) = cos_sim_and_max_err(&ref_sample, &gpu_sample);
        let (c_bf, _) = cos_sim_and_max_err(&ref_sample, &bf_sample);
        assert!(
            c_f32 >= 0.99999,
            "mxfp8_prefill_gemm_prequant F32 M={m_p} N={n_p}: cos={c_f32}"
        );
        assert!(
            c_bf >= 0.9999,
            "mxfp8_prefill_gemm_prequant BF16 M={m_p} N={n_p}: cos={c_bf}"
        );
    }

    let (m_c, n_c, k_c) = (104usize, 260usize, 256usize);
    let nc = k_c / 128;
    let mut wc = vec![0u8; n_c * nc * 132];
    for row in 0..n_c {
        for c in 0..nc {
            let base = (row * nc + c) * 132;
            for g in 0..4 {
                wc[base + g] = 125;
            }
            for i in 0..128 {
                wc[base + 4 + i] = f32_to_fp8_e4m3(lcg_next(&mut rng) * 2.0);
            }
        }
    }
    let xc: Vec<f32> = (0..m_c * k_c).map(|_| lcg_next(&mut rng) * 1.5).collect();
    let d_wc = DevBuf::from_slice(&rt, &wc);
    let d_xc = DevBuf::from_slice(&rt, &xc);
    let d_yc = DevBuf::alloc(&rt, m_c * n_c * 4);
    let d_sc = DevBuf::alloc(&rt, 16 << 20);
    lib.mxfp8_prefill_gemm(
        rt.compute_stream,
        MxFp8PrefillGemmParams {
            x: d_xc.ptr,
            x_dtype: DType::F32,
            w: d_wc.ptr,
            y: d_yc.ptr,
            y_dtype: DType::F32,
            scratch: d_sc.ptr,
            scratch_bytes: 16 << 20,
            m: m_c as u32,
            n: n_c as u32,
            k: k_c as u32,
            tile_n: 128,
            enable_pdl: false,
        },
    )
    .unwrap();
    let gpu_yc: Vec<f32> = d_yc.to_vec(m_c * n_c);
    let mut ref_c = Vec::new();
    let mut got_c = Vec::new();
    for ni in [0usize, 127, 128, n_c - 1] {
        let wrow = dequant_mxfp8_row(&wc[ni * nc * 132..(ni + 1) * nc * 132], k_c);
        for mi in [0usize, 51, m_c - 1] {
            let mut acc = 0.0f64;
            for ki in 0..k_c {
                acc += (xc[mi * k_c + ki] as f64) * (wrow[ki] as f64);
            }
            ref_c.push(acc as f32);
            got_c.push(gpu_yc[mi * n_c + ni]);
        }
    }
    let (cc, _) = cos_sim_and_max_err(&ref_c, &got_c);
    assert!(cc >= 0.9995, "mxfp8_prefill_gemm M>96 native cos={cc}");
}

#[test]
fn parity_mxfp4_prequant_grouped_gemv_and_prefill() {
    let rt = CudaRuntime::new(0).expect("live GPU required");
    if !rt.info.is_sm120() {
        return;
    }
    let lib = KernelLibrary::load(&rt, None).unwrap();
    let mut rng = 0x1357_2468_aaaa_bbbbu64;

    for &(n, k) in &[(133usize, 256usize), (67usize, 96usize)] {
        let n_blocks = k / 32;
        let num_experts = 4usize;
        let mut blobs = Vec::new();
        let mut d_exps = Vec::new();
        for e in 0..num_experts {
            let mut b = vec![0u8; n * n_blocks * 17];
            for r in 0..n {
                for blk in 0..n_blocks {
                    let off = (r * n_blocks + blk) * 17;
                    b[off] = 124 + (((e + r * 3 + blk * 5) % 7) as u8);
                    for i in 0..16 {
                        let lo = (lcg_u32(&mut rng) & 0x0f) as u8;
                        let hi = (lcg_u32(&mut rng) & 0x0f) as u8;
                        b[off + 1 + i] = lo | (hi << 4);
                    }
                }
            }
            d_exps.push(DevBuf::from_slice(&rt, &b));
            blobs.push(b);
        }
        let table: Vec<u64> = vec![d_exps[0].ptr, 0, d_exps[2].ptr, d_exps[3].ptr];
        let d_table = DevBuf::from_slice(&rt, &table);

        let m_toks = 40usize;
        let x: Vec<f32> = (0..m_toks * k).map(|_| lcg_next(&mut rng)).collect();
        let d_x = DevBuf::from_slice(&rt, &x);
        let d_qx = DevBuf::alloc(&rt, m_toks * n_blocks * MXFP4_QUANT3_BLOCK_BYTES);
        lib.mxfp4_quantize_x_3term(
            rt.compute_stream,
            MxFp4QuantizeXParams {
                x: d_x.ptr,
                out_q: d_qx.ptr,
                rows: m_toks as u32,
                k: k as u32,
                enable_pdl: false,
            },
        )
        .unwrap();

        let eids: Vec<u32> = vec![0, 1, 2, 3, 2, 0];
        let tids: Vec<u32> = vec![0, 1, 2, 3, 4, 5];
        let weights: Vec<f32> = vec![0.4, 0.5, 0.7, 0.25, 0.6, 0.8];
        let n_tasks = eids.len();
        let mut ref_lin = vec![0.0f32; n_tasks * n];
        let mut ref_rel = vec![0.0f32; n_tasks * n];
        let clamp = 16.0f32;
        for t in 0..n_tasks {
            let eid = eids[t] as usize;
            if table[eid] == 0 {
                continue;
            }
            let xr = &x[tids[t] as usize * k..(tids[t] as usize + 1) * k];
            for r in 0..n {
                let d = mxfp4_dot_cpu(&blobs[eid][r * n_blocks * 17..(r + 1) * n_blocks * 17], xr);
                ref_lin[t * n + r] = d * weights[t];
                ref_rel[t * n + r] = relu2_clamped(d, clamp) * weights[t];
            }
        }
        let d_eids = DevBuf::from_slice(&rt, &eids);
        let d_tids = DevBuf::from_slice(&rt, &tids);
        let d_w = DevBuf::from_slice(&rt, &weights);
        let d_y = DevBuf::alloc(&rt, n_tasks * n * 4);

        lib.mxfp4_moe_grouped_gemv_prequant(
            rt.compute_stream,
            MxFp4MoeGroupedGemvPrequantParams {
                qx: d_qx.ptr,
                expert_table: d_table.ptr,
                task_expert_ids: d_eids.ptr,
                task_token_ids: d_tids.ptr,
                task_weights: d_w.ptr,
                y: d_y.ptr,
                blob_offset_bytes: 0,
                num_tasks: n_tasks as u32,
                num_experts: num_experts as u32,
                n: n as u32,
                k: k as u32,
                relu2_clamp: 0.0,
                zero_missing: true,
                enable_pdl: false,
            },
        )
        .unwrap();
        let got_lin: Vec<f32> = d_y.to_vec(n_tasks * n);
        let (cl, _) = cos_sim_and_max_err(&ref_lin, &got_lin);
        assert!(
            cl >= 0.99999,
            "mxfp4_moe_grouped_gemv_prequant lin N={n} K={k}: cos={cl}"
        );

        lib.mxfp4_moe_grouped_gemv_prequant(
            rt.compute_stream,
            MxFp4MoeGroupedGemvPrequantParams {
                qx: d_qx.ptr,
                expert_table: d_table.ptr,
                task_expert_ids: d_eids.ptr,
                task_token_ids: d_tids.ptr,
                task_weights: d_w.ptr,
                y: d_y.ptr,
                blob_offset_bytes: 0,
                num_tasks: n_tasks as u32,
                num_experts: num_experts as u32,
                n: n as u32,
                k: k as u32,
                relu2_clamp: clamp,
                zero_missing: true,
                enable_pdl: false,
            },
        )
        .unwrap();
        let got_rel: Vec<f32> = d_y.to_vec(n_tasks * n);
        let (cr, _) = cos_sim_and_max_err(&ref_rel, &got_rel);
        assert!(
            cr >= 0.9999,
            "mxfp4_moe_grouped_gemv_prequant relu2 N={n} K={k}: cos={cr}"
        );

        let p_tasks = 46usize;
        let mut p_eids = vec![0u32; 40];
        p_eids.extend_from_slice(&[1, 1, 2, 2, 2, 2]);
        let p_tids: Vec<u32> = (0..p_tasks as u32).map(|t| t % (m_toks as u32)).collect();
        let p_weights: Vec<f32> = (0..p_tasks).map(|t| 0.2 + 0.01 * (t as f32)).collect();
        let g_eids: Vec<u32> = vec![0, 1, 2];
        let g_offs: Vec<u32> = vec![0, 40, 42, 46];
        let s_ids: Vec<u32> = (0..p_tasks as u32).collect();

        let mut ref_p = vec![0.0f32; p_tasks * n];
        for t in 0..p_tasks {
            let eid = p_eids[t] as usize;
            if table[eid] == 0 {
                continue;
            }
            let xr = &x[p_tids[t] as usize * k..(p_tids[t] as usize + 1) * k];
            for r in 0..n {
                ref_p[t * n + r] =
                    mxfp4_dot_cpu(&blobs[eid][r * n_blocks * 17..(r + 1) * n_blocks * 17], xr)
                        * p_weights[t];
            }
        }
        let d_peids = DevBuf::from_slice(&rt, &p_eids);
        let d_ptids = DevBuf::from_slice(&rt, &p_tids);
        let d_pw = DevBuf::from_slice(&rt, &p_weights);
        let d_geids = DevBuf::from_slice(&rt, &g_eids);
        let d_goffs = DevBuf::from_slice(&rt, &g_offs);
        let d_sids = DevBuf::from_slice(&rt, &s_ids);
        let d_yp = DevBuf::alloc(&rt, p_tasks * n * 4);

        lib.mxfp4_moe_prefill_grouped_gemm_prequant(
            rt.compute_stream,
            MxFp4MoePrefillGroupedGemmPrequantParams {
                qx: d_qx.ptr,
                expert_table: d_table.ptr,
                task_expert_ids: d_peids.ptr,
                task_token_ids: d_ptids.ptr,
                task_weights: d_pw.ptr,
                group_expert_ids: d_geids.ptr,
                group_offsets: d_goffs.ptr,
                sorted_task_ids: d_sids.ptr,
                y: d_yp.ptr,
                blob_offset_bytes: 0,
                num_groups: 3,
                max_group_len: 40,
                num_tasks: p_tasks as u32,
                num_experts: num_experts as u32,
                n: n as u32,
                k: k as u32,
                relu2_clamp: 0.0,
                zero_missing: true,
                enable_pdl: false,
            },
        )
        .unwrap();
        let got_p: Vec<f32> = d_yp.to_vec(p_tasks * n);
        let (cp, _) = cos_sim_and_max_err(&ref_p, &got_p);
        assert!(
            cp >= 0.99999,
            "mxfp4_moe_prefill_grouped_gemm_prequant N={n} K={k}: cos={cp}"
        );

        let s_eids: Vec<u32> = vec![0, 1, 1, 2, 2, 2, 3, 3, 3, 3];
        let s_tasks = s_eids.len();
        let s_tids: Vec<u32> = (0..s_tasks as u32)
            .map(|t| (t * 3 + 1) % (m_toks as u32))
            .collect();
        let s_weights: Vec<f32> = (0..s_tasks).map(|t| 0.15 + 0.07 * (t as f32)).collect();
        let sg_eids: Vec<u32> = vec![0, 1, 2, 3];
        let sg_offs: Vec<u32> = vec![0, 1, 3, 6, 10];
        let sg_sids: Vec<u32> = vec![9, 0, 2, 1, 5, 3, 4, 8, 6, 7];
        let mut sg_eids_perm = vec![0u32; s_tasks];
        for (pos, &ti) in sg_sids.iter().enumerate() {
            sg_eids_perm[ti as usize] = s_eids[pos];
        }

        let d_seids = DevBuf::from_slice(&rt, &sg_eids_perm);
        let d_stids = DevBuf::from_slice(&rt, &s_tids);
        let d_sw = DevBuf::from_slice(&rt, &s_weights);
        let d_sgeids = DevBuf::from_slice(&rt, &sg_eids);
        let d_sgoffs = DevBuf::from_slice(&rt, &sg_offs);
        let d_sgsids = DevBuf::from_slice(&rt, &sg_sids);

        for &(relu2_clamp, zero_missing, use_weights) in
            &[(0.0f32, true, true), (7.0f32, false, false)]
        {
            let sentinel = 42.5f32;
            let mut ref_s = vec![sentinel; s_tasks * n];
            for (pos, &ti_u32) in sg_sids.iter().enumerate() {
                let ti = ti_u32 as usize;
                let eid = s_eids[pos] as usize;
                if table[eid] == 0 {
                    if zero_missing {
                        for r in 0..n {
                            ref_s[ti * n + r] = 0.0;
                        }
                    }
                    continue;
                }
                let xr = &x[s_tids[ti] as usize * k..(s_tids[ti] as usize + 1) * k];
                let wt = if use_weights { s_weights[ti] } else { 1.0 };
                for r in 0..n {
                    let mut v =
                        mxfp4_dot_cpu(&blobs[eid][r * n_blocks * 17..(r + 1) * n_blocks * 17], xr);
                    if relu2_clamp > 0.0 {
                        v = if v <= 0.0 {
                            0.0
                        } else {
                            let c = (relu2_clamp * (v / relu2_clamp).tanh()).max(0.0);
                            c * c
                        };
                    }
                    ref_s[ti * n + r] = v * wt;
                }
            }
            let d_ys = DevBuf::from_slice(&rt, &vec![sentinel; s_tasks * n]);
            lib.mxfp4_moe_prefill_grouped_gemm_prequant(
                rt.compute_stream,
                MxFp4MoePrefillGroupedGemmPrequantParams {
                    qx: d_qx.ptr,
                    expert_table: d_table.ptr,
                    task_expert_ids: d_seids.ptr,
                    task_token_ids: d_stids.ptr,
                    task_weights: if use_weights { d_sw.ptr } else { 0 },
                    group_expert_ids: d_sgeids.ptr,
                    group_offsets: d_sgoffs.ptr,
                    sorted_task_ids: d_sgsids.ptr,
                    y: d_ys.ptr,
                    blob_offset_bytes: 0,
                    num_groups: sg_eids.len() as u32,
                    max_group_len: 4,
                    num_tasks: s_tasks as u32,
                    num_experts: num_experts as u32,
                    n: n as u32,
                    k: k as u32,
                    relu2_clamp,
                    zero_missing,
                    enable_pdl: false,
                },
            )
            .unwrap();
            let got_s: Vec<f32> = d_ys.to_vec(s_tasks * n);
            let (cs, _) = cos_sim_and_max_err(&ref_s, &got_s);
            assert!(
                cs >= 0.9999,
                "mxfp4_moe_small_grouped_gemv_prequant N={n} K={k} relu2={relu2_clamp} zm={zero_missing}: cos={cs}"
            );
        }
    }
}

#[test]
fn parity_sdsa_attend_grouped4_and_bf16_kv() {
    let rt = CudaRuntime::new(0).expect("live GPU required");
    let lib = KernelLibrary::load(&rt, None).unwrap();
    let mut rng = 0xfeed_face_cafe_babeu64;

    let page_bytes = 262_144usize;
    let tokens_per_page = 384usize;
    let kv_len = 512usize;
    let n_pages = kv_len.div_ceil(tokens_per_page);
    let block_table: Vec<u32> = (0..n_pages as u32).rev().collect();
    let head_dim = 256usize;
    let num_q_heads = 16usize;
    let num_queries = 8usize;
    let top_k = 300usize;
    let scale = 1.0f32 / 16.0;

    let k_in: Vec<f32> = (0..kv_len * head_dim)
        .map(|_| lcg_next(&mut rng) * 1.5)
        .collect();
    let v_in: Vec<f32> = (0..kv_len * head_dim)
        .map(|_| lcg_next(&mut rng) * 1.5)
        .collect();
    let positions: Vec<u32> = (0..kv_len as u32).collect();
    let q_attn: Vec<f32> = (0..num_queries * num_q_heads * head_dim)
        .map(|_| lcg_next(&mut rng))
        .collect();
    let mut sel_indices = vec![0u32; num_queries * top_k];
    for tq in 0..num_queries {
        for j in 0..top_k {
            sel_indices[tq * top_k + j] = ((j * 7 + tq * 13) % kv_len) as u32;
        }
    }
    let sel_counts = vec![top_k as u32; num_queries];

    let d_bt = DevBuf::from_slice(&rt, &block_table);
    let d_pos = DevBuf::from_slice(&rt, &positions);
    let d_kin = DevBuf::from_slice(&rt, &k_in);
    let d_vin = DevBuf::from_slice(&rt, &v_in);
    let d_qa = DevBuf::from_slice(&rt, &q_attn);
    let d_sel = DevBuf::from_slice(&rt, &sel_indices);
    let d_cnt = DevBuf::from_slice(&rt, &sel_counts);

    for &is_bf16_kv in &[false, true] {
        let cur_page_bytes = if is_bf16_kv {
            tokens_per_page * head_dim * 4
        } else {
            page_bytes
        };
        let d_pages = DevBuf::alloc(&rt, n_pages * cur_page_bytes);
        rt.memset_async(d_pages.ptr, 0, n_pages * cur_page_bytes, rt.compute_stream)
            .unwrap();
        lib.sdsa_kv_store(
            rt.compute_stream,
            SdsaKvStoreParams {
                k_in: d_kin.ptr,
                v_in: d_vin.ptr,
                kv_pages: d_pages.ptr,
                block_tables: d_bt.ptr,
                positions: d_pos.ptr,
                seq_ids: 0,
                num_tokens: kv_len as u32,
                k_stride: head_dim as u32,
                v_stride: head_dim as u32,
                head_dim: head_dim as u32,
                page_bytes: cur_page_bytes as u32,
                tokens_per_page: tokens_per_page as u32,
                kv_offset_in_page: 0,
                block_table_stride: n_pages as u32,
                is_bf16_kv,
                enable_pdl: false,
            },
        )
        .unwrap();

        let mut cpu_k = vec![0.0f32; kv_len * head_dim];
        let mut cpu_v = vec![0.0f32; kv_len * head_dim];
        for t in 0..kv_len {
            if is_bf16_kv {
                for d in 0..head_dim {
                    cpu_k[t * head_dim + d] = bf16_to_f32(f32_to_bf16(k_in[t * head_dim + d]));
                    cpu_v[t * head_dim + d] = bf16_to_f32(f32_to_bf16(v_in[t * head_dim + d]));
                }
            } else {
                for g in 0..2 {
                    let mut kmax = 0.0f32;
                    let mut vmax = 0.0f32;
                    for d in g * 128..(g + 1) * 128 {
                        kmax = kmax.max(k_in[t * head_dim + d].abs());
                        vmax = vmax.max(v_in[t * head_dim + d].abs());
                    }
                    let ks = pow2_scale_amax(kmax);
                    let vs = pow2_scale_amax(vmax);
                    for d in g * 128..(g + 1) * 128 {
                        cpu_k[t * head_dim + d] = if ks > 0.0 {
                            fp8_e4m3_to_f32(f32_to_fp8_e4m3(k_in[t * head_dim + d] / ks)) * ks
                        } else {
                            0.0
                        };
                        cpu_v[t * head_dim + d] = if vs > 0.0 {
                            fp8_e4m3_to_f32(f32_to_fp8_e4m3(v_in[t * head_dim + d] / vs)) * vs
                        } else {
                            0.0
                        };
                    }
                }
            }
        }

        let mut ref_out = vec![0.0f32; num_queries * num_q_heads * head_dim];
        for tq in 0..num_queries {
            let srow = &sel_indices[tq * top_k..(tq + 1) * top_k];
            for qh in 0..num_q_heads {
                let qv = &q_attn
                    [(tq * num_q_heads + qh) * head_dim..(tq * num_q_heads + qh + 1) * head_dim];
                let mut sc = vec![0.0f64; top_k];
                let mut mx = f64::NEG_INFINITY;
                for (j, &t_u32) in srow.iter().enumerate() {
                    let t = t_u32 as usize;
                    let mut dot = 0.0f64;
                    for d in 0..head_dim {
                        dot += qv[d] as f64 * cpu_k[t * head_dim + d] as f64;
                    }
                    let s = dot * scale as f64;
                    sc[j] = s;
                    mx = mx.max(s);
                }
                let mut sum_e = 0.0f64;
                for s in &mut sc {
                    *s = (*s - mx).exp();
                    sum_e += *s;
                }
                for d in 0..head_dim {
                    let mut acc = 0.0f64;
                    for (j, &t_u32) in srow.iter().enumerate() {
                        acc += (sc[j] / sum_e) * cpu_v[t_u32 as usize * head_dim + d] as f64;
                    }
                    ref_out[(tq * num_q_heads + qh) * head_dim + d] = acc as f32;
                }
            }
        }

        let d_out = DevBuf::alloc(&rt, num_queries * num_q_heads * head_dim * 4);
        lib.sdsa_attend(
            rt.compute_stream,
            SdsaAttendParams {
                q: d_qa.ptr,
                kv_pages: d_pages.ptr,
                block_tables: d_bt.ptr,
                sel_indices: d_sel.ptr,
                sel_counts: d_cnt.ptr,
                seq_ids: 0,
                out: d_out.ptr,
                num_queries: num_queries as u32,
                q_stride: (num_q_heads * head_dim) as u32,
                top_k_stride: top_k as u32,
                num_q_heads: num_q_heads as u32,
                head_dim: head_dim as u32,
                page_bytes: cur_page_bytes as u32,
                tokens_per_page: tokens_per_page as u32,
                kv_offset_in_page: 0,
                block_table_stride: n_pages as u32,
                scale,
                is_bf16_kv,
                enable_pdl: false,
            },
        )
        .unwrap();
        let gpu_out: Vec<f32> = d_out.to_vec(ref_out.len());
        let (ca, ea) = cos_sim_and_max_err(&ref_out, &gpu_out);
        assert!(
            ca >= 0.999999 && ea < 1e-4,
            "sdsa_attend Q8 bf16={is_bf16_kv}: cos={ca} err={ea}"
        );
    }
}

#[test]
fn parity_mxfp8_prefill_gemm_native_large_m() {
    let rt = CudaRuntime::new(0).expect("live GPU required");
    if !rt.info.is_sm120() {
        return;
    }
    let lib = KernelLibrary::load(&rt, None).unwrap();
    let mut rng = 0x5511_9922_aa33_bb44u64;

    let (m, n, k) = (137usize, 512usize, 512usize);
    let n_chunks = k / 128;
    let mut w = vec![0u8; n * n_chunks * 132];
    for row in 0..n {
        for c in 0..n_chunks {
            let base = (row * n_chunks + c) * 132;
            for g in 0..4 {
                w[base + g] = 124 + (((row * 5 + c * 3 + g) % 6) as u8);
            }
            for i in 0..128 {
                w[base + 4 + i] = f32_to_fp8_e4m3(lcg_next(&mut rng) * 1.5);
            }
        }
    }
    let x_f32: Vec<f32> = (0..m * k).map(|_| lcg_next(&mut rng)).collect();
    let x_bf16: Vec<u16> = x_f32.iter().map(|&v| f32_to_bf16(v)).collect();
    let x_bf16_f32: Vec<f32> = x_bf16.iter().map(|&v| bf16_to_f32(v)).collect();

    let mut ref_f32 = vec![0.0f32; m * n];
    let mut ref_bf16 = vec![0.0f32; m * n];
    for ni in 0..n {
        let wr = dequant_mxfp8_row(&w[ni * n_chunks * 132..(ni + 1) * n_chunks * 132], k);
        for mi in 0..m {
            let mut a0 = 0.0f64;
            let mut a1 = 0.0f64;
            for ki in 0..k {
                let wv = wr[ki] as f64;
                a0 += (x_f32[mi * k + ki] as f64) * wv;
                a1 += (x_bf16_f32[mi * k + ki] as f64) * wv;
            }
            ref_f32[mi * n + ni] = a0 as f32;
            ref_bf16[mi * n + ni] = a1 as f32;
        }
    }

    let d_w = DevBuf::from_slice(&rt, &w);
    let d_xf = DevBuf::from_slice(&rt, &x_f32);
    let d_xb = DevBuf::from_slice(&rt, &x_bf16);
    let d_yf = DevBuf::alloc(&rt, m * n * 4);
    let d_yb = DevBuf::alloc(&rt, m * n * 2);
    let scratch_bytes = 32 << 20;
    let d_scratch = DevBuf::alloc(&rt, scratch_bytes);

    lib.mxfp8_prefill_gemm(
        rt.compute_stream,
        MxFp8PrefillGemmParams {
            x: d_xf.ptr,
            x_dtype: DType::F32,
            w: d_w.ptr,
            y: d_yf.ptr,
            y_dtype: DType::F32,
            scratch: d_scratch.ptr,
            scratch_bytes,
            m: m as u32,
            n: n as u32,
            k: k as u32,
            tile_n: 256,
            enable_pdl: false,
        },
    )
    .unwrap();
    let got_f32: Vec<f32> = d_yf.to_vec(m * n);
    let (cf, ef) = cos_sim_and_max_err(&ref_f32, &got_f32);
    let max_rf = ref_f32.iter().fold(1.0f32, |a, &v| a.max(v.abs()));
    assert!(
        cf >= 0.9995 && ef / max_rf < 6e-2,
        "mxfp8 native f32: cos={cf} rel={}",
        ef / max_rf
    );

    lib.mxfp8_prefill_gemm(
        rt.compute_stream,
        MxFp8PrefillGemmParams {
            x: d_xb.ptr,
            x_dtype: DType::Bf16,
            w: d_w.ptr,
            y: d_yb.ptr,
            y_dtype: DType::Bf16,
            scratch: d_scratch.ptr,
            scratch_bytes,
            m: m as u32,
            n: n as u32,
            k: k as u32,
            tile_n: 256,
            enable_pdl: false,
        },
    )
    .unwrap();
    let got_b16: Vec<u16> = d_yb.to_vec(m * n);
    let got_bf: Vec<f32> = got_b16.iter().map(|&v| bf16_to_f32(v)).collect();
    let (cb, eb) = cos_sim_and_max_err(&ref_bf16, &got_bf);
    let max_rb = ref_bf16.iter().fold(1.0f32, |a, &v| a.max(v.abs()));
    assert!(
        cb >= 0.9995 && eb / max_rb < 6e-2,
        "mxfp8 native bf16: cos={cb} rel={}",
        eb / max_rb
    );
}

#[test]
fn parity_mxfp4_moe_prefill_pq_tiled_variants() {
    let rt = CudaRuntime::new(0).expect("live GPU required");
    if !rt.info.is_sm120() {
        return;
    }
    let lib = KernelLibrary::load(&rt, None).unwrap();
    let mut rng = 0x7788_99aa_bbcc_ddee_u64;

    let cases: [(usize, usize, usize, f32); 3] = [
        (24, 256, 256, 0.0),
        (48, 256, 256, 16.0),
        (72, 1536, 256, 16.0),
    ];
    for (g_len, n, k, clamp) in cases {
        let n_blocks = k / 32;
        let num_experts = 3usize;
        let mut blobs = Vec::new();
        let mut d_exps = Vec::new();
        for e in 0..num_experts {
            let mut b = vec![0u8; n * n_blocks * 17];
            for r in 0..n {
                for blk in 0..n_blocks {
                    let off = (r * n_blocks + blk) * 17;
                    b[off] = 124 + (((e * 7 + r * 3 + blk) % 6) as u8);
                    for i in 0..16 {
                        let lo = (lcg_u32(&mut rng) & 0x0f) as u8;
                        let hi = (lcg_u32(&mut rng) & 0x0f) as u8;
                        b[off + 1 + i] = lo | (hi << 4);
                    }
                }
            }
            d_exps.push(DevBuf::from_slice(&rt, &b));
            blobs.push(b);
        }
        let table: Vec<u64> = vec![d_exps[0].ptr, 0, d_exps[2].ptr];
        let d_table = DevBuf::from_slice(&rt, &table);

        let m_toks = g_len + 10;
        let x: Vec<f32> = (0..m_toks * k).map(|_| lcg_next(&mut rng)).collect();
        let d_x = DevBuf::from_slice(&rt, &x);
        let d_qx = DevBuf::alloc(&rt, m_toks * n_blocks * MXFP4_QUANT3_BLOCK_BYTES);
        lib.mxfp4_quantize_x_3term(
            rt.compute_stream,
            MxFp4QuantizeXParams {
                x: d_x.ptr,
                out_q: d_qx.ptr,
                rows: m_toks as u32,
                k: k as u32,
                enable_pdl: false,
            },
        )
        .unwrap();

        let num_tasks = g_len + 6 + 9;
        let mut eids = Vec::with_capacity(num_tasks);
        eids.extend(std::iter::repeat_n(0u32, g_len));
        eids.extend(std::iter::repeat_n(1u32, 6));
        eids.extend(std::iter::repeat_n(2u32, 9));
        let tids: Vec<u32> = (0..num_tasks as u32).map(|t| t % (m_toks as u32)).collect();
        let weights: Vec<f32> = (0..num_tasks).map(|t| 0.3 + 0.005 * (t as f32)).collect();
        let group_eids: Vec<u32> = vec![0, 1, 2];
        let group_offs: Vec<u32> = vec![0, g_len as u32, (g_len + 6) as u32, num_tasks as u32];
        let sorted_tasks: Vec<u32> = (0..num_tasks as u32).collect();

        let mut ref_y = vec![0.0f32; num_tasks * n];
        for t in 0..num_tasks {
            let eid = eids[t] as usize;
            if table[eid] == 0 {
                continue;
            }
            let xr = &x[tids[t] as usize * k..(tids[t] as usize + 1) * k];
            for r in 0..n {
                let d = mxfp4_dot_cpu(&blobs[eid][r * n_blocks * 17..(r + 1) * n_blocks * 17], xr);
                let v = if clamp > 0.0 {
                    relu2_clamped(d, clamp)
                } else {
                    d
                };
                ref_y[t * n + r] = v * weights[t];
            }
        }

        let d_eids = DevBuf::from_slice(&rt, &eids);
        let d_tids = DevBuf::from_slice(&rt, &tids);
        let d_w = DevBuf::from_slice(&rt, &weights);
        let d_ge = DevBuf::from_slice(&rt, &group_eids);
        let d_go = DevBuf::from_slice(&rt, &group_offs);
        let d_st = DevBuf::from_slice(&rt, &sorted_tasks);
        let d_y = DevBuf::from_slice(&rt, &vec![99.0f32; num_tasks * n]);

        lib.mxfp4_moe_prefill_grouped_gemm_prequant(
            rt.compute_stream,
            MxFp4MoePrefillGroupedGemmPrequantParams {
                qx: d_qx.ptr,
                expert_table: d_table.ptr,
                task_expert_ids: d_eids.ptr,
                task_token_ids: d_tids.ptr,
                task_weights: d_w.ptr,
                group_expert_ids: d_ge.ptr,
                group_offsets: d_go.ptr,
                sorted_task_ids: d_st.ptr,
                y: d_y.ptr,
                blob_offset_bytes: 0,
                num_groups: 3,
                max_group_len: g_len as u32,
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
        let got_y: Vec<f32> = d_y.to_vec(num_tasks * n);
        let (cos, _) = cos_sim_and_max_err(&ref_y, &got_y);
        assert!(
            cos >= 0.9999,
            "mxfp4 pq tiled g_len={g_len} n={n} k={k} clamp={clamp}: cos={cos}"
        );
        for t in g_len..g_len + 6 {
            for r in 0..n {
                assert_eq!(got_y[t * n + r], 0.0);
            }
        }
    }
}

#[test]
fn parity_sdsa_idx_scores_qmma_multiseq_and_causal() {
    let rt = CudaRuntime::new(0).expect("live GPU required");
    let lib = KernelLibrary::load(&rt, None).unwrap();
    let mut rng = 0x2233_4455_6677_8899u64;

    let idx_heads = 4usize;
    let idx_dim = 128usize;
    let kv_len0 = 196usize;
    let kv_len1 = 164usize;
    let max_kv_len = kv_len0.max(kv_len1);
    let tokens_per_page = 64usize;
    let n_pages_per_seq = max_kv_len.div_ceil(tokens_per_page);
    let page_bytes = tokens_per_page * (idx_dim + 4);
    let total_pages = 2 * n_pages_per_seq;

    let mut pages = vec![0u8; total_pages * page_bytes];
    let mut cpu_k = vec![vec![0.0f32; max_kv_len * idx_dim]; 2];
    let mut cpu_sk = vec![vec![0.0f32; max_kv_len]; 2];
    let mut bt = vec![0u32; 2 * n_pages_per_seq];
    for seq in 0..2 {
        let len = if seq == 0 { kv_len0 } else { kv_len1 };
        for p in 0..n_pages_per_seq {
            bt[seq * n_pages_per_seq + p] = (seq * n_pages_per_seq + p) as u32;
        }
        for t in 0..len {
            let pid = bt[seq * n_pages_per_seq + t / tokens_per_page] as usize;
            let tip = t % tokens_per_page;
            let off = pid * page_bytes + tip * (idx_dim + 4);
            let s_k = 2.0f32.powi(-8 + ((seq * 3 + t) % 4) as i32);
            cpu_sk[seq][t] = s_k;
            for d in 0..idx_dim {
                let b = f32_to_fp8_e4m3(lcg_next(&mut rng) * 40.0);
                pages[off + d] = b;
                cpu_k[seq][t * idx_dim + d] = fp8_e4m3_to_f32(b);
            }
            pages[off + idx_dim..off + idx_dim + 4].copy_from_slice(&s_k.to_le_bytes());
        }
    }

    let q0 = 37usize;
    let q1 = 32usize;
    let num_queries = q0 + q1;
    let mut seq_ids = Vec::with_capacity(num_queries);
    let mut q_positions = Vec::with_capacity(num_queries);
    for i in 0..q0 {
        seq_ids.push(0u32);
        q_positions.push((kv_len0 - q0 + i) as u32);
    }
    for i in 0..q1 {
        seq_ids.push(1u32);
        q_positions.push((i * 4 + 3) as u32);
    }
    let mut qf = vec![0.0f32; num_queries * idx_heads * idx_dim];
    for v in &mut qf {
        *v = fp8_e4m3_to_f32(f32_to_fp8_e4m3(lcg_next(&mut rng) * 20.0));
    }
    let qw: Vec<f32> = (0..num_queries * idx_heads)
        .map(|_| lcg_next(&mut rng) * 0.1)
        .collect();
    let kv_lens: Vec<u32> = vec![kv_len0 as u32, kv_len1 as u32];
    let scores_stride = 200usize;

    let d_qf = DevBuf::from_slice(&rt, &qf);
    let d_qw = DevBuf::from_slice(&rt, &qw);
    let d_pages = DevBuf::from_slice(&rt, &pages);
    let d_bt = DevBuf::from_slice(&rt, &bt);
    let d_kv_lens = DevBuf::from_slice(&rt, &kv_lens);
    let d_qpos = DevBuf::from_slice(&rt, &q_positions);
    let d_seq = DevBuf::from_slice(&rt, &seq_ids);
    let d_scores = DevBuf::from_slice(&rt, &vec![0.0f32; num_queries * scores_stride]);

    for causal in [true, false] {
        lib.sdsa_idx_scores(
            rt.compute_stream,
            SdsaIdxScoresParams {
                qf: d_qf.ptr,
                qw: d_qw.ptr,
                kv_pages: d_pages.ptr,
                block_tables: d_bt.ptr,
                kv_lens: d_kv_lens.ptr,
                q_positions: d_qpos.ptr,
                seq_ids: d_seq.ptr,
                scores_out: d_scores.ptr,
                num_queries: num_queries as u32,
                max_kv_len: max_kv_len as u32,
                scores_stride: scores_stride as u32,
                idx_heads: idx_heads as u32,
                idx_dim: idx_dim as u32,
                page_bytes: page_bytes as u32,
                tokens_per_page: tokens_per_page as u32,
                idx_offset_in_page: 0,
                block_table_stride: n_pages_per_seq as u32,
                causal,
                enable_pdl: false,
            },
        )
        .unwrap();
        let gpu_scores: Vec<f32> = d_scores.to_vec(num_queries * scores_stride);
        let mut ref_valid = Vec::new();
        let mut gpu_valid = Vec::new();
        for tq in 0..num_queries {
            let seq = seq_ids[tq] as usize;
            let klen = kv_lens[seq] as usize;
            let ve = if causal {
                klen.min(q_positions[tq] as usize + 1)
            } else {
                klen
            };
            for t in 0..max_kv_len {
                let got = gpu_scores[tq * scores_stride + t];
                if t >= ve {
                    assert!(
                        got < -1e30,
                        "causal={causal} tq={tq} t={t} expected -FLT_MAX got {got}"
                    );
                } else {
                    let mut tot = 0.0f64;
                    for h in 0..idx_heads {
                        let qrow = &qf[(tq * idx_heads + h) * idx_dim..][..idx_dim];
                        let krow = &cpu_k[seq][t * idx_dim..][..idx_dim];
                        let mut dot = 0.0f64;
                        for d in 0..idx_dim {
                            dot += (qrow[d] as f64) * (krow[d] as f64);
                        }
                        if dot > 0.0 {
                            tot += (qw[tq * idx_heads + h] as f64) * dot;
                        }
                    }
                    let exp = (tot * cpu_sk[seq][t] as f64) as f32;
                    ref_valid.push(exp);
                    gpu_valid.push(got);
                }
            }
        }
        let (cos, err) = cos_sim_and_max_err(&ref_valid, &gpu_valid);
        assert!(
            cos >= 0.999999 && err < 1e-3,
            "sdsa_idx_scores_qmma causal={causal}: cos={cos} err={err}"
        );
    }
}

#[test]
fn parity_sdsa_idx_scores_decode_qmma_and_split_topk() {
    let rt = CudaRuntime::new(0).expect("live GPU required");
    let lib = KernelLibrary::load(&rt, None).unwrap();
    let mut rng = 0x51a7_9921_cc33_4411u64;

    let idx_heads = 4usize;
    let idx_dim = 128usize;
    let tokens_per_page = 384usize;
    let page_bytes = tokens_per_page * (idx_dim + 4);

    let kv_len0 = 1000usize;
    let kv_len1 = 830usize;
    let max_kv_len = 1152usize;
    let n_pages_per_seq = max_kv_len.div_ceil(tokens_per_page);
    let total_pages = 2 * n_pages_per_seq;
    let mut pages = vec![0u8; total_pages * page_bytes];
    let mut cpu_k = vec![vec![0.0f32; max_kv_len * idx_dim]; 2];
    let mut cpu_sk = vec![vec![0.0f32; max_kv_len]; 2];
    let mut bt = vec![0u32; 2 * n_pages_per_seq];
    for seq in 0..2 {
        let len = if seq == 0 { kv_len0 } else { kv_len1 };
        for p in 0..n_pages_per_seq {
            bt[seq * n_pages_per_seq + p] =
                (seq * n_pages_per_seq + (n_pages_per_seq - 1 - p)) as u32;
        }
        for t in 0..len {
            let pid = bt[seq * n_pages_per_seq + t / tokens_per_page] as usize;
            let tip = t % tokens_per_page;
            let off = pid * page_bytes + tip * (idx_dim + 4);
            let s_k = 2.0f32.powi(-7 + ((seq * 5 + t) % 4) as i32);
            cpu_sk[seq][t] = s_k;
            for d in 0..idx_dim {
                let b = f32_to_fp8_e4m3(lcg_next(&mut rng) * 32.0);
                pages[off + d] = b;
                cpu_k[seq][t * idx_dim + d] = fp8_e4m3_to_f32(b);
            }
            pages[off + idx_dim..off + idx_dim + 4].copy_from_slice(&s_k.to_le_bytes());
        }
    }

    let d_pages = DevBuf::from_slice(&rt, &pages);
    let d_bt = DevBuf::from_slice(&rt, &bt);
    let kv_lens = vec![kv_len0 as u32, kv_len1 as u32];
    let d_kv_lens = DevBuf::from_slice(&rt, &kv_lens);

    let cases: Vec<(Vec<u32>, Vec<u32>)> = vec![
        (vec![0], vec![999]),
        (vec![0, 0, 0, 0], vec![996, 997, 998, 999]),
        (vec![0, 1], vec![999, 829]),
        (vec![0, 0, 0, 1, 1, 1], vec![997, 998, 999, 827, 828, 829]),
    ];
    for (seq_ids, q_positions) in cases {
        let nq = seq_ids.len();
        let mut qf = vec![0.0f32; nq * idx_heads * idx_dim];
        for v in &mut qf {
            *v = fp8_e4m3_to_f32(f32_to_fp8_e4m3(lcg_next(&mut rng) * 16.0));
        }
        let qw: Vec<f32> = (0..nq * idx_heads)
            .map(|_| lcg_next(&mut rng) * 0.1)
            .collect();
        let d_qf = DevBuf::from_slice(&rt, &qf);
        let d_qw = DevBuf::from_slice(&rt, &qw);
        let d_qpos = DevBuf::from_slice(&rt, &q_positions);
        let d_seq = DevBuf::from_slice(&rt, &seq_ids);
        let scores_stride = max_kv_len;
        let d_scores = DevBuf::alloc(&rt, nq * scores_stride * 4);
        for causal in [true, false] {
            let poison = vec![1.0e30f32; nq * scores_stride];
            rt.copy_htod_sync(d_scores.ptr, &poison).unwrap();
            lib.sdsa_idx_scores(
                rt.compute_stream,
                SdsaIdxScoresParams {
                    qf: d_qf.ptr,
                    qw: d_qw.ptr,
                    kv_pages: d_pages.ptr,
                    block_tables: d_bt.ptr,
                    kv_lens: d_kv_lens.ptr,
                    q_positions: d_qpos.ptr,
                    seq_ids: d_seq.ptr,
                    scores_out: d_scores.ptr,
                    num_queries: nq as u32,
                    max_kv_len: max_kv_len as u32,
                    scores_stride: scores_stride as u32,
                    idx_heads: idx_heads as u32,
                    idx_dim: idx_dim as u32,
                    page_bytes: page_bytes as u32,
                    tokens_per_page: tokens_per_page as u32,
                    idx_offset_in_page: 0,
                    block_table_stride: n_pages_per_seq as u32,
                    causal,
                    enable_pdl: false,
                },
            )
            .unwrap();
            let gpu_scores: Vec<f32> = d_scores.to_vec(nq * scores_stride);
            let mut ref_valid = Vec::new();
            let mut gpu_valid = Vec::new();
            for tq in 0..nq {
                let seq = seq_ids[tq] as usize;
                let klen = kv_lens[seq] as usize;
                let ve = if causal {
                    klen.min(q_positions[tq] as usize + 1)
                } else {
                    klen
                };
                let partial_tile_end = if ve > 0 {
                    ve.next_multiple_of(64).min(max_kv_len)
                } else {
                    0
                };
                for t in 0..partial_tile_end {
                    let got = gpu_scores[tq * scores_stride + t];
                    if t >= ve {
                        assert!(
                            got < -1e30,
                            "decode_qmma nq={nq} causal={causal} tq={tq} t={t} got {got}"
                        );
                    } else {
                        let mut tot = 0.0f64;
                        for h in 0..idx_heads {
                            let qrow = &qf[(tq * idx_heads + h) * idx_dim..][..idx_dim];
                            let krow = &cpu_k[seq][t * idx_dim..][..idx_dim];
                            let mut dot = 0.0f64;
                            for d in 0..idx_dim {
                                dot += (qrow[d] as f64) * (krow[d] as f64);
                            }
                            if dot > 0.0 {
                                tot += (qw[tq * idx_heads + h] as f64) * dot;
                            }
                        }
                        ref_valid.push((tot * cpu_sk[seq][t] as f64) as f32);
                        gpu_valid.push(got);
                    }
                }
            }
            let (cos, err) = cos_sim_and_max_err(&ref_valid, &gpu_valid);
            assert!(
                cos >= 0.999999 && err < 1e-3,
                "decode_qmma nq={nq} causal={causal}: cos={cos} err={err}"
            );

            let tk_test = 128usize;
            let d_tk_idx = DevBuf::alloc(&rt, nq * tk_test * 4);
            let d_tk_cnt = DevBuf::alloc(&rt, nq * 4);
            lib.sdsa_idx_topk(
                rt.compute_stream,
                SdsaIdxTopkParams {
                    scores: d_scores.ptr,
                    kv_lens: d_kv_lens.ptr,
                    q_positions: d_qpos.ptr,
                    seq_ids: d_seq.ptr,
                    out_indices: d_tk_idx.ptr,
                    out_counts: d_tk_cnt.ptr,
                    num_queries: nq as u32,
                    scores_stride: scores_stride as u32,
                    top_k: tk_test as u32,
                    causal,
                    enable_pdl: false,
                    scratch: 0,
                    scratch_bytes: 0,
                },
            )
            .unwrap();
            let tk_cnts: Vec<u32> = d_tk_cnt.to_vec(nq);
            let tk_idxs: Vec<u32> = d_tk_idx.to_vec(nq * tk_test);
            for tq in 0..nq {
                let seq = seq_ids[tq] as usize;
                let klen = kv_lens[seq] as usize;
                let ve = if causal {
                    klen.min(q_positions[tq] as usize + 1)
                } else {
                    klen
                };
                assert_eq!(tk_cnts[tq] as usize, ve.min(tk_test));
                for &idx in &tk_idxs[tq * tk_test..tq * tk_test + tk_cnts[tq] as usize] {
                    assert!(
                        (idx as usize) < ve,
                        "topk read poisoned tail index {idx} >= {ve}"
                    );
                }
            }
        }
    }

    let top_k = 2048usize;
    let scratch_bytes = KernelLibrary::sdsa_idx_topk_scratch_bytes(top_k as u32);
    let d_scratch = DevBuf::alloc(&rt, scratch_bytes);
    for &(stride, q_lens) in &[
        (65_536usize, &[65_536u32, 8200u32, 1000u32, 41_234u32][..]),
        (
            524_288usize,
            &[464_000u32, 524_288u32, 9000u32, 1500u32][..],
        ),
        (
            1_048_576usize,
            &[714_882u32, 1_048_576u32, 524_289u32, 9000u32][..],
        ),
    ] {
        let nq = q_lens.len();
        let mut host_scores = vec![0.0f32; nq * stride];
        for (tq, &ve) in q_lens.iter().enumerate() {
            for t in 0..ve as usize {
                let v = if t % 97 == 0 {
                    3.5f32
                } else {
                    lcg_next(&mut rng) * 10.0
                };
                host_scores[tq * stride + t] = v;
            }
        }
        let d_scores = DevBuf::from_slice(&rt, &host_scores);
        let d_kv = DevBuf::from_slice(&rt, &[stride as u32]);
        let qpos: Vec<u32> = q_lens.iter().map(|&l| l - 1).collect();
        let d_qpos = DevBuf::from_slice(&rt, &qpos);
        let zeros = vec![0u32; nq * top_k];
        let d_idx_ref = DevBuf::from_slice(&rt, &zeros);
        let d_cnt_ref = DevBuf::alloc(&rt, nq * 4);
        let d_idx_split = DevBuf::from_slice(&rt, &zeros);
        let d_cnt_split = DevBuf::alloc(&rt, nq * 4);

        lib.sdsa_idx_topk(
            rt.compute_stream,
            SdsaIdxTopkParams {
                scores: d_scores.ptr,
                kv_lens: d_kv.ptr,
                q_positions: d_qpos.ptr,
                seq_ids: 0,
                out_indices: d_idx_ref.ptr,
                out_counts: d_cnt_ref.ptr,
                num_queries: nq as u32,
                scores_stride: stride as u32,
                top_k: top_k as u32,
                causal: true,
                enable_pdl: false,
                scratch: 0,
                scratch_bytes: 0,
            },
        )
        .unwrap();
        lib.sdsa_idx_topk(
            rt.compute_stream,
            SdsaIdxTopkParams {
                scores: d_scores.ptr,
                kv_lens: d_kv.ptr,
                q_positions: d_qpos.ptr,
                seq_ids: 0,
                out_indices: d_idx_split.ptr,
                out_counts: d_cnt_split.ptr,
                num_queries: nq as u32,
                scores_stride: stride as u32,
                top_k: top_k as u32,
                causal: true,
                enable_pdl: false,
                scratch: d_scratch.ptr,
                scratch_bytes,
            },
        )
        .unwrap();

        let ref_cnt: Vec<u32> = d_cnt_ref.to_vec(nq);
        let split_cnt: Vec<u32> = d_cnt_split.to_vec(nq);
        let ref_idx: Vec<u32> = d_idx_ref.to_vec(nq * top_k);
        let split_idx: Vec<u32> = d_idx_split.to_vec(nq * top_k);
        assert_eq!(ref_cnt, split_cnt, "stride={stride} counts mismatch");
        for (tq, &ve) in q_lens.iter().enumerate() {
            let cnt = split_cnt[tq] as usize;
            let expected_cnt = (ve as usize).min(top_k);
            assert_eq!(cnt, expected_cnt, "stride={stride} tq={tq}");
            let mut r_row = ref_idx[tq * top_k..tq * top_k + cnt].to_vec();
            let s_row = &split_idx[tq * top_k..tq * top_k + cnt];
            for w in s_row.windows(2) {
                assert!(w[0] < w[1], "stride={stride} tq={tq} not strictly sorted");
            }
            r_row.sort_unstable();
            assert_eq!(
                r_row.as_slice(),
                s_row,
                "stride={stride} tq={tq} top-k indices differ from single-CTA reference"
            );
        }
    }
}

#[test]
fn parity_sdsa_attend_flash16_large_q() {
    let rt = CudaRuntime::new(0).expect("live GPU required");
    let lib = KernelLibrary::load(&rt, None).unwrap();
    let mut rng = 0x3344_5566_7788_99aau64;

    let num_queries = 69usize;
    let num_q_heads = 16usize;
    let head_dim = 256usize;
    let kv_len = 260usize;
    let top_k = 197usize;
    let tokens_per_page = 64usize;
    let n_pages = kv_len.div_ceil(tokens_per_page);
    let page_bytes = tokens_per_page * 528;
    let scale = 1.0f32 / (head_dim as f32).sqrt();

    let k_in: Vec<f32> = (0..2 * kv_len * head_dim)
        .map(|_| lcg_next(&mut rng) * 1.5)
        .collect();
    let v_in: Vec<f32> = (0..2 * kv_len * head_dim)
        .map(|_| lcg_next(&mut rng) * 1.5)
        .collect();
    let q_stride = num_q_heads * head_dim + 512;
    let mut q_buf = vec![0.0f32; num_queries * q_stride];
    for tq in 0..num_queries {
        let mult = if tq % 3 == 0 { 4.0 } else { 1.0 };
        for i in 0..num_q_heads * head_dim {
            q_buf[tq * q_stride + i] = lcg_next(&mut rng) * mult;
        }
    }
    let bt: Vec<u32> = (0..(2 * n_pages) as u32).collect();
    let mut seq_ids = vec![0u32; num_queries];
    let mut sel_counts = vec![top_k as u32; num_queries];
    sel_counts[0] = 0;
    sel_counts[1] = 17;
    let mut sel_indices = vec![0u32; num_queries * top_k];
    for tq in 0..num_queries {
        seq_ids[tq] = if tq < 35 { 0 } else { 1 };
        let cnt = sel_counts[tq] as usize;
        for j in 0..cnt {
            sel_indices[tq * top_k + j] = ((tq * 19 + j * 7) % kv_len) as u32;
        }
    }

    let d_pages = DevBuf::alloc(&rt, 2 * n_pages * page_bytes);
    let d_bt = DevBuf::from_slice(&rt, &bt);
    let mut pos_all = Vec::with_capacity(2 * kv_len);
    let mut seq_store = Vec::with_capacity(2 * kv_len);
    for seq in 0..2u32 {
        for t in 0..kv_len as u32 {
            pos_all.push(t);
            seq_store.push(seq);
        }
    }
    let d_kin = DevBuf::from_slice(&rt, &k_in);
    let d_vin = DevBuf::from_slice(&rt, &v_in);
    let d_pos = DevBuf::from_slice(&rt, &pos_all);
    let d_sstore = DevBuf::from_slice(&rt, &seq_store);
    lib.sdsa_kv_store(
        rt.compute_stream,
        SdsaKvStoreParams {
            k_in: d_kin.ptr,
            v_in: d_vin.ptr,
            kv_pages: d_pages.ptr,
            block_tables: d_bt.ptr,
            positions: d_pos.ptr,
            seq_ids: d_sstore.ptr,
            num_tokens: (2 * kv_len) as u32,
            k_stride: head_dim as u32,
            v_stride: head_dim as u32,
            head_dim: head_dim as u32,
            page_bytes: page_bytes as u32,
            tokens_per_page: tokens_per_page as u32,
            kv_offset_in_page: 0,
            block_table_stride: n_pages as u32,
            is_bf16_kv: false,
            enable_pdl: false,
        },
    )
    .unwrap();

    let mut cpu_k = vec![0.0f32; 2 * kv_len * head_dim];
    let mut cpu_v = vec![0.0f32; 2 * kv_len * head_dim];
    for idx in 0..2 * kv_len {
        for g in 0..2 {
            let mut kmax = 0.0f32;
            let mut vmax = 0.0f32;
            for d in g * 128..(g + 1) * 128 {
                kmax = kmax.max(k_in[idx * head_dim + d].abs());
                vmax = vmax.max(v_in[idx * head_dim + d].abs());
            }
            let ks = pow2_scale_amax(kmax);
            let vs = pow2_scale_amax(vmax);
            for d in g * 128..(g + 1) * 128 {
                cpu_k[idx * head_dim + d] = if ks > 0.0 {
                    fp8_e4m3_to_f32(f32_to_fp8_e4m3(k_in[idx * head_dim + d] / ks)) * ks
                } else {
                    0.0
                };
                cpu_v[idx * head_dim + d] = if vs > 0.0 {
                    fp8_e4m3_to_f32(f32_to_fp8_e4m3(v_in[idx * head_dim + d] / vs)) * vs
                } else {
                    0.0
                };
            }
        }
    }

    let mut ref_out = vec![0.0f32; num_queries * num_q_heads * head_dim];
    for tq in 0..num_queries {
        let cnt = sel_counts[tq] as usize;
        if cnt == 0 {
            continue;
        }
        let seq = seq_ids[tq] as usize;
        let kv_base = seq * kv_len;
        let srow = &sel_indices[tq * top_k..tq * top_k + cnt];
        for qh in 0..num_q_heads {
            let qv = &q_buf[tq * q_stride + qh * head_dim..][..head_dim];
            let mut sc = vec![0.0f64; cnt];
            let mut mx = f64::NEG_INFINITY;
            for (j, &t_u32) in srow.iter().enumerate() {
                let t = kv_base + t_u32 as usize;
                let mut dot = 0.0f64;
                for d in 0..head_dim {
                    dot += (qv[d] as f64) * (cpu_k[t * head_dim + d] as f64);
                }
                let s = dot * scale as f64;
                sc[j] = s;
                mx = mx.max(s);
            }
            let mut sum_e = 0.0f64;
            for s in &mut sc {
                *s = (*s - mx).exp();
                sum_e += *s;
            }
            for d in 0..head_dim {
                let mut acc = 0.0f64;
                for (j, &t_u32) in srow.iter().enumerate() {
                    let t = kv_base + t_u32 as usize;
                    acc += (sc[j] / sum_e) * (cpu_v[t * head_dim + d] as f64);
                }
                ref_out[(tq * num_q_heads + qh) * head_dim + d] = acc as f32;
            }
        }
    }

    let d_q = DevBuf::from_slice(&rt, &q_buf);
    let d_sel = DevBuf::from_slice(&rt, &sel_indices);
    let d_cnt = DevBuf::from_slice(&rt, &sel_counts);
    let d_seq = DevBuf::from_slice(&rt, &seq_ids);
    let d_out = DevBuf::from_slice(&rt, &vec![42.0f32; num_queries * num_q_heads * head_dim]);
    lib.sdsa_attend(
        rt.compute_stream,
        SdsaAttendParams {
            q: d_q.ptr,
            kv_pages: d_pages.ptr,
            block_tables: d_bt.ptr,
            sel_indices: d_sel.ptr,
            sel_counts: d_cnt.ptr,
            seq_ids: d_seq.ptr,
            out: d_out.ptr,
            num_queries: num_queries as u32,
            q_stride: q_stride as u32,
            top_k_stride: top_k as u32,
            num_q_heads: num_q_heads as u32,
            head_dim: head_dim as u32,
            page_bytes: page_bytes as u32,
            tokens_per_page: tokens_per_page as u32,
            kv_offset_in_page: 0,
            block_table_stride: n_pages as u32,
            scale,
            is_bf16_kv: false,
            enable_pdl: false,
        },
    )
    .unwrap();
    let gpu_out: Vec<f32> = d_out.to_vec(ref_out.len());
    let (ca, ea) = cos_sim_and_max_err(&ref_out, &gpu_out);
    assert!(
        ca >= 0.999999 && ea < 1e-4,
        "sdsa_attend_flash16 Q69: cos={ca} err={ea}"
    );
}

#[test]
fn nvrtc_mxfp8_sequential_runtime_teardown_clean() {
    for _ in 0..2 {
        let rt = CudaRuntime::new(0).expect("live GPU required");
        if !rt.info.is_sm120() {
            return;
        }
        let lib = KernelLibrary::load(&rt, None).unwrap();
        let (m, n, k) = (256usize, 4096usize, 4096usize);
        let d_x = DevBuf::from_slice(&rt, &vec![0.25f32; m * k]);
        let d_w = DevBuf::from_slice(&rt, &vec![0x3cu8; n * (k / 128) * 132]);
        let d_y = DevBuf::alloc(&rt, m * n * 4);
        let d_scratch = DevBuf::alloc(&rt, 32 << 20);
        lib.mxfp8_prefill_gemm(
            rt.compute_stream,
            MxFp8PrefillGemmParams {
                x: d_x.ptr,
                x_dtype: DType::F32,
                w: d_w.ptr,
                y: d_y.ptr,
                y_dtype: DType::F32,
                scratch: d_scratch.ptr,
                scratch_bytes: 32 << 20,
                m: m as u32,
                n: n as u32,
                k: k as u32,
                tile_n: 4096,
                enable_pdl: false,
            },
        )
        .unwrap();
        rt.blocking_sync_compute().unwrap();
        drop(d_scratch);
        drop(d_y);
        drop(d_w);
        drop(d_x);
        drop(lib);
        drop(rt);
        let churn: Vec<Vec<u8>> = (0..4096).map(|_| vec![0xa5u8; 4096]).collect();
        std::hint::black_box(&churn);
    }
}

#[test]
fn parity_mxfp8_subset_lm_head_argmax_and_draft_chain_graph() {
    let rt = CudaRuntime::new(0).expect("live GPU required");
    if !rt.info.is_sm120() {
        return;
    }
    let lib = KernelLibrary::load(&rt, None).unwrap();
    for (name, _regs, local, _smem) in lib.kernel_resource_stats() {
        if matches!(
            name,
            "embed_gather_dev_bf16"
                | "embed_gather_dev_bf16_to_f32"
                | "embed_gather_dev_f32"
                | "mxfp8_subset_lm_head_block_argmax"
                | "mxfp8_subset_argmax_reduce"
        ) {
            assert_eq!(local, 0, "kernel {name} spilled {local}B local memory");
        }
    }

    let mut rng = 0x5152_5354_5556_5758u64;
    let full_vocab = 2048usize;
    let k = 512usize;
    let n_chunks = k / 128;
    let mut w_bytes = vec![0u8; full_vocab * n_chunks * 132];
    for row in 0..full_vocab {
        for ch in 0..n_chunks {
            let blk = &mut w_bytes[(row * n_chunks + ch) * 132..][..132];
            for b in blk.iter_mut().take(4) {
                *b = 124 + (lcg_u32(&mut rng) % 6) as u8;
            }
            for b in blk.iter_mut().skip(4) {
                let v = lcg_next(&mut rng) * 3.0;
                *b = f32_to_fp8_e4m3(v);
            }
        }
    }
    let d_w = DevBuf::from_slice(&rt, &w_bytes);

    let v_sub = 537usize;
    let mut vocab_ids = Vec::with_capacity(v_sub);
    for i in 0..v_sub {
        if i >= 500 && i % 2 == 0 {
            vocab_ids.push(u32::MAX);
        } else {
            vocab_ids.push(((i * 37 + 13) % full_vocab) as u32);
        }
    }
    let d_vocab = DevBuf::from_slice(&rt, &vocab_ids);

    for &m in &[1usize, 2usize, 6usize] {
        let mut x_host: Vec<f32> = (0..m * k).map(|_| lcg_next(&mut rng) * 1.5).collect();
        for mi in 0..m {
            let target_row = vocab_ids[mi * 17 + 3] as usize;
            let w_row = dequant_mxfp8_row(
                &w_bytes[target_row * n_chunks * 132..(target_row + 1) * n_chunks * 132],
                k,
            );
            for j in 0..k {
                x_host[mi * k + j] += w_row[j] * 0.25;
            }
        }
        let d_x = DevBuf::from_slice(&rt, &x_host);
        let d_qx = DevBuf::alloc(&rt, m * (k / 32) * MXFP8_QUANT2_BLOCK_BYTES);
        lib.mxfp8_quantize_x_2term(
            rt.compute_stream,
            MxFp8QuantizeXParams {
                x: d_x.ptr,
                x_dtype: DType::F32,
                out_q: d_qx.ptr,
                rows: m as u32,
                k: k as u32,
                enable_pdl: false,
            },
        )
        .unwrap();
        let d_full_y = DevBuf::alloc(&rt, m * full_vocab * 4);
        lib.mxfp8_decode_gemv_prequant(
            rt.compute_stream,
            MxFp8DecodeGemvPrequantParams {
                qx: d_qx.ptr,
                w: d_w.ptr,
                y: d_full_y.ptr,
                m: m as u32,
                n: full_vocab as u32,
                k: k as u32,
                enable_pdl: false,
            },
        )
        .unwrap();
        let full_logits: Vec<f32> = d_full_y.to_vec(m * full_vocab);

        let scratch_bytes =
            KernelLibrary::mxfp8_subset_lm_head_argmax_scratch_bytes(m as u32, k as u32);
        let d_scratch = DevBuf::alloc(&rt, scratch_bytes);
        let d_out_tok = DevBuf::alloc(&rt, m * 4);
        let d_out_val = DevBuf::alloc(&rt, m * 4);
        lib.mxfp8_subset_lm_head_argmax(
            rt.compute_stream,
            MxFp8SubsetLmHeadArgmaxParams {
                x: d_x.ptr,
                w: d_w.ptr,
                vocab_ids: d_vocab.ptr,
                out_token_ids: d_out_tok.ptr,
                out_values: d_out_val.ptr,
                scratch: d_scratch.ptr,
                scratch_bytes,
                m: m as u32,
                v_sub: v_sub as u32,
                full_vocab: full_vocab as u32,
                k: k as u32,
                enable_pdl: true,
            },
        )
        .unwrap();
        let got_toks: Vec<u32> = d_out_tok.to_vec(m);
        let got_vals: Vec<f32> = d_out_val.to_vec(m);

        for mi in 0..m {
            let mut exp_v = f32::NEG_INFINITY;
            let mut exp_sub = u32::MAX;
            let mut exp_tok = 0u32;
            for (si, &tid) in vocab_ids.iter().enumerate() {
                if (tid as usize) >= full_vocab {
                    continue;
                }
                let v = full_logits[mi * full_vocab + tid as usize];
                if v > exp_v || (v == exp_v && (si as u32) < exp_sub) {
                    exp_v = v;
                    exp_sub = si as u32;
                    exp_tok = tid;
                }
            }
            assert_eq!(
                got_toks[mi], exp_tok,
                "m={m} mi={mi}: got tok {} (val {}) expected {} (val {})",
                got_toks[mi], got_vals[mi], exp_tok, exp_v
            );
            assert!(
                (got_vals[mi] - exp_v).abs() < 1e-3,
                "m={m} mi={mi}: val mismatch got={} exp={}",
                got_vals[mi],
                exp_v
            );
        }
    }

    let embd_bf16: Vec<u16> = (0..full_vocab * k)
        .map(|_| f32_to_bf16(lcg_next(&mut rng)))
        .collect();
    let d_embd = DevBuf::from_slice(&rt, &embd_bf16);
    let d_chain_toks = DevBuf::from_slice(&rt, &[vocab_ids[5], 0u32, 0u32, 0u32]);
    let d_hidden = DevBuf::alloc(&rt, k * 4);
    let scratch_bytes = KernelLibrary::mxfp8_subset_lm_head_argmax_scratch_bytes(1, k as u32);
    let d_scratch = DevBuf::alloc(&rt, scratch_bytes);
    let graph = CapturedGraph::capture(
        &rt,
        rt.compute_stream,
        CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        |stream| {
            for step in 0..3u32 {
                lib.embed_gather_dev(
                    stream,
                    EmbedGatherDevParams {
                        table: d_embd.ptr,
                        token_ids: d_chain_toks.ptr,
                        out: d_hidden.ptr,
                        token_offset: step,
                        num_tokens: 1,
                        hidden_size: k as u32,
                        vocab_size: full_vocab as u32,
                        table_dtype: DType::Bf16,
                        out_dtype: DType::F32,
                        enable_pdl: true,
                    },
                )?;
                lib.mxfp8_subset_lm_head_argmax(
                    stream,
                    MxFp8SubsetLmHeadArgmaxParams {
                        x: d_hidden.ptr,
                        w: d_w.ptr,
                        vocab_ids: d_vocab.ptr,
                        out_token_ids: d_chain_toks.ptr + ((step + 1) * 4) as u64,
                        out_values: 0,
                        scratch: d_scratch.ptr,
                        scratch_bytes,
                        m: 1,
                        v_sub: v_sub as u32,
                        full_vocab: full_vocab as u32,
                        k: k as u32,
                        enable_pdl: true,
                    },
                )?;
            }
            Ok(())
        },
    )
    .unwrap();
    graph.launch(rt.compute_stream).unwrap();
    let chain_out: Vec<u32> = d_chain_toks.to_vec(4);

    let mut cur_tok = vocab_ids[5];
    for step in 0..3usize {
        let mut x_ref = vec![0.0f32; k];
        for j in 0..k {
            x_ref[j] = bf16_to_f32(embd_bf16[cur_tok as usize * k + j]);
        }
        let d_xr = DevBuf::from_slice(&rt, &x_ref);
        let d_yr = DevBuf::alloc(&rt, full_vocab * 4);
        lib.mxfp8_decode_gemv(
            rt.compute_stream,
            MxFp8DecodeGemvParams {
                x: d_xr.ptr,
                w: d_w.ptr,
                y: d_yr.ptr,
                m: 1,
                n: full_vocab as u32,
                k: k as u32,
                enable_pdl: false,
            },
        )
        .unwrap();
        let logits: Vec<f32> = d_yr.to_vec(full_vocab);
        let mut exp_v = f32::NEG_INFINITY;
        let mut exp_tok = 0u32;
        for &tid in &vocab_ids {
            if (tid as usize) >= full_vocab {
                continue;
            }
            let v = logits[tid as usize];
            if v > exp_v {
                exp_v = v;
                exp_tok = tid;
            }
        }
        assert_eq!(
            chain_out[step + 1],
            exp_tok,
            "draft_chain step {step}: got {} expected {}",
            chain_out[step + 1],
            exp_tok
        );
        cur_tok = exp_tok;
    }

    let v_big = 66_000usize;
    let mut big_ids = Vec::with_capacity(v_big);
    for i in 0..v_big {
        big_ids.push(((i * 17 + 3) % full_vocab) as u32);
    }
    let d_big_ids = DevBuf::from_slice(&rt, &big_ids);
    let x_big: Vec<f32> = (0..2 * k).map(|_| lcg_next(&mut rng)).collect();
    let d_xbig = DevBuf::from_slice(&rt, &x_big);
    let d_qxbig = DevBuf::alloc(&rt, 2 * (k / 32) * MXFP8_QUANT2_BLOCK_BYTES);
    lib.mxfp8_quantize_x_2term(
        rt.compute_stream,
        MxFp8QuantizeXParams {
            x: d_xbig.ptr,
            x_dtype: DType::F32,
            out_q: d_qxbig.ptr,
            rows: 2,
            k: k as u32,
            enable_pdl: false,
        },
    )
    .unwrap();
    let d_ybig = DevBuf::alloc(&rt, 2 * full_vocab * 4);
    lib.mxfp8_decode_gemv_prequant(
        rt.compute_stream,
        MxFp8DecodeGemvPrequantParams {
            qx: d_qxbig.ptr,
            w: d_w.ptr,
            y: d_ybig.ptr,
            m: 2,
            n: full_vocab as u32,
            k: k as u32,
            enable_pdl: false,
        },
    )
    .unwrap();
    let big_logits: Vec<f32> = d_ybig.to_vec(2 * full_vocab);
    let sb_big = KernelLibrary::mxfp8_subset_lm_head_argmax_scratch_bytes(2, k as u32);
    let d_sbig = DevBuf::alloc(&rt, sb_big);
    let d_tbig = DevBuf::alloc(&rt, 8);
    let d_vbig = DevBuf::alloc(&rt, 8);
    lib.mxfp8_subset_lm_head_argmax(
        rt.compute_stream,
        MxFp8SubsetLmHeadArgmaxParams {
            x: d_xbig.ptr,
            w: d_w.ptr,
            vocab_ids: d_big_ids.ptr,
            out_token_ids: d_tbig.ptr,
            out_values: d_vbig.ptr,
            scratch: d_sbig.ptr,
            scratch_bytes: sb_big,
            m: 2,
            v_sub: v_big as u32,
            full_vocab: full_vocab as u32,
            k: k as u32,
            enable_pdl: true,
        },
    )
    .unwrap();
    let got_tbig: Vec<u32> = d_tbig.to_vec(2);
    for mi in 0..2 {
        let mut exp_v = f32::NEG_INFINITY;
        let mut exp_tok = 0u32;
        for &tid in &big_ids {
            let v = big_logits[mi * full_vocab + tid as usize];
            if v > exp_v {
                exp_v = v;
                exp_tok = tid;
            }
        }
        assert_eq!(got_tbig[mi], exp_tok, "persistent v_big mi={mi}");
    }
}

#[test]
fn parity_embed_gather_dev_and_zero_copy_mapped() {
    let rt = CudaRuntime::new(0).expect("live GPU required");
    let lib = KernelLibrary::load(&rt, None).unwrap();
    let mut rng = 0x6162_6364_6566_6768u64;
    let vocab = 128usize;

    for &hidden in &[2560usize, 259usize] {
        let tbl_bf16: Vec<u16> = (0..vocab * hidden)
            .map(|_| f32_to_bf16(lcg_next(&mut rng) * 4.0))
            .collect();
        let tbl_f32: Vec<f32> = tbl_bf16.iter().map(|&b| bf16_to_f32(b)).collect();
        let all_ids: Vec<u32> = vec![7, 0, 127, 999, 42, 19];
        let offset = 2u32;
        let num_toks = 4usize;

        let d_ids = DevBuf::from_slice(&rt, &all_ids);
        let d_tbl_bf16 = DevBuf::from_slice(&rt, &tbl_bf16);
        let d_tbl_f32 = DevBuf::from_slice(&rt, &tbl_f32);
        let d_out_bf16 = DevBuf::alloc(&rt, num_toks * hidden * 2);
        let d_out_f32 = DevBuf::alloc(&rt, num_toks * hidden * 4);
        let d_out_f32_direct = DevBuf::alloc(&rt, num_toks * hidden * 4);

        lib.embed_gather_dev(
            rt.compute_stream,
            EmbedGatherDevParams {
                table: d_tbl_bf16.ptr,
                token_ids: d_ids.ptr,
                out: d_out_bf16.ptr,
                token_offset: offset,
                num_tokens: num_toks as u32,
                hidden_size: hidden as u32,
                vocab_size: vocab as u32,
                table_dtype: DType::Bf16,
                out_dtype: DType::Bf16,
                enable_pdl: true,
            },
        )
        .unwrap();
        lib.embed_gather_dev(
            rt.compute_stream,
            EmbedGatherDevParams {
                table: d_tbl_bf16.ptr,
                token_ids: d_ids.ptr,
                out: d_out_f32.ptr,
                token_offset: offset,
                num_tokens: num_toks as u32,
                hidden_size: hidden as u32,
                vocab_size: vocab as u32,
                table_dtype: DType::Bf16,
                out_dtype: DType::F32,
                enable_pdl: true,
            },
        )
        .unwrap();
        lib.embed_gather_dev(
            rt.compute_stream,
            EmbedGatherDevParams {
                table: d_tbl_f32.ptr,
                token_ids: d_ids.ptr,
                out: d_out_f32_direct.ptr,
                token_offset: offset,
                num_tokens: num_toks as u32,
                hidden_size: hidden as u32,
                vocab_size: vocab as u32,
                table_dtype: DType::F32,
                out_dtype: DType::F32,
                enable_pdl: true,
            },
        )
        .unwrap();

        let got_bf16: Vec<u16> = d_out_bf16.to_vec(num_toks * hidden);
        let got_f32: Vec<f32> = d_out_f32.to_vec(num_toks * hidden);
        let got_f32_direct: Vec<f32> = d_out_f32_direct.to_vec(num_toks * hidden);

        for t in 0..num_toks {
            let tid = all_ids[offset as usize + t] as usize;
            for j in 0..hidden {
                let exp_b = if tid < vocab {
                    tbl_bf16[tid * hidden + j]
                } else {
                    0u16
                };
                let exp_f = bf16_to_f32(exp_b);
                assert_eq!(got_bf16[t * hidden + j], exp_b);
                assert_eq!(got_f32[t * hidden + j].to_bits(), exp_f.to_bits());
                assert_eq!(got_f32_direct[t * hidden + j].to_bits(), exp_f.to_bits());
            }
        }
    }

    let hidden = 2560usize;
    let tbl_bf16: Vec<u16> = (0..vocab * hidden)
        .map(|_| f32_to_bf16(lcg_next(&mut rng) * 2.0))
        .collect();
    let bytes = tbl_bf16.len() * 2;
    let mut host_buf = HostMmapBuffer::alloc(bytes, bytes).unwrap();
    unsafe {
        std::ptr::copy_nonoverlapping(tbl_bf16.as_ptr() as *const u8, host_buf.as_mut_ptr(), bytes);
    }
    let mapped = PinnedHostMmap::register_existing_mapped(&rt, host_buf).unwrap();
    let mapped_dev = mapped.dev_ptr().expect("mapped dev_ptr");
    let d_ids = DevBuf::from_slice(&rt, &[5u32, 99u32]);
    let d_out = DevBuf::alloc(&rt, 2 * hidden * 4);
    lib.embed_gather_dev(
        rt.compute_stream,
        EmbedGatherDevParams {
            table: mapped_dev,
            token_ids: d_ids.ptr,
            out: d_out.ptr,
            token_offset: 0,
            num_tokens: 2,
            hidden_size: hidden as u32,
            vocab_size: vocab as u32,
            table_dtype: DType::Bf16,
            out_dtype: DType::F32,
            enable_pdl: true,
        },
    )
    .unwrap();
    let got_zc: Vec<f32> = d_out.to_vec(2 * hidden);
    for (row, &tid) in [5usize, 99usize].iter().enumerate() {
        for j in 0..hidden {
            let exp = bf16_to_f32(tbl_bf16[tid * hidden + j]);
            assert_eq!(got_zc[row * hidden + j].to_bits(), exp.to_bits());
        }
    }
}

#[test]
fn parity_side_stream_fork_join_graph_capture() {
    let rt = CudaRuntime::new(0).expect("live GPU required");
    let lib = KernelLibrary::load(&rt, None).unwrap();
    let mut rng = 0x7172_7374_7576_7778u64;

    let rows = 4usize;
    let hidden = 512usize;
    let x_init: Vec<f32> = (0..rows * hidden).map(|_| lcg_next(&mut rng)).collect();
    let w_norm: Vec<f32> = (0..hidden)
        .map(|_| 0.5 + lcg_next(&mut rng) * 0.2)
        .collect();
    let bias_main: Vec<f32> = (0..hidden).map(|_| lcg_next(&mut rng) * 0.3).collect();
    let bias_side: Vec<f32> = (0..hidden).map(|_| lcg_next(&mut rng) * 0.4).collect();

    let d_x = DevBuf::from_slice(&rt, &x_init);
    let d_w = DevBuf::from_slice(&rt, &w_norm);
    let d_bmain = DevBuf::from_slice(&rt, &bias_main);
    let d_bside = DevBuf::from_slice(&rt, &bias_side);
    let d_main = DevBuf::alloc(&rt, rows * hidden * 4);
    let d_side = DevBuf::alloc(&rt, rows * hidden * 4);
    let d_comb = DevBuf::alloc(&rt, rows * hidden * 4);

    let mut seg = SegmentedCudaGraph::new();
    seg.capture_segment_with_side_stream(&rt, rt.compute_stream, |main_s, fj| {
        for _ in 0..4 {
            lib.rmsnorm(
                main_s,
                RmsNormParams {
                    x: d_x.ptr,
                    weight: d_w.ptr,
                    out: d_main.ptr,
                    residual_in: 0,
                    residual_out: 0,
                    abl_u: 0,
                    abl_scales: 0,
                    rows: rows as u32,
                    hidden_size: hidden as u32,
                    abl_rank: 0,
                    eps: 1e-5,
                    dtype: DType::F32,
                    enable_pdl: true,
                },
            )?;
            fj.fork_join(main_s, |ms, ss| {
                lib.add_bias(
                    ms,
                    AddBiasParams {
                        x: d_main.ptr,
                        bias: d_bmain.ptr,
                        rows: rows as u32,
                        cols: hidden as u32,
                        dtype: DType::F32,
                        enable_pdl: true,
                    },
                )?;
                lib.rmsnorm(
                    ss,
                    RmsNormParams {
                        x: d_x.ptr,
                        weight: d_w.ptr,
                        out: d_side.ptr,
                        residual_in: 0,
                        residual_out: 0,
                        abl_u: 0,
                        abl_scales: 0,
                        rows: rows as u32,
                        hidden_size: hidden as u32,
                        abl_rank: 0,
                        eps: 1e-5,
                        dtype: DType::F32,
                        enable_pdl: true,
                    },
                )?;
                lib.add_bias(
                    ss,
                    AddBiasParams {
                        x: d_side.ptr,
                        bias: d_bside.ptr,
                        rows: rows as u32,
                        cols: hidden as u32,
                        dtype: DType::F32,
                        enable_pdl: true,
                    },
                )?;
                Ok(())
            })?;
            lib.rmsnorm(
                main_s,
                RmsNormParams {
                    x: d_main.ptr,
                    weight: d_w.ptr,
                    out: d_comb.ptr,
                    residual_in: d_side.ptr,
                    residual_out: d_comb.ptr,
                    abl_u: 0,
                    abl_scales: 0,
                    rows: rows as u32,
                    hidden_size: hidden as u32,
                    abl_rank: 0,
                    eps: 1e-5,
                    dtype: DType::F32,
                    enable_pdl: true,
                },
            )?;
        }
        Ok(())
    })
    .unwrap();

    for iter in 0..3 {
        let cur_x: Vec<f32> = x_init
            .iter()
            .map(|&v| v * (1.0 + 0.1 * iter as f32))
            .collect();
        rt.copy_htod_sync(d_x.ptr, &cur_x).unwrap();
        seg.launch_all(rt.compute_stream).unwrap();
        let got_main: Vec<f32> = d_main.to_vec(rows * hidden);
        let got_side: Vec<f32> = d_side.to_vec(rows * hidden);
        let got_comb: Vec<f32> = d_comb.to_vec(rows * hidden);

        let mut exp_main = vec![0.0f32; rows * hidden];
        let mut exp_side = vec![0.0f32; rows * hidden];
        for r in 0..rows {
            let mut ss = 0.0f64;
            for j in 0..hidden {
                let v = cur_x[r * hidden + j] as f64;
                ss += v * v;
            }
            let inv = (1.0 / (ss / hidden as f64 + 1e-5).sqrt()) as f32;
            for j in 0..hidden {
                let norm = cur_x[r * hidden + j] * inv * w_norm[j];
                exp_main[r * hidden + j] = norm + bias_main[j];
                exp_side[r * hidden + j] = norm + bias_side[j];
            }
        }
        let (cm, em) = cos_sim_and_max_err(&exp_main, &got_main);
        let (cs, es) = cos_sim_and_max_err(&exp_side, &got_side);
        assert!(
            cm > 0.999999 && em < 1e-4,
            "iter={iter} main cos={cm} err={em}"
        );
        assert!(
            cs > 0.999999 && es < 1e-4,
            "iter={iter} side cos={cs} err={es}"
        );
        assert!(got_comb.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn parity_memcpy_htod_batch_async() {
    let rt = CudaRuntime::new(0).expect("live GPU required");
    let sizes: [usize; 6] = [64, 4096, 0, 65536, 524_288, 3_342_336];
    let total_bytes: usize = sizes.iter().sum();

    let mut host = PinnedHostMmap::alloc_and_register(&rt, total_bytes, total_bytes).unwrap();
    let slice = host.as_mut_slice();
    for (i, b) in slice.iter_mut().take(total_bytes).enumerate() {
        *b = ((i.wrapping_mul(131) ^ (i >> 7)) & 0xff) as u8;
    }

    let d_dst = DevBuf::alloc(&rt, total_bytes + 4096);
    rt.memset_async(d_dst.ptr, 0, total_bytes + 4096, rt.copy_stream)
        .unwrap();

    let mut dsts = Vec::with_capacity(sizes.len());
    let mut srcs = Vec::with_capacity(sizes.len());
    let mut off = 0usize;
    for &sz in &sizes {
        dsts.push(d_dst.ptr + off as u64);
        srcs.push(unsafe { host.as_ptr().add(off) as *const c_void });
        off += sz;
    }

    rt.memcpy_htod_batch_async(&dsts, &srcs, &sizes, rt.copy_stream)
        .unwrap();
    rt.blocking_sync_copy().unwrap();

    let mut readback = vec![0u8; total_bytes];
    rt.copy_dtoh_sync(&mut readback, d_dst.ptr).unwrap();
    assert_eq!(readback.as_slice(), &host.as_slice()[..total_bytes]);

    rt.memcpy_htod_batch_async(&[], &[], &[], rt.copy_stream)
        .unwrap();
    assert!(matches!(
        rt.memcpy_htod_batch_async(&dsts[..2], &srcs[..1], &sizes[..2], rt.copy_stream),
        Err(CudaError::InvalidArg(_))
    ));
}

fn dequant_mxfp8_planes_cpu(codes: &[u8], scales: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    let n_groups = cols / 32;
    for r in 0..rows {
        for g in 0..n_groups {
            let sc = e8m0_to_f32(scales[r * n_groups + g]);
            for i in 0..32 {
                out[r * cols + g * 32 + i] = fp8_e4m3_to_f32(codes[r * cols + g * 32 + i]) * sc;
            }
        }
    }
    out
}

fn permute_mxfp4_row_to_colmajor(src: &[u8], n: usize, k: usize) -> Vec<u8> {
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

#[test]
fn parity_sm120_mxfp8_tma_and_relu2() {
    let rt = CudaRuntime::new(0).expect("live GPU required");
    if !rt.info.is_sm120() {
        return;
    }
    let lib = KernelLibrary::load(&rt, None).unwrap();
    for (name, regs, local, smem) in lib.kernel_resource_stats() {
        assert_eq!(
            local, 0,
            "kernel {name} spilled {local}B local (regs={regs} smem={smem})"
        );
    }

    let mut rng = 0x1122_3344_5566_7788u64;
    for &(m, n, k, use_bf16) in &[
        (227usize, 261usize, 512usize, false),
        (256usize, 384usize, 1024usize, true),
        (69usize, 192usize, 768usize, false),
        (17usize, 256usize, 512usize, false),
    ] {
        let nc = k / 128;
        let mut w = vec![0u8; n * nc * 132];
        for r in 0..n {
            for ch in 0..nc {
                let base = (r * nc + ch) * 132;
                for s in 0..4 {
                    w[base + s] = 124 + (((r + ch * 3 + s) % 6) as u8);
                }
                for i in 0..128 {
                    let v = lcg_next(&mut rng) * 3.0;
                    w[base + 4 + i] = f32_to_fp8_e4m3(v);
                }
            }
        }
        let x: Vec<f32> = (0..m * k).map(|_| lcg_next(&mut rng) * 1.5).collect();
        let d_w = DevBuf::from_slice(&rt, &w);
        let d_x = DevBuf::from_slice(&rt, &x);
        let p_bytes = mxfp8_planes_bytes(m as u32, k as u32);
        let sc_off = mxfp8_planes_scale_offset(m as u32, k as u32);
        let d_planes = DevBuf::from_slice(&rt, &vec![0u8; p_bytes]);
        lib.mxfp8_quantize_planes(
            rt.compute_stream,
            MxFp8QuantizePlanesParams {
                x: d_x.ptr,
                row_ids: 0,
                x_dtype: DType::F32,
                out_codes: d_planes.ptr,
                out_scales: d_planes.ptr + sc_off as u64,
                rows: m as u32,
                cols: k as u32,
                enable_pdl: false,
            },
        )
        .unwrap();

        let plane_all: Vec<u8> = d_planes.to_vec(p_bytes);
        let qx_f32 = dequant_mxfp8_planes_cpu(
            &plane_all[..m * k],
            &plane_all[sc_off..sc_off + m * (k / 32)],
            m,
            k,
        );
        let mut w_deq = Vec::with_capacity(n * k);
        for r in 0..n {
            w_deq.extend_from_slice(&dequant_mxfp8_row(&w[r * nc * 132..(r + 1) * nc * 132], k));
        }

        let mut ref_q = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f64;
                for p in 0..k {
                    acc += (qx_f32[i * k + p] as f64) * (w_deq[j * k + p] as f64);
                }
                ref_q[i * n + j] = acc as f32;
            }
        }

        let y_dtype = if use_bf16 { DType::Bf16 } else { DType::F32 };
        let y_bytes = m * n * if use_bf16 { 2 } else { 4 };
        let d_y = DevBuf::alloc(&rt, y_bytes);
        lib.mxfp8_dense_planes(
            rt.compute_stream,
            MxFp8DensePlanesParams {
                a_codes: d_planes.ptr,
                a_scales: d_planes.ptr + sc_off as u64,
                w: d_w.ptr,
                y: d_y.ptr,
                y_dtype,
                ld_y: n as u64,
                m: m as u32,
                n: n as u32,
                k: k as u32,
                enable_pdl: false,
            },
        )
        .unwrap();
        let got_y: Vec<f32> = if use_bf16 {
            d_y.to_vec::<u16>(m * n)
                .into_iter()
                .map(bf16_to_f32)
                .collect()
        } else {
            d_y.to_vec(m * n)
        };
        let (cos_q, err_q) = cos_sim_and_max_err(&ref_q, &got_y);
        let max_r = ref_q.iter().fold(1.0f32, |a, &v| a.max(v.abs()));
        let tol = if use_bf16 { 1.5e-2 } else { 2e-4 };
        assert!(
            cos_q >= 0.99995 && err_q / max_r < tol,
            "mxfp8_dense_planes ({m},{n},{k},bf16={use_bf16}): cos={cos_q} rel={}",
            err_q / max_r
        );

        if n.is_multiple_of(32) {
            let cap = 16.0f32;
            let out_bytes = mxfp8_planes_bytes(m as u32, n as u32);
            let out_sc_off = mxfp8_planes_scale_offset(m as u32, n as u32);
            let d_out = DevBuf::from_slice(&rt, &vec![0u8; out_bytes]);
            lib.mxfp8_dense_planes_relu2(
                rt.compute_stream,
                MxFp8DenseRelu2Params {
                    a_codes: d_planes.ptr,
                    a_scales: d_planes.ptr + sc_off as u64,
                    w: d_w.ptr,
                    out_codes: d_out.ptr,
                    out_scales: d_out.ptr + out_sc_off as u64,
                    relu2_cap: cap,
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    enable_pdl: false,
                },
            )
            .unwrap();
            let out_all: Vec<u8> = d_out.to_vec(out_bytes);
            let got_r2 = dequant_mxfp8_planes_cpu(
                &out_all[..m * n],
                &out_all[out_sc_off..out_sc_off + m * (n / 32)],
                m,
                n,
            );
            let ref_r2: Vec<f32> = ref_q.iter().map(|&v| relu2_clamped(v, cap)).collect();
            let (cos_r2, _) = cos_sim_and_max_err(&ref_r2, &got_r2);
            assert!(
                cos_r2 >= 0.9995,
                "mxfp8_dense_planes_relu2 ({m},{n},{k}): cos={cos_r2}"
            );
        }
    }

    let (n_inv, k_inv) = (256usize, 512usize);
    let nc = k_inv / 128;
    let mut w = vec![0u8; n_inv * nc * 132];
    for (i, b) in w.iter_mut().enumerate() {
        *b = if (i % 132) < 4 {
            126
        } else {
            f32_to_fp8_e4m3(lcg_next(&mut rng) * 2.0)
        };
    }
    let x_big: Vec<f32> = (0..400 * k_inv).map(|_| lcg_next(&mut rng)).collect();
    let d_w = DevBuf::from_slice(&rt, &w);
    let d_x_big = DevBuf::from_slice(&rt, &x_big);
    let d_x_sm = DevBuf::from_slice(&rt, &x_big[..17 * k_inv]);
    let sc_bytes = mxfp8_planes_bytes(400, k_inv as u32);
    let d_sc = DevBuf::alloc(&rt, sc_bytes);
    let d_y_big = DevBuf::alloc(&rt, 400 * n_inv * 4);
    let d_y_sm = DevBuf::alloc(&rt, 17 * n_inv * 4);
    lib.mxfp8_prefill_gemm_native(
        rt.compute_stream,
        MxFp8PrefillGemmParams {
            x: d_x_big.ptr,
            x_dtype: DType::F32,
            w: d_w.ptr,
            y: d_y_big.ptr,
            y_dtype: DType::F32,
            scratch: d_sc.ptr,
            scratch_bytes: sc_bytes,
            m: 400,
            n: n_inv as u32,
            k: k_inv as u32,
            tile_n: 256,
            enable_pdl: false,
        },
    )
    .unwrap();
    lib.mxfp8_prefill_gemm_native(
        rt.compute_stream,
        MxFp8PrefillGemmParams {
            x: d_x_sm.ptr,
            x_dtype: DType::F32,
            w: d_w.ptr,
            y: d_y_sm.ptr,
            y_dtype: DType::F32,
            scratch: d_sc.ptr,
            scratch_bytes: sc_bytes,
            m: 17,
            n: n_inv as u32,
            k: k_inv as u32,
            tile_n: 256,
            enable_pdl: false,
        },
    )
    .unwrap();
    let y_big: Vec<f32> = d_y_big.to_vec(400 * n_inv);
    let y_sm: Vec<f32> = d_y_sm.to_vec(17 * n_inv);
    assert_eq!(
        &y_big[..17 * n_inv],
        y_sm.as_slice(),
        "row invariance M=400 vs M=17"
    );
}

#[test]
fn parity_sm120_w4a8_moe_grouped() {
    let rt = CudaRuntime::new(0).expect("live GPU required");
    if !rt.info.is_sm120() {
        return;
    }
    let lib = KernelLibrary::load(&rt, None).unwrap();
    let mut rng = 0xabcd_ef01_2345_6789u64;

    for &(group_cnts, n_up, k_up, clamp) in &[
        ([24usize, 18, 64, 30], 256usize, 256usize, 16.0f32),
        ([110usize, 80, 96, 45], 256usize, 512usize, 16.0f32),
    ] {
        let num_experts = 5usize;
        let num_groups = group_cnts.len();
        let total_tasks: usize = group_cnts.iter().sum();
        let n_tokens = 128usize;

        let n_blocks_up = k_up / 32;
        let up_bytes = n_up * n_blocks_up * 17;
        let n_down = k_up;
        let k_down = n_up;
        let n_blocks_down = k_down / 32;
        let down_bytes = n_down * n_blocks_down * 17;

        let mut up_blobs = Vec::new();
        let mut down_rm_blobs = Vec::new();
        let mut d_up_exps = Vec::new();
        let mut d_down_rm = Vec::new();
        let mut d_down_cm = Vec::new();

        for e in 0..num_experts {
            let mut b_up = vec![0u8; up_bytes];
            for r in 0..n_up {
                for blk in 0..n_blocks_up {
                    let off = (r * n_blocks_up + blk) * 17;
                    b_up[off] = 124 + (((e + r * 3 + blk) % 6) as u8);
                    for i in 0..16 {
                        let lo = (lcg_u32(&mut rng) & 0x0f) as u8;
                        let hi = (lcg_u32(&mut rng) & 0x0f) as u8;
                        b_up[off + 1 + i] = lo | (hi << 4);
                    }
                }
            }
            let mut b_dn = vec![0u8; down_bytes];
            for r in 0..n_down {
                for blk in 0..n_blocks_down {
                    let off = (r * n_blocks_down + blk) * 17;
                    b_dn[off] = 124 + (((e * 5 + r + blk * 3) % 6) as u8);
                    for i in 0..16 {
                        let lo = (lcg_u32(&mut rng) & 0x0f) as u8;
                        let hi = (lcg_u32(&mut rng) & 0x0f) as u8;
                        b_dn[off + 1 + i] = lo | (hi << 4);
                    }
                }
            }
            let b_dn_cm = permute_mxfp4_row_to_colmajor(&b_dn, n_down, k_down);
            d_up_exps.push(DevBuf::from_slice(&rt, &b_up));
            d_down_rm.push(DevBuf::from_slice(&rt, &b_dn));
            d_down_cm.push(DevBuf::from_slice(&rt, &b_dn_cm));
            up_blobs.push(b_up);
            down_rm_blobs.push(b_dn);
        }

        let group_eids: Vec<u32> = vec![0, 1, 3, 4];
        let mut up_table = vec![0u64; num_experts];
        let mut dn_rm_table = vec![0u64; num_experts];
        let mut dn_cm_table = vec![0u64; num_experts];
        for e in 0..num_experts {
            if e != 1 {
                up_table[e] = d_up_exps[e].ptr;
                dn_rm_table[e] = d_down_rm[e].ptr;
                dn_cm_table[e] = d_down_cm[e].ptr;
            }
        }
        let d_up_tbl = DevBuf::from_slice(&rt, &up_table);
        let d_dn_rm_tbl = DevBuf::from_slice(&rt, &dn_rm_table);
        let d_dn_cm_tbl = DevBuf::from_slice(&rt, &dn_cm_table);

        let mut group_offsets = vec![0u32; num_groups + 1];
        for (i, &c) in group_cnts.iter().enumerate() {
            group_offsets[i + 1] = group_offsets[i] + c as u32;
        }
        let sorted_task_ids: Vec<u32> = (0..total_tasks as u32).rev().collect();
        let task_token_ids: Vec<u32> = (0..total_tasks)
            .map(|t| ((t * 7 + 3) % n_tokens) as u32)
            .collect();
        let task_weights: Vec<f32> = (0..total_tasks)
            .map(|t| 0.1 + ((t % 9) as f32) * 0.08)
            .collect();

        let d_geids = DevBuf::from_slice(&rt, &group_eids);
        let d_goffs = DevBuf::from_slice(&rt, &group_offsets);
        let d_stids = DevBuf::from_slice(&rt, &sorted_task_ids);
        let d_ttids = DevBuf::from_slice(&rt, &task_token_ids);
        let d_tw = DevBuf::from_slice(&rt, &task_weights);

        let bt = mxfp4_w4a8_block_tokens(total_tasks as u32, num_groups as u32);
        let d_blk_off = DevBuf::alloc(&rt, (num_groups + 1) * 4);
        lib.mxfp4_w4a8_plan_blocks(
            rt.compute_stream,
            MxFp4W4A8PlanBlocksParams {
                group_offsets: d_goffs.ptr,
                blk_off: d_blk_off.ptr,
                num_groups: num_groups as u32,
                block_tokens: bt,
                enable_pdl: false,
            },
        )
        .unwrap();
        let host_blk_off: Vec<u32> = d_blk_off.to_vec(num_groups + 1);
        assert!(
            host_blk_off[num_groups] >= num_groups as u32
                && host_blk_off[num_groups]
                    <= mxfp4_w4a8_max_blocks(total_tasks as u32, num_groups as u32, bt),
            "invalid host_blk_off={host_blk_off:?}"
        );

        let x: Vec<f32> = (0..n_tokens * k_up)
            .map(|_| lcg_next(&mut rng) * 1.2)
            .collect();
        let d_x = DevBuf::from_slice(&rt, &x);
        let x_bytes = mxfp8_planes_bytes(n_tokens as u32, k_up as u32);
        let x_sc_off = mxfp8_planes_scale_offset(n_tokens as u32, k_up as u32);
        let d_x_pl = DevBuf::from_slice(&rt, &vec![0u8; x_bytes]);
        lib.mxfp8_quantize_planes(
            rt.compute_stream,
            MxFp8QuantizePlanesParams {
                x: d_x.ptr,
                row_ids: 0,
                x_dtype: DType::F32,
                out_codes: d_x_pl.ptr,
                out_scales: d_x_pl.ptr + x_sc_off as u64,
                rows: n_tokens as u32,
                cols: k_up as u32,
                enable_pdl: false,
            },
        )
        .unwrap();
        let x_pl_all: Vec<u8> = d_x_pl.to_vec(x_bytes);
        let x_deq = dequant_mxfp8_planes_cpu(
            &x_pl_all[..n_tokens * k_up],
            &x_pl_all[x_sc_off..x_sc_off + n_tokens * (k_up / 32)],
            n_tokens,
            k_up,
        );

        let up_out_bytes = mxfp8_planes_bytes(total_tasks as u32, n_up as u32);
        let up_out_sc_off = mxfp8_planes_scale_offset(total_tasks as u32, n_up as u32);
        let d_up_pl = DevBuf::from_slice(&rt, &vec![0u8; up_out_bytes]);
        lib.mxfp4_moe_w4a8_gemm(
            rt.compute_stream,
            MxFp4MoeW4A8Params {
                a_codes: d_x_pl.ptr,
                a_scales: d_x_pl.ptr + x_sc_off as u64,
                expert_table: d_up_tbl.ptr,
                blob_offset_bytes: 0,
                group_expert_ids: d_geids.ptr,
                group_offsets: d_goffs.ptr,
                blk_off: d_blk_off.ptr,
                sorted_task_ids: d_stids.ptr,
                task_token_ids: d_ttids.ptr,
                scatter_tok_ids: 0,
                task_weights: 0,
                dst: 0,
                relu2_codes: d_up_pl.ptr,
                relu2_scales: d_up_pl.ptr + up_out_sc_off as u64,
                ld_dst: n_up as u64,
                relu2_clamp: clamp,
                total_tasks: total_tasks as u32,
                num_groups: num_groups as u32,
                num_experts: num_experts as u32,
                n: n_up as u32,
                k: k_up as u32,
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

        let up_pl_all: Vec<u8> = d_up_pl.to_vec(up_out_bytes);
        let got_up = dequant_mxfp8_planes_cpu(
            &up_pl_all[..total_tasks * n_up],
            &up_pl_all[up_out_sc_off..up_out_sc_off + total_tasks * (n_up / 32)],
            total_tasks,
            n_up,
        );

        let mut ref_up = vec![0.0f32; total_tasks * n_up];
        for g in 0..num_groups {
            let eid = group_eids[g] as usize;
            if up_table[eid] == 0 {
                continue;
            }
            for slot in group_offsets[g] as usize..group_offsets[g + 1] as usize {
                let tid_s = sorted_task_ids[slot] as usize;
                let tok = task_token_ids[tid_s] as usize;
                let xr = &x_deq[tok * k_up..(tok + 1) * k_up];
                for r in 0..n_up {
                    let dot = mxfp4_dot_cpu(
                        &up_blobs[eid][r * n_blocks_up * 17..(r + 1) * n_blocks_up * 17],
                        xr,
                    );
                    ref_up[slot * n_up + r] = relu2_clamped(dot, clamp);
                }
            }
        }
        let (cos_up, _) = cos_sim_and_max_err(&ref_up, &got_up);
        let max_up = got_up.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        assert!(max_up > 1e-2, "w4a8 moe up produced zeros (max={max_up})");
        assert!(cos_up >= 0.9995, "w4a8 moe up bt={bt}: cos={cos_up}");

        let d_out_rm = DevBuf::alloc(&rt, total_tasks * n_down * 4);
        let d_out_cm = DevBuf::alloc(&rt, total_tasks * n_down * 4);
        for &(cm, tbl_ptr, out_ptr) in &[
            (false, d_dn_rm_tbl.ptr, d_out_rm.ptr),
            (true, d_dn_cm_tbl.ptr, d_out_cm.ptr),
        ] {
            lib.mxfp4_moe_w4a8_gemm(
                rt.compute_stream,
                MxFp4MoeW4A8Params {
                    a_codes: d_up_pl.ptr,
                    a_scales: d_up_pl.ptr + up_out_sc_off as u64,
                    expert_table: tbl_ptr,
                    blob_offset_bytes: 0,
                    group_expert_ids: d_geids.ptr,
                    group_offsets: d_goffs.ptr,
                    blk_off: d_blk_off.ptr,
                    sorted_task_ids: d_stids.ptr,
                    task_token_ids: 0,
                    scatter_tok_ids: 0,
                    task_weights: d_tw.ptr,
                    dst: out_ptr,
                    relu2_codes: 0,
                    relu2_scales: 0,
                    ld_dst: n_down as u64,
                    relu2_clamp: 0.0,
                    total_tasks: total_tasks as u32,
                    num_groups: num_groups as u32,
                    num_experts: num_experts as u32,
                    n: n_down as u32,
                    k: k_down as u32,
                    block_tokens: bt,
                    in_sorted_order: true,
                    out_in_sorted_order: false,
                    out_dtype: DType::F32,
                    colmajor_w4: cm,
                    zero_missing: true,
                    enable_pdl: false,
                },
            )
            .unwrap();
        }
        let got_dn_rm: Vec<f32> = d_out_rm.to_vec(total_tasks * n_down);
        let got_dn_cm: Vec<f32> = d_out_cm.to_vec(total_tasks * n_down);

        let mut ref_dn = vec![0.0f32; total_tasks * n_down];
        for g in 0..num_groups {
            let eid = group_eids[g] as usize;
            if dn_rm_table[eid] == 0 {
                continue;
            }
            for slot in group_offsets[g] as usize..group_offsets[g + 1] as usize {
                let tid_s = sorted_task_ids[slot] as usize;
                let wt = task_weights[tid_s];
                let xr = &got_up[slot * k_down..(slot + 1) * k_down];
                for r in 0..n_down {
                    let dot = mxfp4_dot_cpu(
                        &down_rm_blobs[eid][r * n_blocks_down * 17..(r + 1) * n_blocks_down * 17],
                        xr,
                    );
                    ref_dn[tid_s * n_down + r] = dot * wt;
                }
            }
        }
        let (cos_rm, err_rm) = cos_sim_and_max_err(&ref_dn, &got_dn_rm);
        let (cos_cm, err_cm) = cos_sim_and_max_err(&ref_dn, &got_dn_cm);
        let (cos_rc, err_rc) = cos_sim_and_max_err(&got_dn_rm, &got_dn_cm);
        let max_dn = got_dn_rm.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        assert!(max_dn > 1e-2, "w4a8 down produced zeros (max={max_dn})");
        assert!(
            cos_rm >= 0.99999,
            "w4a8 down rm bt={bt}: cos={cos_rm} err={err_rm}"
        );
        assert!(
            cos_cm >= 0.99999,
            "w4a8 down cm bt={bt}: cos={cos_cm} err={err_cm}"
        );
        assert!(
            cos_rc >= 0.999999 && err_rc < 1e-4,
            "rm vs cm mismatch: cos={cos_rc} err={err_rc}"
        );

        let d_scat = DevBuf::alloc(&rt, n_tokens * n_down * 4);
        rt.memset_async(d_scat.ptr, 0, n_tokens * n_down * 4, rt.compute_stream)
            .unwrap();
        lib.mxfp4_moe_w4a8_gemm(
            rt.compute_stream,
            MxFp4MoeW4A8Params {
                a_codes: d_up_pl.ptr,
                a_scales: d_up_pl.ptr + up_out_sc_off as u64,
                expert_table: d_dn_cm_tbl.ptr,
                blob_offset_bytes: 0,
                group_expert_ids: d_geids.ptr,
                group_offsets: d_goffs.ptr,
                blk_off: d_blk_off.ptr,
                sorted_task_ids: d_stids.ptr,
                task_token_ids: 0,
                scatter_tok_ids: d_ttids.ptr,
                task_weights: d_tw.ptr,
                dst: d_scat.ptr,
                relu2_codes: 0,
                relu2_scales: 0,
                ld_dst: n_down as u64,
                relu2_clamp: 0.0,
                total_tasks: total_tasks as u32,
                num_groups: num_groups as u32,
                num_experts: num_experts as u32,
                n: n_down as u32,
                k: k_down as u32,
                block_tokens: bt,
                in_sorted_order: true,
                out_in_sorted_order: false,
                out_dtype: DType::F32,
                colmajor_w4: true,
                zero_missing: false,
                enable_pdl: false,
            },
        )
        .unwrap();
        let got_scat: Vec<f32> = d_scat.to_vec(n_tokens * n_down);
        let mut ref_scat = vec![0.0f32; n_tokens * n_down];
        for tid_s in 0..total_tasks {
            let tok = task_token_ids[tid_s] as usize;
            for r in 0..n_down {
                ref_scat[tok * n_down + r] += ref_dn[tid_s * n_down + r];
            }
        }
        let (cos_sc, _) = cos_sim_and_max_err(&ref_scat, &got_scat);
        let max_sc = got_scat.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        assert!(max_sc > 1e-2, "w4a8 scatter produced zeros (max={max_sc})");
        assert!(
            cos_sc >= 0.99999,
            "w4a8 down cm scatter bt={bt}: cos={cos_sc}"
        );
    }
}

#[test]
fn parity_sm120_mx_screen_and_vhead() {
    let rt = CudaRuntime::new(0).expect("live GPU required");
    if !rt.info.is_sm120() {
        return;
    }
    let lib = KernelLibrary::load(&rt, None).unwrap();
    let mut rng = 0xfeed_face_1234_5678u64;

    let vocab = 16_384usize;
    let k = 768usize;
    let nc = k / 128;
    let mut w = vec![0u8; vocab * nc * 132];
    let mut w_f32 = vec![0.0f32; vocab * k];
    for r in 0..vocab {
        for ch in 0..nc {
            let base = (r * nc + ch) * 132;
            for s in 0..4 {
                w[base + s] = 124 + (((r + ch * 5 + s) % 5) as u8);
            }
            for i in 0..128 {
                let code = f32_to_fp8_e4m3(lcg_next(&mut rng) * 2.5);
                w[base + 4 + i] = code;
            }
        }
        let row = dequant_mxfp8_row(&w[r * nc * 132..(r + 1) * nc * 132], k);
        w_f32[r * k..(r + 1) * k].copy_from_slice(&row);
    }

    let d_w = DevBuf::from_slice(&rt, &w);
    let proxy_bytes = mx_head_proxy_bytes(vocab as u32, k as u32);
    let d_proxy = DevBuf::alloc(&rt, proxy_bytes);
    lib.mx_head_proxy_pack(
        rt.compute_stream,
        MxHeadProxyPackParams {
            head_mxfp8: d_w.ptr,
            proxy_buf: d_proxy.ptr,
            vocab: vocab as u32,
            k: k as u32,
            enable_pdl: false,
        },
    )
    .unwrap();

    let n_queries = 64usize;
    let screen_scratch_bytes = KernelLibrary::mx_screen_top1_scratch_bytes(8, k as u32);
    let d_sc_scratch = DevBuf::alloc(&rt, screen_scratch_bytes);
    let d_x = DevBuf::alloc(&rt, 8 * k * 4);
    let d_toks = DevBuf::alloc(&rt, 8 * 4);
    let d_vals = DevBuf::alloc(&rt, 8 * 4);
    let d_probs = DevBuf::alloc(&rt, 8 * 4);

    let mut exact_hits = 0usize;
    for q in 0..n_queries {
        let target = (q * 251 + 17) % vocab;
        let mut xq = vec![0.0f32; k];
        for i in 0..k {
            xq[i] = lcg_next(&mut rng) * 0.5 + 0.14 * w_f32[target * k + i];
        }
        let mut ref_logits = vec![0.0f32; vocab];
        let mut best_ref_val = f32::NEG_INFINITY;
        let mut best_ref_id = 0u32;
        for r in 0..vocab {
            let mut dot = 0.0f64;
            let rw = &w_f32[r * k..(r + 1) * k];
            for i in 0..k {
                dot += (rw[i] as f64) * (xq[i] as f64);
            }
            let d = dot as f32;
            ref_logits[r] = d;
            if d > best_ref_val {
                best_ref_val = d;
                best_ref_id = r as u32;
            }
        }
        let sum_exp: f64 = ref_logits
            .iter()
            .map(|&v| ((v - best_ref_val) as f64).exp())
            .sum();
        let ref_prob = (1.0 / sum_exp) as f32;
        rt.copy_htod_sync(d_x.ptr, &xq).unwrap();
        lib.mx_screen_top1(
            rt.compute_stream,
            MxScreenTop1Params {
                w_mxfp8: d_w.ptr,
                proxy_buf: d_proxy.ptr,
                x: d_x.ptr,
                scratch: d_sc_scratch.ptr,
                scratch_bytes: screen_scratch_bytes,
                out_token_ids: d_toks.ptr,
                out_values: d_vals.ptr,
                out_probs: d_probs.ptr,
                m: 1,
                vocab: vocab as u32,
                k: k as u32,
                enable_pdl: false,
            },
        )
        .unwrap();
        let got_id = d_toks.to_vec::<u32>(1)[0];
        let got_val = d_vals.to_vec::<f32>(1)[0];
        let got_prob = d_probs.to_vec::<f32>(1)[0];
        assert!(
            got_prob.is_finite() && got_prob > 0.0 && got_prob <= 1.0,
            "mx_screen_top1 invalid prob={got_prob}"
        );
        if got_id == best_ref_id {
            exact_hits += 1;
            assert!((got_val - best_ref_val).abs() / best_ref_val.abs().max(1.0) < 1e-4);
            assert!(
                (got_prob - ref_prob).abs() < 0.08,
                "mx_screen_top1 prob mismatch q={q}: got={got_prob} ref={ref_prob}"
            );
        }
    }
    assert!(
        exact_hits * 100 >= n_queries * 99,
        "mx_screen_top1 hit rate {exact_hits}/{n_queries} < 99%"
    );

    let vhead_scratch_bytes = KernelLibrary::mx_vhead_scratch_bytes(8, k as u32);
    let d_vh_scratch = DevBuf::alloc(&rt, vhead_scratch_bytes);
    let d_y = DevBuf::alloc(&rt, 8 * vocab * 4);

    for &m in &[1usize, 4usize, 8usize] {
        let mut xm = vec![0.0f32; m * k];
        for c in 0..m {
            if c % 2 == 0 {
                let target = (c * 1337 + 99) % vocab;
                for i in 0..k {
                    xm[c * k + i] = lcg_next(&mut rng) * 0.4 + 0.16 * w_f32[target * k + i];
                }
            } else {
                for i in 0..k {
                    xm[c * k + i] = lcg_next(&mut rng) * 0.05;
                }
            }
        }
        let mut ref_ids = vec![0u32; m];
        let mut ref_vals = vec![0.0f32; m];
        let mut ref_q8_vals = vec![0.0f32; m];
        for c in 0..m {
            let xc = &xm[c * k..(c + 1) * k];
            let mut xq = vec![0.0f32; k];
            for b in 0..(k / 32) {
                let sl = &xc[b * 32..(b + 1) * 32];
                let amax = sl.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
                let d = amax / 127.0;
                let df = caldera_cuda::ds41_f16_to_f32(caldera_cuda::ds41_f32_to_f16(d));
                for i in 0..32 {
                    let qi = if amax > 0.0 && d > 0.0 {
                        (sl[i] / d).round_ties_even().clamp(-127.0, 127.0) as i32
                    } else {
                        0
                    };
                    xq[b * 32 + i] = (qi as f32) * df;
                }
            }
            let mut bv = f32::NEG_INFINITY;
            let mut bi = 0u32;
            for r in 0..vocab {
                let mut dot = 0.0f64;
                let rw = &w_f32[r * k..(r + 1) * k];
                for i in 0..k {
                    dot += (rw[i] as f64) * (xq[i] as f64);
                }
                let d = dot as f32;
                if d > bv {
                    bv = d;
                    bi = r as u32;
                }
            }
            let mut fp_dot = 0.0f64;
            let rw_top = &w_f32[(bi as usize) * k..((bi as usize) + 1) * k];
            for i in 0..k {
                fp_dot += (rw_top[i] as f64) * (xc[i] as f64);
            }
            ref_ids[c] = bi;
            ref_q8_vals[c] = bv;
            ref_vals[c] = fp_dot as f32;
        }
        rt.copy_htod_sync(d_x.ptr, &xm).unwrap();
        lib.mx_vhead(
            rt.compute_stream,
            MxVheadParams {
                w_mxfp8: d_w.ptr,
                proxy_buf: d_proxy.ptr,
                x: d_x.ptr,
                y: d_y.ptr,
                ld_y: vocab as u64,
                scratch: d_vh_scratch.ptr,
                scratch_bytes: vhead_scratch_bytes,
                out_token_ids: d_toks.ptr,
                m: m as u32,
                vocab: vocab as u32,
                k: k as u32,
                enable_pdl: false,
            },
        )
        .unwrap();
        let got_ids = d_toks.to_vec::<u32>(m);
        let got_y = d_y.to_vec::<f32>(m * vocab);
        for c in 0..m {
            assert_eq!(
                got_ids[c], ref_ids[c],
                "mx_vhead M={m} col={c} top1 mismatch: got={} ref={}",
                got_ids[c], ref_ids[c]
            );
            let y_top = got_y[c * vocab + ref_ids[c] as usize];
            assert!(
                (y_top - ref_q8_vals[c]).abs() / ref_q8_vals[c].abs().max(1.0) < 1e-4,
                "mx_vhead M={m} col={c} top1 q8_1 value mismatch: got={y_top} ref_q8={}",
                ref_q8_vals[c]
            );
            assert!(
                (y_top - ref_vals[c]).abs() / ref_vals[c].abs().max(1.0) < 5e-3,
                "mx_vhead M={m} col={c} top1 fp32 value mismatch: got={y_top} ref_fp32={}",
                ref_vals[c]
            );
        }
    }

    let graph = CapturedGraph::capture(
        &rt,
        rt.compute_stream,
        CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        |s| {
            lib.mx_vhead(
                s,
                MxVheadParams {
                    w_mxfp8: d_w.ptr,
                    proxy_buf: d_proxy.ptr,
                    x: d_x.ptr,
                    y: d_y.ptr,
                    ld_y: vocab as u64,
                    scratch: d_vh_scratch.ptr,
                    scratch_bytes: vhead_scratch_bytes,
                    out_token_ids: d_toks.ptr,
                    m: 4,
                    vocab: vocab as u32,
                    k: k as u32,
                    enable_pdl: true,
                },
            )
        },
    )
    .unwrap();
    for _ in 0..3 {
        graph.launch(rt.compute_stream).unwrap();
    }
    rt.blocking_sync_compute().unwrap();
}

#[test]
fn parity_sdsa_attend_grouped4_splitk_192k_and_local_zero() {
    let rt = CudaRuntime::new(0).expect("live GPU required");
    let lib = KernelLibrary::load(&rt, None).unwrap();
    for (name, _regs, local, _smem) in lib.kernel_resource_stats() {
        assert_eq!(local, 0, "kernel {name} spilled {local} bytes to LOCAL");
    }

    let mut rng = 0x7712_3344_8899_aabbu64;
    let page_bytes = 262_144usize;
    let tokens_per_page = 384usize;
    let kv_offset_in_page = 0usize;
    let idx_offset_in_page = 202_752usize;
    let head_dim = 256usize;
    let num_q_heads = 16usize;
    let idx_heads = 4usize;
    let idx_dim = 128usize;
    let top_k = 2048usize;
    let scale = 1.0f32 / 16.0;

    let phys_pages = 32usize;
    let phys_tokens = phys_pages * tokens_per_page;
    let k_in: Vec<f32> = (0..phys_tokens * head_dim)
        .map(|_| lcg_next(&mut rng) * 1.4)
        .collect();
    let v_in: Vec<f32> = (0..phys_tokens * head_dim)
        .map(|_| lcg_next(&mut rng) * 1.4)
        .collect();
    let phys_bt: Vec<u32> = (0..phys_pages as u32).collect();
    let phys_pos: Vec<u32> = (0..phys_tokens as u32).collect();

    let d_pages = DevBuf::alloc(&rt, phys_pages * page_bytes);
    rt.memset_async(d_pages.ptr, 0, phys_pages * page_bytes, rt.compute_stream)
        .unwrap();
    let d_phys_bt = DevBuf::from_slice(&rt, &phys_bt);
    let d_phys_pos = DevBuf::from_slice(&rt, &phys_pos);
    let d_kin = DevBuf::from_slice(&rt, &k_in);
    let d_vin = DevBuf::from_slice(&rt, &v_in);
    lib.sdsa_kv_store(
        rt.compute_stream,
        SdsaKvStoreParams {
            k_in: d_kin.ptr,
            v_in: d_vin.ptr,
            kv_pages: d_pages.ptr,
            block_tables: d_phys_bt.ptr,
            positions: d_phys_pos.ptr,
            seq_ids: 0,
            num_tokens: phys_tokens as u32,
            k_stride: head_dim as u32,
            v_stride: head_dim as u32,
            head_dim: head_dim as u32,
            page_bytes: page_bytes as u32,
            tokens_per_page: tokens_per_page as u32,
            kv_offset_in_page: kv_offset_in_page as u32,
            block_table_stride: phys_pages as u32,
            is_bf16_kv: false,
            enable_pdl: false,
        },
    )
    .unwrap();

    let mut host_idx_blob = vec![0u8; phys_pages * page_bytes];
    rt.copy_dtoh_sync(&mut host_idx_blob, d_pages.ptr).unwrap();
    for p in 0..phys_pages {
        for tip in 0..tokens_per_page {
            let off = p * page_bytes + idx_offset_in_page + tip * (idx_dim + 4);
            let sk = 2.0f32.powi(-6 + ((p * 7 + tip) % 4) as i32);
            for d in 0..idx_dim {
                host_idx_blob[off + d] = f32_to_fp8_e4m3(lcg_next(&mut rng) * 24.0);
            }
            host_idx_blob[off + idx_dim..off + idx_dim + 4].copy_from_slice(&sk.to_le_bytes());
        }
    }
    rt.copy_htod_sync(d_pages.ptr, &host_idx_blob).unwrap();

    let max_kv_cap = 196_608usize;
    let max_logical_pages = max_kv_cap.div_ceil(tokens_per_page);
    let logical_bt: Vec<u32> = (0..max_logical_pages)
        .map(|lp| ((lp * 13 + 5) % phys_pages) as u32)
        .collect();
    let d_bt = DevBuf::from_slice(&rt, &logical_bt);

    let max_m = 16usize;
    let q_attn: Vec<f32> = (0..max_m * num_q_heads * head_dim)
        .map(|_| lcg_next(&mut rng))
        .collect();
    let d_q = DevBuf::from_slice(&rt, &q_attn);

    let splitk_scratch_bytes =
        KernelLibrary::sdsa_attend_splitk_scratch_bytes(max_m as u32, num_q_heads as u32)
            .max(KernelLibrary::sdsa_idx_topk_scratch_bytes(top_k as u32));
    let d_scratch = DevBuf::alloc(&rt, splitk_scratch_bytes);
    let d_out_ref = DevBuf::alloc(&rt, max_m * num_q_heads * head_dim * 4);
    let d_out_sk = DevBuf::alloc(&rt, max_m * num_q_heads * head_dim * 4);

    for &kv_len in &[256usize, 2048, 8192, 65_536, 196_608] {
        let k_sel = kv_len.min(top_k);
        for &m in &[1usize, 2, 3, 4, 8, 16] {
            let mut sel_indices = vec![0u32; m * top_k];
            let mut sel_counts = vec![0u32; m];
            for tq in 0..m {
                sel_counts[tq] = k_sel as u32;
                let step = (kv_len / k_sel.max(1)).max(1);
                for j in 0..k_sel {
                    sel_indices[tq * top_k + j] = ((j * step + tq * 17) % kv_len) as u32;
                }
            }
            let d_sel = DevBuf::from_slice(&rt, &sel_indices);
            let d_cnt = DevBuf::from_slice(&rt, &sel_counts);

            let params_ref = SdsaAttendParams {
                q: d_q.ptr,
                kv_pages: d_pages.ptr,
                block_tables: d_bt.ptr,
                sel_indices: d_sel.ptr,
                sel_counts: d_cnt.ptr,
                seq_ids: 0,
                out: d_out_ref.ptr,
                num_queries: m as u32,
                q_stride: (num_q_heads * head_dim) as u32,
                top_k_stride: top_k as u32,
                num_q_heads: num_q_heads as u32,
                head_dim: head_dim as u32,
                page_bytes: page_bytes as u32,
                tokens_per_page: tokens_per_page as u32,
                kv_offset_in_page: kv_offset_in_page as u32,
                block_table_stride: max_logical_pages as u32,
                scale,
                is_bf16_kv: false,
                enable_pdl: false,
            };
            lib.sdsa_attend(rt.compute_stream, params_ref).unwrap();

            let mut params_sk = params_ref;
            params_sk.out = d_out_sk.ptr;
            params_sk.enable_pdl = rt.info.is_sm120();
            lib.sdsa_attend_with_scratch(
                rt.compute_stream,
                params_sk,
                d_scratch.ptr,
                splitk_scratch_bytes,
                k_sel as u32,
            )
            .unwrap();

            let ref_vec: Vec<f32> = d_out_ref.to_vec(m * num_q_heads * head_dim);
            let sk_vec: Vec<f32> = d_out_sk.to_vec(m * num_q_heads * head_dim);
            let (cos, max_abs) = cos_sim_and_max_err(&ref_vec, &sk_vec);
            assert!(
                cos >= 0.999999 && max_abs < 1e-4,
                "splitk attend mismatch kv_len={kv_len} M={m}: cos={cos} max_abs={max_abs}"
            );
        }
    }

    {
        let m = 2usize;
        let sel_indices = vec![0u32; m * top_k];
        let sel_counts = vec![0u32, 5u32];
        let d_sel = DevBuf::from_slice(&rt, &sel_indices);
        let d_cnt = DevBuf::from_slice(&rt, &sel_counts);
        let p_ref = SdsaAttendParams {
            q: d_q.ptr,
            kv_pages: d_pages.ptr,
            block_tables: d_bt.ptr,
            sel_indices: d_sel.ptr,
            sel_counts: d_cnt.ptr,
            seq_ids: 0,
            out: d_out_ref.ptr,
            num_queries: m as u32,
            q_stride: (num_q_heads * head_dim) as u32,
            top_k_stride: top_k as u32,
            num_q_heads: num_q_heads as u32,
            head_dim: head_dim as u32,
            page_bytes: page_bytes as u32,
            tokens_per_page: tokens_per_page as u32,
            kv_offset_in_page: kv_offset_in_page as u32,
            block_table_stride: max_logical_pages as u32,
            scale,
            is_bf16_kv: false,
            enable_pdl: false,
        };
        lib.sdsa_attend(rt.compute_stream, p_ref).unwrap();
        let mut p_sk = p_ref;
        p_sk.out = d_out_sk.ptr;
        lib.sdsa_attend_with_scratch(
            rt.compute_stream,
            p_sk,
            d_scratch.ptr,
            splitk_scratch_bytes,
            2048,
        )
        .unwrap();
        let ref_vec: Vec<f32> = d_out_ref.to_vec(m * num_q_heads * head_dim);
        let sk_vec: Vec<f32> = d_out_sk.to_vec(m * num_q_heads * head_dim);
        let (_, max_abs) = cos_sim_and_max_err(&ref_vec, &sk_vec);
        assert!(max_abs < 1e-5, "edge k_sel=0,5 max_abs={max_abs}");
    }

    if rt.info.is_sm120() {
        let nq = 3usize;
        let valid_kv = 175_000usize;
        let bucket_kv = 196_608usize;
        let qf: Vec<f32> = (0..nq * idx_heads * idx_dim)
            .map(|_| fp8_e4m3_to_f32(f32_to_fp8_e4m3(lcg_next(&mut rng) * 12.0)))
            .collect();
        let qw: Vec<f32> = (0..nq * idx_heads)
            .map(|_| lcg_next(&mut rng) * 0.1)
            .collect();
        let d_qf = DevBuf::from_slice(&rt, &qf);
        let d_qw = DevBuf::from_slice(&rt, &qw);
        let d_kvl = DevBuf::from_slice(&rt, &[valid_kv as u32]);
        let d_qpos = DevBuf::from_slice(
            &rt,
            &[
                (valid_kv - 3) as u32,
                (valid_kv - 2) as u32,
                (valid_kv - 1) as u32,
            ],
        );
        let d_scores_uninit = DevBuf::alloc(&rt, nq * bucket_kv * 4);
        let d_sel_idx = DevBuf::alloc(&rt, nq * top_k * 4);
        let d_sel_cnt = DevBuf::alloc(&rt, nq * 4);

        lib.sdsa_idx_scores(
            rt.compute_stream,
            SdsaIdxScoresParams {
                qf: d_qf.ptr,
                qw: d_qw.ptr,
                kv_pages: d_pages.ptr,
                block_tables: d_bt.ptr,
                kv_lens: d_kvl.ptr,
                q_positions: d_qpos.ptr,
                seq_ids: 0,
                scores_out: d_scores_uninit.ptr,
                num_queries: nq as u32,
                max_kv_len: bucket_kv as u32,
                scores_stride: bucket_kv as u32,
                idx_heads: idx_heads as u32,
                idx_dim: idx_dim as u32,
                page_bytes: page_bytes as u32,
                tokens_per_page: tokens_per_page as u32,
                idx_offset_in_page: idx_offset_in_page as u32,
                block_table_stride: max_logical_pages as u32,
                causal: true,
                enable_pdl: true,
            },
        )
        .unwrap();
        lib.sdsa_idx_topk(
            rt.compute_stream,
            SdsaIdxTopkParams {
                scores: d_scores_uninit.ptr,
                kv_lens: d_kvl.ptr,
                q_positions: d_qpos.ptr,
                seq_ids: 0,
                out_indices: d_sel_idx.ptr,
                out_counts: d_sel_cnt.ptr,
                num_queries: nq as u32,
                scores_stride: bucket_kv as u32,
                top_k: top_k as u32,
                causal: true,
                enable_pdl: true,
                scratch: d_scratch.ptr,
                scratch_bytes: splitk_scratch_bytes,
            },
        )
        .unwrap();
        lib.sdsa_attend_with_scratch(
            rt.compute_stream,
            SdsaAttendParams {
                q: d_q.ptr,
                kv_pages: d_pages.ptr,
                block_tables: d_bt.ptr,
                sel_indices: d_sel_idx.ptr,
                sel_counts: d_sel_cnt.ptr,
                seq_ids: 0,
                out: d_out_sk.ptr,
                num_queries: nq as u32,
                q_stride: (num_q_heads * head_dim) as u32,
                top_k_stride: top_k as u32,
                num_q_heads: num_q_heads as u32,
                head_dim: head_dim as u32,
                page_bytes: page_bytes as u32,
                tokens_per_page: tokens_per_page as u32,
                kv_offset_in_page: kv_offset_in_page as u32,
                block_table_stride: max_logical_pages as u32,
                scale,
                is_bf16_kv: false,
                enable_pdl: true,
            },
            d_scratch.ptr,
            splitk_scratch_bytes,
            top_k as u32,
        )
        .unwrap();
        let cnts: Vec<u32> = d_sel_cnt.to_vec(nq);
        let idxs: Vec<u32> = d_sel_idx.to_vec(nq * top_k);
        assert_eq!(cnts, vec![top_k as u32; nq]);
        for tq in 0..nq {
            let lim = valid_kv - 2 + tq;
            for &idx in &idxs[tq * top_k..(tq + 1) * top_k] {
                assert!(
                    (idx as usize) < lim,
                    "selected out-of-range idx {idx} >= {lim}"
                );
            }
        }
    }
}

fn cpu_float_to_ordered(f: f32) -> u32 {
    let b = f.to_bits();
    if (b & 0x7fff_ffff) > 0x7f80_0000 {
        return 0;
    }
    if (b & 0x8000_0000) != 0 {
        !b
    } else {
        b | 0x8000_0000
    }
}

fn cpu_exact_topk_sorted_asc(row: &[f32], top_k: usize) -> Vec<u32> {
    if row.len() <= top_k {
        return (0..row.len() as u32).collect();
    }
    let mut pairs: Vec<(u32, u32)> = row
        .iter()
        .enumerate()
        .map(|(i, &v)| (cpu_float_to_ordered(v), i as u32))
        .collect();
    pairs.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut out: Vec<u32> = pairs[..top_k].iter().map(|&(_, idx)| idx).collect();
    out.sort_unstable();
    out
}

#[test]
fn parity_sdsa_kslice_panel_and_running_topk_exact() {
    let rt = CudaRuntime::new(0).expect("live GPU required");
    let lib = KernelLibrary::load(&rt, None).unwrap();
    if !rt.caps().fp8_tc {
        return;
    }
    assert!(lib.has_sdsa_kslice_panel());
    let stats = lib.kernel_resource_stats();
    for target in [
        "sdsa_idx_key_panels_slice",
        "sdsa_idx_query_panels",
        "sdsa_idx_panel_scores",
        "sdsa_idx_topk_running_sampled",
    ] {
        let entry = stats
            .iter()
            .find(|(name, _, _, _)| *name == target)
            .unwrap_or_else(|| panic!("missing resource stats for {target}"));
        eprintln!(
            "{}: regs={} local={} smem={}",
            entry.0, entry.1, entry.2, entry.3
        );
        assert_eq!(
            entry.2, 0,
            "{target} spilled {} bytes to local mem",
            entry.2
        );
    }

    let mut rng = 0x7711_aabb_3344_cc55u64;
    let idx_heads = 4usize;
    let idx_dim = 128usize;
    let tokens_per_page = 384usize;
    let page_bytes = tokens_per_page * (idx_dim + 4);
    let top_k = 2048usize;

    for &(kv_len, k_slice, num_queries, q_sub) in &[
        (40_000usize, 65_536usize, 45usize, 32usize),
        (80_000usize, 32_768usize, 73usize, 32usize),
    ] {
        let n_pages = kv_len.div_ceil(tokens_per_page);
        let mut pages = vec![0u8; n_pages * page_bytes];
        let mut bt = vec![0u32; n_pages];
        for (p, slot) in bt.iter_mut().enumerate() {
            *slot = (n_pages - 1 - p) as u32;
        }
        for t in 0..kv_len {
            let pid = bt[t / tokens_per_page] as usize;
            let tip = t % tokens_per_page;
            let off = pid * page_bytes + tip * (idx_dim + 4);
            let s_k = 2.0f32.powi(-7 + ((t * 7) % 5) as i32);
            for d in 0..idx_dim {
                pages[off + d] = f32_to_fp8_e4m3(lcg_next(&mut rng) * 28.0);
            }
            pages[off + idx_dim..off + idx_dim + 4].copy_from_slice(&s_k.to_le_bytes());
        }

        let mut q_positions = Vec::with_capacity(num_queries);
        for i in 0..num_queries {
            let pos = match i {
                0 => 500,
                1 => top_k - 1,
                2 => top_k,
                3 => 9_500,
                4 => k_slice.min(kv_len) - 1,
                5 => (k_slice + 17).min(kv_len - 1),
                _ => (kv_len - num_queries + i).min(kv_len - 1),
            };
            q_positions.push(pos as u32);
        }

        let mut qf = vec![0.0f32; num_queries * idx_heads * idx_dim];
        for v in &mut qf {
            *v = fp8_e4m3_to_f32(f32_to_fp8_e4m3(lcg_next(&mut rng) * 18.0));
        }
        let qw: Vec<f32> = (0..num_queries * idx_heads)
            .map(|_| lcg_next(&mut rng) * 0.15)
            .collect();
        let kv_lens = vec![kv_len as u32];

        let d_pages = DevBuf::from_slice(&rt, &pages);
        let d_bt = DevBuf::from_slice(&rt, &bt);
        let d_kvl = DevBuf::from_slice(&rt, &kv_lens);
        let d_qpos = DevBuf::from_slice(&rt, &q_positions);
        let d_qf = DevBuf::from_slice(&rt, &qf);
        let d_qw = DevBuf::from_slice(&rt, &qw);

        let d_ref_scores = DevBuf::alloc(&rt, num_queries * kv_len * 4);
        lib.sdsa_idx_scores(
            rt.compute_stream,
            SdsaIdxScoresParams {
                qf: d_qf.ptr,
                qw: d_qw.ptr,
                kv_pages: d_pages.ptr,
                block_tables: d_bt.ptr,
                kv_lens: d_kvl.ptr,
                q_positions: d_qpos.ptr,
                seq_ids: 0,
                scores_out: d_ref_scores.ptr,
                num_queries: num_queries as u32,
                max_kv_len: kv_len as u32,
                scores_stride: kv_len as u32,
                idx_heads: idx_heads as u32,
                idx_dim: idx_dim as u32,
                page_bytes: page_bytes as u32,
                tokens_per_page: tokens_per_page as u32,
                idx_offset_in_page: 0,
                block_table_stride: n_pages as u32,
                causal: true,
                enable_pdl: true,
            },
        )
        .unwrap();
        let ref_scores: Vec<f32> = d_ref_scores.to_vec(num_queries * kv_len);

        let k_panels_cap = kv_len.min(k_slice).next_multiple_of(SDSA_KEY_PANEL_KEYS);
        let d_k_panels = DevBuf::alloc(
            &rt,
            (k_panels_cap / SDSA_KEY_PANEL_KEYS) * SDSA_KEY_PANEL_BYTES,
        );
        let d_q_panels = DevBuf::alloc(
            &rt,
            num_queries.next_multiple_of(32) * SDSA_QUERY_PANEL_ROW_BYTES,
        );
        let d_scores_slice = DevBuf::alloc(&rt, q_sub * k_panels_cap * 4);
        let d_run_cand = DevBuf::alloc(&rt, num_queries * top_k * 8);
        let d_run_min = DevBuf::alloc(&rt, num_queries * 4);
        let d_run_cnt = DevBuf::alloc(&rt, num_queries * 4);
        let d_out_idx = DevBuf::alloc(&rt, num_queries * top_k * 4);
        let d_out_cnt = DevBuf::alloc(&rt, num_queries * 4);

        lib.sdsa_idx_query_panels(
            rt.compute_stream,
            SdsaIdxQueryPanelsParams {
                qf: d_qf.ptr,
                q_panels_out: d_q_panels.ptr,
                num_queries: num_queries as u32,
                enable_pdl: true,
            },
        )
        .unwrap();

        let mut panel_scores_all = vec![0.0f32; num_queries * kv_len];
        for &reverse_slices in &[false, true] {
            let mut slices = Vec::new();
            if reverse_slices {
                let mut k_end = kv_len;
                while k_end > 0 {
                    let k_start = k_end.saturating_sub(k_slice);
                    slices.push((k_start, k_end - k_start));
                    k_end = k_start;
                }
            } else {
                let mut k_start = 0usize;
                while k_start < kv_len {
                    let k_count = (kv_len - k_start).min(k_slice);
                    slices.push((k_start, k_count));
                    k_start += k_count;
                }
            }

            for (si, &(k_start, k_count)) in slices.iter().enumerate() {
                let scores_stride = k_count.next_multiple_of(4);
                let is_first = si == 0;
                let is_last = si + 1 == slices.len();

                lib.sdsa_idx_key_panels_slice(
                    rt.compute_stream,
                    SdsaIdxKeyPanelsSliceParams {
                        kv_pages: d_pages.ptr,
                        block_tables: d_bt.ptr,
                        kv_lens: d_kvl.ptr,
                        panels_out: d_k_panels.ptr,
                        seq_id: 0,
                        k_start: k_start as u32,
                        k_count: k_count as u32,
                        page_bytes: page_bytes as u32,
                        tokens_per_page: tokens_per_page as u32,
                        idx_offset_in_page: 0,
                        block_table_stride: n_pages as u32,
                        enable_pdl: true,
                    },
                )
                .unwrap();

                let mut q_off = 0usize;
                while q_off < num_queries {
                    let sq = (num_queries - q_off).min(q_sub);
                    lib.sdsa_idx_panel_scores(
                        rt.compute_stream,
                        SdsaIdxPanelScoresParams {
                            q_panels: d_q_panels.ptr + (q_off * SDSA_QUERY_PANEL_ROW_BYTES) as u64,
                            qw: d_qw.ptr + (q_off * idx_heads * 4) as u64,
                            kv_lens: d_kvl.ptr,
                            q_positions: d_qpos.ptr + (q_off * 4) as u64,
                            seq_ids: 0,
                            k_panels: d_k_panels.ptr,
                            scores_out: d_scores_slice.ptr,
                            sub_q: sq as u32,
                            k_start: k_start as u32,
                            k_count: k_count as u32,
                            scores_stride: scores_stride as u32,
                            top_k: top_k as u32,
                            causal: true,
                            stream_stores: false,
                            enable_pdl: true,
                        },
                    )
                    .unwrap();

                    if !reverse_slices {
                        let mut row_tmp = vec![0.0f32; scores_stride];
                        for r in 0..sq {
                            let gq = q_off + r;
                            let ve = kv_len.min(q_positions[gq] as usize + 1);
                            if ve > top_k && ve > k_start {
                                let lim = (ve - k_start).min(k_count);
                                rt.copy_dtoh_sync(
                                    &mut row_tmp[..lim],
                                    d_scores_slice.ptr + (r * scores_stride * 4) as u64,
                                )
                                .unwrap();
                                panel_scores_all
                                    [gq * kv_len + k_start..gq * kv_len + k_start + lim]
                                    .copy_from_slice(&row_tmp[..lim]);
                            }
                        }
                    }

                    lib.sdsa_idx_topk_running_sampled(
                        rt.compute_stream,
                        SdsaIdxTopkRunningSampledParams {
                            scores: d_scores_slice.ptr,
                            kv_lens: d_kvl.ptr,
                            q_positions: d_qpos.ptr + (q_off * 4) as u64,
                            seq_ids: 0,
                            running_cand: d_run_cand.ptr + (q_off * top_k * 8) as u64,
                            running_min: d_run_min.ptr + (q_off * 4) as u64,
                            running_cnt: d_run_cnt.ptr + (q_off * 4) as u64,
                            out_indices: d_out_idx.ptr + (q_off * top_k * 4) as u64,
                            out_counts: d_out_cnt.ptr + (q_off * 4) as u64,
                            sub_q: sq as u32,
                            k_start: k_start as u32,
                            k_count: k_count as u32,
                            scores_stride: scores_stride as u32,
                            top_k: top_k as u32,
                            causal: true,
                            is_first_slice: is_first,
                            is_last_slice: is_last,
                            reverse_slices,
                            enable_pdl: true,
                        },
                    )
                    .unwrap();
                    q_off += sq;
                }
            }

            let got_cnt: Vec<u32> = d_out_cnt.to_vec(num_queries);

            let mut cmp_ref = Vec::new();
            let mut cmp_got = Vec::new();
            for gq in 0..num_queries {
                let ve = kv_len.min(q_positions[gq] as usize + 1);
                let exp_cnt = ve.min(top_k);
                assert_eq!(
                    got_cnt[gq] as usize, exp_cnt,
                    "kv={kv_len} rev={reverse_slices} gq={gq} count"
                );
                let mut got_row = vec![0u32; exp_cnt];
                if exp_cnt > 0 {
                    rt.copy_dtoh_sync(&mut got_row, d_out_idx.ptr + (gq * top_k * 4) as u64)
                        .unwrap();
                }
                if ve <= top_k {
                    let exp: Vec<u32> = (0..ve as u32).collect();
                    assert_eq!(&got_row[..], &exp[..]);
                } else {
                    let row_got = &panel_scores_all[gq * kv_len..gq * kv_len + ve];
                    if !reverse_slices && gq < 8 {
                        let row_ref = &ref_scores[gq * kv_len..gq * kv_len + ve];
                        cmp_ref.extend_from_slice(row_ref);
                        cmp_got.extend_from_slice(row_got);
                    }
                    let exp = cpu_exact_topk_sorted_asc(row_got, top_k);
                    assert_eq!(
                        &got_row[..],
                        &exp[..],
                        "kv={kv_len} k_slice={k_slice} rev={reverse_slices} gq={gq} topk mismatch"
                    );
                }
            }
            if !reverse_slices {
                let (cos, err) = cos_sim_and_max_err(&cmp_ref, &cmp_got);
                assert!(
                    cos >= 0.999999 && err < 1e-4,
                    "panel_scores vs sdsa_idx_scores kv={kv_len}: cos={cos} err={err}"
                );
            }
        }
    }
}

#[test]
fn parity_sdsa_topk_running_sampled_adversarial() {
    let rt = CudaRuntime::new(0).expect("live GPU required");
    let lib = KernelLibrary::load(&rt, None).unwrap();
    if !rt.caps().fp8_tc {
        return;
    }

    let kv_len = 75_000usize;
    let k_slice = 32_768usize;
    let top_k = 2048usize;
    let num_queries = 9usize;
    let q_positions: Vec<u32> = vec![
        (kv_len - 1) as u32,
        (kv_len - 1) as u32,
        (kv_len - 1) as u32,
        (kv_len - 1) as u32,
        (kv_len - 1) as u32,
        (kv_len - 1) as u32,
        (kv_len - 1) as u32,
        1000,
        3500,
    ];
    let mut rng = 0xdead_beef_cafe_1234u64;
    let mut full_scores = vec![0.0f32; num_queries * kv_len];
    for t in 0..kv_len {
        full_scores[t] = 0.0f32;
        full_scores[kv_len + t] = if (t % 3) == 0 { 0.0f32 } else { -0.0f32 };
        full_scores[2 * kv_len + t] = if t % 150 == 7 {
            5.0f32 + (t as f32) * 1e-6
        } else if t % 7 == 0 {
            1.0f32
        } else {
            -1.0f32
        };
        full_scores[3 * kv_len + t] = if t < k_slice {
            lcg_next(&mut rng) * 0.5
        } else if t < 2 * k_slice {
            -10.0f32
        } else {
            100.0f32 + lcg_next(&mut rng) * 50.0
        };
        full_scores[4 * kv_len + t] = t as f32;
        full_scores[5 * kv_len + t] = (kv_len - t) as f32;
        full_scores[6 * kv_len + t] = match t % 11 {
            0 => f32::NAN,
            1 => f32::NEG_INFINITY,
            2 if t < 50 => f32::INFINITY,
            3 => 1e-40f32,
            4 => -0.0f32,
            5 => 0.0f32,
            _ => lcg_next(&mut rng) * 20.0,
        };
        full_scores[7 * kv_len + t] = lcg_next(&mut rng);
        full_scores[8 * kv_len + t] = lcg_next(&mut rng);
    }

    let kv_lens = vec![kv_len as u32];
    let d_kvl = DevBuf::from_slice(&rt, &kv_lens);
    let d_qpos = DevBuf::from_slice(&rt, &q_positions);
    let d_run_cand = DevBuf::alloc(&rt, num_queries * top_k * 8);
    let d_run_min = DevBuf::alloc(&rt, num_queries * 4);
    let d_run_cnt = DevBuf::alloc(&rt, num_queries * 4);
    let d_out_idx = DevBuf::alloc(&rt, num_queries * top_k * 4);
    let d_out_cnt = DevBuf::alloc(&rt, num_queries * 4);

    for &reverse_slices in &[false, true] {
        let mut slices = Vec::new();
        if reverse_slices {
            let mut k_end = kv_len;
            while k_end > 0 {
                let k_start = k_end.saturating_sub(k_slice);
                slices.push((k_start, k_end - k_start));
                k_end = k_start;
            }
        } else {
            let mut k_start = 0usize;
            while k_start < kv_len {
                let k_count = (kv_len - k_start).min(k_slice);
                slices.push((k_start, k_count));
                k_start += k_count;
            }
        }
        for (si, &(k_start, k_count)) in slices.iter().enumerate() {
            let scores_stride = k_count.next_multiple_of(4);
            let mut slice_buf = vec![0.0f32; num_queries * scores_stride];
            for q in 0..num_queries {
                slice_buf[q * scores_stride..q * scores_stride + k_count].copy_from_slice(
                    &full_scores[q * kv_len + k_start..q * kv_len + k_start + k_count],
                );
            }
            let d_scores = DevBuf::from_slice(&rt, &slice_buf);
            lib.sdsa_idx_topk_running_sampled(
                rt.compute_stream,
                SdsaIdxTopkRunningSampledParams {
                    scores: d_scores.ptr,
                    kv_lens: d_kvl.ptr,
                    q_positions: d_qpos.ptr,
                    seq_ids: 0,
                    running_cand: d_run_cand.ptr,
                    running_min: d_run_min.ptr,
                    running_cnt: d_run_cnt.ptr,
                    out_indices: d_out_idx.ptr,
                    out_counts: d_out_cnt.ptr,
                    sub_q: num_queries as u32,
                    k_start: k_start as u32,
                    k_count: k_count as u32,
                    scores_stride: scores_stride as u32,
                    top_k: top_k as u32,
                    causal: true,
                    is_first_slice: si == 0,
                    is_last_slice: si + 1 == slices.len(),
                    reverse_slices,
                    enable_pdl: true,
                },
            )
            .unwrap();
        }

        let got_cnt: Vec<u32> = d_out_cnt.to_vec(num_queries);
        for q in 0..num_queries {
            let ve = kv_len.min(q_positions[q] as usize + 1);
            let exp = cpu_exact_topk_sorted_asc(&full_scores[q * kv_len..q * kv_len + ve], top_k);
            assert_eq!(
                got_cnt[q] as usize,
                exp.len(),
                "adversarial rev={reverse_slices} q={q} count"
            );
            let mut got_row = vec![0u32; exp.len()];
            if !exp.is_empty() {
                rt.copy_dtoh_sync(&mut got_row, d_out_idx.ptr + (q * top_k * 4) as u64)
                    .unwrap();
            }
            assert_eq!(
                &got_row[..],
                &exp[..],
                "adversarial rev={reverse_slices} q={q} bit-exact topk mismatch"
            );
        }
    }
}

#[test]
#[ignore]
fn bench_sdsa_kslice_vs_legacy_967k() {
    let rt = CudaRuntime::new(0).expect("live GPU required");
    let lib = KernelLibrary::load(&rt, None).unwrap();
    assert!(rt.info.is_sm120() && lib.has_sdsa_kslice_panel());

    let idx_heads = 4usize;
    let idx_dim = 128usize;
    let tokens_per_page = 384usize;
    let page_bytes = tokens_per_page * (idx_dim + 4);
    let kv_len = 967_064usize;
    let num_queries = 8_192usize;
    let top_k = 2_048usize;
    let n_pages = kv_len.div_ceil(tokens_per_page);

    let mut rng = 0x1357_2468_ace0_bdf1u64;
    let mut pages = vec![0u8; n_pages * page_bytes];
    let mut bt = vec![0u32; n_pages];
    for (p, slot) in bt.iter_mut().enumerate() {
        *slot = ((p * 37) % n_pages) as u32;
    }
    let mut page_seed = vec![0u8; page_bytes];
    for tip in 0..tokens_per_page {
        let off = tip * (idx_dim + 4);
        let s_k = 2.0f32.powi(-7 + (tip % 4) as i32);
        for d in 0..idx_dim {
            page_seed[off + d] = f32_to_fp8_e4m3(lcg_next(&mut rng) * 24.0);
        }
        page_seed[off + idx_dim..off + idx_dim + 4].copy_from_slice(&s_k.to_le_bytes());
    }
    for p in 0..n_pages {
        pages[p * page_bytes..(p + 1) * page_bytes].copy_from_slice(&page_seed);
    }

    let mut qf = vec![0.0f32; num_queries * idx_heads * idx_dim];
    for v in &mut qf {
        *v = fp8_e4m3_to_f32(f32_to_fp8_e4m3(lcg_next(&mut rng) * 16.0));
    }
    let qw: Vec<f32> = (0..num_queries * idx_heads)
        .map(|_| lcg_next(&mut rng) * 0.12)
        .collect();
    let q_positions: Vec<u32> = (0..num_queries)
        .map(|i| (kv_len - num_queries + i) as u32)
        .collect();
    let kv_lens = vec![kv_len as u32];

    let d_pages = DevBuf::from_slice(&rt, &pages);
    let d_bt = DevBuf::from_slice(&rt, &bt);
    let d_kvl = DevBuf::from_slice(&rt, &kv_lens);
    let d_qpos = DevBuf::from_slice(&rt, &q_positions);
    let d_qf = DevBuf::from_slice(&rt, &qf);
    let d_qw = DevBuf::from_slice(&rt, &qw);

    let scores_cap_elems = 16 * 1_048_576usize;
    let d_scores = DevBuf::alloc(&rt, scores_cap_elems * 4);
    let topk_scratch_bytes = KernelLibrary::sdsa_idx_topk_scratch_bytes(top_k as u32);
    let d_topk_scratch = DevBuf::alloc(&rt, topk_scratch_bytes);
    let d_sel_idx = DevBuf::alloc(&rt, num_queries * top_k * 4);
    let d_sel_cnt = DevBuf::alloc(&rt, num_queries * 4);

    let k_slice = 65_536usize;
    let d_k_panels = DevBuf::alloc(&rt, (k_slice / SDSA_KEY_PANEL_KEYS) * SDSA_KEY_PANEL_BYTES);
    let d_q_panels = DevBuf::alloc(&rt, num_queries * SDSA_QUERY_PANEL_ROW_BYTES);
    let d_run_cand = DevBuf::alloc(&rt, num_queries * top_k * 8);
    let d_run_min = DevBuf::alloc(&rt, num_queries * 4);
    let d_run_cnt = DevBuf::alloc(&rt, num_queries * 4);

    let run_legacy = |nq: usize| -> f64 {
        let max_q = (scores_cap_elems / kv_len).max(1);
        rt.blocking_sync_compute().unwrap();
        let t0 = std::time::Instant::now();
        let mut q_off = 0usize;
        while q_off < nq {
            let sq = (nq - q_off).min(max_q);
            lib.sdsa_idx_scores(
                rt.compute_stream,
                SdsaIdxScoresParams {
                    qf: d_qf.ptr + (q_off * idx_heads * idx_dim * 4) as u64,
                    qw: d_qw.ptr + (q_off * idx_heads * 4) as u64,
                    kv_pages: d_pages.ptr,
                    block_tables: d_bt.ptr,
                    kv_lens: d_kvl.ptr,
                    q_positions: d_qpos.ptr + (q_off * 4) as u64,
                    seq_ids: 0,
                    scores_out: d_scores.ptr,
                    num_queries: sq as u32,
                    max_kv_len: kv_len as u32,
                    scores_stride: kv_len as u32,
                    idx_heads: idx_heads as u32,
                    idx_dim: idx_dim as u32,
                    page_bytes: page_bytes as u32,
                    tokens_per_page: tokens_per_page as u32,
                    idx_offset_in_page: 0,
                    block_table_stride: n_pages as u32,
                    causal: true,
                    enable_pdl: true,
                },
            )
            .unwrap();
            lib.sdsa_idx_topk(
                rt.compute_stream,
                SdsaIdxTopkParams {
                    scores: d_scores.ptr,
                    kv_lens: d_kvl.ptr,
                    q_positions: d_qpos.ptr + (q_off * 4) as u64,
                    seq_ids: 0,
                    out_indices: d_sel_idx.ptr + (q_off * top_k * 4) as u64,
                    out_counts: d_sel_cnt.ptr + (q_off * 4) as u64,
                    num_queries: sq as u32,
                    scores_stride: kv_len as u32,
                    top_k: top_k as u32,
                    causal: true,
                    enable_pdl: true,
                    scratch: d_topk_scratch.ptr,
                    scratch_bytes: topk_scratch_bytes,
                },
            )
            .unwrap();
            q_off += sq;
        }
        rt.blocking_sync_compute().unwrap();
        t0.elapsed().as_secs_f64() * 1000.0
    };

    let run_kslice = |nq: usize, ks: usize, qs: usize| -> f64 {
        rt.blocking_sync_compute().unwrap();
        let t0 = std::time::Instant::now();
        lib.sdsa_idx_query_panels(
            rt.compute_stream,
            SdsaIdxQueryPanelsParams {
                qf: d_qf.ptr,
                q_panels_out: d_q_panels.ptr,
                num_queries: nq as u32,
                enable_pdl: true,
            },
        )
        .unwrap();
        let mut k_end = kv_len;
        while k_end > 0 {
            let k_start = k_end.saturating_sub(ks);
            let k_count = k_end - k_start;
            let scores_stride = k_count.next_multiple_of(4);
            let is_first = k_end == kv_len;
            let is_last = k_start == 0;
            lib.sdsa_idx_key_panels_slice(
                rt.compute_stream,
                SdsaIdxKeyPanelsSliceParams {
                    kv_pages: d_pages.ptr,
                    block_tables: d_bt.ptr,
                    kv_lens: d_kvl.ptr,
                    panels_out: d_k_panels.ptr,
                    seq_id: 0,
                    k_start: k_start as u32,
                    k_count: k_count as u32,
                    page_bytes: page_bytes as u32,
                    tokens_per_page: tokens_per_page as u32,
                    idx_offset_in_page: 0,
                    block_table_stride: n_pages as u32,
                    enable_pdl: true,
                },
            )
            .unwrap();
            let mut q_off = 0usize;
            while q_off < nq {
                let sq = (nq - q_off).min(qs);
                lib.sdsa_idx_panel_scores(
                    rt.compute_stream,
                    SdsaIdxPanelScoresParams {
                        q_panels: d_q_panels.ptr + (q_off * SDSA_QUERY_PANEL_ROW_BYTES) as u64,
                        qw: d_qw.ptr + (q_off * idx_heads * 4) as u64,
                        kv_lens: d_kvl.ptr,
                        q_positions: d_qpos.ptr + (q_off * 4) as u64,
                        seq_ids: 0,
                        k_panels: d_k_panels.ptr,
                        scores_out: d_scores.ptr,
                        sub_q: sq as u32,
                        k_start: k_start as u32,
                        k_count: k_count as u32,
                        scores_stride: scores_stride as u32,
                        top_k: top_k as u32,
                        causal: true,
                        stream_stores: false,
                        enable_pdl: true,
                    },
                )
                .unwrap();
                lib.sdsa_idx_topk_running_sampled(
                    rt.compute_stream,
                    SdsaIdxTopkRunningSampledParams {
                        scores: d_scores.ptr,
                        kv_lens: d_kvl.ptr,
                        q_positions: d_qpos.ptr + (q_off * 4) as u64,
                        seq_ids: 0,
                        running_cand: d_run_cand.ptr + (q_off * top_k * 8) as u64,
                        running_min: d_run_min.ptr + (q_off * 4) as u64,
                        running_cnt: d_run_cnt.ptr + (q_off * 4) as u64,
                        out_indices: d_sel_idx.ptr + (q_off * top_k * 4) as u64,
                        out_counts: d_sel_cnt.ptr + (q_off * 4) as u64,
                        sub_q: sq as u32,
                        k_start: k_start as u32,
                        k_count: k_count as u32,
                        scores_stride: scores_stride as u32,
                        top_k: top_k as u32,
                        causal: true,
                        is_first_slice: is_first,
                        is_last_slice: is_last,
                        reverse_slices: true,
                        enable_pdl: true,
                    },
                )
                .unwrap();
                q_off += sq;
            }
            k_end = k_start;
        }
        rt.blocking_sync_compute().unwrap();
        t0.elapsed().as_secs_f64() * 1000.0
    };

    let _ = run_kslice(256, 65_536, 128);
    let legacy_8k = run_legacy(num_queries);
    let new_8k_64k_128 = run_kslice(num_queries, 65_536, 128);
    let new_8k_64k_160 = run_kslice(num_queries, 65_536, 160);
    let new_8k_32k_128 = run_kslice(num_queries, 32_768, 128);
    let legacy_365 = run_legacy(365);
    let new_365 = run_kslice(365, 32_768, 128);
    eprintln!(
        "967K bench (1 layer / x8 layers): legacy 8K = {:.1} ms ({:.2} s), kslice(64K,128) = {:.1} ms ({:.2} s, {:.2}x), kslice(64K,160) = {:.1} ms ({:.2} s, {:.2}x), kslice(32K,128) = {:.1} ms ({:.2} s, {:.2}x)",
        legacy_8k,
        legacy_8k * 8.0 / 1000.0,
        new_8k_64k_128,
        new_8k_64k_128 * 8.0 / 1000.0,
        legacy_8k / new_8k_64k_128,
        new_8k_64k_160,
        new_8k_64k_160 * 8.0 / 1000.0,
        legacy_8k / new_8k_64k_160,
        new_8k_32k_128,
        new_8k_32k_128 * 8.0 / 1000.0,
        legacy_8k / new_8k_32k_128,
    );
    eprintln!(
        "967K bench 365 tok (1 layer / x8 layers): legacy = {:.1} ms ({:.2} s), kslice(32K,128) = {:.1} ms ({:.2} s, {:.2}x)",
        legacy_365,
        legacy_365 * 8.0 / 1000.0,
        new_365,
        new_365 * 8.0 / 1000.0,
        legacy_365 / new_365,
    );
}

fn cpu_splitmix64_f64(seed: u64, step: u64) -> f64 {
    let mut z = seed
        .wrapping_add(step.wrapping_mul(0x9e37_79b9_7f4a_7c15))
        .wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

fn cpu_ref_sample_next_token_checked(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    top_k: usize,
    min_p: f32,
    seed: u64,
    step: u64,
) -> Option<(u32, f32)> {
    if logits.is_empty() || logits.iter().any(|v| v.is_nan()) {
        return None;
    }
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    if !best_val.is_finite() {
        return None;
    }
    if temperature <= 0.0 {
        let cut = best_val - 20.0;
        let mut raw_sum = 0.0f32;
        for &v in logits {
            if v > cut {
                raw_sum += (v - best_val).exp();
            }
        }
        let p_max = if raw_sum > 0.0 { 1.0 / raw_sum } else { 1.0 };
        return Some((best_idx as u32, p_max));
    }
    let inv_t = 1.0f64 / (temperature as f64).max(1e-6);
    let scaled_max = (best_val as f64) * inv_t;
    let mp = min_p.clamp(0.0, 1.0) as f64;
    let tp = top_p.clamp(0.0, 1.0) as f64;
    let min_p_cut = if mp > 0.0 {
        mp.ln() - 1e-9
    } else {
        f64::NEG_INFINITY
    };
    let fast_cut = if mp > 0.0 {
        min_p_cut.max(-30.0)
    } else {
        -14.0
    };
    let raw_cut_pmax = best_val - 20.5;
    let raw_cut_prob = (best_val as f64 - 31.0 / inv_t) as f32;
    let raw_cut_any = raw_cut_pmax.min(raw_cut_prob);

    let mut probs: Vec<(u32, f64)> = Vec::new();
    let mut raw_sum = 0.0f32;
    let mut prob_sum = 0.0f64;
    let mut fast_sum = 0.0f64;
    for (i, &v) in logits.iter().enumerate() {
        if v > raw_cut_any && v.is_finite() {
            let d_raw = v - best_val;
            if d_raw > -20.0 {
                raw_sum += d_raw.exp();
            }
            let d_t = (v as f64) * inv_t - scaled_max;
            if d_t > -30.0 {
                let p = d_t.exp();
                prob_sum += p;
                if d_t >= fast_cut {
                    probs.push((i as u32, p));
                    fast_sum += p;
                }
            }
        }
    }
    let p_max = if raw_sum > 0.0 { 1.0 / raw_sum } else { 1.0 };
    if prob_sum <= 0.0 {
        return Some((best_idx as u32, p_max));
    }
    let u_unit = cpu_splitmix64_f64(seed, step);
    let top_k_satisfied = top_k == 0 || probs.len() >= top_k;
    let fast_sufficient = top_k_satisfied
        && if mp > 0.0 {
            fast_cut <= min_p_cut && !probs.is_empty()
        } else if tp < 1.0 {
            fast_sum >= (tp + 1e-12) * prob_sum
        } else {
            fast_sum >= (u_unit + 1e-12) * prob_sum
        };
    if !fast_sufficient {
        probs.clear();
        prob_sum = 0.0;
        for (i, &v) in logits.iter().enumerate() {
            if v.is_finite() {
                let p = ((v as f64) * inv_t - scaled_max).exp();
                if p > 0.0 {
                    probs.push((i as u32, p));
                    prob_sum += p;
                }
            }
        }
        if probs.is_empty() || prob_sum <= 0.0 {
            return Some((best_idx as u32, p_max));
        }
    }
    let inv_sum = 1.0 / prob_sum;
    for (_, p) in probs.iter_mut() {
        *p *= inv_sum;
    }
    probs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    if top_k > 0 && probs.len() > top_k {
        probs.truncate(top_k);
    }
    let top_prob = probs[0].1;
    if mp > 0.0 {
        let thresh = top_prob * mp;
        let keep = probs
            .iter()
            .position(|&(_, p)| p < thresh)
            .unwrap_or(probs.len())
            .max(1);
        probs.truncate(keep);
    }
    if tp < 1.0 {
        let mut cum = 0.0f64;
        let mut keep = probs.len();
        for (idx, &(_, p)) in probs.iter().enumerate() {
            cum += p;
            if cum >= tp {
                keep = idx + 1;
                break;
            }
        }
        probs.truncate(keep.max(1));
    }
    let kept_sum = if top_k == 0 && mp <= 0.0 && tp >= 1.0 && fast_sufficient {
        1.0
    } else {
        probs.iter().map(|&(_, p)| p).sum()
    };
    let u = u_unit * kept_sum;
    let mut acc = 0.0f64;
    for &(tok, p) in probs.iter() {
        acc += p;
        if acc >= u {
            return Some((tok, p_max));
        }
    }
    Some((
        probs.last().map(|&(t, _)| t).unwrap_or(best_idx as u32),
        p_max,
    ))
}

#[test]
fn parity_sm120_mx_head_proxy_pack_subset_and_screen_subset() {
    let rt = CudaRuntime::new(0).expect("live GPU required");
    if !rt.info.is_sm120() {
        return;
    }
    let lib = KernelLibrary::load(&rt, None).unwrap();
    let mut rng = 0xa1b2_c3d4_e5f6_7788u64;

    for &k in &[512usize, 384usize] {
        let full_vocab = 49_152usize;
        let base_len = 32_768usize;
        let dyn_cap = 512usize;
        let sub_rows = base_len + dyn_cap;
        let nc = k / 128;
        let mut w = vec![0u8; full_vocab * nc * 132];
        let mut w_f32 = vec![0.0f32; full_vocab * k];
        for r in 0..full_vocab {
            for ch in 0..nc {
                let base = (r * nc + ch) * 132;
                for s in 0..4 {
                    w[base + s] = 124 + (((r + ch * 3 + s) % 5) as u8);
                }
                for i in 0..128 {
                    w[base + 4 + i] = f32_to_fp8_e4m3(lcg_next(&mut rng) * 2.4);
                }
            }
            let row = dequant_mxfp8_row(&w[r * nc * 132..(r + 1) * nc * 132], k);
            w_f32[r * k..(r + 1) * k].copy_from_slice(&row);
        }

        let tie_lo = 120usize;
        let tie_hi = 41_000usize;
        w.copy_within(
            tie_lo * nc * 132..(tie_lo + 1) * nc * 132,
            tie_hi * nc * 132,
        );
        w_f32.copy_within(tie_lo * k..(tie_lo + 1) * k, tie_hi * k);

        let mut vocab_ids = vec![u32::MAX; sub_rows];
        let mut used = vec![false; full_vocab];
        vocab_ids[10] = tie_hi as u32;
        vocab_ids[900] = tie_lo as u32;
        used[tie_hi] = true;
        used[tie_lo] = true;
        let mut cur_orig = 7usize;
        for vid in vocab_ids.iter_mut().take(base_len) {
            if *vid != u32::MAX {
                continue;
            }
            while used[cur_orig] {
                cur_orig = (cur_orig + 37) % full_vocab;
            }
            *vid = cur_orig as u32;
            used[cur_orig] = true;
            cur_orig = (cur_orig + 37) % full_vocab;
        }
        let mut unmapped = Vec::new();
        for (orig, &is_used) in used.iter().enumerate() {
            if !is_used {
                unmapped.push(orig as u32);
            }
        }
        assert!(unmapped.len() > 1024);
        for d in 0..128 {
            vocab_ids[base_len + d * 2] = unmapped[d];
        }

        let d_w = DevBuf::from_slice(&rt, &w);
        let d_vids = DevBuf::from_slice(&rt, &vocab_ids);
        let proxy_bytes = mx_head_proxy_bytes(sub_rows as u32, k as u32);
        let d_proxy = DevBuf::alloc(&rt, proxy_bytes);
        rt.memset_async(d_proxy.ptr, 0, proxy_bytes, rt.compute_stream)
            .unwrap();

        lib.mx_head_proxy_pack_subset(
            rt.compute_stream,
            MxHeadProxyPackSubsetParams {
                head_mxfp8: d_w.ptr,
                vocab_ids: d_vids.ptr,
                proxy_buf: d_proxy.ptr,
                row_offset: 0,
                row_count: sub_rows as u32,
                total_rows: sub_rows as u32,
                full_vocab: full_vocab as u32,
                k: k as u32,
                enable_pdl: false,
            },
        )
        .unwrap();

        let sc_bytes = KernelLibrary::mx_screen_top1_scratch_bytes(4, k as u32);
        let d_sc = DevBuf::alloc(&rt, sc_bytes);
        let d_x = DevBuf::alloc(&rt, 4 * k * 4);
        let d_toks = DevBuf::alloc(&rt, 4 * 4);
        let d_vals = DevBuf::alloc(&rt, 4 * 4);
        let d_probs = DevBuf::alloc(&rt, 4 * 4);

        let eval_subset_ref = |vids: &[u32], xq: &[f32]| -> (u32, f32, f32) {
            let mut best_val = f32::NEG_INFINITY;
            let mut best_id = u32::MAX;
            let mut vals = Vec::with_capacity(vids.len());
            for &orig in vids {
                if (orig as usize) < full_vocab {
                    let rw = &w_f32[(orig as usize) * k..(orig as usize + 1) * k];
                    let mut dot = 0.0f64;
                    for i in 0..k {
                        dot += (rw[i] as f64) * (xq[i] as f64);
                    }
                    let d = dot as f32;
                    vals.push(d);
                    if d > best_val || (d == best_val && orig < best_id) {
                        best_val = d;
                        best_id = orig;
                    }
                }
            }
            let sum_exp: f64 = vals.iter().map(|&v| ((v - best_val) as f64).exp()).sum();
            (best_id, best_val, (1.0 / sum_exp) as f32)
        };

        {
            let mut x_tie = vec![0.0f32; k];
            for i in 0..k {
                x_tie[i] = 0.25 * w_f32[tie_lo * k + i];
            }
            let (ref_id, ref_val, ref_prob) = eval_subset_ref(&vocab_ids, &x_tie);
            assert_eq!(ref_id, tie_lo as u32);
            rt.copy_htod_sync(d_x.ptr, &x_tie).unwrap();
            lib.mx_screen_top1_subset(
                rt.compute_stream,
                MxScreenTop1SubsetParams {
                    w_mxfp8: d_w.ptr,
                    proxy_buf: d_proxy.ptr,
                    vocab_ids: d_vids.ptr,
                    x: d_x.ptr,
                    scratch: d_sc.ptr,
                    scratch_bytes: sc_bytes,
                    out_token_ids: d_toks.ptr,
                    out_values: d_vals.ptr,
                    out_probs: d_probs.ptr,
                    m: 1,
                    vocab: sub_rows as u32,
                    full_vocab: full_vocab as u32,
                    k: k as u32,
                    enable_pdl: false,
                },
            )
            .unwrap();
            assert_eq!(d_toks.to_vec::<u32>(1)[0], tie_lo as u32);
            assert!((d_vals.to_vec::<f32>(1)[0] - ref_val).abs() < 1e-2);
            assert!((d_probs.to_vec::<f32>(1)[0] - ref_prob).abs() < 0.08);
        }

        let mut hits_m4 = 0usize;
        for batch_q in 0..8usize {
            let mut xm = vec![0.0f32; 4 * k];
            let mut refs = [(0u32, 0.0f32, 0.0f32); 4];
            for c in 0..4 {
                let active_orig = if c == 3 {
                    unmapped[(batch_q * 7 + 3) % 128]
                } else {
                    vocab_ids[(batch_q * 997 + c * 4099 + 3) % base_len]
                };
                let forbidden_orig = unmapped[500 + batch_q * 4 + c];
                for i in 0..k {
                    xm[c * k + i] = lcg_next(&mut rng) * 0.35
                        + 0.18 * w_f32[(active_orig as usize) * k + i]
                        + 0.30 * w_f32[(forbidden_orig as usize) * k + i];
                }
                refs[c] = eval_subset_ref(&vocab_ids, &xm[c * k..(c + 1) * k]);
            }
            rt.copy_htod_sync(d_x.ptr, &xm).unwrap();
            lib.mx_screen_top1_subset(
                rt.compute_stream,
                MxScreenTop1SubsetParams {
                    w_mxfp8: d_w.ptr,
                    proxy_buf: d_proxy.ptr,
                    vocab_ids: d_vids.ptr,
                    x: d_x.ptr,
                    scratch: d_sc.ptr,
                    scratch_bytes: sc_bytes,
                    out_token_ids: d_toks.ptr,
                    out_values: d_vals.ptr,
                    out_probs: d_probs.ptr,
                    m: 4,
                    vocab: sub_rows as u32,
                    full_vocab: full_vocab as u32,
                    k: k as u32,
                    enable_pdl: true,
                },
            )
            .unwrap();
            let got_ids = d_toks.to_vec::<u32>(4);
            let got_vals = d_vals.to_vec::<f32>(4);
            let got_probs = d_probs.to_vec::<f32>(4);
            for c in 0..4 {
                assert!(used[got_ids[c] as usize] || unmapped[..128].contains(&got_ids[c]));
                assert!(got_probs[c].is_finite() && got_probs[c] > 0.0 && got_probs[c] <= 1.0);
                if got_ids[c] == refs[c].0 {
                    hits_m4 += 1;
                    assert!(
                        (got_vals[c] - refs[c].1).abs() / refs[c].1.abs().max(1.0) < 1e-4,
                        "val mismatch got={} ref={}",
                        got_vals[c],
                        refs[c].1
                    );
                    assert!(
                        (got_probs[c] - refs[c].2).abs() < 0.08,
                        "prob mismatch got={} ref={}",
                        got_probs[c],
                        refs[c].2
                    );
                }
            }
        }
        assert!(hits_m4 >= 31, "subset M=4 hit rate {hits_m4}/32 too low");

        let masked_dyn_orig = vocab_ids[base_len + 4];
        vocab_ids[base_len + 4] = u32::MAX;
        rt.copy_htod_sync(d_vids.ptr, &vocab_ids).unwrap();
        {
            let mut x_masked = vec![0.0f32; k];
            for i in 0..k {
                x_masked[i] = 0.30 * w_f32[(masked_dyn_orig as usize) * k + i];
            }
            rt.copy_htod_sync(d_x.ptr, &x_masked).unwrap();
            lib.mx_screen_top1_subset(
                rt.compute_stream,
                MxScreenTop1SubsetParams {
                    w_mxfp8: d_w.ptr,
                    proxy_buf: d_proxy.ptr,
                    vocab_ids: d_vids.ptr,
                    x: d_x.ptr,
                    scratch: d_sc.ptr,
                    scratch_bytes: sc_bytes,
                    out_token_ids: d_toks.ptr,
                    out_values: d_vals.ptr,
                    out_probs: d_probs.ptr,
                    m: 1,
                    vocab: sub_rows as u32,
                    full_vocab: full_vocab as u32,
                    k: k as u32,
                    enable_pdl: false,
                },
            )
            .unwrap();
            assert_ne!(d_toks.to_vec::<u32>(1)[0], masked_dyn_orig);
        }

        for d in 0..dyn_cap {
            vocab_ids[base_len + d] = if d % 3 == 0 {
                unmapped[200 + d]
            } else {
                u32::MAX
            };
        }
        let fresh_dyn_orig = unmapped[200 + 243];
        vocab_ids[base_len + 243] = fresh_dyn_orig;
        rt.copy_htod_sync(d_vids.ptr, &vocab_ids).unwrap();

        lib.mx_head_proxy_pack_subset(
            rt.compute_stream,
            MxHeadProxyPackSubsetParams {
                head_mxfp8: d_w.ptr,
                vocab_ids: d_vids.ptr,
                proxy_buf: d_proxy.ptr,
                row_offset: base_len as u32,
                row_count: dyn_cap as u32,
                total_rows: sub_rows as u32,
                full_vocab: full_vocab as u32,
                k: k as u32,
                enable_pdl: false,
            },
        )
        .unwrap();

        let d_proxy_ref = DevBuf::alloc(&rt, proxy_bytes);
        rt.memset_async(d_proxy_ref.ptr, 0, proxy_bytes, rt.compute_stream)
            .unwrap();
        lib.mx_head_proxy_pack_subset(
            rt.compute_stream,
            MxHeadProxyPackSubsetParams {
                head_mxfp8: d_w.ptr,
                vocab_ids: d_vids.ptr,
                proxy_buf: d_proxy_ref.ptr,
                row_offset: 0,
                row_count: sub_rows as u32,
                total_rows: sub_rows as u32,
                full_vocab: full_vocab as u32,
                k: k as u32,
                enable_pdl: false,
            },
        )
        .unwrap();
        assert_eq!(
            d_proxy.to_vec::<u8>(proxy_bytes),
            d_proxy_ref.to_vec::<u8>(proxy_bytes),
            "incremental dynamic-ring repack mismatch for k={k}"
        );

        let mut x_dyn = vec![0.0f32; k];
        for i in 0..k {
            x_dyn[i] = lcg_next(&mut rng) * 0.25 + 0.24 * w_f32[(fresh_dyn_orig as usize) * k + i];
        }
        let (ref_id, ref_val, ref_prob) = eval_subset_ref(&vocab_ids, &x_dyn);
        assert_eq!(ref_id, fresh_dyn_orig);
        rt.copy_htod_sync(d_x.ptr, &x_dyn).unwrap();
        lib.mx_screen_top1_subset(
            rt.compute_stream,
            MxScreenTop1SubsetParams {
                w_mxfp8: d_w.ptr,
                proxy_buf: d_proxy.ptr,
                vocab_ids: d_vids.ptr,
                x: d_x.ptr,
                scratch: d_sc.ptr,
                scratch_bytes: sc_bytes,
                out_token_ids: d_toks.ptr,
                out_values: d_vals.ptr,
                out_probs: d_probs.ptr,
                m: 1,
                vocab: sub_rows as u32,
                full_vocab: full_vocab as u32,
                k: k as u32,
                enable_pdl: true,
            },
        )
        .unwrap();
        assert_eq!(d_toks.to_vec::<u32>(1)[0], fresh_dyn_orig);
        assert!((d_vals.to_vec::<f32>(1)[0] - ref_val).abs() / ref_val.abs().max(1.0) < 1e-4);
        assert!((d_probs.to_vec::<f32>(1)[0] - ref_prob).abs() < 0.08);
    }
}

#[test]
fn parity_sm120_mx_sample_logits_top64_f32() {
    let rt = CudaRuntime::new(0).expect("live GPU required");
    if !rt.info.is_sm120() {
        return;
    }
    let lib = KernelLibrary::load(&rt, None).unwrap();
    let mut rng = 0x55aa_9911_33cc_77eeu64;

    let vocab = 33_283usize;
    let m = 4usize;
    let ld_y = 33_284usize;
    let mut y_host = vec![f32::NEG_INFINITY; m * ld_y];
    for c in 0..m {
        let base = c * ld_y;
        for i in 0..vocab {
            y_host[base + i] = lcg_next(&mut rng) * 7.0 - 14.0;
        }
        for p in 0..48 {
            let idx = (c * 701 + p * 613 + 11) % vocab;
            y_host[base + idx] = 10.0 + (48 - p) as f32 * 0.16 + lcg_next(&mut rng) * 0.05;
        }
        y_host[base + 100 + c] = f32::NEG_INFINITY;
    }
    y_host[2 * ld_y + 777] = 21.5;
    y_host[2 * ld_y + 1999] = 21.5;

    let d_y = DevBuf::from_slice(&rt, &y_host);
    let d_toks = DevBuf::alloc(&rt, 8 * 4);
    let d_pmax = DevBuf::alloc(&rt, 8 * 4);

    let configs: &[(f32, f32, u32, f32)] = &[
        (0.0, 1.0, 0, 0.0),
        (0.6, 0.95, 40, 0.05),
        (0.8, 0.9, 0, 0.0),
        (0.7, 1.0, 32, 0.0),
        (0.5, 1.0, 0, 0.0),
    ];

    for &(temp, top_p, top_k, min_p) in configs {
        for step_round in 0..16u64 {
            let seed = 0x1234_5678_9abc_def0u64 ^ step_round.wrapping_mul(0x9e37_79b9);
            let base_step = step_round * 7 + 3;
            lib.mx_sample_logits_top64_f32(
                rt.compute_stream,
                MxSampleLogitsTop64Params {
                    y: d_y.ptr,
                    vhead_vs_ptr: 0,
                    out_token_ids: d_toks.ptr,
                    out_pmax: d_pmax.ptr,
                    vocab: vocab as u32,
                    m: m as u32,
                    ld_y: ld_y as u64,
                    temperature: temp,
                    top_p,
                    top_k,
                    min_p,
                    seed,
                    base_step,
                    enable_pdl: (step_round & 1) != 0,
                },
            )
            .unwrap();
            let got_ids = d_toks.to_vec::<u32>(m);
            let got_pm = d_pmax.to_vec::<f32>(m);
            for c in 0..m {
                let slice = &y_host[c * ld_y..c * ld_y + vocab];
                let (exp_id, exp_pm) = cpu_ref_sample_next_token_checked(
                    slice,
                    temp,
                    top_p,
                    top_k as usize,
                    min_p,
                    seed,
                    base_step + c as u64,
                )
                .unwrap();
                assert_eq!(
                    got_ids[c], exp_id,
                    "cfg=({temp},{top_p},{top_k},{min_p}) round={step_round} col={c}: got={} exp={exp_id}",
                    got_ids[c]
                );
                assert!(
                    (got_pm[c] - exp_pm).abs() < 1e-5,
                    "pmax cfg=({temp},{top_p},{top_k},{min_p}) round={step_round} col={c}: got={} exp={exp_pm}",
                    got_pm[c]
                );
            }
        }
    }

    {
        let mut y_unaligned = vec![0.0f32; 3 * vocab];
        for c in 0..3 {
            y_unaligned[c * vocab..c * vocab + vocab]
                .copy_from_slice(&y_host[c * ld_y..c * ld_y + vocab]);
        }
        let d_yu = DevBuf::from_slice(&rt, &y_unaligned);
        lib.mx_sample_logits_top64_f32(
            rt.compute_stream,
            MxSampleLogitsTop64Params {
                y: d_yu.ptr,
                vhead_vs_ptr: 0,
                out_token_ids: d_toks.ptr,
                out_pmax: d_pmax.ptr,
                vocab: vocab as u32,
                m: 3,
                ld_y: 0,
                temperature: 0.6,
                top_p: 0.95,
                top_k: 40,
                min_p: 0.05,
                seed: 999,
                base_step: 42,
                enable_pdl: false,
            },
        )
        .unwrap();
        let got_ids = d_toks.to_vec::<u32>(3);
        let got_pm = d_pmax.to_vec::<f32>(3);
        for c in 0..3 {
            let (exp_id, exp_pm) = cpu_ref_sample_next_token_checked(
                &y_unaligned[c * vocab..(c + 1) * vocab],
                0.6,
                0.95,
                40,
                0.05,
                999,
                42 + c as u64,
            )
            .unwrap();
            assert_eq!(got_ids[c], exp_id);
            assert!((got_pm[c] - exp_pm).abs() < 1e-5);
        }
    }

    {
        let mut y_special = vec![0.0f32; 4 * ld_y];
        for slot in y_special.iter_mut().take(vocab) {
            *slot = 5.0 + lcg_next(&mut rng) * 0.2;
        }
        y_special[ld_y..ld_y + vocab].copy_from_slice(&y_host[..vocab]);
        y_special[ld_y + 1234] = f32::NAN;
        for i in 0..vocab {
            y_special[2 * ld_y + i] = f32::NAN;
            y_special[3 * ld_y + i] = f32::NEG_INFINITY;
        }
        let d_ys = DevBuf::from_slice(&rt, &y_special);
        lib.mx_sample_logits_top64_f32(
            rt.compute_stream,
            MxSampleLogitsTop64Params {
                y: d_ys.ptr,
                vhead_vs_ptr: 0,
                out_token_ids: d_toks.ptr,
                out_pmax: d_pmax.ptr,
                vocab: vocab as u32,
                m: 4,
                ld_y: ld_y as u64,
                temperature: 0.8,
                top_p: 0.9,
                top_k: 0,
                min_p: 0.0,
                seed: 77,
                base_step: 1,
                enable_pdl: false,
            },
        )
        .unwrap();
        let got_ids = d_toks.to_vec::<u32>(4);
        let got_pm = d_pmax.to_vec::<f32>(4);
        assert_eq!(got_ids[0], u32::MAX, "expected total_cand > 1024 fallback");
        assert!(got_pm[0].is_finite() && got_pm[0] > 0.0);
        assert_eq!(got_ids[1], u32::MAX, "expected single-NaN fallback");
        assert_eq!(got_pm[1], 0.0);
        assert_eq!(got_ids[2], u32::MAX, "expected all-NaN fallback");
        assert_eq!(got_pm[2], 0.0);
        assert_eq!(got_ids[3], u32::MAX, "expected all-neg-inf fallback");
        assert_eq!(got_pm[3], 0.0);
    }

    {
        let vh_vocab = 8192usize;
        let k = 512usize;
        let nc = k / 128;
        let mut w = vec![0u8; vh_vocab * nc * 132];
        let mut w_f32 = vec![0.0f32; vh_vocab * k];
        for r in 0..vh_vocab {
            for ch in 0..nc {
                let base = (r * nc + ch) * 132;
                for s in 0..4 {
                    w[base + s] = 125;
                }
                for i in 0..128 {
                    w[base + 4 + i] = f32_to_fp8_e4m3(lcg_next(&mut rng) * 2.2);
                }
            }
            let row = dequant_mxfp8_row(&w[r * nc * 132..(r + 1) * nc * 132], k);
            w_f32[r * k..(r + 1) * k].copy_from_slice(&row);
        }
        let d_w = DevBuf::from_slice(&rt, &w);
        let proxy_bytes = mx_head_proxy_bytes(vh_vocab as u32, k as u32);
        let d_proxy = DevBuf::alloc(&rt, proxy_bytes);
        lib.mx_head_proxy_pack(
            rt.compute_stream,
            MxHeadProxyPackParams {
                head_mxfp8: d_w.ptr,
                proxy_buf: d_proxy.ptr,
                vocab: vh_vocab as u32,
                k: k as u32,
                enable_pdl: false,
            },
        )
        .unwrap();

        let mut x2 = vec![0.0f32; 2 * k];
        for c in 0..2 {
            let t0 = 100 + c * 777;
            let t1 = 200 + c * 777;
            for i in 0..k {
                x2[c * k + i] =
                    lcg_next(&mut rng) * 0.2 + 0.22 * w_f32[t0 * k + i] + 0.19 * w_f32[t1 * k + i];
            }
        }
        let d_x2 = DevBuf::from_slice(&rt, &x2);
        let vh_scratch_bytes = KernelLibrary::mx_vhead_scratch_bytes(2, k as u32);
        let vs_off = KernelLibrary::mx_vhead_vs_offset(2, k as u32);
        let d_vh_sc = DevBuf::alloc(&rt, vh_scratch_bytes);
        let d_vy = DevBuf::alloc(&rt, 2 * vh_vocab * 4);
        lib.mx_vhead(
            rt.compute_stream,
            MxVheadParams {
                w_mxfp8: d_w.ptr,
                proxy_buf: d_proxy.ptr,
                x: d_x2.ptr,
                y: d_vy.ptr,
                ld_y: vh_vocab as u64,
                scratch: d_vh_sc.ptr,
                scratch_bytes: vh_scratch_bytes,
                out_token_ids: 0,
                m: 2,
                vocab: vh_vocab as u32,
                k: k as u32,
                enable_pdl: false,
            },
        )
        .unwrap();

        let vs_ptr = d_vh_sc.ptr + vs_off as u64;
        lib.mx_sample_logits_top64_f32(
            rt.compute_stream,
            MxSampleLogitsTop64Params {
                y: d_vy.ptr,
                vhead_vs_ptr: vs_ptr,
                out_token_ids: d_toks.ptr,
                out_pmax: d_pmax.ptr,
                vocab: vh_vocab as u32,
                m: 2,
                ld_y: vh_vocab as u64,
                temperature: 0.6,
                top_p: 0.95,
                top_k: 40,
                min_p: 0.05,
                seed: 555,
                base_step: 10,
                enable_pdl: true,
            },
        )
        .unwrap();
        let got_vh_ids = d_toks.to_vec::<u32>(2);
        let got_vh_y = d_vy.to_vec::<f32>(2 * vh_vocab);
        for c in 0..2 {
            assert_ne!(got_vh_ids[c], u32::MAX);
            let (exp_id, _) = cpu_ref_sample_next_token_checked(
                &got_vh_y[c * vh_vocab..(c + 1) * vh_vocab],
                0.6,
                0.95,
                40,
                0.05,
                555,
                10 + c as u64,
            )
            .unwrap();
            assert_eq!(got_vh_ids[c], exp_id);
        }

        let high_thr = [9999.0f32, -9999.0f32];
        rt.copy_htod_sync(vs_ptr + (8 * 1024 * 4) as u64, &high_thr)
            .unwrap();
        let zero_um = [0u32];
        let um_byte_off = (8 * 1024 + 8 + 8 + 8 + 16 + 8 + 8 + 8 + 8 + 8 + 1 + 8) * 4;
        rt.copy_htod_sync(vs_ptr + um_byte_off as u64, &zero_um)
            .unwrap();
        lib.mx_sample_logits_top64_f32(
            rt.compute_stream,
            MxSampleLogitsTop64Params {
                y: d_vy.ptr,
                vhead_vs_ptr: vs_ptr,
                out_token_ids: d_toks.ptr,
                out_pmax: d_pmax.ptr,
                vocab: vh_vocab as u32,
                m: 2,
                ld_y: vh_vocab as u64,
                temperature: 0.6,
                top_p: 0.95,
                top_k: 40,
                min_p: 0.05,
                seed: 555,
                base_step: 10,
                enable_pdl: false,
            },
        )
        .unwrap();
        let fb_ids = d_toks.to_vec::<u32>(2);
        assert_eq!(fb_ids[0], u32::MAX, "col 0 must fallback on high vh_thr");
        assert_ne!(fb_ids[1], u32::MAX, "col 1 must succeed on low vh_thr");
    }
}

#[test]
fn parity_latent_combine_bf16_epilogue_bit_exact() {
    let rt = CudaRuntime::new(0).expect("live GPU required");
    let lib = KernelLibrary::load(&rt, None).unwrap();
    let mut rng = 0x3141_5926_5358_9793u64;

    for &cnt in &[1usize, 3, 4, 7, 255, 256, 259, 1024, 1027, 4101] {
        let src: Vec<f32> = (0..cnt + 8).map(|_| lcg_next(&mut rng) * 3.5).collect();
        let d_src = DevBuf::from_slice(&rt, &src);
        let d_dst_aligned = DevBuf::alloc(&rt, (cnt + 8) * 2);
        lib.f32_to_bf16_vec(
            rt.compute_stream,
            d_src.ptr,
            d_dst_aligned.ptr,
            cnt as u64,
            false,
        )
        .unwrap();
        let got_aligned: Vec<u16> = d_dst_aligned.to_vec(cnt);
        for i in 0..cnt {
            let exp = caldera_cpu::f32_to_bf16(src[i]);
            assert_eq!(
                got_aligned[i], exp,
                "aligned f32_to_bf16_vec mismatch at i={i} cnt={cnt}"
            );
        }

        let d_dst_unaligned = DevBuf::from_slice(&rt, &vec![0xdeadu16; cnt + 8]);
        lib.f32_to_bf16_vec(
            rt.compute_stream,
            d_src.ptr + 4,
            d_dst_unaligned.ptr + 2,
            cnt as u64,
            false,
        )
        .unwrap();
        let got_unaligned_all: Vec<u16> = d_dst_unaligned.to_vec(cnt + 2);
        assert_eq!(got_unaligned_all[0], 0xdeadu16);
        assert_eq!(got_unaligned_all[cnt + 1], 0xdeadu16);
        for i in 0..cnt {
            let exp = caldera_cpu::f32_to_bf16(src[i + 1]);
            assert_eq!(
                got_unaligned_all[i + 1],
                exp,
                "unaligned f32_to_bf16_vec mismatch at i={i} cnt={cnt}"
            );
        }
    }

    for &(rows, num_items, cols, with_norm, with_weights) in &[
        (37usize, 1usize, 1024usize, true, false),
        (19, 4, 2688, true, true),
        (13, 2, 260, false, true),
        (7, 1, 262, true, false),
    ] {
        let inputs: Vec<f32> = (0..rows * num_items * cols)
            .map(|_| lcg_next(&mut rng) * 2.0)
            .collect();
        let weights: Vec<f32> = (0..rows * num_items)
            .map(|_| 0.5 + 0.5 * lcg_next(&mut rng))
            .collect();
        let norm_w: Vec<f32> = (0..cols).map(|_| 0.8 + 0.3 * lcg_next(&mut rng)).collect();

        let d_in = DevBuf::from_slice(&rt, &inputs);
        let d_w = DevBuf::from_slice(&rt, &weights);
        let d_nw = DevBuf::from_slice(&rt, &norm_w);
        let d_f32_ref = DevBuf::alloc(&rt, rows * cols * 4);
        let d_bf16_ref = DevBuf::alloc(&rt, rows * cols * 2);
        let d_bf16_only = DevBuf::alloc(&rt, rows * cols * 2);
        let d_f32_dual = DevBuf::alloc(&rt, rows * cols * 4);
        let d_bf16_dual = DevBuf::alloc(&rt, rows * cols * 2);

        let w_ptr = if with_weights { d_w.ptr } else { 0 };
        let nw_ptr = if with_norm { d_nw.ptr } else { 0 };

        lib.latent_combine(
            rt.compute_stream,
            LatentCombineParams {
                inputs: d_in.ptr,
                weights: w_ptr,
                norm_weight: nw_ptr,
                out: d_f32_ref.ptr,
                out_bf16: 0,
                rows: rows as u32,
                num_items: num_items as u32,
                cols: cols as u32,
                eps: 1e-5,
                enable_pdl: false,
            },
        )
        .unwrap();
        lib.f32_to_bf16_vec(
            rt.compute_stream,
            d_f32_ref.ptr,
            d_bf16_ref.ptr,
            (rows * cols) as u64,
            false,
        )
        .unwrap();

        lib.latent_combine(
            rt.compute_stream,
            LatentCombineParams {
                inputs: d_in.ptr,
                weights: w_ptr,
                norm_weight: nw_ptr,
                out: 0,
                out_bf16: d_bf16_only.ptr,
                rows: rows as u32,
                num_items: num_items as u32,
                cols: cols as u32,
                eps: 1e-5,
                enable_pdl: true,
            },
        )
        .unwrap();

        lib.latent_combine(
            rt.compute_stream,
            LatentCombineParams {
                inputs: d_in.ptr,
                weights: w_ptr,
                norm_weight: nw_ptr,
                out: d_f32_dual.ptr,
                out_bf16: d_bf16_dual.ptr,
                rows: rows as u32,
                num_items: num_items as u32,
                cols: cols as u32,
                eps: 1e-5,
                enable_pdl: false,
            },
        )
        .unwrap();

        let ref_f32_bits: Vec<u32> = d_f32_ref.to_vec(rows * cols);
        let dual_f32_bits: Vec<u32> = d_f32_dual.to_vec(rows * cols);
        let ref_bf16: Vec<u16> = d_bf16_ref.to_vec(rows * cols);
        let only_bf16: Vec<u16> = d_bf16_only.to_vec(rows * cols);
        let dual_bf16: Vec<u16> = d_bf16_dual.to_vec(rows * cols);

        assert_eq!(ref_f32_bits, dual_f32_bits);
        assert_eq!(ref_bf16, only_bf16);
        assert_eq!(ref_bf16, dual_bf16);
    }
}

#[test]
fn parity_wide_residual_step_prefill_fused_bit_exact() {
    let rt = CudaRuntime::new(0).expect("live GPU required");
    let lib = KernelLibrary::load(&rt, None).unwrap();
    let mut rng = 0x2718_2818_2845_9045u64;

    for &(rows, hidden, abl_rank) in &[(35usize, 2688usize, 0usize), (33, 3072, 4), (17, 2688, 12)]
    {
        let max_forget = 0.1f32;
        let eps = 1e-5f32;
        let streams: Vec<f32> = (0..rows * 3 * hidden).map(|_| lcg_next(&mut rng)).collect();
        let update: Vec<f32> = (0..rows * hidden).map(|_| lcg_next(&mut rng)).collect();
        let update2: Vec<f32> = (0..rows * hidden).map(|_| lcg_next(&mut rng)).collect();
        let write_logits: Vec<f32> = (0..3).map(|_| lcg_next(&mut rng)).collect();
        let retain_logits: Vec<f32> = (0..3).map(|_| lcg_next(&mut rng)).collect();
        let read1_logits: Vec<f32> = (0..3).map(|_| lcg_next(&mut rng)).collect();
        let read2_logits: Vec<f32> = (0..3).map(|_| lcg_next(&mut rng)).collect();
        let norm1: Vec<f32> = (0..hidden)
            .map(|_| 0.8 + 0.2 * lcg_next(&mut rng))
            .collect();
        let norm2: Vec<f32> = (0..hidden)
            .map(|_| 0.8 + 0.2 * lcg_next(&mut rng))
            .collect();

        let num_layers = 4usize;
        let active_layer = 2usize;
        let max_rank = abl_rank.max(4);
        let d_abl_opt = if abl_rank > 0 {
            let layer_stride = 4 + (2 * max_rank * max_rank + hidden * max_rank) * 4;
            let mut blob = vec![0u8; 16 + num_layers * layer_stride];
            blob[0..4].copy_from_slice(&(hidden as u32).to_le_bytes());
            blob[4..8].copy_from_slice(&(num_layers as u32).to_le_bytes());
            blob[8..12].copy_from_slice(&(max_rank as u32).to_le_bytes());
            blob[12..16].copy_from_slice(&0.75f32.to_le_bytes());
            let off = 16 + active_layer * layer_stride;
            blob[off..off + 4].copy_from_slice(&(abl_rank as u32).to_le_bytes());
            let mut f_off = off + 4;
            for _ in 0..(2 * max_rank * max_rank) {
                let v = lcg_next(&mut rng) * 0.2;
                blob[f_off..f_off + 4].copy_from_slice(&v.to_le_bytes());
                f_off += 4;
            }
            for _ in 0..(hidden * max_rank) {
                let v = lcg_next(&mut rng) * 0.05;
                blob[f_off..f_off + 4].copy_from_slice(&v.to_le_bytes());
                f_off += 4;
            }
            Some(DevBuf::from_slice(&rt, &blob))
        } else {
            None
        };
        let abl_ptr = d_abl_opt.as_ref().map_or(0, |b| b.ptr);

        let d_streams_ref = DevBuf::from_slice(&rt, &streams);
        let d_u1 = DevBuf::from_slice(&rt, &update);
        let d_u2 = DevBuf::from_slice(&rt, &update2);
        let d_wl = DevBuf::from_slice(&rt, &write_logits);
        let d_rl = DevBuf::from_slice(&rt, &retain_logits);
        let d_r1 = DevBuf::from_slice(&rt, &read1_logits);
        let d_n1 = DevBuf::from_slice(&rt, &norm1);
        let d_o1_ref = DevBuf::alloc(&rt, rows * hidden * 4);
        let d_r2 = DevBuf::from_slice(&rt, &read2_logits);
        let d_n2 = DevBuf::from_slice(&rt, &norm2);
        let d_o2_ref = DevBuf::alloc(&rt, rows * hidden * 4);

        if abl_ptr != 0 {
            lib.wide_residual_step_abl4(
                rt.compute_stream,
                WideResidualStepAbl4Params {
                    streams: d_streams_ref.ptr,
                    update: d_u1.ptr,
                    update2: d_u2.ptr,
                    write_logits: d_wl.ptr,
                    retain_logits: d_rl.ptr,
                    read1_logits: d_r1.ptr,
                    norm1: d_n1.ptr,
                    out1: d_o1_ref.ptr,
                    read2_logits: d_r2.ptr,
                    norm2: d_n2.ptr,
                    out2: d_o2_ref.ptr,
                    abl_slot: abl_ptr,
                    abl_layer: active_layer as u32,
                    abl_site: 1,
                    abl_scale_override: 1.0,
                    rows: rows as u32,
                    hidden_size: hidden as u32,
                    max_forget,
                    eps,
                    enable_pdl: false,
                },
            )
            .unwrap();
        } else {
            lib.wide_residual_step(
                rt.compute_stream,
                WideResidualStepParams {
                    streams: d_streams_ref.ptr,
                    update: d_u1.ptr,
                    update2: d_u2.ptr,
                    write_logits: d_wl.ptr,
                    retain_logits: d_rl.ptr,
                    read1_logits: d_r1.ptr,
                    norm1: d_n1.ptr,
                    out1: d_o1_ref.ptr,
                    read2_logits: d_r2.ptr,
                    norm2: d_n2.ptr,
                    out2: d_o2_ref.ptr,
                    rows: rows as u32,
                    hidden_size: hidden as u32,
                    max_forget,
                    eps,
                    enable_pdl: false,
                },
            )
            .unwrap();
        }

        let d_o1_bf16_ref = DevBuf::alloc(&rt, rows * hidden * 2);
        let d_o2_bf16_ref = DevBuf::alloc(&rt, rows * hidden * 2);
        lib.f32_to_bf16_vec(
            rt.compute_stream,
            d_o1_ref.ptr,
            d_o1_bf16_ref.ptr,
            (rows * hidden) as u64,
            false,
        )
        .unwrap();
        lib.f32_to_bf16_vec(
            rt.compute_stream,
            d_o2_ref.ptr,
            d_o2_bf16_ref.ptr,
            (rows * hidden) as u64,
            false,
        )
        .unwrap();

        let has_mx = rt.caps().mxfp_block_tc;
        let planes_bytes = mxfp8_planes_bytes(rows as u32, hidden as u32);
        let sc_off = mxfp8_planes_scale_offset(rows as u32, hidden as u32);
        let sc_len = rows * (hidden / 32);
        let d_planes_ref = DevBuf::from_slice(&rt, &vec![0xa5u8; planes_bytes]);
        if has_mx {
            lib.mxfp8_quantize_planes(
                rt.compute_stream,
                MxFp8QuantizePlanesParams {
                    x: d_o1_ref.ptr,
                    row_ids: 0,
                    x_dtype: DType::F32,
                    out_codes: d_planes_ref.ptr,
                    out_scales: d_planes_ref.ptr + sc_off as u64,
                    rows: rows as u32,
                    cols: hidden as u32,
                    enable_pdl: false,
                },
            )
            .unwrap();
        }

        for &elide_f32 in &[true, false] {
            let d_streams_fused = DevBuf::from_slice(&rt, &streams);
            let d_o1_fused = DevBuf::alloc(&rt, rows * hidden * 4);
            let d_o2_fused = DevBuf::alloc(&rt, rows * hidden * 4);
            let d_o1_bf16_fused = DevBuf::alloc(&rt, rows * hidden * 2);
            let d_o2_bf16_fused = DevBuf::alloc(&rt, rows * hidden * 2);
            let d_planes_fused = DevBuf::from_slice(&rt, &vec![0xa5u8; planes_bytes]);

            lib.wide_residual_step_prefill_fused(
                rt.compute_stream,
                WideResidualStepPrefillFusedParams {
                    streams: d_streams_fused.ptr,
                    update: d_u1.ptr,
                    update2: d_u2.ptr,
                    write_logits: d_wl.ptr,
                    retain_logits: d_rl.ptr,
                    read1_logits: d_r1.ptr,
                    norm1: d_n1.ptr,
                    out1: if elide_f32 { 0 } else { d_o1_fused.ptr },
                    out1_bf16: d_o1_bf16_fused.ptr,
                    out1_codes: if has_mx { d_planes_fused.ptr } else { 0 },
                    out1_scales: if has_mx {
                        d_planes_fused.ptr + sc_off as u64
                    } else {
                        0
                    },
                    read2_logits: d_r2.ptr,
                    norm2: d_n2.ptr,
                    out2: if elide_f32 { 0 } else { d_o2_fused.ptr },
                    out2_bf16: d_o2_bf16_fused.ptr,
                    abl_slot: abl_ptr,
                    abl_layer: active_layer as u32,
                    abl_site: 1,
                    abl_scale_override: 1.0,
                    rows: rows as u32,
                    hidden_size: hidden as u32,
                    max_forget,
                    eps,
                    enable_pdl: true,
                },
            )
            .unwrap();

            let ref_st_bits: Vec<u32> = d_streams_ref.to_vec(rows * 3 * hidden);
            let got_st_bits: Vec<u32> = d_streams_fused.to_vec(rows * 3 * hidden);
            assert_eq!(ref_st_bits, got_st_bits);

            if !elide_f32 {
                let ref_o1_bits: Vec<u32> = d_o1_ref.to_vec(rows * hidden);
                let got_o1_bits: Vec<u32> = d_o1_fused.to_vec(rows * hidden);
                assert_eq!(ref_o1_bits, got_o1_bits);

                let ref_o2_bits: Vec<u32> = d_o2_ref.to_vec(rows * hidden);
                let got_o2_bits: Vec<u32> = d_o2_fused.to_vec(rows * hidden);
                assert_eq!(ref_o2_bits, got_o2_bits);
            }

            let ref_o1_bf16: Vec<u16> = d_o1_bf16_ref.to_vec(rows * hidden);
            let got_o1_bf16: Vec<u16> = d_o1_bf16_fused.to_vec(rows * hidden);
            assert_eq!(ref_o1_bf16, got_o1_bf16);

            let ref_o2_bf16: Vec<u16> = d_o2_bf16_ref.to_vec(rows * hidden);
            let got_o2_bf16: Vec<u16> = d_o2_bf16_fused.to_vec(rows * hidden);
            assert_eq!(ref_o2_bf16, got_o2_bf16);

            if has_mx {
                let ref_planes: Vec<u8> = d_planes_ref.to_vec(planes_bytes);
                let got_planes: Vec<u8> = d_planes_fused.to_vec(planes_bytes);
                assert_eq!(&ref_planes[..rows * hidden], &got_planes[..rows * hidden]);
                assert_eq!(
                    &ref_planes[sc_off..sc_off + sc_len],
                    &got_planes[sc_off..sc_off + sc_len]
                );
            }
        }
    }
}
