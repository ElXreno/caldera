use caldera_cuda::{
    ArgmaxParams, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL, CapturedGraph, CuDevicePtr, CudaRuntime,
    DecodeGemvFp8Params, DecodeGemvMxfp4QuantParams, DecodeGemvParams, EagerDebugTap,
    EmbedLookupParams, GemmBackend, GemmExOp, GemmOp, KernelLibrary, KvAppendParams,
    NvrtcGemmBackend, PagedAttentionParams, RmsNormParams, RopeParams, SegmentedCudaGraph,
    SoftmaxParams, SwigluParams, TapRequest,
};
use caldera_hal::DType;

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

fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    let mant = bits & 0x007f_ffff;
    if exp > 15 {
        return sign | 0x7c00;
    }
    if exp < -24 {
        return sign;
    }
    if exp < -14 {
        let m = (mant | 0x0080_0000) >> (-14 - exp + 13);
        return sign | (m as u16);
    }
    let h_exp = ((exp + 15) as u16) << 10;
    let h_mant = (mant >> 13) as u16;
    let rem = mant & 0x1fff;
    let mut out = sign | h_exp | h_mant;
    if rem > 0x1000 || (rem == 0x1000 && (out & 1) != 0) {
        out = out.wrapping_add(1);
    }
    out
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

const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

fn e8m0_to_f32(e: u8) -> f32 {
    if e == 0 {
        f32::from_bits(0x0040_0000)
    } else if e == 255 {
        f32::NAN
    } else {
        f32::from_bits((e as u32) << 23)
    }
}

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

fn dequant_mxfp4_row(blocks: &[u8]) -> Vec<f32> {
    let n_blocks = blocks.len() / 17;
    let mut out = vec![0.0f32; n_blocks * 32];
    for b in 0..n_blocks {
        let base = b * 17;
        let scale = e8m0_to_f32(blocks[base]);
        for i in 0..16 {
            let byte = blocks[base + 1 + i];
            out[b * 32 + i] = E2M1_LUT[(byte & 0x0f) as usize] * scale;
            out[b * 32 + i + 16] = E2M1_LUT[(byte >> 4) as usize] * scale;
        }
    }
    out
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

#[test]
fn nvrtc_disk_cubin_cache_hit_and_miss() {
    let rt = CudaRuntime::new(0).expect("live GPU required");
    let cache_dir =
        std::env::temp_dir().join(format!("caldera-cuda-cache-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&cache_dir);

    let lib1 = KernelLibrary::load(&rt, Some(&cache_dir)).unwrap();
    assert!(!lib1.general_cache_hit);
    assert!(lib1.general_is_cubin);
    if rt.info.is_sm120() {
        assert!(!lib1.mma_cache_hit);
        assert!(lib1.mma_is_cubin);
    }

    let lib2 = KernelLibrary::load(&rt, Some(&cache_dir)).unwrap();
    assert!(lib2.general_cache_hit);
    if rt.info.is_sm120() {
        assert!(lib2.mma_cache_hit);
    }
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn parity_rmsnorm_and_abl4_f32_and_bf16() {
    let rt = CudaRuntime::new(0).expect("live GPU required");
    let lib = KernelLibrary::load(&rt, None).unwrap();
    let mut rng = 0x1234_5678_9abc_def0u64;

    for hidden_size in [1536usize, 9216usize] {
        let rows = 4usize;
        let rank = 3usize;
        let eps = 1e-5f32;

        let x: Vec<f32> = (0..rows * hidden_size)
            .map(|_| lcg_next(&mut rng))
            .collect();
        let res_in: Vec<f32> = (0..rows * hidden_size)
            .map(|_| lcg_next(&mut rng))
            .collect();
        let weight: Vec<f32> = (0..hidden_size)
            .map(|_| 0.5 + 0.5 * lcg_next(&mut rng))
            .collect();

        let mut u = vec![0.0f32; rank * hidden_size];
        for k in 0..rank {
            for i in 0..hidden_size {
                u[k * hidden_size + i] = lcg_next(&mut rng);
            }
            for prev in 0..k {
                let mut dot = 0.0f64;
                for i in 0..hidden_size {
                    dot += (u[k * hidden_size + i] as f64) * (u[prev * hidden_size + i] as f64);
                }
                for i in 0..hidden_size {
                    u[k * hidden_size + i] -= (dot as f32) * u[prev * hidden_size + i];
                }
            }
            let norm: f64 = u[k * hidden_size..(k + 1) * hidden_size]
                .iter()
                .map(|&v| (v as f64) * (v as f64))
                .sum::<f64>()
                .sqrt();
            for i in 0..hidden_size {
                u[k * hidden_size + i] /= norm as f32;
            }
        }
        let scales = vec![1.0f32, 0.75, 0.5];

        let mut ref_res = vec![0.0f32; rows * hidden_size];
        let mut ref_out = vec![0.0f32; rows * hidden_size];
        for r in 0..rows {
            let mut h: Vec<f64> = (0..hidden_size)
                .map(|i| x[r * hidden_size + i] as f64 + res_in[r * hidden_size + i] as f64)
                .collect();
            let mut coeffs = vec![0.0f64; rank];
            for k in 0..rank {
                let dot: f64 = (0..hidden_size)
                    .map(|i| h[i] * (u[k * hidden_size + i] as f64))
                    .sum();
                coeffs[k] = dot * (scales[k] as f64);
            }
            let mut sq = 0.0f64;
            for i in 0..hidden_size {
                for k in 0..rank {
                    h[i] -= coeffs[k] * (u[k * hidden_size + i] as f64);
                }
                ref_res[r * hidden_size + i] = h[i] as f32;
                sq += h[i] * h[i];
            }
            let inv_rms = 1.0 / (sq / (hidden_size as f64) + eps as f64).sqrt();
            for i in 0..hidden_size {
                ref_out[r * hidden_size + i] = (h[i] * inv_rms * (weight[i] as f64)) as f32;
            }
        }

        let d_x = DevBuf::from_slice(&rt, &x);
        let d_w = DevBuf::from_slice(&rt, &weight);
        let d_res = DevBuf::from_slice(&rt, &res_in);
        let d_out = DevBuf::alloc(&rt, rows * hidden_size * 4);
        let d_u = DevBuf::from_slice(&rt, &u);
        let d_sc = DevBuf::from_slice(&rt, &scales);

        lib.rmsnorm(
            rt.compute_stream,
            RmsNormParams {
                x: d_x.ptr,
                weight: d_w.ptr,
                out: d_out.ptr,
                residual_in: d_res.ptr,
                residual_out: d_res.ptr,
                abl_u: d_u.ptr,
                abl_scales: d_sc.ptr,
                rows: rows as u32,
                hidden_size: hidden_size as u32,
                abl_rank: rank as u32,
                eps,
                dtype: DType::F32,
                enable_pdl: false,
            },
        )
        .unwrap();

        let gpu_out: Vec<f32> = d_out.to_vec(rows * hidden_size);
        let gpu_res: Vec<f32> = d_res.to_vec(rows * hidden_size);
        let (cos_o, err_o) = cos_sim_and_max_err(&ref_out, &gpu_out);
        let (cos_r, err_r) = cos_sim_and_max_err(&ref_res, &gpu_res);
        println!(
            "rmsnorm+abl4 f32 (D={hidden_size}): out cos={cos_o:.7} max_err={err_o:.2e}, res cos={cos_r:.7} max_err={err_r:.2e}"
        );
        assert!(cos_o >= 0.999999 && err_o < 1e-4);
        assert!(cos_r >= 0.999999 && err_r < 1e-4);

        let d_out_plain = DevBuf::alloc(&rt, rows * hidden_size * 4);
        lib.rmsnorm(
            rt.compute_stream,
            RmsNormParams {
                x: d_x.ptr,
                weight: d_w.ptr,
                out: d_out_plain.ptr,
                residual_in: 0,
                residual_out: 0,
                abl_u: 0,
                abl_scales: 0,
                rows: rows as u32,
                hidden_size: hidden_size as u32,
                abl_rank: 0,
                eps,
                dtype: DType::F32,
                enable_pdl: false,
            },
        )
        .unwrap();
        let mut ref_plain = vec![0.0f32; rows * hidden_size];
        for r in 0..rows {
            let sq: f64 = (0..hidden_size)
                .map(|i| {
                    let v = x[r * hidden_size + i] as f64;
                    v * v
                })
                .sum();
            let inv = 1.0 / (sq / (hidden_size as f64) + eps as f64).sqrt();
            for i in 0..hidden_size {
                ref_plain[r * hidden_size + i] =
                    ((x[r * hidden_size + i] as f64) * inv * (weight[i] as f64)) as f32;
            }
        }
        let gpu_plain: Vec<f32> = d_out_plain.to_vec(rows * hidden_size);
        let (cp, ep) = cos_sim_and_max_err(&ref_plain, &gpu_plain);
        assert!(cp >= 0.999999 && ep < 1e-4);

        let x_bf16: Vec<u16> = x.iter().map(|&v| f32_to_bf16(v)).collect();
        let res_bf16: Vec<u16> = res_in.iter().map(|&v| f32_to_bf16(v)).collect();
        let w_bf16: Vec<u16> = weight.iter().map(|&v| f32_to_bf16(v)).collect();
        let d_xb = DevBuf::from_slice(&rt, &x_bf16);
        let d_rb = DevBuf::from_slice(&rt, &res_bf16);
        let d_wb = DevBuf::from_slice(&rt, &w_bf16);
        let d_ob = DevBuf::alloc(&rt, rows * hidden_size * 2);

        lib.rmsnorm(
            rt.compute_stream,
            RmsNormParams {
                x: d_xb.ptr,
                weight: d_wb.ptr,
                out: d_ob.ptr,
                residual_in: d_rb.ptr,
                residual_out: d_rb.ptr,
                abl_u: d_u.ptr,
                abl_scales: d_sc.ptr,
                rows: rows as u32,
                hidden_size: hidden_size as u32,
                abl_rank: rank as u32,
                eps,
                dtype: DType::Bf16,
                enable_pdl: false,
            },
        )
        .unwrap();

        let gpu_ob: Vec<f32> = d_ob
            .to_vec::<u16>(rows * hidden_size)
            .into_iter()
            .map(bf16_to_f32)
            .collect();
        let (cos_b, err_b) = cos_sim_and_max_err(&ref_out, &gpu_ob);
        println!("rmsnorm+abl4 bf16 (D={hidden_size}): cos={cos_b:.7} max_err={err_b:.2e}");
        assert!(cos_b >= 0.9999 && err_b < 3e-2);
    }
}

#[test]
fn parity_rope_neox_and_interleaved() {
    let rt = CudaRuntime::new(0).expect("live GPU required");
    let lib = KernelLibrary::load(&rt, None).unwrap();
    let mut rng = 0x2222_3333_4444_5555u64;

    let num_tokens = 4usize;
    let num_q_heads = 8usize;
    let num_kv_heads = 2usize;
    let head_dim = 128usize;
    let rotary_dim = 96usize;

    for (interleaved, use_pos_arr, theta, pos_offset) in [
        (false, false, 500_000.0f32, 137i32),
        (true, true, 1_000_000.0f32, 0i32),
    ] {
        let q_orig: Vec<f32> = (0..num_tokens * num_q_heads * head_dim)
            .map(|_| lcg_next(&mut rng))
            .collect();
        let k_orig: Vec<f32> = (0..num_tokens * num_kv_heads * head_dim)
            .map(|_| lcg_next(&mut rng))
            .collect();
        let positions = vec![0i32, 19, 4097, 65535];

        let mut q_ref = q_orig.clone();
        let mut k_ref = k_orig.clone();
        let apply_cpu = |buf: &mut [f32], heads: usize| {
            let half = rotary_dim / 2;
            for (tok, &pos_val) in positions.iter().enumerate().take(num_tokens) {
                let pos = if use_pos_arr {
                    pos_val
                } else {
                    pos_offset + tok as i32
                };
                for h in 0..heads {
                    let base = (tok * heads + h) * head_dim;
                    for i in 0..half {
                        let freq = (theta as f64).powf(-2.0 * (i as f64) / (rotary_dim as f64));
                        let angle = (pos as f64) * freq;
                        let c = angle.cos() as f32;
                        let s = angle.sin() as f32;
                        let (i0, i1) = if interleaved {
                            (base + 2 * i, base + 2 * i + 1)
                        } else {
                            (base + i, base + i + half)
                        };
                        let x0 = buf[i0];
                        let x1 = buf[i1];
                        buf[i0] = x0 * c - x1 * s;
                        buf[i1] = x0 * s + x1 * c;
                    }
                }
            }
        };
        apply_cpu(&mut q_ref, num_q_heads);
        apply_cpu(&mut k_ref, num_kv_heads);

        let d_q = DevBuf::from_slice(&rt, &q_orig);
        let d_k = DevBuf::from_slice(&rt, &k_orig);
        let d_pos = DevBuf::from_slice(&rt, &positions);

        lib.rope_inplace(
            rt.compute_stream,
            RopeParams {
                q: d_q.ptr,
                k: d_k.ptr,
                positions: if use_pos_arr { d_pos.ptr } else { 0 },
                num_tokens: num_tokens as u32,
                num_q_heads: num_q_heads as u32,
                num_kv_heads: num_kv_heads as u32,
                head_dim: head_dim as u32,
                rotary_dim: rotary_dim as u32,
                pos_offset,
                rope_theta: theta,
                interleaved,
                dtype: DType::F32,
                enable_pdl: false,
            },
        )
        .unwrap();

        let q_gpu: Vec<f32> = d_q.to_vec(q_orig.len());
        let k_gpu: Vec<f32> = d_k.to_vec(k_orig.len());
        let (cq, eq) = cos_sim_and_max_err(&q_ref, &q_gpu);
        let (ck, ek) = cos_sim_and_max_err(&k_ref, &k_gpu);
        println!(
            "rope f32 (interleaved={interleaved}): Q cos={cq:.7} err={eq:.2e}, K cos={ck:.7} err={ek:.2e}"
        );
        assert!(cq >= 0.999999 && eq < 1e-5);
        assert!(ck >= 0.999999 && ek < 1e-5);

        let q_bf16: Vec<u16> = q_orig.iter().map(|&v| f32_to_bf16(v)).collect();
        let k_bf16: Vec<u16> = k_orig.iter().map(|&v| f32_to_bf16(v)).collect();
        let d_qb = DevBuf::from_slice(&rt, &q_bf16);
        let d_kb = DevBuf::from_slice(&rt, &k_bf16);
        lib.rope_inplace(
            rt.compute_stream,
            RopeParams {
                q: d_qb.ptr,
                k: d_kb.ptr,
                positions: if use_pos_arr { d_pos.ptr } else { 0 },
                num_tokens: num_tokens as u32,
                num_q_heads: num_q_heads as u32,
                num_kv_heads: num_kv_heads as u32,
                head_dim: head_dim as u32,
                rotary_dim: rotary_dim as u32,
                pos_offset,
                rope_theta: theta,
                interleaved,
                dtype: DType::Bf16,
                enable_pdl: false,
            },
        )
        .unwrap();
        let q_bgpu: Vec<f32> = d_qb
            .to_vec::<u16>(q_orig.len())
            .into_iter()
            .map(bf16_to_f32)
            .collect();
        let (cqb, eqb) = cos_sim_and_max_err(&q_ref, &q_bgpu);
        println!("rope bf16 (interleaved={interleaved}): Q cos={cqb:.7} err={eqb:.2e}");
        assert!(cqb >= 0.9999 && eqb < 2e-2);
    }
}

#[test]
fn parity_swiglu_f32_and_bf16() {
    let rt = CudaRuntime::new(0).expect("live GPU required");
    let lib = KernelLibrary::load(&rt, None).unwrap();
    let mut rng = 0xaaaa_bbbb_cccc_ddddu64;
    let n = 16_384usize;

    let gate: Vec<f32> = (0..n).map(|_| lcg_next(&mut rng) * 3.0).collect();
    let up: Vec<f32> = (0..n).map(|_| lcg_next(&mut rng) * 2.0).collect();
    let expected: Vec<f32> = gate
        .iter()
        .zip(up.iter())
        .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
        .collect();

    let d_g = DevBuf::from_slice(&rt, &gate);
    let d_u = DevBuf::from_slice(&rt, &up);
    let d_o = DevBuf::alloc(&rt, n * 4);
    lib.swiglu(
        rt.compute_stream,
        SwigluParams {
            gate: d_g.ptr,
            up: d_u.ptr,
            out: d_o.ptr,
            n: n as u32,
            dtype: DType::F32,
            enable_pdl: false,
        },
    )
    .unwrap();
    let gpu: Vec<f32> = d_o.to_vec(n);
    let (cos, err) = cos_sim_and_max_err(&expected, &gpu);
    println!("swiglu f32: cos={cos:.7} err={err:.2e}");
    assert!(cos >= 0.999999 && err < 1e-5);

    let gb: Vec<u16> = gate.iter().map(|&v| f32_to_bf16(v)).collect();
    let ub: Vec<u16> = up.iter().map(|&v| f32_to_bf16(v)).collect();
    let d_gb = DevBuf::from_slice(&rt, &gb);
    let d_ub = DevBuf::from_slice(&rt, &ub);
    let d_ob = DevBuf::alloc(&rt, n * 2);
    lib.swiglu(
        rt.compute_stream,
        SwigluParams {
            gate: d_gb.ptr,
            up: d_ub.ptr,
            out: d_ob.ptr,
            n: n as u32,
            dtype: DType::Bf16,
            enable_pdl: false,
        },
    )
    .unwrap();
    let gpub: Vec<f32> = d_ob.to_vec::<u16>(n).into_iter().map(bf16_to_f32).collect();
    let (cosb, errb) = cos_sim_and_max_err(&expected, &gpub);
    println!("swiglu bf16: cos={cosb:.7} err={errb:.2e}");
    assert!(cosb >= 0.9999 && errb < 5e-2);
}

#[test]
fn parity_nvrtc_gemm_f32_f16_bf16_fp8() {
    let rt = CudaRuntime::new(0).expect("live GPU required");
    let backend = NvrtcGemmBackend::new(&rt, None).unwrap();
    assert!(matches!(backend.name(), "nvrtc-sm120" | "nvrtc-sm89"));
    let mut rng = 0x5555_6666_7777_8888u64;

    let (m, n, k) = (64usize, 128usize, 96usize);
    let a_f32: Vec<f32> = (0..m * k).map(|_| lcg_next(&mut rng) * 0.5).collect();
    let b_f32: Vec<f32> = (0..k * n).map(|_| lcg_next(&mut rng) * 0.5).collect();
    let mut ref_nn = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f64;
            for p in 0..k {
                acc += (a_f32[i * k + p] as f64) * (b_f32[p * n + j] as f64);
            }
            ref_nn[i * n + j] = acc as f32;
        }
    }

    let d_a = DevBuf::from_slice(&rt, &a_f32);
    let d_b = DevBuf::from_slice(&rt, &b_f32);
    let d_c = DevBuf::alloc(&rt, m * n * 4);
    backend
        .matmul(
            rt.compute_stream,
            GemmOp {
                m,
                n,
                k,
                a: d_a.ptr,
                b: d_b.ptr,
                c: d_c.ptr,
                dtype: DType::F32,
            },
        )
        .unwrap();
    let c_gpu: Vec<f32> = d_c.to_vec(m * n);
    let (cos, err) = cos_sim_and_max_err(&ref_nn, &c_gpu);
    println!("nvrtc-sm120 F32 NN: cos={cos:.7} err={err:.2e}");
    assert!(cos >= 0.999999 && err < 1e-4);

    let a_bf16: Vec<u16> = a_f32.iter().map(|&v| f32_to_bf16(v)).collect();
    let b_bf16: Vec<u16> = b_f32.iter().map(|&v| f32_to_bf16(v)).collect();
    let d_ab = DevBuf::from_slice(&rt, &a_bf16);
    let d_bb = DevBuf::from_slice(&rt, &b_bf16);
    let d_cb = DevBuf::alloc(&rt, m * n * 2);
    backend
        .matmul(
            rt.compute_stream,
            GemmOp {
                m,
                n,
                k,
                a: d_ab.ptr,
                b: d_bb.ptr,
                c: d_cb.ptr,
                dtype: DType::Bf16,
            },
        )
        .unwrap();
    let cb_gpu: Vec<f32> = d_cb
        .to_vec::<u16>(m * n)
        .into_iter()
        .map(bf16_to_f32)
        .collect();
    let (cosb, errb) = cos_sim_and_max_err(&ref_nn, &cb_gpu);
    println!("nvrtc-sm120 BF16 NN: cos={cosb:.7} err={errb:.2e}");
    assert!(cosb >= 0.9999 && errb < 3e-2);

    let a_f16: Vec<u16> = a_f32.iter().map(|&v| f32_to_f16(v)).collect();
    let b_f16: Vec<u16> = b_f32.iter().map(|&v| f32_to_f16(v)).collect();
    let d_ah = DevBuf::from_slice(&rt, &a_f16);
    let d_bh = DevBuf::from_slice(&rt, &b_f16);
    let d_ch = DevBuf::alloc(&rt, m * n * 2);
    backend
        .matmul(
            rt.compute_stream,
            GemmOp {
                m,
                n,
                k,
                a: d_ah.ptr,
                b: d_bh.ptr,
                c: d_ch.ptr,
                dtype: DType::F16,
            },
        )
        .unwrap();
    let ch_gpu: Vec<f32> = d_ch
        .to_vec::<u16>(m * n)
        .into_iter()
        .map(f16_to_f32)
        .collect();
    let (cosh, errh) = cos_sim_and_max_err(&ref_nn, &ch_gpu);
    println!("nvrtc-sm120 F16 NN: cos={cosh:.7} err={errh:.2e}");
    assert!(cosh >= 0.9999 && errh < 2e-2);

    let a_fp8: Vec<u8> = a_f32.iter().map(|&v| f32_to_fp8_e4m3(v)).collect();
    let b_nt_f32: Vec<f32> = (0..n * k).map(|_| lcg_next(&mut rng) * 0.5).collect();
    let b_nt_fp8: Vec<u8> = b_nt_f32.iter().map(|&v| f32_to_fp8_e4m3(v)).collect();
    let mut ref_fp8_nt = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f64;
            for p in 0..k {
                acc += (fp8_e4m3_to_f32(a_fp8[i * k + p]) as f64)
                    * (fp8_e4m3_to_f32(b_nt_fp8[j * k + p]) as f64);
            }
            ref_fp8_nt[i * n + j] = acc as f32;
        }
    }

    let d_a8 = DevBuf::from_slice(&rt, &a_fp8);
    let d_b8 = DevBuf::from_slice(&rt, &b_nt_fp8);
    let d_c8_bf16 = DevBuf::alloc(&rt, m * n * 2);
    let d_c8_e4m3 = DevBuf::alloc(&rt, m * n);
    let d_scale_one = DevBuf::from_slice(&rt, &[1.0f32]);

    backend
        .matmul_ex(
            rt.compute_stream,
            GemmExOp {
                m,
                n,
                k,
                a: d_a8.ptr,
                b: d_b8.ptr,
                c: d_c8_bf16.ptr,
                d: d_c8_bf16.ptr,
                a_dtype: DType::Fp8E4m3,
                b_dtype: DType::Fp8E4m3,
                c_dtype: DType::Bf16,
                d_dtype: DType::Bf16,
                trans_a: false,
                trans_b: true,
                alpha: 1.0,
                beta: 0.0,
                a_scale: Some(d_scale_one.ptr),
                b_scale: Some(d_scale_one.ptr),
                d_scale: None,
            },
        )
        .unwrap();
    let c8b_gpu: Vec<f32> = d_c8_bf16
        .to_vec::<u16>(m * n)
        .into_iter()
        .map(bf16_to_f32)
        .collect();
    let (cos8b, err8b) = cos_sim_and_max_err(&ref_fp8_nt, &c8b_gpu);
    println!("nvrtc-sm120 FP8 NT->BF16: cos={cos8b:.7} err={err8b:.2e}");
    assert!(cos8b >= 0.9999 && err8b < 5e-2);

    let b_nn_fp8: Vec<u8> = b_f32.iter().map(|&v| f32_to_fp8_e4m3(v)).collect();
    let mut ref_fp8_nn = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f64;
            for p in 0..k {
                acc += (fp8_e4m3_to_f32(a_fp8[i * k + p]) as f64)
                    * (fp8_e4m3_to_f32(b_nn_fp8[p * n + j]) as f64);
            }
            ref_fp8_nn[i * n + j] = acc as f32;
        }
    }
    let d_b8_nn = DevBuf::from_slice(&rt, &b_nn_fp8);
    backend
        .matmul(
            rt.compute_stream,
            GemmOp {
                m,
                n,
                k,
                a: d_a8.ptr,
                b: d_b8_nn.ptr,
                c: d_c8_e4m3.ptr,
                dtype: DType::Fp8E4m3,
            },
        )
        .unwrap();
    let c8_gpu: Vec<f32> = d_c8_e4m3
        .to_vec::<u8>(m * n)
        .into_iter()
        .map(fp8_e4m3_to_f32)
        .collect();
    let ref_fp8_rounded: Vec<f32> = ref_fp8_nn
        .iter()
        .map(|&v| fp8_e4m3_to_f32(f32_to_fp8_e4m3(v)))
        .collect();
    let (cos8, err8) = cos_sim_and_max_err(&ref_fp8_rounded, &c8_gpu);
    println!("nvrtc-sm120 FP8 NN->FP8: cos={cos8:.7} err={err8:.2e}");
    assert!(cos8 >= 0.9999 && err8 < 2e-1);

    let d_scale_a = DevBuf::from_slice(&rt, &[0.5f32]);
    let d_scale_b = DevBuf::from_slice(&rt, &[2.5f32]);
    let d_c8_f32 = DevBuf::alloc(&rt, m * n * 4);
    backend
        .matmul_ex(
            rt.compute_stream,
            GemmExOp {
                m,
                n,
                k,
                a: d_a8.ptr,
                b: d_b8.ptr,
                c: d_c8_f32.ptr,
                d: d_c8_f32.ptr,
                a_dtype: DType::Fp8E4m3,
                b_dtype: DType::Fp8E4m3,
                c_dtype: DType::F32,
                d_dtype: DType::F32,
                trans_a: false,
                trans_b: true,
                alpha: 1.0,
                beta: 0.0,
                a_scale: Some(d_scale_a.ptr),
                b_scale: Some(d_scale_b.ptr),
                d_scale: None,
            },
        )
        .unwrap();
    let ref_fp8_scaled: Vec<f32> = ref_fp8_nt.iter().map(|&v| v * 1.25).collect();
    let c8f_gpu: Vec<f32> = d_c8_f32.to_vec(m * n);
    let (cos8f, err8f) = cos_sim_and_max_err(&ref_fp8_scaled, &c8f_gpu);
    println!("nvrtc-sm120 FP8 NT->F32 scaled: cos={cos8f:.7} err={err8f:.2e}");
    assert!(cos8f >= 0.999999 && err8f < 1e-3);

    let b_nt_bf16: Vec<u16> = b_nt_f32.iter().map(|&v| f32_to_bf16(v)).collect();
    let d_bnt_b = DevBuf::from_slice(&rt, &b_nt_bf16);
    let d_cnt_b = DevBuf::alloc(&rt, m * n * 2);
    backend
        .matmul_nt(
            rt.compute_stream,
            GemmOp {
                m,
                n,
                k,
                a: d_ab.ptr,
                b: d_bnt_b.ptr,
                c: d_cnt_b.ptr,
                dtype: DType::Bf16,
            },
        )
        .unwrap();
    let mut ref_nt_bf16 = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f64;
            for p in 0..k {
                acc += (bf16_to_f32(a_bf16[i * k + p]) as f64)
                    * (bf16_to_f32(b_nt_bf16[j * k + p]) as f64);
            }
            ref_nt_bf16[i * n + j] = acc as f32;
        }
    }
    let cnt_gpu: Vec<f32> = d_cnt_b
        .to_vec::<u16>(m * n)
        .into_iter()
        .map(bf16_to_f32)
        .collect();
    let (cosnt, errnt) = cos_sim_and_max_err(&ref_nt_bf16, &cnt_gpu);
    println!("nvrtc-sm120 BF16 NT: cos={cosnt:.7} err={errnt:.2e}");
    assert!(cosnt >= 0.9999 && errnt < 2e-2);
}

#[test]
fn parity_decode_gemv_bf16_fp8_q8_0_mxfp4() {
    let rt = CudaRuntime::new(0).expect("live GPU required");
    let lib = KernelLibrary::load(&rt, None).unwrap();
    let mut rng = 0x7777_1111_2222_3333u64;

    for &(n, k) in &[(131usize, 512usize), (47usize, 96usize)] {
        for m in 1..=4usize {
            let x_f32: Vec<f32> = (0..m * k).map(|_| lcg_next(&mut rng)).collect();
            let w_f32: Vec<f32> = (0..n * k).map(|_| lcg_next(&mut rng)).collect();

            let x_bf16: Vec<u16> = x_f32.iter().map(|&v| f32_to_bf16(v)).collect();
            let w_bf16: Vec<u16> = w_f32.iter().map(|&v| f32_to_bf16(v)).collect();
            let mut ref_bf16 = vec![0.0f32; m * n];
            for mi in 0..m {
                for ni in 0..n {
                    let mut acc = 0.0f64;
                    for ki in 0..k {
                        acc += (bf16_to_f32(x_bf16[mi * k + ki]) as f64)
                            * (bf16_to_f32(w_bf16[ni * k + ki]) as f64);
                    }
                    ref_bf16[mi * n + ni] = acc as f32;
                }
            }
            let d_xb = DevBuf::from_slice(&rt, &x_bf16);
            let d_wb = DevBuf::from_slice(&rt, &w_bf16);
            let d_yb = DevBuf::alloc(&rt, m * n * 4);
            lib.decode_gemv(
                rt.compute_stream,
                DecodeGemvParams {
                    x: d_xb.ptr,
                    w: d_wb.ptr,
                    y: d_yb.ptr,
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    weight_dtype: DType::Bf16,
                    out_dtype: DType::F32,
                    enable_pdl: false,
                },
            )
            .unwrap();
            let yb_gpu: Vec<f32> = d_yb.to_vec(m * n);
            let (cb, eb) = cos_sim_and_max_err(&ref_bf16, &yb_gpu);
            println!("decode_gemv BF16->F32 (M={m},N={n},K={k}): cos={cb:.7} err={eb:.2e}");
            assert!(cb >= 0.999999 && eb < 1e-3);

            let d_ybb = DevBuf::alloc(&rt, m * n * 2);
            lib.decode_gemv(
                rt.compute_stream,
                DecodeGemvParams {
                    x: d_xb.ptr,
                    w: d_wb.ptr,
                    y: d_ybb.ptr,
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    weight_dtype: DType::Bf16,
                    out_dtype: DType::Bf16,
                    enable_pdl: false,
                },
            )
            .unwrap();
            let ybb_gpu: Vec<f32> = d_ybb
                .to_vec::<u16>(m * n)
                .into_iter()
                .map(bf16_to_f32)
                .collect();
            let (cbb, _) = cos_sim_and_max_err(&ref_bf16, &ybb_gpu);
            assert!(cbb >= 0.9999);

            let n_blocks = k / 32;
            let mut w_q8 = vec![0u8; n * n_blocks * 34];
            for row in 0..n {
                for b in 0..n_blocks {
                    let slice = &w_f32[row * k + b * 32..row * k + (b + 1) * 32];
                    let amax = slice.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
                    let d = amax / 127.0;
                    let d_h = f32_to_f16(d);
                    let base = (row * n_blocks + b) * 34;
                    w_q8[base] = (d_h & 0xff) as u8;
                    w_q8[base + 1] = (d_h >> 8) as u8;
                    let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
                    for i in 0..32 {
                        let q = (slice[i] * inv_d).round().clamp(-127.0, 127.0) as i8;
                        w_q8[base + 2 + i] = q as u8;
                    }
                }
            }
            let mut ref_q8 = vec![0.0f32; m * n];
            for mi in 0..m {
                for ni in 0..n {
                    let mut acc = 0.0f64;
                    for b in 0..n_blocks {
                        let base = (ni * n_blocks + b) * 34;
                        let d = f16_to_f32(u16::from_le_bytes([w_q8[base], w_q8[base + 1]])) as f64;
                        for i in 0..32 {
                            let q = (w_q8[base + 2 + i] as i8) as f64;
                            acc += (d * q) * (x_f32[mi * k + b * 32 + i] as f64);
                        }
                    }
                    ref_q8[mi * n + ni] = acc as f32;
                }
            }
            let d_xf = DevBuf::from_slice(&rt, &x_f32);
            let d_wq8 = DevBuf::from_slice(&rt, &w_q8);
            let d_yq8 = DevBuf::alloc(&rt, m * n * 4);
            lib.decode_gemv(
                rt.compute_stream,
                DecodeGemvParams {
                    x: d_xf.ptr,
                    w: d_wq8.ptr,
                    y: d_yq8.ptr,
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    weight_dtype: DType::Q8_0,
                    out_dtype: DType::F32,
                    enable_pdl: false,
                },
            )
            .unwrap();
            let yq8_gpu: Vec<f32> = d_yq8.to_vec(m * n);
            let (cq8, eq8) = cos_sim_and_max_err(&ref_q8, &yq8_gpu);
            println!("decode_gemv Q8_0 (M={m}): cos={cq8:.7} err={eq8:.2e}");
            assert!(cq8 >= 0.999999 && eq8 < 1e-3);

            if rt.info.is_sm120() {
                let x_fp8: Vec<u8> = x_f32.iter().map(|&v| f32_to_fp8_e4m3(v)).collect();
                let w_fp8: Vec<u8> = w_f32.iter().map(|&v| f32_to_fp8_e4m3(v)).collect();
                let scale = 0.75f32;
                let mut ref_fp8 = vec![0.0f32; m * n];
                for mi in 0..m {
                    for ni in 0..n {
                        let mut acc = 0.0f64;
                        for ki in 0..k {
                            acc += (fp8_e4m3_to_f32(x_fp8[mi * k + ki]) as f64)
                                * (fp8_e4m3_to_f32(w_fp8[ni * k + ki]) as f64);
                        }
                        ref_fp8[mi * n + ni] = (acc * (scale as f64)) as f32;
                    }
                }
                let d_x8 = DevBuf::from_slice(&rt, &x_fp8);
                let d_w8 = DevBuf::from_slice(&rt, &w_fp8);
                let d_y8 = DevBuf::alloc(&rt, m * n * 4);
                lib.decode_gemv_fp8(
                    rt.compute_stream,
                    DecodeGemvFp8Params {
                        x: d_x8.ptr,
                        w: d_w8.ptr,
                        y: d_y8.ptr,
                        m: m as u32,
                        n: n as u32,
                        k: k as u32,
                        scale,
                        enable_pdl: false,
                    },
                )
                .unwrap();
                let y8_gpu: Vec<f32> = d_y8.to_vec(m * n);
                let (c8, e8) = cos_sim_and_max_err(&ref_fp8, &y8_gpu);
                println!("decode_gemv FP8 QMMA.SF (M={m}): cos={c8:.7} err={e8:.2e}");
                assert!(c8 >= 0.999999 && e8 < 1e-3);

                let mut w_mx = vec![0u8; n * n_blocks * 17];
                for row in 0..n {
                    for b in 0..n_blocks {
                        let base = (row * n_blocks + b) * 17;
                        w_mx[base] = 123 + (((row * 7 + b * 3) % 9) as u8);
                        for i in 0..16 {
                            let lo = ((row * 13 + b * 5 + i * 7) & 0x0f) as u8;
                            let hi = ((row * 11 + b * 17 + i * 3) & 0x0f) as u8;
                            w_mx[base + 1 + i] = lo | (hi << 4);
                        }
                    }
                }

                let mut x_mx = vec![0u8; m * n_blocks * 17];
                for mi in 0..m {
                    for b in 0..n_blocks {
                        let base = (mi * n_blocks + b) * 17;
                        x_mx[base] = 125 + (((mi * 5 + b * 2) % 5) as u8);
                        for i in 0..16 {
                            let lo = ((mi * 9 + b * 11 + i * 5) & 0x0f) as u8;
                            let hi = ((mi * 3 + b * 7 + i * 13) & 0x0f) as u8;
                            x_mx[base + 1 + i] = lo | (hi << 4);
                        }
                    }
                }
                let mut ref_mx_q = vec![0.0f32; m * n];
                for mi in 0..m {
                    let x_deq =
                        dequant_mxfp4_row(&x_mx[mi * n_blocks * 17..(mi + 1) * n_blocks * 17]);
                    for ni in 0..n {
                        let wb = &w_mx[ni * n_blocks * 17..(ni + 1) * n_blocks * 17];
                        ref_mx_q[mi * n + ni] = mxfp4_dot_cpu(wb, &x_deq);
                    }
                }
                let d_xmx = DevBuf::from_slice(&rt, &x_mx);
                let d_wmx = DevBuf::from_slice(&rt, &w_mx);
                let d_ymx = DevBuf::alloc(&rt, m * n * 4);
                lib.decode_gemv_mxfp4_quantized(
                    rt.compute_stream,
                    DecodeGemvMxfp4QuantParams {
                        x: d_xmx.ptr,
                        w: d_wmx.ptr,
                        y: d_ymx.ptr,
                        m: m as u32,
                        n: n as u32,
                        k: k as u32,
                        enable_pdl: false,
                    },
                )
                .unwrap();
                let ymx_q_gpu: Vec<f32> = d_ymx.to_vec(m * n);
                let (cmq, emq) = cos_sim_and_max_err(&ref_mx_q, &ymx_q_gpu);
                println!("decode_gemv MXFP4 quant m16n8k64 (M={m}): cos={cmq:.7} err={emq:.2e}");
                assert!(cmq >= 0.999999 && emq < 1e-2);

                let mut ref_mx_f32 = vec![0.0f32; m * n];
                for mi in 0..m {
                    let xrow = &x_f32[mi * k..(mi + 1) * k];
                    for ni in 0..n {
                        let wb = &w_mx[ni * n_blocks * 17..(ni + 1) * n_blocks * 17];
                        ref_mx_f32[mi * n + ni] = mxfp4_dot_cpu(wb, xrow);
                    }
                }
                lib.decode_gemv(
                    rt.compute_stream,
                    DecodeGemvParams {
                        x: d_xf.ptr,
                        w: d_wmx.ptr,
                        y: d_ymx.ptr,
                        m: m as u32,
                        n: n as u32,
                        k: k as u32,
                        weight_dtype: DType::MxFp4,
                        out_dtype: DType::F32,
                        enable_pdl: false,
                    },
                )
                .unwrap();
                let ymx_f_gpu: Vec<f32> = d_ymx.to_vec(m * n);
                let (cmf, emf) = cos_sim_and_max_err(&ref_mx_f32, &ymx_f_gpu);
                let max_ref = ref_mx_f32.iter().fold(1.0f32, |a, &v| a.max(v.abs()));
                let rel_err = emf / max_ref;
                println!(
                    "decode_gemv MXFP4 F32->m16n8k64 (M={m},N={n},K={k}): cos={cmf:.7} rel_err={rel_err:.2e}"
                );
                assert!(cmf >= 0.99999 && rel_err < 3e-3);
            }
        }
    }
}

#[test]
fn parity_paged_gqa_attention_prefill_and_decode_bf16_and_fp8() {
    let rt = CudaRuntime::new(0).expect("live GPU required");
    let lib = KernelLibrary::load(&rt, None).unwrap();
    let mut rng = 0x9999_8888_7777_6666u64;

    let num_q_heads = 8usize;
    let num_kv_heads = 2usize;
    let gqa = num_q_heads / num_kv_heads;
    let head_dim = 128usize;
    let page_size = 16usize;
    let num_pages = 8usize;
    let block_table: Vec<u32> = vec![5, 2, 7, 0, 4, 1, 6, 3];
    let scale = 1.0f32 / (head_dim as f32).sqrt();

    let total_kv_len = 73usize;
    let k_all: Vec<f32> = (0..total_kv_len * num_kv_heads * head_dim)
        .map(|_| lcg_next(&mut rng) * 1.5)
        .collect();
    let v_all: Vec<f32> = (0..total_kv_len * num_kv_heads * head_dim)
        .map(|_| lcg_next(&mut rng) * 1.5)
        .collect();

    let cpu_attn = |q: &[f32],
                    k_eff: &[f32],
                    v_eff: &[f32],
                    q_len: usize,
                    past_len: usize,
                    causal: bool|
     -> Vec<f32> {
        let mut out = vec![0.0f32; q_len * num_q_heads * head_dim];
        for tq in 0..q_len {
            let kv_end = if causal {
                (past_len + tq + 1).min(total_kv_len)
            } else {
                total_kv_len
            };
            for qh in 0..num_q_heads {
                let kvh = qh / gqa;
                let qv =
                    &q[(tq * num_q_heads + qh) * head_dim..(tq * num_q_heads + qh + 1) * head_dim];
                let mut scores = vec![0.0f64; kv_end];
                let mut max_s = f64::NEG_INFINITY;
                for t in 0..kv_end {
                    let kv = &k_eff[(t * num_kv_heads + kvh) * head_dim
                        ..(t * num_kv_heads + kvh + 1) * head_dim];
                    let mut dot = 0.0f64;
                    for d in 0..head_dim {
                        dot += (qv[d] as f64) * (kv[d] as f64);
                    }
                    let s = dot * (scale as f64);
                    scores[t] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_e = 0.0f64;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum_e += *s;
                }
                for d in 0..head_dim {
                    let mut acc = 0.0f64;
                    for t in 0..kv_end {
                        let vv = v_eff[(t * num_kv_heads + kvh) * head_dim + d] as f64;
                        acc += (scores[t] / sum_e) * vv;
                    }
                    out[(tq * num_q_heads + qh) * head_dim + d] = acc as f32;
                }
            }
        }
        out
    };

    let d_bt = DevBuf::from_slice(&rt, &block_table);
    let d_k_in = DevBuf::from_slice(&rt, &k_all);
    let d_v_in = DevBuf::from_slice(&rt, &v_all);

    let cache_elems = num_pages * num_kv_heads * page_size * head_dim;
    let d_k_bf16 = DevBuf::alloc(&rt, cache_elems * 2);
    let d_v_bf16 = DevBuf::alloc(&rt, cache_elems * 2);
    lib.kv_cache_append(
        rt.compute_stream,
        KvAppendParams {
            k_in: d_k_in.ptr,
            v_in: d_v_in.ptr,
            k_cache: d_k_bf16.ptr,
            v_cache: d_v_bf16.ptr,
            block_table: d_bt.ptr,
            num_tokens: total_kv_len as u32,
            num_kv_heads: num_kv_heads as u32,
            head_dim: head_dim as u32,
            page_size: page_size as u32,
            start_pos: 0,
            in_dtype: DType::F32,
            cache_dtype: DType::Bf16,
            k_scale: 1.0,
            v_scale: 1.0,
        },
    )
    .unwrap();

    let k_bf16_eff: Vec<f32> = k_all.iter().map(|&v| bf16_to_f32(f32_to_bf16(v))).collect();
    let v_bf16_eff: Vec<f32> = v_all.iter().map(|&v| bf16_to_f32(f32_to_bf16(v))).collect();

    for (label, q_len, past_len) in [
        ("prefill_causal", 19usize, 0usize),
        ("chunked_prefill", 7usize, 40usize),
        ("decode", 1usize, 72usize),
    ] {
        let q: Vec<f32> = (0..q_len * num_q_heads * head_dim)
            .map(|_| lcg_next(&mut rng) * 1.2)
            .collect();
        let expected = cpu_attn(&q, &k_bf16_eff, &v_bf16_eff, q_len, past_len, true);
        let d_q = DevBuf::from_slice(&rt, &q);
        let d_o = DevBuf::alloc(&rt, expected.len() * 4);
        lib.paged_gqa_attention(
            rt.compute_stream,
            PagedAttentionParams {
                q: d_q.ptr,
                k_cache: d_k_bf16.ptr,
                v_cache: d_v_bf16.ptr,
                block_table: d_bt.ptr,
                out: d_o.ptr,
                q_len: q_len as u32,
                past_len: past_len as u32,
                total_kv_len: total_kv_len as u32,
                num_q_heads: num_q_heads as u32,
                num_kv_heads: num_kv_heads as u32,
                head_dim: head_dim as u32,
                page_size: page_size as u32,
                scale,
                k_scale: 1.0,
                v_scale: 1.0,
                causal: true,
                sliding_window: 0,
                qo_dtype: DType::F32,
                kv_dtype: DType::Bf16,
                enable_pdl: false,
            },
        )
        .unwrap();
        let gpu: Vec<f32> = d_o.to_vec(expected.len());
        let (cos, err) = cos_sim_and_max_err(&expected, &gpu);
        println!("paged_gqa_attention BF16 KV ({label}): cos={cos:.7} err={err:.2e}");
        assert!(cos >= 0.999999 && err < 1e-4);
    }

    let k_scale = 0.25f32;
    let v_scale = 0.5f32;
    let d_k_fp8 = DevBuf::alloc(&rt, cache_elems);
    let d_v_fp8 = DevBuf::alloc(&rt, cache_elems);
    lib.kv_cache_append(
        rt.compute_stream,
        KvAppendParams {
            k_in: d_k_in.ptr,
            v_in: d_v_in.ptr,
            k_cache: d_k_fp8.ptr,
            v_cache: d_v_fp8.ptr,
            block_table: d_bt.ptr,
            num_tokens: total_kv_len as u32,
            num_kv_heads: num_kv_heads as u32,
            head_dim: head_dim as u32,
            page_size: page_size as u32,
            start_pos: 0,
            in_dtype: DType::F32,
            cache_dtype: DType::Fp8E4m3,
            k_scale,
            v_scale,
        },
    )
    .unwrap();

    let k_fp8_eff: Vec<f32> = k_all
        .iter()
        .map(|&v| fp8_e4m3_to_f32(f32_to_fp8_e4m3(v / k_scale)) * k_scale)
        .collect();
    let v_fp8_eff: Vec<f32> = v_all
        .iter()
        .map(|&v| fp8_e4m3_to_f32(f32_to_fp8_e4m3(v / v_scale)) * v_scale)
        .collect();

    for (label, q_len, past_len) in [
        ("prefill_fp8", 13usize, 0usize),
        ("decode_fp8", 1usize, 72usize),
    ] {
        let q: Vec<f32> = (0..q_len * num_q_heads * head_dim)
            .map(|_| lcg_next(&mut rng) * 1.2)
            .collect();
        let expected = cpu_attn(&q, &k_fp8_eff, &v_fp8_eff, q_len, past_len, true);
        let d_q = DevBuf::from_slice(&rt, &q);
        let d_o = DevBuf::alloc(&rt, expected.len() * 4);
        lib.paged_gqa_attention(
            rt.compute_stream,
            PagedAttentionParams {
                q: d_q.ptr,
                k_cache: d_k_fp8.ptr,
                v_cache: d_v_fp8.ptr,
                block_table: d_bt.ptr,
                out: d_o.ptr,
                q_len: q_len as u32,
                past_len: past_len as u32,
                total_kv_len: total_kv_len as u32,
                num_q_heads: num_q_heads as u32,
                num_kv_heads: num_kv_heads as u32,
                head_dim: head_dim as u32,
                page_size: page_size as u32,
                scale,
                k_scale,
                v_scale,
                causal: true,
                sliding_window: 0,
                qo_dtype: DType::F32,
                kv_dtype: DType::Fp8E4m3,
                enable_pdl: false,
            },
        )
        .unwrap();
        let gpu: Vec<f32> = d_o.to_vec(expected.len());
        let (cos, err) = cos_sim_and_max_err(&expected, &gpu);
        println!("paged_gqa_attention FP8 KV ({label}): cos={cos:.7} err={err:.2e}");
        assert!(cos >= 0.999999 && err < 1e-4);

        let q_bf16: Vec<u16> = q.iter().map(|&v| f32_to_bf16(v)).collect();
        let d_qb = DevBuf::from_slice(&rt, &q_bf16);
        let d_ob = DevBuf::alloc(&rt, expected.len() * 2);
        lib.paged_gqa_attention(
            rt.compute_stream,
            PagedAttentionParams {
                q: d_qb.ptr,
                k_cache: d_k_fp8.ptr,
                v_cache: d_v_fp8.ptr,
                block_table: d_bt.ptr,
                out: d_ob.ptr,
                q_len: q_len as u32,
                past_len: past_len as u32,
                total_kv_len: total_kv_len as u32,
                num_q_heads: num_q_heads as u32,
                num_kv_heads: num_kv_heads as u32,
                head_dim: head_dim as u32,
                page_size: page_size as u32,
                scale,
                k_scale,
                v_scale,
                causal: true,
                sliding_window: 0,
                qo_dtype: DType::Bf16,
                kv_dtype: DType::Fp8E4m3,
                enable_pdl: false,
            },
        )
        .unwrap();
        let gpub: Vec<f32> = d_ob
            .to_vec::<u16>(expected.len())
            .into_iter()
            .map(bf16_to_f32)
            .collect();
        let (cosb, _) = cos_sim_and_max_err(&expected, &gpub);
        assert!(cosb >= 0.9999);
    }
}

#[test]
fn parity_embed_lookup_softmax_argmax() {
    let rt = CudaRuntime::new(0).expect("live GPU required");
    let lib = KernelLibrary::load(&rt, None).unwrap();
    let mut rng = 0x3141_5926_5358_9793u64;

    let vocab = 1024usize;
    let hidden = 512usize;
    let table_f32: Vec<f32> = (0..vocab * hidden).map(|_| lcg_next(&mut rng)).collect();
    let table_bf16: Vec<u16> = table_f32.iter().map(|&v| f32_to_bf16(v)).collect();
    let ids = vec![0u32, 42, 1023, 2000];

    let d_tb = DevBuf::from_slice(&rt, &table_bf16);
    let d_ids = DevBuf::from_slice(&rt, &ids);
    let d_emb = DevBuf::alloc(&rt, ids.len() * hidden * 4);
    lib.embed_lookup(
        rt.compute_stream,
        EmbedLookupParams {
            table: d_tb.ptr,
            token_ids: d_ids.ptr,
            out: d_emb.ptr,
            num_tokens: ids.len() as u32,
            hidden_size: hidden as u32,
            vocab_size: vocab as u32,
            table_dtype: DType::Bf16,
            out_dtype: DType::F32,
        },
    )
    .unwrap();
    let emb_gpu: Vec<f32> = d_emb.to_vec(ids.len() * hidden);
    let mut emb_ref = vec![0.0f32; ids.len() * hidden];
    for (ti, &id) in ids.iter().enumerate() {
        if (id as usize) < vocab {
            for i in 0..hidden {
                emb_ref[ti * hidden + i] = bf16_to_f32(table_bf16[(id as usize) * hidden + i]);
            }
        }
    }
    let (ce, ee) = cos_sim_and_max_err(&emb_ref, &emb_gpu);
    println!("embed_lookup bf16->f32: cos={ce:.7} err={ee:.2e}");
    assert!(ce >= 0.999999 && ee == 0.0);

    let rows = 3usize;
    let cols = 32_768usize;
    let mut logits: Vec<f32> = (0..rows * cols)
        .map(|_| lcg_next(&mut rng) * 5.0 + 100.0)
        .collect();
    logits[1234] = 150.0;
    logits[cols + 7777] = 150.0;
    logits[cols + 9999] = 150.0;
    logits[2 * cols + 32_767] = 155.5;

    let d_log = DevBuf::from_slice(&rt, &logits);
    let d_prob = DevBuf::alloc(&rt, rows * cols * 4);
    let d_idx = DevBuf::alloc(&rt, rows * 4);
    let d_val = DevBuf::alloc(&rt, rows * 4);

    lib.softmax(
        rt.compute_stream,
        SoftmaxParams {
            input: d_log.ptr,
            output: d_prob.ptr,
            rows: rows as u32,
            cols: cols as u32,
            dtype: DType::F32,
            enable_pdl: false,
        },
    )
    .unwrap();
    lib.argmax(
        rt.compute_stream,
        ArgmaxParams {
            logits: d_log.ptr,
            out_idx: d_idx.ptr,
            out_val: d_val.ptr,
            rows: rows as u32,
            cols: cols as u32,
            dtype: DType::F32,
        },
    )
    .unwrap();

    let probs_gpu: Vec<f32> = d_prob.to_vec(rows * cols);
    let idxs_gpu: Vec<u32> = d_idx.to_vec(rows);
    let vals_gpu: Vec<f32> = d_val.to_vec(rows);

    let mut probs_ref = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let row = &logits[r * cols..(r + 1) * cols];
        let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let sum: f64 = row.iter().map(|&v| ((v as f64) - mx).exp()).sum();
        for c in 0..cols {
            probs_ref[r * cols + c] = (((row[c] as f64) - mx).exp() / sum) as f32;
        }
    }
    let (cs, es) = cos_sim_and_max_err(&probs_ref, &probs_gpu);
    println!("softmax f32 (V={cols}): cos={cs:.7} err={es:.2e}, argmax={idxs_gpu:?}");
    assert!(cs >= 0.999999 && es < 1e-5);
    assert_eq!(idxs_gpu, vec![1234, 7777, 32_767]);
    assert!((vals_gpu[0] - 150.0).abs() < 1e-5);
    assert!((vals_gpu[1] - 150.0).abs() < 1e-5);
    assert!((vals_gpu[2] - 155.5).abs() < 1e-5);

    let logits_bf16: Vec<u16> = logits.iter().map(|&v| f32_to_bf16(v)).collect();
    let d_log_b = DevBuf::from_slice(&rt, &logits_bf16);
    let d_prob_b = DevBuf::alloc(&rt, rows * cols * 2);
    let d_idx_b = DevBuf::alloc(&rt, rows * 4);
    lib.softmax(
        rt.compute_stream,
        SoftmaxParams {
            input: d_log_b.ptr,
            output: d_prob_b.ptr,
            rows: rows as u32,
            cols: cols as u32,
            dtype: DType::Bf16,
            enable_pdl: false,
        },
    )
    .unwrap();
    lib.argmax(
        rt.compute_stream,
        ArgmaxParams {
            logits: d_log_b.ptr,
            out_idx: d_idx_b.ptr,
            out_val: 0,
            rows: rows as u32,
            cols: cols as u32,
            dtype: DType::Bf16,
        },
    )
    .unwrap();
    let probs_bgpu: Vec<f32> = d_prob_b
        .to_vec::<u16>(rows * cols)
        .into_iter()
        .map(bf16_to_f32)
        .collect();
    let idxs_bgpu: Vec<u32> = d_idx_b.to_vec(rows);
    let (csb, _) = cos_sim_and_max_err(&probs_ref, &probs_bgpu);
    assert!(csb >= 0.9999);
    assert_eq!(idxs_bgpu, vec![1234, 7777, 32_767]);
}

#[test]
fn segmented_cuda_graphs_pdl_and_eager_debug_tap() {
    let rt = CudaRuntime::new(0).expect("live GPU required");
    let lib = KernelLibrary::load(&rt, None).unwrap();
    let mut rng = 0xface_b00c_1234_5678u64;

    let hidden = 1024usize;
    let x: Vec<f32> = (0..hidden).map(|_| lcg_next(&mut rng)).collect();
    let w: Vec<f32> = (0..hidden)
        .map(|_| 0.8 + 0.2 * lcg_next(&mut rng))
        .collect();
    let up: Vec<f32> = (0..hidden).map(|_| lcg_next(&mut rng)).collect();

    let d_x = DevBuf::from_slice(&rt, &x);
    let d_w = DevBuf::from_slice(&rt, &w);
    let d_up = DevBuf::from_slice(&rt, &up);
    let d_norm_eager = DevBuf::alloc(&rt, hidden * 4);
    let d_swi_eager = DevBuf::alloc(&rt, hidden * 4);
    let d_sm_eager = DevBuf::alloc(&rt, hidden * 4);
    let d_arg_eager = DevBuf::alloc(&rt, 4);

    let d_norm_graph = DevBuf::alloc(&rt, hidden * 4);
    let d_swi_graph = DevBuf::alloc(&rt, hidden * 4);
    let d_sm_graph = DevBuf::alloc(&rt, hidden * 4);
    let d_arg_graph = DevBuf::alloc(&rt, 4);

    let mut disabled_tap = EagerDebugTap::disabled();
    let mut enabled_tap = EagerDebugTap::enabled(Some(vec![0, 2]));

    lib.rmsnorm(
        rt.compute_stream,
        RmsNormParams {
            x: d_x.ptr,
            weight: d_w.ptr,
            out: d_norm_eager.ptr,
            residual_in: 0,
            residual_out: 0,
            abl_u: 0,
            abl_scales: 0,
            rows: 1,
            hidden_size: hidden as u32,
            abl_rank: 0,
            eps: 1e-5,
            dtype: DType::F32,
            enable_pdl: true,
        },
    )
    .unwrap();
    disabled_tap
        .tap_if_enabled(
            &rt,
            rt.compute_stream,
            TapRequest {
                layer: 0,
                label: "norm",
                dtype: DType::F32,
                shape: &[1, hidden],
                ptr: d_norm_eager.ptr,
                byte_len: hidden * 4,
            },
        )
        .unwrap();
    enabled_tap
        .tap_if_enabled(
            &rt,
            rt.compute_stream,
            TapRequest {
                layer: 0,
                label: "norm",
                dtype: DType::F32,
                shape: &[1, hidden],
                ptr: d_norm_eager.ptr,
                byte_len: hidden * 4,
            },
        )
        .unwrap();

    lib.swiglu(
        rt.compute_stream,
        SwigluParams {
            gate: d_norm_eager.ptr,
            up: d_up.ptr,
            out: d_swi_eager.ptr,
            n: hidden as u32,
            dtype: DType::F32,
            enable_pdl: true,
        },
    )
    .unwrap();
    enabled_tap
        .tap_if_enabled(
            &rt,
            rt.compute_stream,
            TapRequest {
                layer: 1,
                label: "swiglu_skipped",
                dtype: DType::F32,
                shape: &[1, hidden],
                ptr: d_swi_eager.ptr,
                byte_len: hidden * 4,
            },
        )
        .unwrap();
    lib.softmax(
        rt.compute_stream,
        SoftmaxParams {
            input: d_swi_eager.ptr,
            output: d_sm_eager.ptr,
            rows: 1,
            cols: hidden as u32,
            dtype: DType::F32,
            enable_pdl: true,
        },
    )
    .unwrap();
    enabled_tap
        .tap_if_enabled(
            &rt,
            rt.compute_stream,
            TapRequest {
                layer: 2,
                label: "softmax",
                dtype: DType::F32,
                shape: &[1, hidden],
                ptr: d_sm_eager.ptr,
                byte_len: hidden * 4,
            },
        )
        .unwrap();
    lib.argmax(
        rt.compute_stream,
        ArgmaxParams {
            logits: d_sm_eager.ptr,
            out_idx: d_arg_eager.ptr,
            out_val: 0,
            rows: 1,
            cols: hidden as u32,
            dtype: DType::F32,
        },
    )
    .unwrap();

    let eager_sm: Vec<f32> = d_sm_eager.to_vec(hidden);
    let eager_arg: Vec<u32> = d_arg_eager.to_vec(1);

    assert!(disabled_tap.records().is_empty());
    assert_eq!(enabled_tap.records().len(), 2);
    assert_eq!(enabled_tap.records()[0].layer, 0);
    assert_eq!(enabled_tap.records()[1].layer, 2);
    let tapped_sm = enabled_tap.records()[1].as_f32_vec().unwrap();
    let (ctap, etap) = cos_sim_and_max_err(&eager_sm, &tapped_sm);
    assert!(ctap >= 0.999999 && etap == 0.0);

    let mut seg_graph = SegmentedCudaGraph::new();
    seg_graph
        .capture_segment(&rt, rt.compute_stream, |s| {
            lib.rmsnorm(
                s,
                RmsNormParams {
                    x: d_x.ptr,
                    weight: d_w.ptr,
                    out: d_norm_graph.ptr,
                    residual_in: 0,
                    residual_out: 0,
                    abl_u: 0,
                    abl_scales: 0,
                    rows: 1,
                    hidden_size: hidden as u32,
                    abl_rank: 0,
                    eps: 1e-5,
                    dtype: DType::F32,
                    enable_pdl: true,
                },
            )?;
            lib.swiglu(
                s,
                SwigluParams {
                    gate: d_norm_graph.ptr,
                    up: d_up.ptr,
                    out: d_swi_graph.ptr,
                    n: hidden as u32,
                    dtype: DType::F32,
                    enable_pdl: true,
                },
            )
        })
        .unwrap();

    let seg1 = CapturedGraph::capture(
        &rt,
        rt.compute_stream,
        CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        |s| {
            lib.softmax(
                s,
                SoftmaxParams {
                    input: d_swi_graph.ptr,
                    output: d_sm_graph.ptr,
                    rows: 1,
                    cols: hidden as u32,
                    dtype: DType::F32,
                    enable_pdl: true,
                },
            )?;
            lib.argmax(
                s,
                ArgmaxParams {
                    logits: d_sm_graph.ptr,
                    out_idx: d_arg_graph.ptr,
                    out_val: 0,
                    rows: 1,
                    cols: hidden as u32,
                    dtype: DType::F32,
                },
            )
        },
    )
    .unwrap();
    seg_graph.push_segment(seg1);
    assert_eq!(seg_graph.len(), 2);

    let mut callbacks = 0usize;
    seg_graph
        .launch_all_with_between(rt.compute_stream, |_idx, _s| {
            callbacks += 1;
            Ok(())
        })
        .unwrap();
    assert_eq!(callbacks, 2);

    let graph_sm: Vec<f32> = d_sm_graph.to_vec(hidden);
    let graph_arg: Vec<u32> = d_arg_graph.to_vec(1);
    let (cg, eg) = cos_sim_and_max_err(&eager_sm, &graph_sm);
    println!("segmented_graph+PDL vs eager: cos={cg:.7} err={eg:.2e}, argmax={graph_arg:?}");
    assert!(cg >= 0.999999 && eg == 0.0);
    assert_eq!(graph_arg, eager_arg);
}

#[test]
fn parity_nvrtc_gemm_backend() {
    let rt = CudaRuntime::new(0).expect("live GPU required");
    if !rt.info.is_sm120() {
        return;
    }
    let backend = NvrtcGemmBackend::new(&rt, None).unwrap();
    assert!(matches!(backend.name(), "nvrtc-sm120" | "nvrtc-sm89"));
    for (name, regs, local, smem) in backend.kernel_resource_stats() {
        println!("nvrtc_gemm {name}: regs={regs} local={local}B smem={smem}B");
        assert_eq!(local, 0, "nvrtc_gemm {name} spilled {local}B local memory");
    }

    let mut rng = 0x9988_7766_5544_3322u64;
    for &(m, n, k) in &[(64usize, 128usize, 96usize), (73usize, 141usize, 113usize)] {
        let a_f32: Vec<f32> = (0..m * k).map(|_| lcg_next(&mut rng) * 0.5).collect();
        let b_nn_f32: Vec<f32> = (0..k * n).map(|_| lcg_next(&mut rng) * 0.5).collect();
        let b_nt_f32: Vec<f32> = (0..n * k).map(|_| lcg_next(&mut rng) * 0.5).collect();
        let c_init_f32: Vec<f32> = (0..m * n).map(|_| lcg_next(&mut rng) * 0.25).collect();

        let mut ref_nn = vec![0.0f32; m * n];
        let mut ref_nt = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc_nn = 0.0f64;
                let mut acc_nt = 0.0f64;
                for p in 0..k {
                    acc_nn += (a_f32[i * k + p] as f64) * (b_nn_f32[p * n + j] as f64);
                    acc_nt += (a_f32[i * k + p] as f64) * (b_nt_f32[j * k + p] as f64);
                }
                ref_nn[i * n + j] = acc_nn as f32;
                ref_nt[i * n + j] = acc_nt as f32;
            }
        }

        let d_a = DevBuf::from_slice(&rt, &a_f32);
        let d_b_nn = DevBuf::from_slice(&rt, &b_nn_f32);
        let d_c = DevBuf::alloc(&rt, m * n * 4);
        backend
            .matmul(
                rt.compute_stream,
                GemmOp {
                    m,
                    n,
                    k,
                    a: d_a.ptr,
                    b: d_b_nn.ptr,
                    c: d_c.ptr,
                    dtype: DType::F32,
                },
            )
            .unwrap();
        let c_gpu: Vec<f32> = d_c.to_vec(m * n);
        let (cos, err) = cos_sim_and_max_err(&ref_nn, &c_gpu);
        assert!(
            cos >= 0.999999 && err < 1e-4,
            "nvrtc F32 NN ({m},{n},{k}): cos={cos} err={err}"
        );

        let a_bf16: Vec<u16> = a_f32.iter().map(|&v| f32_to_bf16(v)).collect();
        let b_nn_bf16: Vec<u16> = b_nn_f32.iter().map(|&v| f32_to_bf16(v)).collect();
        let b_nt_bf16: Vec<u16> = b_nt_f32.iter().map(|&v| f32_to_bf16(v)).collect();
        let mut ref_bf16_nn = vec![0.0f32; m * n];
        let mut ref_bf16_nt = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut s_nn = 0.0f64;
                let mut s_nt = 0.0f64;
                for p in 0..k {
                    s_nn += (bf16_to_f32(a_bf16[i * k + p]) as f64)
                        * (bf16_to_f32(b_nn_bf16[p * n + j]) as f64);
                    s_nt += (bf16_to_f32(a_bf16[i * k + p]) as f64)
                        * (bf16_to_f32(b_nt_bf16[j * k + p]) as f64);
                }
                ref_bf16_nn[i * n + j] = s_nn as f32;
                ref_bf16_nt[i * n + j] = s_nt as f32;
            }
        }

        let d_ab = DevBuf::from_slice(&rt, &a_bf16);
        let d_bb_nn = DevBuf::from_slice(&rt, &b_nn_bf16);
        let d_bb_nt = DevBuf::from_slice(&rt, &b_nt_bf16);
        let d_cb = DevBuf::alloc(&rt, m * n * 2);
        backend
            .matmul(
                rt.compute_stream,
                GemmOp {
                    m,
                    n,
                    k,
                    a: d_ab.ptr,
                    b: d_bb_nn.ptr,
                    c: d_cb.ptr,
                    dtype: DType::Bf16,
                },
            )
            .unwrap();
        let cb_gpu: Vec<f32> = d_cb
            .to_vec::<u16>(m * n)
            .into_iter()
            .map(bf16_to_f32)
            .collect();
        let (cosb, _) = cos_sim_and_max_err(&ref_bf16_nn, &cb_gpu);
        assert!(cosb >= 0.99999, "nvrtc BF16 NN ({m},{n},{k}): cos={cosb}");

        let d_cf32 = DevBuf::from_slice(&rt, &c_init_f32);
        let alpha = 0.75f32;
        let beta = 0.5f32;
        backend
            .matmul_ex(
                rt.compute_stream,
                GemmExOp {
                    m,
                    n,
                    k,
                    a: d_ab.ptr,
                    b: d_bb_nt.ptr,
                    c: d_cf32.ptr,
                    d: d_cf32.ptr,
                    a_dtype: DType::Bf16,
                    b_dtype: DType::Bf16,
                    c_dtype: DType::F32,
                    d_dtype: DType::F32,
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
        let cf32_gpu: Vec<f32> = d_cf32.to_vec(m * n);
        let ref_bf16_ab: Vec<f32> = ref_bf16_nt
            .iter()
            .zip(&c_init_f32)
            .map(|(&r, &c)| alpha * r + beta * c)
            .collect();
        let (cosbf, errbf) = cos_sim_and_max_err(&ref_bf16_ab, &cf32_gpu);
        assert!(
            cosbf >= 0.999999 && errbf < 1e-4,
            "nvrtc BF16->F32 NT alpha/beta ({m},{n},{k}): cos={cosbf} err={errbf}"
        );

        let a_f16: Vec<u16> = a_f32.iter().map(|&v| f32_to_f16(v)).collect();
        let b_nt_f16: Vec<u16> = b_nt_f32.iter().map(|&v| f32_to_f16(v)).collect();
        let mut ref_f16_nt = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut s = 0.0f64;
                for p in 0..k {
                    s += (f16_to_f32(a_f16[i * k + p]) as f64)
                        * (f16_to_f32(b_nt_f16[j * k + p]) as f64);
                }
                ref_f16_nt[i * n + j] = s as f32;
            }
        }
        let d_ah = DevBuf::from_slice(&rt, &a_f16);
        let d_bh = DevBuf::from_slice(&rt, &b_nt_f16);
        let d_ch = DevBuf::alloc(&rt, m * n * 2);
        backend
            .matmul_ex(
                rt.compute_stream,
                GemmExOp {
                    m,
                    n,
                    k,
                    a: d_ah.ptr,
                    b: d_bh.ptr,
                    c: d_ch.ptr,
                    d: d_ch.ptr,
                    a_dtype: DType::F16,
                    b_dtype: DType::F16,
                    c_dtype: DType::F16,
                    d_dtype: DType::F16,
                    trans_a: false,
                    trans_b: true,
                    alpha: 1.0,
                    beta: 0.0,
                    a_scale: None,
                    b_scale: None,
                    d_scale: None,
                },
            )
            .unwrap();
        let ch_gpu: Vec<f32> = d_ch
            .to_vec::<u16>(m * n)
            .into_iter()
            .map(f16_to_f32)
            .collect();
        let (cosh, _) = cos_sim_and_max_err(&ref_f16_nt, &ch_gpu);
        assert!(cosh >= 0.99999, "nvrtc F16 NT ({m},{n},{k}): cos={cosh}");

        let a_fp8: Vec<u8> = a_f32.iter().map(|&v| f32_to_fp8_e4m3(v)).collect();
        let b_fp8: Vec<u8> = b_nt_f32.iter().map(|&v| f32_to_fp8_e4m3(v)).collect();
        let sa = 1.25f32;
        let sb = 0.8f32;
        let mut ref_fp8 = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut s = 0.0f64;
                for p in 0..k {
                    s += (fp8_e4m3_to_f32(a_fp8[i * k + p]) as f64)
                        * (fp8_e4m3_to_f32(b_fp8[j * k + p]) as f64);
                }
                ref_fp8[i * n + j] = (s as f32) * sa * sb;
            }
        }
        let d_a8 = DevBuf::from_slice(&rt, &a_fp8);
        let d_b8 = DevBuf::from_slice(&rt, &b_fp8);
        let d_sa = DevBuf::from_slice(&rt, &[sa]);
        let d_sb = DevBuf::from_slice(&rt, &[sb]);
        let d_c8 = DevBuf::alloc(&rt, m * n * 4);
        backend
            .matmul_ex(
                rt.compute_stream,
                GemmExOp {
                    m,
                    n,
                    k,
                    a: d_a8.ptr,
                    b: d_b8.ptr,
                    c: d_c8.ptr,
                    d: d_c8.ptr,
                    a_dtype: DType::Fp8E4m3,
                    b_dtype: DType::Fp8E4m3,
                    c_dtype: DType::F32,
                    d_dtype: DType::F32,
                    trans_a: false,
                    trans_b: true,
                    alpha: 1.0,
                    beta: 0.0,
                    a_scale: Some(d_sa.ptr),
                    b_scale: Some(d_sb.ptr),
                    d_scale: None,
                },
            )
            .unwrap();
        let c8_gpu: Vec<f32> = d_c8.to_vec(m * n);
        let (cos8, err8) = cos_sim_and_max_err(&ref_fp8, &c8_gpu);
        assert!(
            cos8 >= 0.999999 && err8 < 1e-4,
            "nvrtc FP8 NT ({m},{n},{k}): cos={cos8} err={err8}"
        );
    }

    for &(m, n, k) in &[
        (8192usize, 512usize, 64usize),
        (8192usize, 768usize, 64usize),
        (6531usize, 517usize, 72usize),
    ] {
        let a_bf16: Vec<u16> = (0..m * k)
            .map(|_| f32_to_bf16(lcg_next(&mut rng) * 0.5))
            .collect();
        let b_bf16: Vec<u16> = (0..n * k)
            .map(|_| f32_to_bf16(lcg_next(&mut rng) * 0.5))
            .collect();
        let d_a = DevBuf::from_slice(&rt, &a_bf16);
        let d_b = DevBuf::from_slice(&rt, &b_bf16);
        let d_d = DevBuf::alloc(&rt, m * n * 4);
        backend
            .matmul_ex(
                rt.compute_stream,
                GemmExOp {
                    m,
                    n,
                    k,
                    a: d_a.ptr,
                    b: d_b.ptr,
                    c: d_d.ptr,
                    d: d_d.ptr,
                    a_dtype: DType::Bf16,
                    b_dtype: DType::Bf16,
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
            )
            .unwrap();
        let got: Vec<f32> = d_d.to_vec(m * n);
        for &row in &[0usize, m / 2, m - 1] {
            for col in 0..n {
                let mut acc = 0.0f64;
                for p in 0..k {
                    acc += (bf16_to_f32(a_bf16[row * k + p]) as f64)
                        * (bf16_to_f32(b_bf16[col * k + p]) as f64);
                }
                let err = (acc as f32 - got[row * n + col]).abs();
                assert!(
                    err < 1e-4,
                    "nvrtc 128x128 BF16 NT ({m},{n},{k}) at ({row},{col}): err={err}"
                );
            }
        }
    }
}
