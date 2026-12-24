use caldera_cuda::{
    Abl4VramHeader, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL, CapturedGraph, CuDevicePtr, CudaRuntime,
    HybridKvFormat, KernelLibrary, Qwen4DFlash2CandidatePathParams, Qwen4EmbedQ80Params,
    Qwen4GdnAlphaBetaParams, Qwen4GdnConvPrepParams, Qwen4GdnScanParams, Qwen4HcReadParams,
    Qwen4HcWriteAblParams, Qwen4I8DecodeGemvParams, Qwen4I8PrefillGemmParams,
    Qwen4LogprobTopkParams, Qwen4MoeCombineAblParams, Qwen4MoeRouterTop8Params,
    Qwen4PleGateConvParams, Qwen4PleNgramGatherParams, Qwen4Q80GemvParams,
    Qwen4QsaIndexedAttnParams, Qwen4QsaIndexerPrepParams, Qwen4QsaIndexerSelectParams,
    Qwen4QsaPrepKvAppendParams, Qwen4StqMoeDecodeParams, Qwen4StqMoePrefillParams,
    Qwen4SwigluQuantizeI8Params, hybrid_kv_cell_bytes, qwen4_hc_read_scratch_bytes,
    qwen4_i8_quant_scratch_bytes, qwen4_stq_moe_decode_scratch_bytes,
    qwen4_stq_moe_prefill_scratch_bytes,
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

fn f32_to_bf16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7fff + lsb) >> 16) as u16
}

fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as i32;
    let mant = (h & 0x03ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign << 31);
        }
        let val = (mant as f32) * 2.0f32.powi(-24);
        return if sign != 0 { -val } else { val };
    }
    if exp == 31 {
        let bits = (sign << 31) | 0x7f800000u32 | (mant << 13);
        return f32::from_bits(bits);
    }
    let f_exp = ((exp - 15 + 127) as u32) << 23;
    f32::from_bits((sign << 31) | f_exp | (mant << 13))
}

fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 255 {
        if mant != 0 {
            return sign | 0x7e00;
        }
        return sign | 0x7c00;
    }
    let h_exp = exp - 127 + 15;
    if h_exp >= 31 {
        return sign | 0x7c00;
    }
    if h_exp <= 0 {
        if h_exp < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - h_exp) as u32;
        let half_way = 1u32 << (shift - 1);
        let odd = (m >> shift) & 1;
        let rounded = (m + half_way - 1 + odd) >> shift;
        return sign | (rounded as u16);
    }
    let odd = (mant >> 13) & 1;
    let rounded_mant = mant + 0x0fff + odd;
    if rounded_mant >= 0x0080_0000 {
        let next_exp = h_exp + 1;
        if next_exp >= 31 {
            return sign | 0x7c00;
        }
        return sign | ((next_exp as u16) << 10);
    }
    sign | ((h_exp as u16) << 10) | ((rounded_mant >> 13) as u16)
}

fn e4m3_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((b >> 3) & 0x0f) as i32;
    let mant = (b & 0x07) as f32;
    let mag = if exp == 0 {
        mant * 2.0f32.powi(-9)
    } else if exp == 15 && (b & 0x07) == 7 {
        f32::NAN
    } else {
        (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
    };
    sign * mag
}

fn cos_sim(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xd = x as f64;
        let yd = y as f64;
        dot += xd * yd;
        na += xd * xd;
        nb += yd * yd;
    }
    if na == 0.0 && nb == 0.0 {
        return 1.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

fn fwht128_cpu(buf: &mut [f32]) {
    assert_eq!(buf.len(), 128);
    let mut len = 1usize;
    while len < 128 {
        let mut base = 0usize;
        while base < 128 {
            for j in 0..len {
                let u = buf[base + j];
                let v = buf[base + j + len];
                buf[base + j] = u + v;
                buf[base + j + len] = u - v;
            }
            base += 2 * len;
        }
        len <<= 1;
    }
    let scale = 1.0f32 / (128.0f32).sqrt();
    for v in buf.iter_mut() {
        *v *= scale;
    }
}

fn pair_bits_n64_cpu(cw: u16) -> (f32, f32) {
    let product = (cw as u32).wrapping_mul(0xE2C7FC0Du32);
    let h0 = product & 0x8F408FA0u32;
    let h1 = product.rotate_left(3) & 0x8FC98F11u32;
    let b_h0 = h0.to_le_bytes();
    let b_h1 = h1.to_le_bytes();
    let lo_a = u16::from_le_bytes([b_h0[0], b_h0[1]]);
    let lo_b = u16::from_le_bytes([b_h1[0], b_h1[1]]);
    let hi_a = u16::from_le_bytes([b_h0[2], b_h0[3]]);
    let hi_b = u16::from_le_bytes([b_h1[2], b_h1[3]]);
    let scale = f16_bits_to_f32(0x6c00);
    let s0 = f16_bits_to_f32(f32_to_f16_bits(
        f16_bits_to_f32(lo_a) + f16_bits_to_f32(hi_a),
    ));
    let s1 = f16_bits_to_f32(f32_to_f16_bits(
        f16_bits_to_f32(lo_b) + f16_bits_to_f32(hi_b),
    ));
    (
        f16_bits_to_f32(f32_to_f16_bits(s0 * scale)),
        f16_bits_to_f32(f32_to_f16_bits(s1 * scale)),
    )
}

fn decode_stq_p1_n64_tile16x16_cpu(tile_bytes: &[u8]) -> [f32; 256] {
    assert_eq!(tile_bytes.len(), 128);
    let mut words = [0u32; 32];
    for i in 0..32 {
        words[i] = u32::from_le_bytes(tile_bytes[i * 4..i * 4 + 4].try_into().unwrap());
    }
    let mut out = [0.0f32; 256];
    for j in 0..128usize {
        let e = 8 * (j + 1);
        let hi = (e - 1) / 32;
        let lo = (hi + 31) % 32;
        let v64 = ((words[lo] as u64) << 32) | (words[hi] as u64);
        let cw = (v64 >> ((hi + 1) * 32 - e)) as u16;
        let (w0, w1) = pair_bits_n64_cpu(cw);
        let in_col = 2 * ((j / 4) % 4) + 8 * (j % 2);
        let out_row = (j / 16) + 8 * ((j % 4) / 2);
        out[out_row * 16 + in_col] = w0;
        out[out_row * 16 + in_col + 1] = w1;
    }
    out
}

fn stq_matvec_cpu(
    x: &[f32],
    mat_bytes: &[u8],
    suh_f16: &[u16],
    svh_f16: &[u16],
    out_dim: usize,
    in_dim: usize,
) -> Vec<f32> {
    let mut xr = x.to_vec();
    for c in 0..in_dim {
        xr[c] *= f16_bits_to_f32(suh_f16[c]);
    }
    for blk in 0..(in_dim / 128) {
        fwht128_cpu(&mut xr[blk * 128..(blk + 1) * 128]);
    }
    let ot = out_dim / 16;
    let it = in_dim / 16;
    let mut u = vec![0.0f32; out_dim];
    for pb in 0..(ot / 2) {
        for kt in 0..it {
            for sub in 0..2usize {
                let off = ((pb * it + kt) * 2 + sub) * 128;
                let tile = decode_stq_p1_n64_tile16x16_cpu(&mat_bytes[off..off + 128]);
                let out_r0 = (2 * pb + sub) * 16;
                let in_c0 = kt * 16;
                for r in 0..16 {
                    let mut acc = 0.0f32;
                    for c in 0..16 {
                        acc += tile[r * 16 + c] * xr[in_c0 + c];
                    }
                    u[out_r0 + r] += acc;
                }
            }
        }
    }
    for blk in 0..(out_dim / 128) {
        fwht128_cpu(&mut u[blk * 128..(blk + 1) * 128]);
    }
    for r in 0..out_dim {
        u[r] *= f16_bits_to_f32(svh_f16[r]);
    }
    u
}

#[allow(clippy::too_many_arguments)]
fn build_abl_slot_bytes(
    hidden: usize,
    num_layers: usize,
    max_rank: usize,
    scale: f32,
    active_layer: usize,
    active_site: usize,
    u_vecs: &[Vec<f32>],
    m_mat: &[f32],
) -> Vec<u8> {
    let layer_stride = 4 + (2 * max_rank * max_rank + hidden * max_rank) * 4;
    let total_bytes = 16 + num_layers * layer_stride;
    let mut buf = vec![0u8; total_bytes];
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
    let lbase = 16 + active_layer * layer_stride;
    let rank = u_vecs.len() as u32;
    buf[lbase..lbase + 4].copy_from_slice(&rank.to_le_bytes());
    let sc_base = lbase + 4 + active_site * max_rank * max_rank * 4;
    for r in 0..u_vecs.len() {
        for c in 0..u_vecs.len() {
            let v = m_mat[r * u_vecs.len() + c];
            let pos = sc_base + (r * max_rank + c) * 4;
            buf[pos..pos + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
    let u_base = lbase + 4 + 2 * max_rank * max_rank * 4;
    for (r, uv) in u_vecs.iter().enumerate() {
        for (col, &val) in uv.iter().enumerate() {
            let pos = u_base + (col * max_rank + r) * 4;
            buf[pos..pos + 4].copy_from_slice(&val.to_le_bytes());
        }
    }
    buf
}

#[test]
fn qwen4_all_kernels_zero_local_memory() {
    let Ok(rt) = CudaRuntime::new(0) else {
        return;
    };
    if !rt.info.is_sm120() {
        return;
    }
    let kl = KernelLibrary::load(&rt, None).unwrap();
    let stats = kl.qwen4_kernel_resource_stats();
    assert_eq!(stats.len(), 60, "expected all 60 Qwen4 SM120 kernels");
    for (name, regs, smem, local) in &stats {
        assert_eq!(
            *local, 0,
            "kernel {name} spilled to local memory: local={local}B regs={regs} smem={smem}B"
        );
    }
}

#[test]
fn qwen4_stq_p1_n64_codebook_and_moe_decode_prefill_parity() {
    let fixture_n64: [u16; 192] = [
        0x8f54, 0x5cf1, 0xb9a1, 0xfdd7, 0xaea7, 0x3787, 0xbf5f, 0x4329, 0xdfb9, 0xd9c8, 0xe6fe,
        0xd186, 0x4e38, 0x79e6, 0x7dfd, 0x8a23, 0xb41d, 0xa4e9, 0x9b03, 0x4366, 0x81b4, 0xf269,
        0x4afd, 0xabbf, 0xb7fb, 0xd157, 0x52c0, 0x086f, 0x3790, 0x7ce0, 0x171a, 0xac20, 0x7d87,
        0x3237, 0x8e32, 0x9cc3, 0x848a, 0x95c2, 0x894a, 0x9593, 0x0539, 0x15dd, 0x5e1c, 0x9d70,
        0x8244, 0xcf4d, 0x2154, 0xd5a2, 0x86d3, 0xe9f7, 0xbcf2, 0x0b41, 0x5359, 0x234a, 0x13cf,
        0x104b, 0x4cae, 0xc2f0, 0xa26a, 0xf5bc, 0xa7b7, 0xd426, 0xd902, 0xbc67, 0x8191, 0x4a9d,
        0xc4f2, 0x3a40, 0x02d1, 0x2c2a, 0xf604, 0xf905, 0x5700, 0x8bbc, 0x8ad7, 0xf0e8, 0x16f9,
        0x7ae5, 0xc66f, 0xcffb, 0xa74b, 0x7519, 0x3add, 0x023b, 0x9099, 0xb973, 0x46f2, 0xbf26,
        0xbc75, 0x8dd5, 0xdeab, 0x3848, 0x36e9, 0x6fc8, 0x9b0c, 0xc266, 0x3c5f, 0xe3c1, 0xe019,
        0x9d54, 0xdb7a, 0x631d, 0xb20b, 0x0dff, 0xcc3a, 0xa625, 0xf9a0, 0xae67, 0x25c6, 0x06fc,
        0x2011, 0x5a8f, 0xf6fa, 0xb12a, 0xea0f, 0x4dfb, 0x5564, 0x8e10, 0x1a4f, 0x53c3, 0x2893,
        0x50ab, 0x9e22, 0xf2e1, 0x5ab4, 0x749c, 0x9114, 0x44cf, 0xc984, 0xd991, 0xfeb7, 0x595a,
        0x5935, 0x78af, 0xe526, 0x3f7b, 0x31d6, 0x6422, 0xb86d, 0xc71e, 0x90fa, 0x9ffd, 0xe451,
        0x902f, 0xc078, 0x9a6e, 0xa519, 0x35a9, 0x8951, 0x2ae2, 0x8bfb, 0x154d, 0x66df, 0x8af5,
        0xf76c, 0x6d49, 0x3ca9, 0xb7bf, 0xad56, 0xb0ca, 0x52ad, 0x0b6a, 0x2d49, 0xc388, 0xc0db,
        0x25b4, 0x0b30, 0x6189, 0x1cbf, 0xbb8f, 0xd97a, 0x9b07, 0x6be3, 0x6756, 0xee16, 0xbb8b,
        0xb134, 0xeee8, 0x61bb, 0x55fc, 0x19be, 0xe373, 0xe458, 0xcb42, 0x7980, 0xc0f0, 0x057a,
        0x31e5, 0xd6c6, 0x0999, 0x01ec, 0x6426,
    ];
    let mut sushi_tiles = vec![0u8; 3 * 128];
    for (i, &w) in fixture_n64.iter().enumerate() {
        let b = w.to_le_bytes();
        sushi_tiles[i * 2] = b[0];
        sushi_tiles[i * 2 + 1] = b[1];
    }
    let mut sum = 0u32;
    for t in 0..3usize {
        let dec = decode_stq_p1_n64_tile16x16_cpu(&sushi_tiles[t * 128..(t + 1) * 128]);
        let mut wv = [0u16; 256];
        for out_r in 0..16usize {
            for in_c in 0..16usize {
                wv[16 * in_c + out_r] = f32_to_f16_bits(dec[out_r * 16 + in_c]);
            }
        }
        for (i, &h16) in wv.iter().enumerate() {
            sum = sum.wrapping_add(((i + 1) as u32).wrapping_mul(h16 as u32));
        }
    }
    assert_eq!(sum, 0xb80e8521u32);

    let Ok(rt) = CudaRuntime::new(0) else {
        return;
    };
    if !rt.info.is_sm120() {
        return;
    }
    let kl = KernelLibrary::load(&rt, None).unwrap();

    let hidden = 256usize;
    let ff = 128usize;
    let num_experts = 16usize;
    let top_k = 4usize;
    let hc_count = 4usize;
    let gu_mat_bytes = (ff / 16) * (hidden / 16) * 128;
    let tail_bytes = 6 * (hidden + ff);
    let expert_blob_bytes = 3 * gu_mat_bytes + tail_bytes;

    let mut seed = 0x51a0_2026u64;
    let mut experts_blob = vec![0u8; num_experts * expert_blob_bytes];
    for e in 0..num_experts {
        let base = e * expert_blob_bytes;
        for b in 0..(3 * gu_mat_bytes) {
            experts_blob[base + b] = (lcg_u32(&mut seed) & 0xff) as u8;
        }
        let vec_base = base + 3 * gu_mat_bytes;
        let total_scales = 3 * (hidden + ff);
        for i in 0..total_scales {
            let s = 0.5 + 0.5 * lcg_f32(&mut seed).abs();
            let sign = if (lcg_u32(&mut seed) & 1) != 0 {
                -1.0
            } else {
                1.0
            };
            let h16 = f32_to_f16_bits(sign * s);
            experts_blob[vec_base + i * 2..vec_base + i * 2 + 2]
                .copy_from_slice(&h16.to_le_bytes());
        }
    }

    let router_f32: Vec<f32> = (0..num_experts * hidden)
        .map(|_| lcg_f32(&mut seed) * 0.4)
        .collect();
    let router_bf16: Vec<u16> = router_f32.iter().map(|&v| f32_to_bf16_bits(v)).collect();
    let shexp_gate_bf16: Vec<u16> = (0..hidden)
        .map(|_| f32_to_bf16_bits(lcg_f32(&mut seed) * 0.3))
        .collect();

    let d_experts = DevBuf::from_slice(&rt, &experts_blob);
    let d_router = DevBuf::from_slice(&rt, &router_bf16);
    let d_shexp_gw = DevBuf::from_slice(&rt, &shexp_gate_bf16);

    for &num_tokens in &[1usize, 8usize] {
        let x: Vec<f32> = (0..num_tokens * hidden)
            .map(|_| lcg_f32(&mut seed))
            .collect();
        let shared_raw: Vec<f32> = (0..num_tokens * hidden)
            .map(|_| lcg_f32(&mut seed) * 0.25)
            .collect();
        let inject_sc: Vec<f32> = (0..num_tokens * hc_count)
            .map(|_| 0.5 + 0.5 * lcg_f32(&mut seed))
            .collect();
        let r_init: Vec<f32> = (0..num_tokens * hc_count * hidden)
            .map(|_| lcg_f32(&mut seed) * 0.2)
            .collect();

        let mut u0: Vec<f32> = (0..hidden).map(|_| lcg_f32(&mut seed)).collect();
        let n0: f32 = u0.iter().map(|v| v * v).sum::<f32>().sqrt();
        for v in &mut u0 {
            *v = bf16_bits_to_f32(f32_to_bf16_bits(*v / n0));
        }
        let mut u1: Vec<f32> = (0..hidden).map(|_| lcg_f32(&mut seed)).collect();
        let dot01: f32 = u0.iter().zip(u1.iter()).map(|(a, b)| a * b).sum();
        for i in 0..hidden {
            u1[i] -= dot01 * u0[i];
        }
        let n1: f32 = u1.iter().map(|v| v * v).sum::<f32>().sqrt();
        for v in &mut u1 {
            *v = bf16_bits_to_f32(f32_to_bf16_bits(*v / n1));
        }
        let m_mat = [1.0f32, 0.1f32, 0.1f32, 1.0f32];
        let abl_bytes =
            build_abl_slot_bytes(hidden, 4, 2, 1.25, 2, 1, &[u0.clone(), u1.clone()], &m_mat);
        let d_abl = DevBuf::from_slice(&rt, &abl_bytes);

        let d_x = DevBuf::from_slice(&rt, &x);
        let d_ids = DevBuf::alloc(&rt, num_tokens * top_k * 4);
        let d_w = DevBuf::alloc(&rt, num_tokens * top_k * 4);
        let d_sh_sc = DevBuf::alloc(&rt, num_tokens * 4);
        let scratch_bytes = qwen4_stq_moe_decode_scratch_bytes(
            num_tokens as u32,
            top_k as u32,
            hidden as u32,
            ff as u32,
        );
        let d_scratch = DevBuf::alloc(&rt, scratch_bytes);
        let rtr_scr_bytes = num_tokens * num_experts * 4;
        let d_rtr_scr = DevBuf::alloc(&rt, rtr_scr_bytes);
        let d_parts = DevBuf::alloc(&rt, num_tokens * top_k * hidden * 4);
        let d_sh_raw = DevBuf::from_slice(&rt, &shared_raw);
        let d_inj = DevBuf::from_slice(&rt, &inject_sc);
        let d_r = DevBuf::from_slice(&rt, &r_init);
        let d_out = DevBuf::alloc(&rt, num_tokens * hidden * 4);

        let cap_stream = rt.create_stream().unwrap();
        let graph =
            CapturedGraph::capture(&rt, cap_stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL, |s| {
                kl.qwen4_moe_router_top8(
                    s,
                    Qwen4MoeRouterTop8Params {
                        x: d_x.ptr,
                        x_dtype: DType::F32,
                        router_w: d_router.ptr,
                        shexp_gate_w: d_shexp_gw.ptr,
                        out_ids: d_ids.ptr,
                        out_weights: d_w.ptr,
                        out_shexp_scale: d_sh_sc.ptr,
                        scratch: d_rtr_scr.ptr,
                        scratch_bytes: rtr_scr_bytes,
                        num_tokens: num_tokens as u32,
                        hidden_size: hidden as u32,
                        num_experts: num_experts as u32,
                        top_k: top_k as u32,
                        renorm: true,
                        enable_pdl: true,
                    },
                )?;
                kl.qwen4_stq_moe_decode(
                    s,
                    Qwen4StqMoeDecodeParams {
                        x: d_x.ptr,
                        x_dtype: DType::F32,
                        experts_base: d_experts.ptr,
                        expert_ids: d_ids.ptr,
                        scratch: d_scratch.ptr,
                        scratch_bytes,
                        parts_out: d_parts.ptr,
                        num_tokens: num_tokens as u32,
                        num_experts: num_experts as u32,
                        top_k: top_k as u32,
                        hidden_size: hidden as u32,
                        ff_size: ff as u32,
                        expert_blob_bytes: expert_blob_bytes as u64,
                        enable_pdl: true,
                    },
                )?;
                kl.qwen4_moe_combine_abl(
                    s,
                    Qwen4MoeCombineAblParams {
                        parts: d_parts.ptr,
                        router_weights: d_w.ptr,
                        shared_raw: d_sh_raw.ptr,
                        shexp_scale: d_sh_sc.ptr,
                        abl_slot: d_abl.ptr,
                        abl_layer: 2,
                        abl_site: 1,
                        abl_scale_override: -1.0,
                        inject_scale: d_inj.ptr,
                        r_streams: d_r.ptr,
                        block_out: d_out.ptr,
                        num_tokens: num_tokens as u32,
                        hidden_size: hidden as u32,
                        top_k: top_k as u32,
                        hc_count: hc_count as u32,
                        enable_pdl: true,
                    },
                )
            })
            .unwrap();
        graph.launch(cap_stream).unwrap();
        rt.blocking_sync_stream(cap_stream).unwrap();
        drop(graph);
        rt.destroy_stream(cap_stream).unwrap();

        let gpu_out: Vec<f32> = d_out.to_vec(num_tokens * hidden);
        let gpu_r: Vec<f32> = d_r.to_vec(num_tokens * hc_count * hidden);

        let mut ref_out = vec![0.0f32; num_tokens * hidden];
        let mut ref_r = r_init.clone();
        for tok in 0..num_tokens {
            let xt = &x[tok * hidden..(tok + 1) * hidden];
            let mut sh_dot = 0.0f32;
            for c in 0..hidden {
                sh_dot += xt[c] * bf16_bits_to_f32(shexp_gate_bf16[c]);
            }
            let sh_scale = sigmoid(sh_dot);

            let mut logits = vec![0.0f32; num_experts];
            for e in 0..num_experts {
                let mut acc = 0.0f32;
                for c in 0..hidden {
                    acc += xt[c] * bf16_bits_to_f32(router_bf16[e * hidden + c]);
                }
                logits[e] = acc;
            }
            let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = logits.iter().map(|&v| (v - mx).exp()).collect();
            let sum_e: f32 = exps.iter().sum();
            let mut probs: Vec<f32> = exps.iter().map(|&v| v / sum_e).collect();
            let mut picked = Vec::with_capacity(top_k);
            let mut wts = Vec::with_capacity(top_k);
            for _ in 0..top_k {
                let mut bi = 0usize;
                let mut bv = -1.0f32;
                for (e, &pv) in probs.iter().enumerate() {
                    if pv > bv {
                        bv = pv;
                        bi = e;
                    }
                }
                picked.push(bi);
                wts.push(bv);
                probs[bi] = -2.0;
            }
            let wsum: f32 = wts.iter().sum();
            for w in &mut wts {
                *w /= wsum;
            }

            let mut comb = vec![0.0f64; hidden];
            for (k, &eid) in picked.iter().enumerate() {
                let base = eid * expert_blob_bytes;
                let vec_base = base + 3 * gu_mat_bytes;
                let read_f16 = |byte_off: usize, n: usize| -> Vec<u16> {
                    (0..n)
                        .map(|i| {
                            u16::from_le_bytes([
                                experts_blob[vec_base + byte_off + i * 2],
                                experts_blob[vec_base + byte_off + i * 2 + 1],
                            ])
                        })
                        .collect()
                };
                let suh_g = read_f16(0, hidden);
                let svh_g = read_f16(2 * hidden, ff);
                let suh_u = read_f16(2 * (hidden + ff), hidden);
                let svh_u = read_f16(2 * (2 * hidden + ff), ff);
                let suh_d = read_f16(4 * (hidden + ff), ff);
                let svh_d = read_f16(4 * (hidden + ff) + 2 * ff, hidden);

                let g_out = stq_matvec_cpu(
                    xt,
                    &experts_blob[base..base + gu_mat_bytes],
                    &suh_g,
                    &svh_g,
                    ff,
                    hidden,
                );
                let u_out = stq_matvec_cpu(
                    xt,
                    &experts_blob[base + gu_mat_bytes..base + 2 * gu_mat_bytes],
                    &suh_u,
                    &svh_u,
                    ff,
                    hidden,
                );
                let h_act: Vec<f32> = g_out
                    .iter()
                    .zip(u_out.iter())
                    .map(|(&g, &u)| silu(g) * u)
                    .collect();
                let d_out_e = stq_matvec_cpu(
                    &h_act,
                    &experts_blob[base + 2 * gu_mat_bytes..base + 3 * gu_mat_bytes],
                    &suh_d,
                    &svh_d,
                    hidden,
                    ff,
                );
                for c in 0..hidden {
                    comb[c] += (wts[k] as f64) * (d_out_e[c] as f64);
                }
            }
            for c in 0..hidden {
                comb[c] += (shared_raw[tok * hidden + c] * sh_scale) as f64;
            }
            let mut y_tok: Vec<f32> = comb.iter().map(|&v| v as f32).collect();
            let d0: f32 = y_tok.iter().zip(u0.iter()).map(|(a, b)| a * b).sum();
            let d1: f32 = y_tok.iter().zip(u1.iter()).map(|(a, b)| a * b).sum();
            let p0 = 1.25 * (m_mat[0] * d0 + m_mat[1] * d1);
            let p1 = 1.25 * (m_mat[2] * d0 + m_mat[3] * d1);
            for c in 0..hidden {
                y_tok[c] -= p0 * u0[c] + p1 * u1[c];
                ref_out[tok * hidden + c] = y_tok[c];
            }
            for sc in 0..hc_count {
                let isc = inject_sc[tok * hc_count + sc];
                for c in 0..hidden {
                    ref_r[(tok * hc_count + sc) * hidden + c] += y_tok[c] * isc;
                }
            }
        }

        let cs_out = cos_sim(&gpu_out, &ref_out);
        let cs_r = cos_sim(&gpu_r, &ref_r);
        assert!(
            cs_out >= 0.9999 && cs_r >= 0.9999,
            "decode T={num_tokens} cos_sim out={cs_out} r={cs_r}"
        );
    }

    let pf_tokens = 160usize;
    let x_pf: Vec<f32> = (0..pf_tokens * hidden)
        .map(|_| lcg_f32(&mut seed))
        .collect();
    let d_x_pf = DevBuf::from_slice(&rt, &x_pf);
    let d_ids_pf = DevBuf::alloc(&rt, pf_tokens * top_k * 4);
    let d_w_pf = DevBuf::alloc(&rt, pf_tokens * top_k * 4);
    let d_sh_pf = DevBuf::alloc(&rt, pf_tokens * 4);
    let pf_rtr_scr = pf_tokens * num_experts * 4;
    let d_rtr_pf = DevBuf::alloc(&rt, pf_rtr_scr);
    kl.qwen4_moe_router_top8(
        rt.compute_stream,
        Qwen4MoeRouterTop8Params {
            x: d_x_pf.ptr,
            x_dtype: DType::F32,
            router_w: d_router.ptr,
            shexp_gate_w: d_shexp_gw.ptr,
            out_ids: d_ids_pf.ptr,
            out_weights: d_w_pf.ptr,
            out_shexp_scale: d_sh_pf.ptr,
            scratch: d_rtr_pf.ptr,
            scratch_bytes: pf_rtr_scr,
            num_tokens: pf_tokens as u32,
            hidden_size: hidden as u32,
            num_experts: num_experts as u32,
            top_k: top_k as u32,
            renorm: true,
            enable_pdl: false,
        },
    )
    .unwrap();

    let dec_scr_bytes = qwen4_stq_moe_decode_scratch_bytes(
        pf_tokens as u32,
        top_k as u32,
        hidden as u32,
        ff as u32,
    );
    let pf_scr_bytes = qwen4_stq_moe_prefill_scratch_bytes(
        pf_tokens as u32,
        top_k as u32,
        num_experts as u32,
        hidden as u32,
        ff as u32,
    );
    let d_pf_scr = DevBuf::alloc(&rt, pf_scr_bytes);
    let d_parts_pf = DevBuf::alloc(&rt, pf_tokens * top_k * hidden * 4);
    kl.qwen4_stq_moe_prefill(
        rt.compute_stream,
        Qwen4StqMoePrefillParams {
            x: d_x_pf.ptr,
            x_dtype: DType::F32,
            experts_base: d_experts.ptr,
            expert_ids: d_ids_pf.ptr,
            scratch: d_pf_scr.ptr,
            scratch_bytes: pf_scr_bytes,
            parts_out: d_parts_pf.ptr,
            num_tokens: pf_tokens as u32,
            num_experts: num_experts as u32,
            top_k: top_k as u32,
            hidden_size: hidden as u32,
            ff_size: ff as u32,
            expert_blob_bytes: expert_blob_bytes as u64,
            enable_pdl: false,
        },
    )
    .unwrap();
    rt.blocking_sync_compute().unwrap();
    let _ = dec_scr_bytes;

    let ids_host: Vec<u32> = d_ids_pf.to_vec(pf_tokens * top_k);
    let parts_pf_host: Vec<f32> = d_parts_pf.to_vec(pf_tokens * top_k * hidden);
    let mut ref_parts_pf = vec![0.0f32; pf_tokens * top_k * hidden];
    for task in 0..(pf_tokens * top_k) {
        let tok = task / top_k;
        let eid = ids_host[task] as usize;
        let xt = &x_pf[tok * hidden..(tok + 1) * hidden];
        let base = eid * expert_blob_bytes;
        let vec_base = base + 3 * gu_mat_bytes;
        let read_f16 = |byte_off: usize, n: usize| -> Vec<u16> {
            (0..n)
                .map(|i| {
                    u16::from_le_bytes([
                        experts_blob[vec_base + byte_off + i * 2],
                        experts_blob[vec_base + byte_off + i * 2 + 1],
                    ])
                })
                .collect()
        };
        let g_out = stq_matvec_cpu(
            xt,
            &experts_blob[base..base + gu_mat_bytes],
            &read_f16(0, hidden),
            &read_f16(2 * hidden, ff),
            ff,
            hidden,
        );
        let u_out = stq_matvec_cpu(
            xt,
            &experts_blob[base + gu_mat_bytes..base + 2 * gu_mat_bytes],
            &read_f16(2 * (hidden + ff), hidden),
            &read_f16(2 * (2 * hidden + ff), ff),
            ff,
            hidden,
        );
        let h_act: Vec<f32> = g_out
            .iter()
            .zip(u_out.iter())
            .map(|(&g, &u)| silu(g) * u)
            .collect();
        let d_out_e = stq_matvec_cpu(
            &h_act,
            &experts_blob[base + 2 * gu_mat_bytes..base + 3 * gu_mat_bytes],
            &read_f16(4 * (hidden + ff), ff),
            &read_f16(4 * (hidden + ff) + 2 * ff, hidden),
            hidden,
            ff,
        );
        ref_parts_pf[task * hidden..(task + 1) * hidden].copy_from_slice(&d_out_e);
    }
    let cs_pf = cos_sim(&parts_pf_host, &ref_parts_pf);
    assert!(
        cs_pf >= 0.9999,
        "STQ prefill grouped GEMM BM=64 cos_sim={cs_pf}"
    );
}

#[test]
fn qwen4_i8_gemv_and_tma_gemm_parity() {
    let Ok(rt) = CudaRuntime::new(0) else {
        return;
    };
    if !rt.info.is_sm120() {
        return;
    }
    let kl = KernelLibrary::load(&rt, None).unwrap();
    let mut seed = 0x1818_2026u64;

    for &(m, n, k, force_fb) in &[
        (1usize, 2048usize, 2048usize, false),
        (1usize, 8192usize, 1536usize, false),
        (8usize, 4096usize, 2048usize, false),
        (192usize, 512usize, 1024usize, false),
        (160usize, 384usize, 512usize, true),
    ] {
        let x: Vec<f32> = (0..m * k).map(|_| lcg_f32(&mut seed) * 1.5).collect();
        let w_f32: Vec<f32> = (0..n * k).map(|_| lcg_f32(&mut seed) * 0.5).collect();
        let mut w_codes = vec![0i8; n * k];
        let mut w_scale = vec![0.0f32; n];
        for r in 0..n {
            let amax = w_f32[r * k..(r + 1) * k]
                .iter()
                .map(|v| v.abs())
                .fold(0.0f32, f32::max);
            let sc = if amax > 0.0 { amax / 127.0 } else { 0.0 };
            let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
            w_scale[r] = sc;
            for c in 0..k {
                w_codes[r * k + c] = (w_f32[r * k + c] * inv).round().clamp(-127.0, 127.0) as i8;
            }
        }

        let d_x = DevBuf::from_slice(&rt, &x);
        let d_wc = DevBuf::from_slice(&rt, &w_codes);
        let d_ws = DevBuf::from_slice(&rt, &w_scale);
        let scr_bytes = qwen4_i8_quant_scratch_bytes(m as u32, k as u32);
        let d_scr = DevBuf::alloc(&rt, scr_bytes);
        let d_y = DevBuf::alloc(&rt, m * n * 4);

        if m <= 16 && !force_fb {
            kl.qwen4_i8_decode_gemv(
                rt.compute_stream,
                Qwen4I8DecodeGemvParams {
                    x: d_x.ptr,
                    x_dtype: DType::F32,
                    qx: 0,
                    a_scale: 0,
                    a_scale_stride: 0,
                    w_codes: d_wc.ptr,
                    w_scale: d_ws.ptr,
                    y: d_y.ptr,
                    y_dtype: DType::F32,
                    scratch: d_scr.ptr,
                    scratch_bytes: scr_bytes,
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    enable_pdl: false,
                },
            )
            .unwrap();
        } else {
            kl.qwen4_i8_prefill_gemm(
                rt.compute_stream,
                Qwen4I8PrefillGemmParams {
                    x: d_x.ptr,
                    x_dtype: DType::F32,
                    qx: 0,
                    a_scale: 0,
                    a_scale_stride: 0,
                    w_codes: d_wc.ptr,
                    w_scale: d_ws.ptr,
                    y: d_y.ptr,
                    y_dtype: DType::F32,
                    scratch: d_scr.ptr,
                    scratch_bytes: scr_bytes,
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    force_fallback: force_fb,
                    enable_pdl: false,
                },
            )
            .unwrap();
        }
        rt.blocking_sync_compute().unwrap();
        let gpu_y: Vec<f32> = d_y.to_vec(m * n);

        let mut ref_y = vec![0.0f32; m * n];
        for r_tok in 0..m {
            for col_w in 0..n {
                let mut acc = 0.0f32;
                for c in 0..k {
                    acc += x[r_tok * k + c] * (w_codes[col_w * k + c] as f32) * w_scale[col_w];
                }
                ref_y[r_tok * n + col_w] = acc;
            }
        }
        let cs = cos_sim(&gpu_y, &ref_y);
        assert!(
            cs >= 0.9999,
            "i8 gemm m={m} n={n} k={k} fb={force_fb} cos_sim={cs}"
        );
    }

    let m_sw = 4usize;
    let k_sw = 512usize;
    let gu: Vec<f32> = (0..m_sw * 2 * k_sw).map(|_| lcg_f32(&mut seed)).collect();
    let d_gu = DevBuf::from_slice(&rt, &gu);
    let d_q = DevBuf::alloc(&rt, m_sw * k_sw);
    let d_sc = DevBuf::alloc(&rt, (k_sw / 128) * m_sw * 4);
    kl.qwen4_swiglu_quantize_i8(
        rt.compute_stream,
        Qwen4SwigluQuantizeI8Params {
            gate_up: d_gu.ptr,
            in_dtype: DType::F32,
            up_offset: k_sw as u32,
            in_stride: (2 * k_sw) as u32,
            out_q: d_q.ptr,
            out_scale: d_sc.ptr,
            m_rows: m_sw as u32,
            m_padded: m_sw as u32,
            k_cols: k_sw as u32,
            enable_pdl: false,
        },
    )
    .unwrap();
    rt.blocking_sync_compute().unwrap();
    let q_host: Vec<i8> = d_q.to_vec(m_sw * k_sw);
    let sc_host: Vec<f32> = d_sc.to_vec((k_sw / 128) * m_sw);
    let mut deq = vec![0.0f32; m_sw * k_sw];
    let mut ref_sw = vec![0.0f32; m_sw * k_sw];
    for r in 0..m_sw {
        for c in 0..k_sw {
            ref_sw[r * k_sw + c] = silu(gu[r * 2 * k_sw + c]) * gu[r * 2 * k_sw + k_sw + c];
            deq[r * k_sw + c] = (q_host[r * k_sw + c] as f32) * sc_host[(c / 128) * m_sw + r];
        }
    }
    assert!(cos_sim(&deq, &ref_sw) >= 0.9999);
}

#[test]
fn qwen4_hc_fp8_ple_gdn_qsa_dflash2_parity() {
    let Ok(rt) = CudaRuntime::new(0) else {
        return;
    };
    if !rt.info.is_sm120() {
        return;
    }
    let kl = KernelLibrary::load(&rt, None).unwrap();
    let mut seed = 0x9c4e_2026u64;

    {
        let vocab = 32usize;
        let hidden = 128usize;
        let hc_count = 4usize;
        let n_blocks = hidden / 32;
        let mut table = vec![0u8; vocab * n_blocks * 34];
        for r in 0..vocab {
            for b in 0..n_blocks {
                let off = (r * n_blocks + b) * 34;
                let sc = f32_to_f16_bits(0.02 + 0.01 * (b as f32));
                table[off..off + 2].copy_from_slice(&sc.to_le_bytes());
                for j in 0..32 {
                    table[off + 2 + j] = ((lcg_u32(&mut seed) % 200) as i32 - 100) as i8 as u8;
                }
            }
        }
        let toks = [3u32, 17u32, 29u32];
        let d_tab = DevBuf::from_slice(&rt, &table);
        let d_toks = DevBuf::from_slice(&rt, &toks);
        let d_emb = DevBuf::alloc(&rt, toks.len() * hidden * 4);
        let d_rs = DevBuf::alloc(&rt, toks.len() * hc_count * hidden * 4);
        kl.qwen4_embed_q8_0(
            rt.compute_stream,
            Qwen4EmbedQ80Params {
                table_q8_0: d_tab.ptr,
                token_ids: d_toks.ptr,
                out_emb: d_emb.ptr,
                out_r_streams: d_rs.ptr,
                token_offset: 0,
                num_tokens: toks.len() as u32,
                hidden_size: hidden as u32,
                vocab_size: vocab as u32,
                hc_count: hc_count as u32,
                enable_pdl: false,
            },
        )
        .unwrap();
        let x_gemv: Vec<f32> = (0..toks.len() * hidden)
            .map(|_| lcg_f32(&mut seed))
            .collect();
        let d_xg = DevBuf::from_slice(&rt, &x_gemv);
        let d_yg = DevBuf::alloc(&rt, toks.len() * vocab * 4);
        kl.qwen4_q8_0_gemv(
            rt.compute_stream,
            Qwen4Q80GemvParams {
                x: d_xg.ptr,
                x_dtype: DType::F32,
                w_q8_0: d_tab.ptr,
                y: d_yg.ptr,
                y_dtype: DType::F32,
                m: toks.len() as u32,
                n: vocab as u32,
                k: hidden as u32,
                enable_pdl: false,
            },
        )
        .unwrap();
        rt.blocking_sync_compute().unwrap();
        let emb_gpu: Vec<f32> = d_emb.to_vec(toks.len() * hidden);
        let yg_gpu: Vec<f32> = d_yg.to_vec(toks.len() * vocab);

        let mut w_deq = vec![0.0f32; vocab * hidden];
        for r in 0..vocab {
            for b in 0..n_blocks {
                let off = (r * n_blocks + b) * 34;
                let sc = f16_bits_to_f32(u16::from_le_bytes([table[off], table[off + 1]]));
                for j in 0..32 {
                    w_deq[r * hidden + b * 32 + j] = sc * ((table[off + 2 + j] as i8) as f32);
                }
            }
        }
        let mut ref_emb = vec![0.0f32; toks.len() * hidden];
        let mut ref_yg = vec![0.0f32; toks.len() * vocab];
        for (ti, &tk) in toks.iter().enumerate() {
            ref_emb[ti * hidden..(ti + 1) * hidden]
                .copy_from_slice(&w_deq[(tk as usize) * hidden..((tk as usize) + 1) * hidden]);
            for r in 0..vocab {
                let mut acc = 0.0f32;
                for c in 0..hidden {
                    acc += x_gemv[ti * hidden + c] * w_deq[r * hidden + c];
                }
                ref_yg[ti * vocab + r] = acc;
            }
        }
        assert!(cos_sim(&emb_gpu, &ref_emb) >= 0.99999);
        assert!(cos_sim(&yg_gpu, &ref_yg) >= 0.99999);
    }

    for &m_hc in &[4usize, 96usize] {
        let hidden = 256usize;
        let hc_count = 4usize;
        let hc_dim = hc_count * hidden;
        let hc_lr = 64usize;
        let eps = 1e-6f32;

        let r_streams: Vec<f32> = (0..m_hc * hc_dim).map(|_| lcg_f32(&mut seed)).collect();
        let w_norm: Vec<f32> = (0..hc_dim)
            .map(|_| 0.8 + 0.4 * lcg_f32(&mut seed).abs())
            .collect();
        let gen_e4m3 = |s: &mut u64| -> u8 {
            loop {
                let b = (lcg_u32(s) & 0xff) as u8;
                if (b & 0x7f) != 0x7f {
                    return b;
                }
            }
        };
        let down_codes: Vec<u8> = (0..hc_lr * hc_dim).map(|_| gen_e4m3(&mut seed)).collect();
        let down_scales: Vec<u16> = (0..hc_lr)
            .map(|_| f32_to_bf16_bits(0.02 + 0.02 * lcg_f32(&mut seed).abs()))
            .collect();
        let up_codes: Vec<u8> = (0..hc_dim * hc_lr).map(|_| gen_e4m3(&mut seed)).collect();
        let up_scales: Vec<u16> = (0..hc_dim)
            .map(|_| f32_to_bf16_bits(0.03 + 0.02 * lcg_f32(&mut seed).abs()))
            .collect();
        let inject_bf16: Vec<u16> = (0..hc_count * hc_dim)
            .map(|_| f32_to_bf16_bits(lcg_f32(&mut seed) * 0.2))
            .collect();

        let d_rs = DevBuf::from_slice(&rt, &r_streams);
        let d_wn = DevBuf::from_slice(&rt, &w_norm);
        let d_dc = DevBuf::from_slice(&rt, &down_codes);
        let d_ds = DevBuf::from_slice(&rt, &down_scales);
        let d_uc = DevBuf::from_slice(&rt, &up_codes);
        let d_us = DevBuf::from_slice(&rt, &up_scales);
        let d_inj_w = DevBuf::from_slice(&rt, &inject_bf16);
        let scr_bytes =
            qwen4_hc_read_scratch_bytes(m_hc as u32, hidden as u32, hc_lr as u32, hc_count as u32);
        let d_scr = DevBuf::alloc(&rt, scr_bytes);
        let d_mixed = DevBuf::alloc(&rt, m_hc * hidden * 4);
        let d_isc = DevBuf::alloc(&rt, m_hc * hc_count * 4);

        kl.qwen4_hc_read(
            rt.compute_stream,
            Qwen4HcReadParams {
                r_streams: d_rs.ptr,
                w_norm: d_wn.ptr,
                down_codes: d_dc.ptr,
                down_scales: d_ds.ptr,
                up_codes: d_uc.ptr,
                up_scales: d_us.ptr,
                inject_bf16: d_inj_w.ptr,
                mixed_out: d_mixed.ptr,
                inject_scale_out: d_isc.ptr,
                scratch: d_scr.ptr,
                scratch_bytes: scr_bytes,
                num_tokens: m_hc as u32,
                hidden_size: hidden as u32,
                hc_lr: hc_lr as u32,
                hc_count: hc_count as u32,
                eps,
                enable_pdl: false,
            },
        )
        .unwrap();
        rt.blocking_sync_compute().unwrap();
        let gpu_mixed: Vec<f32> = d_mixed.to_vec(m_hc * hidden);
        let gpu_isc: Vec<f32> = d_isc.to_vec(m_hc * hc_count);

        let mut ref_mixed = vec![0.0f32; m_hc * hidden];
        let mut ref_isc = vec![0.0f32; m_hc * hc_count];
        for tok in 0..m_hc {
            let mut xn = vec![0.0f32; hc_dim];
            for c in 0..hc_count {
                let mut sq = 0.0f32;
                for d in 0..hidden {
                    let v = r_streams[tok * hc_dim + c * hidden + d];
                    sq += v * v;
                }
                let inv = 1.0 / (sq / (hidden as f32) + eps).sqrt();
                for d in 0..hidden {
                    xn[c * hidden + d] =
                        r_streams[tok * hc_dim + c * hidden + d] * inv * w_norm[c * hidden + d];
                }
            }
            let mut lo = vec![0.0f32; hc_lr];
            for r in 0..hc_lr {
                let mut acc = 0.0f32;
                for k in 0..hc_dim {
                    acc += e4m3_to_f32(down_codes[r * hc_dim + k]) * xn[k];
                }
                lo[r] = silu(acc * bf16_bits_to_f32(down_scales[r]) / (hc_count as f32));
            }
            for c in 0..hc_count {
                let mut inj_acc = 0.0f32;
                for k in 0..hc_dim {
                    inj_acc += bf16_bits_to_f32(inject_bf16[c * hc_dim + k]) * xn[k];
                }
                ref_isc[tok * hc_count + c] = 2.0 * sigmoid(inj_acc / (hc_count as f32));
                for d in 0..hidden {
                    let row = c * hidden + d;
                    let mut up_acc = 0.0f32;
                    for r in 0..hc_lr {
                        up_acc += e4m3_to_f32(up_codes[row * hc_lr + r]) * lo[r];
                    }
                    let gate = sigmoid(up_acc * bf16_bits_to_f32(up_scales[row]));
                    ref_mixed[tok * hidden + d] += xn[row] * gate / (hc_count as f32);
                }
            }
        }
        assert!(
            cos_sim(&gpu_mixed, &ref_mixed) >= 0.9999,
            "hc_read m={m_hc} mixed cos_sim={}",
            cos_sim(&gpu_mixed, &ref_mixed)
        );
        assert!(
            cos_sim(&gpu_isc, &ref_isc) >= 0.9999,
            "hc_read m={m_hc} inject_scale cos_sim={}",
            cos_sim(&gpu_isc, &ref_isc)
        );

        kl.qwen4_hc_write_abl(
            rt.compute_stream,
            Qwen4HcWriteAblParams {
                block_in: d_mixed.ptr,
                in_dtype: DType::F32,
                abl_slot: 0,
                abl_layer: 0,
                abl_site: 0,
                abl_scale_override: -1.0,
                inject_scale: d_isc.ptr,
                r_streams: d_rs.ptr,
                num_tokens: m_hc as u32,
                hidden_size: hidden as u32,
                hc_count: hc_count as u32,
                enable_pdl: false,
            },
        )
        .unwrap();
        rt.blocking_sync_compute().unwrap();
        let gpu_rs_after: Vec<f32> = d_rs.to_vec(m_hc * hc_dim);
        let mut ref_rs_after = r_streams.clone();
        for tok in 0..m_hc {
            for c in 0..hc_count {
                let isc = ref_isc[tok * hc_count + c];
                for d in 0..hidden {
                    ref_rs_after[tok * hc_dim + c * hidden + d] +=
                        ref_mixed[tok * hidden + d] * isc;
                }
            }
        }
        assert!(cos_sim(&gpu_rs_after, &ref_rs_after) >= 0.9999);
    }

    {
        let ple_heads = 4usize;
        let ple_hd = 64usize;
        let ple_dim = ple_heads * ple_hd;
        let head_vocabs = [17u64, 19u64, 23u64, 29u64];
        let mut head_offsets = [0u64; 4];
        let mut total_rows = 0u64;
        for h in 0..4 {
            head_offsets[h] = total_rows;
            total_rows += head_vocabs[h];
        }
        let mults = [42101u64, 57601u64, 72533u64];
        let row_bytes = (ple_hd / 32) * 18;
        let mut ple_tab = vec![0u8; (total_rows as usize) * row_bytes];
        for r in 0..(total_rows as usize) {
            for b in 0..(ple_hd / 32) {
                let off = r * row_bytes + b * 18;
                let sc = f32_to_f16_bits(0.05);
                ple_tab[off..off + 2].copy_from_slice(&sc.to_le_bytes());
                for j in 0..16 {
                    ple_tab[off + 2 + j] = (lcg_u32(&mut seed) & 0xff) as u8;
                }
            }
        }
        let toks = [5u32, 99u32, 12u32, 7u32];
        let prev_init = [3i32, 4i32];
        let d_ptab = DevBuf::from_slice(&rt, &ple_tab);
        let d_ptoks = DevBuf::from_slice(&rt, &toks);
        let d_prev = DevBuf::from_slice(&rt, &prev_init);
        let d_mult = DevBuf::from_slice(&rt, &mults);
        let d_hv = DevBuf::from_slice(&rt, &head_vocabs);
        let d_ho = DevBuf::from_slice(&rt, &head_offsets);
        let d_pemb = DevBuf::alloc(&rt, toks.len() * ple_dim * 4);
        kl.qwen4_ple_ngram_gather(
            rt.compute_stream,
            Qwen4PleNgramGatherParams {
                ple_table: d_ptab.ptr,
                token_ids: d_ptoks.ptr,
                prev_tokens: d_prev.ptr,
                multipliers: d_mult.ptr,
                head_vocab_sizes: d_hv.ptr,
                head_offsets: d_ho.ptr,
                out_ple_emb: d_pemb.ptr,
                token_offset: 0,
                num_tokens: toks.len() as u32,
                ple_head_dim: ple_hd as u32,
                ple_num_heads: ple_heads as u32,
                ple_eos_id: 99,
                advance_prev: true,
                enable_pdl: false,
            },
        )
        .unwrap();
        rt.blocking_sync_compute().unwrap();
        let gpu_pemb: Vec<f32> = d_pemb.to_vec(toks.len() * ple_dim);
        let gpu_prev: Vec<i32> = d_prev.to_vec(2);
        assert_eq!(gpu_prev, vec![12i32, 7i32]);

        let cb: [i32; 16] = [
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
        ];
        let mut ref_pemb = vec![0.0f32; toks.len() * ple_dim];
        for ti in 0..toks.len() {
            let cur = toks[ti] as i32;
            let p1 = if ti >= 1 {
                toks[ti - 1] as i32
            } else {
                prev_init[1]
            };
            let p2 = if ti >= 2 {
                toks[ti - 2] as i32
            } else if ti == 1 {
                prev_init[1]
            } else {
                prev_init[0]
            };
            let cut1 = p1 < 0 || p1 == 99;
            let c1 = if cut1 { 99u64 } else { p1 as u64 };
            let cut2 = cut1 || p2 < 0 || p2 == 99;
            let c2 = if cut2 { 99u64 } else { p2 as u64 };
            let mix2 = ((cur as u64).wrapping_mul(mults[0])) ^ (c1.wrapping_mul(mults[1]));
            let mix3 = mix2 ^ (c2.wrapping_mul(mults[2]));
            for h in 0..4 {
                let mx = if h < 2 { mix2 } else { mix3 };
                let row = ((mx % head_vocabs[h]) + head_offsets[h]) as usize;
                for b in 0..(ple_hd / 32) {
                    let off = row * row_bytes + b * 18;
                    let sc = f16_bits_to_f32(u16::from_le_bytes([ple_tab[off], ple_tab[off + 1]]));
                    for j in 0..32 {
                        let qb = ple_tab[off + 2 + (j & 15)];
                        let nib = if j < 16 { qb & 15 } else { qb >> 4 } as usize;
                        ref_pemb[ti * ple_dim + h * ple_hd + b * 32 + j] = sc * (cb[nib] as f32);
                    }
                }
            }
        }
        assert!(cos_sim(&gpu_pemb, &ref_pemb) >= 0.999999);
    }

    {
        let m_ple = 12usize;
        let hidden = 128usize;
        let hc_count = 4usize;
        let hc_dim = hc_count * hidden;
        let eps = 1e-6f32;
        let ple_k: Vec<f32> = (0..m_ple * hc_dim).map(|_| lcg_f32(&mut seed)).collect();
        let ple_v: Vec<f32> = (0..m_ple * hidden).map(|_| lcg_f32(&mut seed)).collect();
        let nk: Vec<f32> = (0..hc_dim)
            .map(|_| 0.7 + 0.5 * lcg_f32(&mut seed).abs())
            .collect();
        let nq: Vec<f32> = (0..hc_dim)
            .map(|_| 0.7 + 0.5 * lcg_f32(&mut seed).abs())
            .collect();
        let nc: Vec<f32> = (0..hc_dim)
            .map(|_| 0.7 + 0.5 * lcg_f32(&mut seed).abs())
            .collect();
        let cw_f16: Vec<u16> = (0..hc_dim * 4)
            .map(|_| f32_to_f16_bits(lcg_f32(&mut seed) * 0.3))
            .collect();
        let mut hist_ref: Vec<f32> = (0..hc_dim * 9).map(|_| lcg_f32(&mut seed) * 0.2).collect();
        let mut r_ref: Vec<f32> = (0..m_ple * hc_dim).map(|_| lcg_f32(&mut seed)).collect();

        let d_pk = DevBuf::from_slice(&rt, &ple_k);
        let d_pv = DevBuf::from_slice(&rt, &ple_v);
        let d_nk = DevBuf::from_slice(&rt, &nk);
        let d_nq = DevBuf::from_slice(&rt, &nq);
        let d_nc = DevBuf::from_slice(&rt, &nc);
        let d_cw = DevBuf::from_slice(&rt, &cw_f16);
        let d_hist = DevBuf::from_slice(&rt, &hist_ref);
        let d_r = DevBuf::from_slice(&rt, &r_ref);
        let d_nscr = DevBuf::alloc(&rt, m_ple * hc_dim * 4);

        kl.qwen4_ple_gate_conv(
            rt.compute_stream,
            Qwen4PleGateConvParams {
                ple_key_proj: d_pk.ptr,
                ple_val_proj: d_pv.ptr,
                norm_key_w: d_nk.ptr,
                norm_query_w: d_nq.ptr,
                norm_conv_w: d_nc.ptr,
                conv1d_f16: d_cw.ptr,
                ple_hist: d_hist.ptr,
                r_streams: d_r.ptr,
                norm_seq_scratch: d_nscr.ptr,
                num_tokens: m_ple as u32,
                hidden_size: hidden as u32,
                hc_count: hc_count as u32,
                eps,
                enable_pdl: false,
            },
        )
        .unwrap();
        rt.blocking_sync_compute().unwrap();
        let gpu_r: Vec<f32> = d_r.to_vec(m_ple * hc_dim);
        let gpu_hist: Vec<f32> = d_hist.to_vec(hc_dim * 9);

        let mut norm_seq = vec![0.0f32; m_ple * hc_dim];
        for c in 0..hc_count {
            for t in 0..m_ple {
                let base = t * hc_dim + c * hidden;
                let w_off = c * hidden;
                let sq_k: f32 = (0..hidden).map(|d| ple_k[base + d].powi(2)).sum();
                let sq_q: f32 = (0..hidden).map(|d| r_ref[base + d].powi(2)).sum();
                let ik = 1.0 / (sq_k / (hidden as f32) + eps).sqrt();
                let iq = 1.0 / (sq_q / (hidden as f32) + eps).sqrt();
                let mut dot = 0.0f32;
                for d in 0..hidden {
                    dot += (ple_k[base + d] * ik * nk[w_off + d])
                        * (r_ref[base + d] * iq * nq[w_off + d]);
                }
                let s = dot / (hidden as f32).sqrt();
                let mag = s.abs().max(eps).sqrt();
                let gate = sigmoid(if s < 0.0 { -mag } else { mag });
                let sq_c: f32 = (0..hidden)
                    .map(|d| (ple_v[t * hidden + d] * gate).powi(2))
                    .sum();
                let ic = 1.0 / (sq_c / (hidden as f32) + eps).sqrt();
                for d in 0..hidden {
                    let ch = w_off + d;
                    let gv = ple_v[t * hidden + d] * gate;
                    let nv = gv * ic * nc[ch];
                    norm_seq[t * hc_dim + ch] = nv;
                    let t0 = if t >= 9 {
                        norm_seq[(t - 9) * hc_dim + ch]
                    } else {
                        hist_ref[ch * 9 + t]
                    };
                    let t1 = if t >= 6 {
                        norm_seq[(t - 6) * hc_dim + ch]
                    } else {
                        hist_ref[ch * 9 + t + 3]
                    };
                    let t2 = if t >= 3 {
                        norm_seq[(t - 3) * hc_dim + ch]
                    } else {
                        hist_ref[ch * 9 + t + 6]
                    };
                    let cv = t0 * f16_bits_to_f32(cw_f16[ch * 4])
                        + t1 * f16_bits_to_f32(cw_f16[ch * 4 + 1])
                        + t2 * f16_bits_to_f32(cw_f16[ch * 4 + 2])
                        + nv * f16_bits_to_f32(cw_f16[ch * 4 + 3]);
                    r_ref[base + d] += gv + silu(cv);
                }
            }
            for d in 0..hidden {
                let ch = c * hidden + d;
                let old = hist_ref[ch * 9..ch * 9 + 9].to_vec();
                for r in 0..9 {
                    let virt = m_ple + r;
                    hist_ref[ch * 9 + r] = if virt < 9 {
                        old[virt]
                    } else {
                        norm_seq[(virt - 9) * hc_dim + ch]
                    };
                }
            }
        }
        assert!(cos_sim(&gpu_r, &r_ref) >= 0.99999);
        assert!(cos_sim(&gpu_hist, &hist_ref) >= 0.99999);
    }

    {
        let t_gdn = 7usize;
        let hidden = 256usize;
        let nk = 2usize;
        let nv = 4usize;
        let hd = 128usize;
        let conv_cols = (2 * nk + nv) * hd;
        let eps = 1e-6f32;
        let x: Vec<f32> = (0..t_gdn * hidden).map(|_| lcg_f32(&mut seed)).collect();
        let qkv_z: Vec<f32> = (0..t_gdn * (conv_cols + nv * hd))
            .map(|_| lcg_f32(&mut seed))
            .collect();
        let conv_w: Vec<f32> = (0..conv_cols * 4)
            .map(|_| lcg_f32(&mut seed) * 0.4)
            .collect();
        let mut conv_hist_ref: Vec<f32> = (0..conv_cols * 3)
            .map(|_| lcg_f32(&mut seed) * 0.2)
            .collect();
        let w_alpha: Vec<u16> = (0..nv * hidden)
            .map(|_| f32_to_bf16_bits(lcg_f32(&mut seed) * 0.3))
            .collect();
        let w_beta: Vec<u16> = (0..nv * hidden)
            .map(|_| f32_to_bf16_bits(lcg_f32(&mut seed) * 0.3))
            .collect();
        let dt_bias: Vec<f32> = (0..nv).map(|_| lcg_f32(&mut seed) * 0.2).collect();
        let ssm_a: Vec<f32> = (0..nv)
            .map(|_| -0.2 - 0.5 * lcg_f32(&mut seed).abs())
            .collect();
        let ssm_norm: Vec<f32> = (0..hd)
            .map(|_| 0.8 + 0.4 * lcg_f32(&mut seed).abs())
            .collect();
        let mut s_ref: Vec<f32> = (0..nv * hd * hd)
            .map(|_| lcg_f32(&mut seed) * 0.05)
            .collect();

        let d_x = DevBuf::from_slice(&rt, &x);
        let d_qkvz = DevBuf::from_slice(&rt, &qkv_z);
        let d_cw = DevBuf::from_slice(&rt, &conv_w);
        let d_ch = DevBuf::from_slice(&rt, &conv_hist_ref);
        let d_cout = DevBuf::alloc(&rt, t_gdn * conv_cols * 4);
        let d_wa = DevBuf::from_slice(&rt, &w_alpha);
        let d_wb = DevBuf::from_slice(&rt, &w_beta);
        let d_dtb = DevBuf::from_slice(&rt, &dt_bias);
        let d_sa = DevBuf::from_slice(&rt, &ssm_a);
        let d_gate = DevBuf::alloc(&rt, t_gdn * nv * 4);
        let d_beta = DevBuf::alloc(&rt, t_gdn * nv * 4);
        let d_snorm = DevBuf::from_slice(&rt, &ssm_norm);
        let d_s = DevBuf::from_slice(&rt, &s_ref);
        let d_y = DevBuf::alloc(&rt, t_gdn * nv * hd * 4);

        let stride = conv_cols + nv * hd;
        kl.qwen4_gdn_conv_prep(
            rt.compute_stream,
            Qwen4GdnConvPrepParams {
                qkv_in: d_qkvz.ptr,
                qkv_stride: stride as u32,
                conv_w: d_cw.ptr,
                conv_hist: d_ch.ptr,
                conv_out: d_cout.ptr,
                num_tokens: t_gdn as u32,
                conv_channels: conv_cols as u32,
                qk_heads_total: (2 * nk) as u32,
                eps,
                enable_pdl: false,
            },
        )
        .unwrap();
        kl.qwen4_gdn_alpha_beta(
            rt.compute_stream,
            Qwen4GdnAlphaBetaParams {
                x: d_x.ptr,
                x_dtype: DType::F32,
                w_alpha: d_wa.ptr,
                w_beta: d_wb.ptr,
                dt_bias: d_dtb.ptr,
                ssm_a: d_sa.ptr,
                gate_out: d_gate.ptr,
                beta_out: d_beta.ptr,
                num_tokens: t_gdn as u32,
                hidden_size: hidden as u32,
                num_v_heads: nv as u32,
                enable_pdl: false,
            },
        )
        .unwrap();
        kl.qwen4_gdn_scan(
            rt.compute_stream,
            Qwen4GdnScanParams {
                conv_qkv: d_cout.ptr,
                z_in: d_qkvz.ptr,
                z_offset: conv_cols as u32,
                z_stride: stride as u32,
                gate_in: d_gate.ptr,
                beta_in: d_beta.ptr,
                ssm_norm_w: d_snorm.ptr,
                s_state: d_s.ptr,
                y_out: d_y.ptr,
                num_tokens: t_gdn as u32,
                num_k_heads: nk as u32,
                num_v_heads: nv as u32,
                eps,
                enable_pdl: false,
            },
        )
        .unwrap();
        rt.blocking_sync_compute().unwrap();
        let gpu_y: Vec<f32> = d_y.to_vec(t_gdn * nv * hd);
        let gpu_s: Vec<f32> = d_s.to_vec(nv * hd * hd);

        let mut conv_ref = vec![0.0f32; t_gdn * conv_cols];
        for t in 0..t_gdn {
            for ch in 0..conv_cols {
                let xv = qkv_z[t * stride + ch];
                let sum = conv_hist_ref[ch * 3] * conv_w[ch * 4]
                    + conv_hist_ref[ch * 3 + 1] * conv_w[ch * 4 + 1]
                    + conv_hist_ref[ch * 3 + 2] * conv_w[ch * 4 + 2]
                    + xv * conv_w[ch * 4 + 3];
                conv_hist_ref[ch * 3] = conv_hist_ref[ch * 3 + 1];
                conv_hist_ref[ch * 3 + 1] = conv_hist_ref[ch * 3 + 2];
                conv_hist_ref[ch * 3 + 2] = xv;
                conv_ref[t * conv_cols + ch] = silu(sum);
            }
            for hb in 0..(2 * nk) {
                let sl = &mut conv_ref[t * conv_cols + hb * hd..t * conv_cols + (hb + 1) * hd];
                let ss: f32 = sl.iter().map(|v| v * v).sum();
                let inv = 1.0 / (ss + eps).sqrt();
                for v in sl {
                    *v *= inv;
                }
            }
        }
        let mut ref_y = vec![0.0f32; t_gdn * nv * hd];
        for t in 0..t_gdn {
            for hv in 0..nv {
                let hk = hv % nk;
                let mut a_dot = 0.0f32;
                let mut b_dot = 0.0f32;
                for c in 0..hidden {
                    a_dot += x[t * hidden + c] * bf16_bits_to_f32(w_alpha[hv * hidden + c]);
                    b_dot += x[t * hidden + c] * bf16_bits_to_f32(w_beta[hv * hidden + c]);
                }
                let g = (softplus(a_dot + dt_bias[hv]) * ssm_a[hv]).exp();
                let beta = sigmoid(b_dot);
                let q = &conv_ref[t * conv_cols + hk * hd..t * conv_cols + (hk + 1) * hd];
                let k = &conv_ref
                    [t * conv_cols + nk * hd + hk * hd..t * conv_cols + nk * hd + (hk + 1) * hd];
                let v = &conv_ref[t * conv_cols + 2 * nk * hd + hv * hd
                    ..t * conv_cols + 2 * nk * hd + (hv + 1) * hd];
                let sh = &mut s_ref[hv * hd * hd..(hv + 1) * hd * hd];
                let mut out_col = vec![0.0f32; hd];
                for col in 0..hd {
                    let mut kv = 0.0f32;
                    for r in 0..hd {
                        kv += sh[r * hd + col] * k[r];
                    }
                    let delta = (v[col] - g * kv) * beta;
                    let mut o = 0.0f32;
                    for r in 0..hd {
                        sh[r * hd + col] = g * sh[r * hd + col] + k[r] * delta;
                        o += sh[r * hd + col] * q[r];
                    }
                    out_col[col] = o / (128.0f32).sqrt();
                }
                let ss: f32 = out_col.iter().map(|val| val * val).sum();
                let ns = 1.0 / (ss / 128.0 + eps).sqrt();
                for col in 0..hd {
                    let zz = qkv_z[t * stride + conv_cols + hv * hd + col];
                    ref_y[(t * nv + hv) * hd + col] =
                        out_col[col] * ns * ssm_norm[col] * sigmoid(zz);
                }
            }
        }
        assert!(cos_sim(&gpu_y, &ref_y) >= 0.99999);
        assert!(cos_sim(&gpu_s, &s_ref) >= 0.99999);
    }

    {
        let n_kv = 26usize;
        let nq_h = 8usize;
        let nkv_h = 1usize;
        let idx_h = 4usize;
        let row_stride = nq_h * 512 + nkv_h * 256 + nkv_h * 256 + idx_h * 128 + 128;
        let eps = 1e-6f32;
        let rope_theta = 10_000_000.0f32;
        let qkv_all: Vec<f32> = (0..n_kv * row_stride).map(|_| lcg_f32(&mut seed)).collect();
        let q_norm: Vec<f32> = (0..256)
            .map(|_| 0.8 + 0.4 * lcg_f32(&mut seed).abs())
            .collect();
        let k_norm: Vec<f32> = (0..256)
            .map(|_| 0.8 + 0.4 * lcg_f32(&mut seed).abs())
            .collect();
        let iq_norm: Vec<f32> = (0..128)
            .map(|_| 0.8 + 0.4 * lcg_f32(&mut seed).abs())
            .collect();
        let ik_norm: Vec<f32> = (0..128)
            .map(|_| 0.8 + 0.4 * lcg_f32(&mut seed).abs())
            .collect();
        let mut mrope_pos3 = Vec::with_capacity(n_kv * 3);
        for p in 0..n_kv {
            mrope_pos3.push(p as i32);
            mrope_pos3.push((p + 2) as i32);
            mrope_pos3.push((p + 5) as i32);
        }

        let cell_stride = hybrid_kv_cell_bytes(HybridKvFormat::Int8, nkv_h as u32, 256) as u64;
        let d_qkv = DevBuf::from_slice(&rt, &qkv_all);
        let d_qn = DevBuf::from_slice(&rt, &q_norm);
        let d_kn = DevBuf::from_slice(&rt, &k_norm);
        let d_iqn = DevBuf::from_slice(&rt, &iq_norm);
        let d_ikn = DevBuf::from_slice(&rt, &ik_norm);
        let d_mrope = DevBuf::from_slice(&rt, &mrope_pos3);
        let d_qrot = DevBuf::alloc(&rt, n_kv * nq_h * 256 * 2);
        let d_qgate = DevBuf::alloc(&rt, n_kv * nq_h * 256 * 2);
        let d_kc = DevBuf::alloc(&rt, n_kv * (cell_stride as usize));
        let d_vc = DevBuf::alloc(&rt, n_kv * (cell_stride as usize));
        let d_itail = DevBuf::alloc(&rt, 3 * 128 * 4);
        let d_ipool = DevBuf::alloc(&rt, 16 * 128 * 4);
        let d_iqrot = DevBuf::alloc(&rt, n_kv * idx_h * 128 * 4);

        let q_off = 0u32;
        let k_off = (nq_h * 512) as u32;
        let v_off = k_off + (nkv_h * 256) as u32;
        let iq_off = v_off + (nkv_h * 256) as u32;
        let ik_off = iq_off + (idx_h * 128) as u32;

        kl.qwen4_qsa_prep_kv_append(
            rt.compute_stream,
            Qwen4QsaPrepKvAppendParams {
                qkv_in: d_qkv.ptr,
                q_offset: q_off,
                k_offset: k_off,
                v_offset: v_off,
                row_stride: row_stride as u32,
                q_norm_w: d_qn.ptr,
                k_norm_w: d_kn.ptr,
                positions_dev: 0,
                mrope_pos3_dev: d_mrope.ptr,
                q_rot_bf16: d_qrot.ptr,
                q_gate_bf16: d_qgate.ptr,
                k_cache: d_kc.ptr,
                v_cache: d_vc.ptr,
                num_tokens: n_kv as u32,
                num_q_heads: nq_h as u32,
                num_kv_heads: nkv_h as u32,
                start_pos: 0,
                kv_cell_stride: cell_stride,
                eps,
                rope_theta,
                enable_pdl: false,
            },
        )
        .unwrap();
        kl.qwen4_qsa_indexer_prep(
            rt.compute_stream,
            Qwen4QsaIndexerPrepParams {
                qkv_in: d_qkv.ptr,
                idx_q_offset: iq_off,
                idx_k_offset: ik_off,
                row_stride: row_stride as u32,
                idx_q_norm_w: d_iqn.ptr,
                idx_k_norm_w: d_ikn.ptr,
                positions_dev: 0,
                mrope_pos3_dev: d_mrope.ptr,
                idx_tail_raw: d_itail.ptr,
                idx_pooled_k: d_ipool.ptr,
                idx_q_rot_out: d_iqrot.ptr,
                num_tokens: n_kv as u32,
                idx_heads: idx_h as u32,
                start_pos: 0,
                eps,
                rope_theta,
                enable_pdl: false,
            },
        )
        .unwrap();

        let top_k_cells = 12u32;
        let sel_stride = 16u32;
        let max_blocks = 16u32;
        let d_bscores = DevBuf::alloc(&rt, n_kv * (max_blocks as usize) * 4);
        let d_sel_cells = DevBuf::alloc(&rt, n_kv * (sel_stride as usize) * 4);
        let d_sel_cnts = DevBuf::alloc(&rt, n_kv * 4);
        kl.qwen4_qsa_indexer_select(
            rt.compute_stream,
            Qwen4QsaIndexerSelectParams {
                idx_q_rot: d_iqrot.ptr,
                idx_pooled_k: d_ipool.ptr,
                positions_dev: 0,
                block_scores_scratch: d_bscores.ptr,
                sel_cells_out: d_sel_cells.ptr,
                sel_counts_out: d_sel_cnts.ptr,
                num_queries: n_kv as u32,
                idx_heads: idx_h as u32,
                start_pos: 0,
                max_blocks_stride: max_blocks,
                top_k_cells,
                sel_stride,
                enable_pdl: false,
            },
        )
        .unwrap();

        let d_attn_out = DevBuf::alloc(&rt, n_kv * nq_h * 256 * 4);
        kl.qwen4_qsa_indexed_attn(
            rt.compute_stream,
            Qwen4QsaIndexedAttnParams {
                q_bf16: d_qrot.ptr,
                gate_bf16: d_qgate.ptr,
                k_cache: d_kc.ptr,
                v_cache: d_vc.ptr,
                sel_cells: d_sel_cells.ptr,
                sel_counts: d_sel_cnts.ptr,
                out: d_attn_out.ptr,
                out_dtype: DType::F32,
                num_queries: n_kv as u32,
                num_q_heads: nq_h as u32,
                num_kv_heads: nkv_h as u32,
                kv_cell_stride: cell_stride,
                sel_stride,
                scale: 1.0 / (256.0f32).sqrt(),
                enable_pdl: false,
            },
        )
        .unwrap();
        rt.blocking_sync_compute().unwrap();

        let sel_cells_gpu: Vec<u32> = d_sel_cells.to_vec(n_kv * (sel_stride as usize));
        let sel_cnts_gpu: Vec<u32> = d_sel_cnts.to_vec(n_kv);
        let attn_gpu: Vec<f32> = d_attn_out.to_vec(n_kv * nq_h * 256);

        let mrope_apply = |vec: &mut [f32], pos: usize| {
            let p3 = &mrope_pos3[pos * 3..pos * 3 + 3];
            let orig = vec[0..64].to_vec();
            for pair in 0..32usize {
                let rp = p3[pair % 3] as f64;
                let freq = rope_theta.powf(-2.0 * (pair as f32) / 64.0) as f64;
                let ang = rp * freq;
                let sn = ang.sin() as f32;
                let cs = ang.cos() as f32;
                vec[pair] = orig[pair] * cs - orig[pair + 32] * sn;
                vec[pair + 32] = orig[pair + 32] * cs + orig[pair] * sn;
            }
        };

        let mut k_ref = vec![0.0f32; n_kv * 256];
        let mut v_ref = vec![0.0f32; n_kv * 256];
        let mut q_ref = vec![0.0f32; n_kv * nq_h * 256];
        let mut g_ref = vec![0.0f32; n_kv * nq_h * 256];
        let mut iq_ref = vec![0.0f32; n_kv * idx_h * 128];
        let mut ik_raw = vec![0.0f32; n_kv * 128];

        for t in 0..n_kv {
            let row = &qkv_all[t * row_stride..(t + 1) * row_stride];
            for h in 0..nq_h {
                let mut qv = row[h * 512..h * 512 + 256].to_vec();
                let gv = &row[h * 512 + 256..h * 512 + 512];
                for d in 0..256 {
                    g_ref[(t * nq_h + h) * 256 + d] = bf16_bits_to_f32(f32_to_bf16_bits(gv[d]));
                }
                let sq: f32 = qv.iter().map(|v| v * v).sum();
                let inv = 1.0 / (sq / 256.0 + eps).sqrt();
                for d in 0..256 {
                    qv[d] *= inv * q_norm[d];
                }
                mrope_apply(&mut qv, t);
                for d in 0..256 {
                    q_ref[(t * nq_h + h) * 256 + d] = bf16_bits_to_f32(f32_to_bf16_bits(qv[d]));
                }
            }
            let mut kv = row[(k_off as usize)..(k_off as usize) + 256].to_vec();
            let sq_k: f32 = kv.iter().map(|v| v * v).sum();
            let inv_k = 1.0 / (sq_k / 256.0 + eps).sqrt();
            for d in 0..256 {
                kv[d] *= inv_k * k_norm[d];
            }
            mrope_apply(&mut kv, t);
            for g64 in 0..4 {
                let sl = &kv[g64 * 64..(g64 + 1) * 64];
                let amax = sl.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let sc =
                    f16_bits_to_f32(f32_to_f16_bits(if amax > 0.0 { amax / 127.0 } else { 0.0 }));
                let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
                for j in 0..64 {
                    let q8 = (sl[j] * inv).round().clamp(-127.0, 127.0) as i8;
                    k_ref[t * 256 + g64 * 64 + j] = (q8 as f32) * sc;
                }
            }
            let vv = &row[(v_off as usize)..(v_off as usize) + 256];
            for g64 in 0..4 {
                let sl = &vv[g64 * 64..(g64 + 1) * 64];
                let amax = sl.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let sc =
                    f16_bits_to_f32(f32_to_f16_bits(if amax > 0.0 { amax / 127.0 } else { 0.0 }));
                let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
                for j in 0..64 {
                    let q8 = (sl[j] * inv).round().clamp(-127.0, 127.0) as i8;
                    v_ref[t * 256 + g64 * 64 + j] = (q8 as f32) * sc;
                }
            }
            for h in 0..idx_h {
                let mut iqv =
                    row[(iq_off as usize) + h * 128..(iq_off as usize) + (h + 1) * 128].to_vec();
                let sq: f32 = iqv.iter().map(|v| v * v).sum();
                let inv = 1.0 / (sq / 128.0 + eps).sqrt();
                for d in 0..128 {
                    iqv[d] *= inv * iq_norm[d];
                }
                mrope_apply(&mut iqv, t);
                iq_ref[(t * idx_h + h) * 128..(t * idx_h + h + 1) * 128].copy_from_slice(&iqv);
            }
            ik_raw[t * 128..(t + 1) * 128]
                .copy_from_slice(&row[(ik_off as usize)..(ik_off as usize) + 128]);
        }

        let n_full_blocks = n_kv / 4;
        let mut pooled_ref = vec![0.0f32; n_full_blocks * 128];
        for b in 0..n_full_blocks {
            let mut mk = vec![0.0f32; 128];
            for j in 0..4 {
                for d in 0..128 {
                    mk[d] += 0.25 * ik_raw[(b * 4 + j) * 128 + d];
                }
            }
            let sq: f32 = mk.iter().map(|v| v * v).sum();
            let inv = 1.0 / (sq / 128.0 + eps).sqrt();
            for d in 0..128 {
                mk[d] *= inv * ik_norm[d];
            }
            mrope_apply(&mut mk, b * 4);
            pooled_ref[b * 128..(b + 1) * 128].copy_from_slice(&mk);
        }

        let mut attn_ref = vec![0.0f32; n_kv * nq_h * 256];
        let max_w = (top_k_cells + 3) as usize;
        for q_i in 0..n_kv {
            let cur_nkv = q_i + 1;
            let sel: Vec<usize> = if cur_nkv <= max_w {
                (0..cur_nkv).collect()
            } else {
                let nb = cur_nkv / 4;
                let tail_s = nb * 4;
                let tail_c = cur_nkv - tail_s;
                let rem_cells = max_w - tail_c;
                let need_b = rem_cells.div_ceil(4);
                let part_last = rem_cells & 3;
                let mut b_sc: Vec<(f32, usize)> = (0..nb)
                    .map(|b| {
                        let mut tot = 0.0f32;
                        for h in 0..idx_h {
                            let mut dot = 0.0f32;
                            for d in 0..128 {
                                dot +=
                                    iq_ref[(q_i * idx_h + h) * 128 + d] * pooled_ref[b * 128 + d];
                            }
                            tot += dot.max(0.0);
                        }
                        (tot, b)
                    })
                    .collect();
                b_sc.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                let mut picked_b: Vec<(usize, bool)> = b_sc[..need_b]
                    .iter()
                    .enumerate()
                    .map(|(idx, &(_, b))| (b, idx + 1 == need_b && part_last != 0))
                    .collect();
                picked_b.sort_by_key(|x| x.0);
                let mut cells = Vec::with_capacity(max_w);
                for (b, is_part) in picked_b {
                    let take = if is_part { part_last } else { 4 };
                    for j in 0..take {
                        cells.push(b * 4 + j);
                    }
                }
                for j in 0..tail_c {
                    cells.push(tail_s + j);
                }
                cells
            };
            assert_eq!(sel_cnts_gpu[q_i] as usize, sel.len());
            let gpu_slice: Vec<usize> = sel_cells_gpu
                [q_i * (sel_stride as usize)..q_i * (sel_stride as usize) + sel.len()]
                .iter()
                .map(|&v| v as usize)
                .collect();
            assert_eq!(gpu_slice, sel, "QSA block selection mismatch at q_i={q_i}");

            let sc = 1.0 / (256.0f32).sqrt();
            for h in 0..nq_h {
                let qv = &q_ref[(q_i * nq_h + h) * 256..(q_i * nq_h + h + 1) * 256];
                let logits: Vec<f32> = sel
                    .iter()
                    .map(|&c| {
                        let kv = &k_ref[c * 256..(c + 1) * 256];
                        qv.iter().zip(kv.iter()).map(|(a, b)| a * b).sum::<f32>() * sc
                    })
                    .collect();
                let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = logits.iter().map(|&v| (v - mx).exp()).collect();
                let sum_e: f32 = exps.iter().sum();
                for d in 0..256 {
                    let mut o = 0.0f32;
                    for (si, &c) in sel.iter().enumerate() {
                        o += (exps[si] / sum_e) * v_ref[c * 256 + d];
                    }
                    attn_ref[(q_i * nq_h + h) * 256 + d] =
                        o * sigmoid(g_ref[(q_i * nq_h + h) * 256 + d]);
                }
            }
        }
        let cs_attn = cos_sim(&attn_gpu, &attn_ref);
        assert!(cs_attn >= 0.9999, "QSA indexed int8 attn cos_sim={cs_attn}");
    }

    for &vocab in &[128usize, 4096usize] {
        let num_draft = 7usize;
        let top_k = 16usize;
        let lp_stride = 2 + 2 * top_k;
        let rank = 256usize;
        let logits: Vec<f32> = (0..num_draft * vocab)
            .map(|_| lcg_f32(&mut seed) * 3.0)
            .collect();
        let h_proj: Vec<f32> = (0..num_draft * rank)
            .map(|_| lcg_f32(&mut seed) * 0.5)
            .collect();
        let pred_cb: Vec<u16> = (0..vocab * rank)
            .map(|_| f32_to_bf16_bits(lcg_f32(&mut seed) * 0.3))
            .collect();
        let succ_cb: Vec<u16> = (0..vocab * rank)
            .map(|_| f32_to_bf16_bits(lcg_f32(&mut seed) * 0.3))
            .collect();
        let anchor = 11u32;

        let d_logits = DevBuf::from_slice(&rt, &logits);
        let d_lp = DevBuf::alloc(&rt, num_draft * lp_stride * 4);
        let lp_scr_bytes = num_draft * 64 * 34 * 4;
        let d_lp_scr = DevBuf::alloc(&rt, lp_scr_bytes);
        let d_hp = DevBuf::from_slice(&rt, &h_proj);
        let d_pred = DevBuf::from_slice(&rt, &pred_cb);
        let d_succ = DevBuf::from_slice(&rt, &succ_cb);
        let d_ids = DevBuf::alloc(&rt, num_draft * 4);
        let d_conf = DevBuf::alloc(&rt, num_draft * 4);

        kl.qwen4_logprob_topk16(
            rt.compute_stream,
            Qwen4LogprobTopkParams {
                logits: d_logits.ptr,
                lp_rows_out: d_lp.ptr,
                scratch: d_lp_scr.ptr,
                scratch_bytes: lp_scr_bytes,
                num_rows: num_draft as u32,
                vocab_size: vocab as u32,
                top_k: top_k as u32,
                lp_stride: lp_stride as u32,
                enable_pdl: false,
            },
        )
        .unwrap();
        kl.qwen4_dflash2_candidate_path(
            rt.compute_stream,
            Qwen4DFlash2CandidatePathParams {
                lp_rows: d_lp.ptr,
                lp_stride: lp_stride as u32,
                top_k: top_k as u32,
                h_proj: d_hp.ptr,
                pred_codebook: d_pred.ptr,
                succ_codebook: d_succ.ptr,
                rank: rank as u32,
                anchor_dev: 0,
                default_anchor: anchor,
                num_draft: num_draft as u32,
                out_ids: d_ids.ptr,
                out_conf: d_conf.ptr,
                enable_pdl: false,
            },
        )
        .unwrap();
        rt.blocking_sync_compute().unwrap();

        let gpu_ids: Vec<u32> = d_ids.to_vec(num_draft);
        let gpu_conf: Vec<f32> = d_conf.to_vec(num_draft);

        let mut prev = anchor as usize;
        for p in 0..num_draft {
            let row = &logits[p * vocab..(p + 1) * vocab];
            let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let lse = mx + row.iter().map(|&v| (v - mx).exp()).sum::<f32>().ln();
            let mut idx_v: Vec<(usize, f32)> = row.iter().copied().enumerate().collect();
            idx_v.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let top = &idx_v[..top_k];
            let mut scores = Vec::with_capacity(top_k);
            for &(cid, lv) in top {
                let mut dot = 0.0f32;
                for i in 0..rank {
                    dot += bf16_bits_to_f32(pred_cb[prev * rank + i])
                        * h_proj[p * rank + i]
                        * bf16_bits_to_f32(succ_cb[cid * rank + i]);
                }
                scores.push((lv - lse) + dot);
            }
            let mut best_k = 0usize;
            for k in 1..top_k {
                if scores[k] > scores[best_k] {
                    best_k = k;
                }
            }
            let z: f32 = scores.iter().map(|&s| (s - scores[best_k]).exp()).sum();
            let conf = 1.0 / z;
            assert_eq!(gpu_ids[p], top[best_k].0 as u32);
            assert!((gpu_conf[p] - conf).abs() < 1e-4);
            prev = top[best_k].0;
        }
    }
}

#[test]
fn qwen4_sm120_roofline_gates() {
    if cfg!(debug_assertions) {
        return;
    }
    let Ok(rt) = CudaRuntime::new(0) else {
        return;
    };
    if !rt.info.is_sm120() {
        return;
    }
    let kl = KernelLibrary::load(&rt, None).unwrap();

    {
        let n = 248_320u32;
        let k = 2_048u32;
        let w_bytes = (n as usize) * (k as usize);
        let d_qx = DevBuf::alloc(&rt, k as usize);
        let d_asc = DevBuf::from_slice(&rt, &vec![0.01f32; (k / 128) as usize]);
        let d_wc = DevBuf::alloc(&rt, w_bytes);
        let d_ws = DevBuf::from_slice(&rt, &vec![0.01f32; n as usize]);
        let d_y = DevBuf::alloc(&rt, (n as usize) * 4);

        for _ in 0..8 {
            kl.qwen4_i8_decode_gemv(
                rt.compute_stream,
                Qwen4I8DecodeGemvParams {
                    x: 0,
                    x_dtype: DType::F32,
                    qx: d_qx.ptr,
                    a_scale: d_asc.ptr,
                    a_scale_stride: 1,
                    w_codes: d_wc.ptr,
                    w_scale: d_ws.ptr,
                    y: d_y.ptr,
                    y_dtype: DType::F32,
                    scratch: 0,
                    scratch_bytes: 0,
                    m: 1,
                    n,
                    k,
                    enable_pdl: false,
                },
            )
            .unwrap();
        }
        rt.blocking_sync_compute().unwrap();
        let ev0 = rt.create_timing_event().unwrap();
        let ev1 = rt.create_timing_event().unwrap();
        let iters = 40usize;
        rt.record_event(ev0, rt.compute_stream).unwrap();
        for _ in 0..iters {
            kl.qwen4_i8_decode_gemv(
                rt.compute_stream,
                Qwen4I8DecodeGemvParams {
                    x: 0,
                    x_dtype: DType::F32,
                    qx: d_qx.ptr,
                    a_scale: d_asc.ptr,
                    a_scale_stride: 1,
                    w_codes: d_wc.ptr,
                    w_scale: d_ws.ptr,
                    y: d_y.ptr,
                    y_dtype: DType::F32,
                    scratch: 0,
                    scratch_bytes: 0,
                    m: 1,
                    n,
                    k,
                    enable_pdl: false,
                },
            )
            .unwrap();
        }
        rt.record_event(ev1, rt.compute_stream).unwrap();
        rt.synchronize_event(ev1).unwrap();
        let ms = rt.event_elapsed_ms(ev0, ev1).unwrap() as f64;
        rt.destroy_event(ev0).unwrap();
        rt.destroy_event(ev1).unwrap();
        let total_bytes = ((w_bytes + (n as usize) * 8) * iters) as f64;
        let gbps = total_bytes / (ms * 1e-3) / 1e9;
        println!("ROOFLINE head_i8/dense_i8 decode GEMV (248320x2048): {gbps:.1} GB/s");
        assert!(
            gbps >= 600.0,
            "i8 decode GEMV {gbps:.1} GB/s < 600 GB/s floor"
        );
    }

    {
        let m = 4_096u32;
        let n = 12_288u32;
        let k = 2_048u32;
        let d_qx = DevBuf::alloc(&rt, (m as usize) * (k as usize));
        let d_asc = DevBuf::from_slice(&rt, &vec![0.01f32; ((k / 128) * m) as usize]);
        let d_wc = DevBuf::alloc(&rt, (n as usize) * (k as usize));
        let d_ws = DevBuf::from_slice(&rt, &vec![0.01f32; n as usize]);
        let d_y = DevBuf::alloc(&rt, (m as usize) * (n as usize) * 2);

        for _ in 0..8 {
            kl.qwen4_i8_prefill_gemm(
                rt.compute_stream,
                Qwen4I8PrefillGemmParams {
                    x: 0,
                    x_dtype: DType::Bf16,
                    qx: d_qx.ptr,
                    a_scale: d_asc.ptr,
                    a_scale_stride: m,
                    w_codes: d_wc.ptr,
                    w_scale: d_ws.ptr,
                    y: d_y.ptr,
                    y_dtype: DType::Bf16,
                    scratch: 0,
                    scratch_bytes: 0,
                    m,
                    n,
                    k,
                    force_fallback: false,
                    enable_pdl: false,
                },
            )
            .unwrap();
        }
        rt.blocking_sync_compute().unwrap();
        let ev0 = rt.create_timing_event().unwrap();
        let ev1 = rt.create_timing_event().unwrap();
        let iters = 40usize;
        rt.record_event(ev0, rt.compute_stream).unwrap();
        for _ in 0..iters {
            kl.qwen4_i8_prefill_gemm(
                rt.compute_stream,
                Qwen4I8PrefillGemmParams {
                    x: 0,
                    x_dtype: DType::Bf16,
                    qx: d_qx.ptr,
                    a_scale: d_asc.ptr,
                    a_scale_stride: m,
                    w_codes: d_wc.ptr,
                    w_scale: d_ws.ptr,
                    y: d_y.ptr,
                    y_dtype: DType::Bf16,
                    scratch: 0,
                    scratch_bytes: 0,
                    m,
                    n,
                    k,
                    force_fallback: false,
                    enable_pdl: false,
                },
            )
            .unwrap();
        }
        rt.record_event(ev1, rt.compute_stream).unwrap();
        rt.synchronize_event(ev1).unwrap();
        let ms = rt.event_elapsed_ms(ev0, ev1).unwrap() as f64;
        rt.destroy_event(ev0).unwrap();
        rt.destroy_event(ev1).unwrap();
        let flops = 2.0 * (m as f64) * (n as f64) * (k as f64) * (iters as f64);
        let tflops = flops / (ms * 1e-3) / 1e12;
        println!("ROOFLINE dense_i8 TMA prefill GEMM (4096x12288x2048): {tflops:.1} TFLOPS");
        assert!(
            tflops >= 220.0,
            "dense_i8 TMA GEMM {tflops:.1} TFLOPS < 220 TFLOPS floor"
        );
    }

    {
        let num_experts = 256u32;
        let hidden = 2_048u32;
        let ff = 512u32;
        let expert_blob_bytes = 1_588_224u64;
        let total_expert_bytes = (num_experts as usize) * (expert_blob_bytes as usize);
        let d_experts = DevBuf::alloc(&rt, total_expert_bytes);

        let num_tokens = 16u32;
        let top_k = 8u32;
        let total_tasks = (num_tokens * top_k) as usize;
        let ids: Vec<u32> = (0..total_tasks).map(|i| (i as u32) % num_experts).collect();
        let d_ids = DevBuf::from_slice(&rt, &ids);
        let d_x = DevBuf::alloc(&rt, (num_tokens as usize) * (hidden as usize) * 4);
        let scr_bytes = qwen4_stq_moe_decode_scratch_bytes(num_tokens, top_k, hidden, ff);
        let d_scr = DevBuf::alloc(&rt, scr_bytes);
        let d_parts = DevBuf::alloc(&rt, total_tasks * (hidden as usize) * 4);

        let cap_stream = rt.create_stream().unwrap();
        let graph =
            CapturedGraph::capture(&rt, cap_stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL, |s| {
                kl.qwen4_stq_moe_decode(
                    s,
                    Qwen4StqMoeDecodeParams {
                        x: d_x.ptr,
                        x_dtype: DType::F32,
                        experts_base: d_experts.ptr,
                        expert_ids: d_ids.ptr,
                        scratch: d_scr.ptr,
                        scratch_bytes: scr_bytes,
                        parts_out: d_parts.ptr,
                        num_tokens,
                        num_experts,
                        top_k,
                        hidden_size: hidden,
                        ff_size: ff,
                        expert_blob_bytes,
                        enable_pdl: true,
                    },
                )
            })
            .unwrap();
        for _ in 0..10 {
            graph.launch(cap_stream).unwrap();
        }
        rt.blocking_sync_stream(cap_stream).unwrap();
        let ev0 = rt.create_timing_event().unwrap();
        let ev1 = rt.create_timing_event().unwrap();
        let iters = 40usize;
        rt.record_event(ev0, cap_stream).unwrap();
        for _ in 0..iters {
            graph.launch(cap_stream).unwrap();
        }
        rt.record_event(ev1, cap_stream).unwrap();
        rt.synchronize_event(ev1).unwrap();
        let ms = rt.event_elapsed_ms(ev0, ev1).unwrap() as f64;
        rt.destroy_event(ev0).unwrap();
        rt.destroy_event(ev1).unwrap();
        drop(graph);
        rt.destroy_stream(cap_stream).unwrap();
        let unique_experts = total_tasks.min(num_experts as usize);
        let bytes_read = (unique_experts * (expert_blob_bytes as usize) * iters) as f64;
        let gbps = bytes_read / (ms * 1e-3) / 1e9;
        println!("ROOFLINE STQ_P1_N64 resident MoE decode GEMV (128 experts): {gbps:.1} GB/s");
        assert!(
            gbps >= 600.0,
            "STQ_P1_N64 decode GEMV {gbps:.1} GB/s < 600 GB/s floor"
        );
    }

    {
        let num_experts = 64u32;
        let hidden = 2_048u32;
        let ff = 2_048u32;
        let gu_mat_bytes = ((ff as usize) / 16) * ((hidden as usize) / 16) * 128;
        let tail_bytes = 6 * ((hidden + ff) as usize);
        let expert_blob_bytes = (3 * gu_mat_bytes + tail_bytes) as u64;
        let d_experts = DevBuf::alloc(&rt, (num_experts as usize) * (expert_blob_bytes as usize));
        let num_tokens = 4_096u32;
        let top_k = 8u32;
        let total_tasks = (num_tokens * top_k) as usize;
        let ids: Vec<u32> = (0..total_tasks)
            .map(|i| ((i / 512) as u32) % num_experts)
            .collect();
        let d_ids = DevBuf::from_slice(&rt, &ids);
        let d_x = DevBuf::alloc(&rt, (num_tokens as usize) * (hidden as usize) * 4);
        let scr_bytes =
            qwen4_stq_moe_prefill_scratch_bytes(num_tokens, top_k, num_experts, hidden, ff);
        let d_scr = DevBuf::alloc(&rt, scr_bytes);
        let d_parts = DevBuf::alloc(&rt, total_tasks * (hidden as usize) * 4);

        for _ in 0..4 {
            kl.qwen4_stq_moe_prefill(
                rt.compute_stream,
                Qwen4StqMoePrefillParams {
                    x: d_x.ptr,
                    x_dtype: DType::F32,
                    experts_base: d_experts.ptr,
                    expert_ids: d_ids.ptr,
                    scratch: d_scr.ptr,
                    scratch_bytes: scr_bytes,
                    parts_out: d_parts.ptr,
                    num_tokens,
                    num_experts,
                    top_k,
                    hidden_size: hidden,
                    ff_size: ff,
                    expert_blob_bytes,
                    enable_pdl: true,
                },
            )
            .unwrap();
        }
        rt.blocking_sync_compute().unwrap();
        let ev0 = rt.create_timing_event().unwrap();
        let ev1 = rt.create_timing_event().unwrap();
        let iters = 32usize;
        rt.record_event(ev0, rt.compute_stream).unwrap();
        for _ in 0..iters {
            kl.qwen4_stq_prefill_grouped_gemm_prequant_gu(
                rt.compute_stream,
                Qwen4StqMoePrefillParams {
                    x: d_x.ptr,
                    x_dtype: DType::F32,
                    experts_base: d_experts.ptr,
                    expert_ids: d_ids.ptr,
                    scratch: d_scr.ptr,
                    scratch_bytes: scr_bytes,
                    parts_out: d_parts.ptr,
                    num_tokens,
                    num_experts,
                    top_k,
                    hidden_size: hidden,
                    ff_size: ff,
                    expert_blob_bytes,
                    enable_pdl: false,
                },
            )
            .unwrap();
        }
        rt.record_event(ev1, rt.compute_stream).unwrap();
        rt.synchronize_event(ev1).unwrap();
        let ms = rt.event_elapsed_ms(ev0, ev1).unwrap() as f64;
        rt.destroy_event(ev0).unwrap();
        rt.destroy_event(ev1).unwrap();
        let flops =
            2.0 * 2.0 * (total_tasks as f64) * (hidden as f64) * (ff as f64) * (iters as f64);
        let tflops = flops / (ms * 1e-3) / 1e12;
        println!("ROOFLINE STQ_P1_N64 prefill grouped GEMM: {tflops:.1} TFLOPS");
        assert!(
            tflops >= 115.0,
            "STQ_P1_N64 prefill grouped GEMM {tflops:.1} TFLOPS < 115 TFLOPS floor"
        );
    }
}
