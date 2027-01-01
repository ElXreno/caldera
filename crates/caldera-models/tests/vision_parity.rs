use caldera_cuda::{
    CudaRuntime, EagerDebugTap, GpuBuffer, KernelLibrary, NvrtcGemmBackend, VramBroker,
};
use caldera_formats::{
    BASALT_FILE_HEADER_BYTES, BASALT_MAGIC, BASALT_SECTION_ALIGN, BASALT_SECTION_ENTRY_BYTES,
    BASALT_TENSOR_ALIGN, BasaltFile, sha256,
};
use caldera_models::backend::{
    EncodedMediaSpan, MediaInput, ModelBackend, find_delimited_media_spans,
};
use caldera_models::common::vision::{
    CpuVisionRef, DecodedImage, VisionEncoder, VisionEncoderConfig, VisionMediaCache,
    decode_image_bytes, plan_image, preprocess_mistral5,
};
use caldera_models::{Mistral5LoadOptions, Mistral5Model};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("caldera_{prefix}_{}_{nanos}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn shared_nvrtc_cache_dir() -> PathBuf {
    let dir = std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
        .unwrap_or_else(std::env::temp_dir)
        .join("caldera")
        .join("cubin");
    let _ = fs::create_dir_all(&dir);
    dir
}

struct GpuCtx {
    gemm: Arc<NvrtcGemmBackend>,
    kernels: Arc<KernelLibrary>,
    rt: Arc<CudaRuntime>,
}

impl GpuCtx {
    fn new(nvrtc_cache: Option<&Path>) -> Self {
        let rt = CudaRuntime::new(0).expect("CUDA runtime required");
        let kernels =
            Arc::new(KernelLibrary::load(&rt, nvrtc_cache).expect("NVRTC kernel compile failed"));
        let gemm =
            Arc::new(NvrtcGemmBackend::new(&rt, nvrtc_cache).expect("NVRTC GEMM init failed"));
        Self { gemm, kernels, rt }
    }

    fn refs(&self) -> (Arc<CudaRuntime>, Arc<KernelLibrary>, Arc<NvrtcGemmBackend>) {
        (
            Arc::clone(&self.rt),
            Arc::clone(&self.kernels),
            Arc::clone(&self.gemm),
        )
    }
}

fn align_up(v: usize, align: usize) -> usize {
    v.div_ceil(align) * align
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        assert!(x.is_finite(), "non-finite expected value");
        assert!(y.is_finite(), "non-finite actual value");
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom == 0.0 {
        if na == 0.0 && nb == 0.0 { 1.0 } else { 0.0 }
    } else {
        dot / denom
    }
}

fn encode_f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn encode_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        let bits = (v.to_bits() >> 16) as u16;
        out.extend_from_slice(&bits.to_le_bytes());
    }
    out
}

fn pow2_e8m0(amax: f32, max_quant: f32) -> (u8, f32) {
    if amax <= 0.0 || !amax.is_finite() {
        return (0, 0.0);
    }
    let need = amax / max_quant;
    let mut exp = -126i32;
    while exp < 127 {
        let scale = f32::from_bits(((exp + 127) as u32) << 23);
        if scale >= need {
            return ((exp + 127) as u8, scale);
        }
        exp += 1;
    }
    (254, f32::from_bits(254u32 << 23))
}

fn f32_to_fp8_e4m3(val: f32) -> u8 {
    if val.is_nan() {
        return 0x7f;
    }
    let sign = if val.is_sign_negative() { 0x80u8 } else { 0u8 };
    let abs_val = val.abs();
    if abs_val == 0.0 {
        return sign;
    }
    if abs_val >= 448.0 {
        return sign | 0x7e;
    }
    let mut best_code = 0u8;
    let mut best_err = f32::INFINITY;
    for code in 0u8..0x7f {
        let exp = ((code >> 3) & 0x0f) as i32;
        let mant = (code & 0x07) as f32;
        let cand = if exp == 0 {
            (mant / 8.0) * 2.0f32.powi(-6)
        } else {
            (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
        };
        let err = (abs_val - cand).abs();
        if err < best_err {
            best_err = err;
            best_code = code;
        }
    }
    sign | best_code
}

fn encode_mxfp8_row(row: &[f32]) -> Vec<u8> {
    assert!(row.len().is_multiple_of(128));
    let mut out = Vec::with_capacity((row.len() / 128) * 132);
    for blk in row.as_chunks::<128>().0 {
        let mut scales = [127u8; 4];
        let mut codes = [0u8; 128];
        for g in 0..4 {
            let sub = &blk[g * 32..(g + 1) * 32];
            let amax = sub.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let (e8, scale) = if amax == 0.0 {
                (127u8, 1.0f32)
            } else {
                pow2_e8m0(amax, 448.0)
            };
            scales[g] = e8;
            let inv = 1.0 / scale;
            for j in 0..32 {
                codes[g * 32 + j] = f32_to_fp8_e4m3(sub[j] * inv);
            }
        }
        out.extend_from_slice(&scales);
        out.extend_from_slice(&codes);
    }
    out
}

fn encode_mxfp4_row(row: &[f32]) -> Vec<u8> {
    const LUT: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let mut out = Vec::with_capacity((row.len() / 32) * 17);
    for blk in row.as_chunks::<32>().0 {
        let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let (e8m0, scale) = pow2_e8m0(amax, 6.0);
        out.push(e8m0);
        for pair in 0..16 {
            let mut packed = 0u8;
            for (slot, idx) in [pair, pair + 16].iter().enumerate() {
                let v = if scale > 0.0 { blk[*idx] / scale } else { 0.0 };
                let sign = if v.is_sign_negative() { 8u8 } else { 0u8 };
                let a = v.abs();
                let mut best = 0u8;
                let mut best_err = f32::INFINITY;
                for (code, &cand) in LUT.iter().enumerate() {
                    let err = (a - cand).abs();
                    if err < best_err {
                        best_err = err;
                        best = code as u8;
                    }
                }
                let nib = sign | best;
                if slot == 0 {
                    packed |= nib;
                } else {
                    packed |= nib << 4;
                }
            }
            out.push(packed);
        }
    }
    out
}

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for &b in data {
        s1 = (s1 + b as u32) % 65521;
        s2 = (s2 + s1) % 65521;
    }
    (s2 << 16) | s1
}

fn png_chunk(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + payload.len());
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(payload);
    let mut crc_in = Vec::with_capacity(4 + payload.len());
    crc_in.extend_from_slice(kind);
    crc_in.extend_from_slice(payload);
    out.extend_from_slice(&crc32_ieee(&crc_in).to_be_bytes());
    out
}

fn encode_png_stored(width: usize, height: usize, color_type: u8, pixels: &[u8]) -> Vec<u8> {
    let bpp = match color_type {
        2 => 3usize,
        6 => 4usize,
        _ => panic!("unsupported test color_type"),
    };
    let row_bytes = width * bpp;
    assert_eq!(pixels.len(), height * row_bytes);
    let mut raw = Vec::with_capacity(height * (1 + row_bytes));
    for y in 0..height {
        raw.push(0);
        raw.extend_from_slice(&pixels[y * row_bytes..(y + 1) * row_bytes]);
    }
    let mut zlib = Vec::new();
    zlib.push(0x78);
    zlib.push(0x01);
    let mut pos = 0usize;
    while pos < raw.len() {
        let len = (raw.len() - pos).min(65535);
        let is_final = if pos + len == raw.len() { 1u8 } else { 0u8 };
        zlib.push(is_final);
        let l16 = len as u16;
        zlib.extend_from_slice(&l16.to_le_bytes());
        zlib.extend_from_slice(&(!l16).to_le_bytes());
        zlib.extend_from_slice(&raw[pos..pos + len]);
        pos += len;
    }
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&(width as u32).to_be_bytes());
    ihdr.extend_from_slice(&(height as u32).to_be_bytes());
    ihdr.push(8);
    ihdr.push(color_type);
    ihdr.push(0);
    ihdr.push(0);
    ihdr.push(0);

    let mut out = Vec::new();
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    out.extend_from_slice(&png_chunk(b"IHDR", &ihdr));
    out.extend_from_slice(&png_chunk(b"IDAT", &zlib));
    out.extend_from_slice(&png_chunk(b"IEND", &[]));
    out
}

fn encode_solid_baseline_jpeg(width: u16, height: u16, r: u8, g: u8, b: u8) -> Vec<u8> {
    let rf = r as f64;
    let gf = g as f64;
    let bf = b as f64;
    let y_v = (0.299 * rf + 0.587 * gf + 0.114 * bf)
        .round()
        .clamp(0.0, 255.0) as i32;
    let cb_v = (128.0 - 0.168736 * rf - 0.331264 * gf + 0.5 * bf)
        .round()
        .clamp(0.0, 255.0) as i32;
    let cr_v = (128.0 + 0.5 * rf - 0.418688 * gf - 0.081312 * bf)
        .round()
        .clamp(0.0, 255.0) as i32;

    let mut out = Vec::new();
    out.extend_from_slice(&[0xff, 0xd8]);

    out.extend_from_slice(&[0xff, 0xdb, 0x00, 0x43, 0x00]);
    out.extend_from_slice(&[1u8; 64]);

    out.extend_from_slice(&[0xff, 0xc0, 0x00, 0x11, 0x08]);
    out.extend_from_slice(&height.to_be_bytes());
    out.extend_from_slice(&width.to_be_bytes());
    out.extend_from_slice(&[3, 1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0]);

    let mut dc_counts = [0u8; 16];
    dc_counts[3] = 12;
    out.extend_from_slice(&[0xff, 0xc4, 0x00, 31, 0x00]);
    out.extend_from_slice(&dc_counts);
    out.extend_from_slice(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);

    let mut ac_counts = [0u8; 16];
    ac_counts[0] = 1;
    out.extend_from_slice(&[0xff, 0xc4, 0x00, 20, 0x10]);
    out.extend_from_slice(&ac_counts);
    out.push(0x00);

    out.extend_from_slice(&[
        0xff, 0xda, 0x00, 0x0c, 0x03, 1, 0x00, 2, 0x00, 3, 0x00, 0, 63, 0,
    ]);

    struct BitWriter {
        buf: Vec<u8>,
        cur: u8,
        bits: u8,
    }
    impl BitWriter {
        fn push_bits(&mut self, val: u32, n: u8) {
            for i in (0..n).rev() {
                let bit = ((val >> i) & 1) as u8;
                self.cur = (self.cur << 1) | bit;
                self.bits += 1;
                if self.bits == 8 {
                    self.buf.push(self.cur);
                    if self.cur == 0xff {
                        self.buf.push(0x00);
                    }
                    self.cur = 0;
                    self.bits = 0;
                }
            }
        }
        fn flush(mut self) -> Vec<u8> {
            if self.bits > 0 {
                self.push_bits((1u32 << (8 - self.bits)) - 1, 8 - self.bits);
            }
            self.buf
        }
    }

    let mut bw = BitWriter {
        buf: Vec::new(),
        cur: 0,
        bits: 0,
    };
    let mcus = ((width as usize).div_ceil(8)) * ((height as usize).div_ceil(8));
    let dc_vals = [(y_v - 128) * 8, (cb_v - 128) * 8, (cr_v - 128) * 8];
    for mcu in 0..mcus {
        for &dc in &dc_vals {
            let diff = if mcu == 0 { dc } else { 0 };
            if diff == 0 {
                bw.push_bits(0, 4);
            } else {
                let cat = (32 - diff.unsigned_abs().leading_zeros()) as u8;
                bw.push_bits(cat as u32, 4);
                let enc = if diff < 0 {
                    (diff + ((1i32 << cat) - 1)) as u32
                } else {
                    diff as u32
                };
                bw.push_bits(enc, cat);
            }
            bw.push_bits(0, 1);
        }
    }
    out.extend_from_slice(&bw.flush());
    out.extend_from_slice(&[0xff, 0xd9]);
    out
}

fn make_synth_rgb(w: usize, h: usize) -> Vec<u8> {
    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let p = (y * w + x) * 3;
            rgb[p] = ((x * 7 + y * 3) % 256) as u8;
            rgb[p + 1] = ((x * x + 5 * y) % 256) as u8;
            rgb[p + 2] = (((x ^ y) * 11) % 256) as u8;
        }
    }
    rgb
}

fn make_high_contrast_png(w: usize, h: usize, invert: bool) -> Vec<u8> {
    let mut rgb = vec![0u8; w * h * 3];
    let bg = if invert {
        [20u8, 220, 40]
    } else {
        [20u8, 60, 230]
    };
    let fg = if invert {
        [240u8, 230, 20]
    } else {
        [235u8, 25, 25]
    };
    for y in 0..h {
        for x in 0..w {
            let inside = x >= w / 4 && x < (3 * w) / 4 && y >= h / 4 && y < (3 * h) / 4;
            let c = if inside { fg } else { bg };
            let p = (y * w + x) * 3;
            rgb[p] = c[0];
            rgb[p + 1] = c[1];
            rgb[p + 2] = c[2];
        }
    }
    encode_png_stored(w, h, 2, &rgb)
}

fn det_matrix_f32(rows: usize, cols: usize, seed: usize, scale: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let x = ((r * 131 + c * 37 + seed * 977) % 1021) as f32 / 1021.0 - 0.5;
            out[r * cols + c] = x * scale;
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn write_synthetic_mistral5_with_vision(
    path: &Path,
    v_layers: usize,
    v_width: usize,
    v_ff: usize,
    v_heads: usize,
    v_patch: usize,
    v_merge: usize,
    v_image_size: usize,
) {
    let e = 128usize;
    let ff = 128usize;
    let vocab = 128usize;
    let context_length = 4096usize;
    let attn_h = 1usize;
    let attn_kv = 1usize;
    let attn_d = 256usize;
    let idx_h = 2usize;
    let idx_d = 128usize;
    let gdp_h = 2usize;
    let gdp_k = 64usize;
    let gdp_v = 64usize;
    let gdp_hh = 3usize;
    let gdp_conv_k = 4usize;
    let gdp_conv_cols = gdp_h * gdp_k + gdp_h * gdp_hh * gdp_k + gdp_h * gdp_hh * gdp_v;
    let gdp_z = gdp_h * gdp_v;
    let gdp_in_out = gdp_conv_cols + gdp_z;
    let n_exp = 4usize;
    let exp_used = 2usize;
    let exp_lat = 128usize;
    let exp_ff = 128usize;
    let pp = 3 * v_patch * v_patch;

    let mut gguf_payload: Vec<u8> = Vec::new();
    let mut tensor_entries: Vec<String> = Vec::new();
    let mut add_tensor = |name: &str,
                          type_id: u32,
                          type_name: &str,
                          shape: Vec<usize>,
                          bytes: Vec<u8>| {
        let aligned_off = align_up(gguf_payload.len(), BASALT_TENSOR_ALIGN as usize);
        gguf_payload.resize(aligned_off, 0);
        let byte_len = bytes.len() as u64;
        gguf_payload.extend_from_slice(&bytes);
        let shape_str = shape
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(",");
        tensor_entries.push(format!(
            "\"{name}\":{{\"type\":\"{type_name}\",\"type_id\":{type_id},\"shape\":[{shape_str}],\"bytes\":{byte_len},\"offset\":{aligned_off}}}"
        ));
    };

    let make_mxfp8_mat = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
        let mut raw = Vec::new();
        for r in 0..rows {
            let mut row = vec![0.0f32; cols];
            row[(r + seed) % cols] = 0.25;
            row[(r * 3 + seed + 1) % cols] += -0.125;
            raw.extend_from_slice(&encode_mxfp8_row(&row));
        }
        raw
    };
    let make_bf16_mat = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
        let mut vals = vec![0.0f32; rows * cols];
        for r in 0..rows {
            vals[r * cols + (r + seed) % cols] = 0.25;
        }
        encode_bf16_bytes(&vals)
    };

    let emb_vals = det_matrix_f32(vocab, e, 1, 0.2);
    add_tensor(
        "token_embd",
        30,
        "BF16",
        vec![e, vocab],
        encode_bf16_bytes(&emb_vals),
    );
    let mut out_raw = Vec::new();
    for r in 0..vocab {
        let mut row = vec![0.0f32; e];
        row[r % e] = 1.0;
        row[(r + 1) % e] = -0.25;
        out_raw.extend_from_slice(&encode_mxfp8_row(&row));
    }
    add_tensor("output", 46, "MXFP8", vec![e, vocab], out_raw);
    add_tensor(
        "output_norm",
        0,
        "F32",
        vec![e],
        encode_f32_bytes(&vec![1.0f32; e]),
    );
    add_tensor(
        "readout",
        0,
        "F32",
        vec![3],
        encode_f32_bytes(&[0.5, 0.25, 0.25]),
    );

    add_tensor(
        "blk.0.attn_read",
        0,
        "F32",
        vec![3],
        encode_f32_bytes(&[0.2, 0.3, 0.5]),
    );
    add_tensor(
        "blk.0.attn_norm",
        0,
        "F32",
        vec![e],
        encode_f32_bytes(&vec![1.0; e]),
    );
    add_tensor(
        "blk.0.attn_write",
        0,
        "F32",
        vec![3],
        encode_f32_bytes(&[0.1, 0.2, 0.3]),
    );
    add_tensor(
        "blk.0.attn_retain",
        0,
        "F32",
        vec![3],
        encode_f32_bytes(&[1.0, 1.0, 1.0]),
    );
    add_tensor(
        "blk.0.gdp_in",
        46,
        "MXFP8",
        vec![e, gdp_in_out],
        make_mxfp8_mat(gdp_in_out, e, 1),
    );
    add_tensor(
        "blk.0.gdp_ab",
        30,
        "BF16",
        vec![e, gdp_h * (1 + gdp_hh)],
        make_bf16_mat(gdp_h * (1 + gdp_hh), e, 2),
    );
    add_tensor(
        "blk.0.gdp_conv",
        0,
        "F32",
        vec![gdp_conv_k, gdp_conv_cols],
        encode_f32_bytes(&vec![0.25; gdp_conv_cols * gdp_conv_k]),
    );
    add_tensor(
        "blk.0.gdp_a_log",
        0,
        "F32",
        vec![gdp_h],
        encode_f32_bytes(&vec![-1.0; gdp_h]),
    );
    add_tensor(
        "blk.0.gdp_dt_bias",
        0,
        "F32",
        vec![gdp_h],
        encode_f32_bytes(&vec![0.0; gdp_h]),
    );
    add_tensor(
        "blk.0.gdp_norm",
        0,
        "F32",
        vec![gdp_z],
        encode_f32_bytes(&vec![1.0; gdp_z]),
    );
    add_tensor(
        "blk.0.gdp_out",
        46,
        "MXFP8",
        vec![gdp_z, e],
        make_mxfp8_mat(e, gdp_z, 3),
    );

    add_tensor(
        "blk.1.attn_read",
        0,
        "F32",
        vec![3],
        encode_f32_bytes(&[0.5, 0.0, 0.0]),
    );
    add_tensor(
        "blk.1.attn_norm",
        0,
        "F32",
        vec![e],
        encode_f32_bytes(&vec![1.0; e]),
    );
    add_tensor(
        "blk.1.attn_write",
        0,
        "F32",
        vec![3],
        encode_f32_bytes(&[0.0, 0.5, 0.0]),
    );
    add_tensor(
        "blk.1.attn_retain",
        0,
        "F32",
        vec![3],
        encode_f32_bytes(&[0.5, 0.5, 0.5]),
    );
    add_tensor(
        "blk.1.attn_qkv",
        46,
        "MXFP8",
        vec![e, attn_h * attn_d + 2 * attn_kv * attn_d],
        make_mxfp8_mat(attn_h * attn_d + 2 * attn_kv * attn_d, e, 4),
    );
    add_tensor(
        "blk.1.attn_out",
        46,
        "MXFP8",
        vec![attn_h * attn_d, e],
        make_mxfp8_mat(e, attn_h * attn_d, 5),
    );
    add_tensor(
        "blk.1.idx_q",
        46,
        "MXFP8",
        vec![e, idx_h * idx_d],
        make_mxfp8_mat(idx_h * idx_d, e, 6),
    );
    add_tensor(
        "blk.1.idx_kw",
        30,
        "BF16",
        vec![e, idx_d + 16],
        make_bf16_mat(idx_d + 16, e, 7),
    );
    add_tensor(
        "blk.1.idx_q_norm",
        0,
        "F32",
        vec![e],
        encode_f32_bytes(&vec![1.0; e]),
    );
    add_tensor(
        "blk.1.idx_q_norm_b",
        0,
        "F32",
        vec![e],
        encode_f32_bytes(&vec![0.0; e]),
    );
    add_tensor(
        "blk.1.idx_k_norm",
        0,
        "F32",
        vec![idx_d],
        encode_f32_bytes(&vec![1.0; idx_d]),
    );
    add_tensor(
        "blk.1.idx_k_norm_b",
        0,
        "F32",
        vec![idx_d],
        encode_f32_bytes(&vec![0.0; idx_d]),
    );
    add_tensor(
        "blk.1.moe_read",
        0,
        "F32",
        vec![3],
        encode_f32_bytes(&[0.1, 0.2, 0.7]),
    );
    add_tensor(
        "blk.1.moe_norm",
        0,
        "F32",
        vec![e],
        encode_f32_bytes(&vec![1.0; e]),
    );
    add_tensor(
        "blk.1.moe_router",
        30,
        "BF16",
        vec![e, n_exp],
        make_bf16_mat(n_exp, e, 8),
    );
    add_tensor(
        "blk.1.moe_router_bias",
        0,
        "F32",
        vec![n_exp],
        encode_f32_bytes(&[0.1, -0.1, 0.2, 0.0]),
    );
    add_tensor(
        "blk.1.moe_lat_down",
        30,
        "BF16",
        vec![e, exp_lat],
        make_bf16_mat(exp_lat, e, 9),
    );
    add_tensor(
        "blk.1.moe_lat_norm",
        0,
        "F32",
        vec![exp_lat],
        encode_f32_bytes(&vec![1.0; exp_lat]),
    );
    add_tensor(
        "blk.1.moe_lat_up",
        30,
        "BF16",
        vec![exp_lat, e],
        make_bf16_mat(e, exp_lat, 10),
    );
    add_tensor(
        "blk.1.ffn_read",
        0,
        "F32",
        vec![3],
        encode_f32_bytes(&[0.0, 0.0, 0.5]),
    );
    add_tensor(
        "blk.1.ffn_norm",
        0,
        "F32",
        vec![e],
        encode_f32_bytes(&vec![1.0; e]),
    );
    add_tensor(
        "blk.1.ffn_write",
        0,
        "F32",
        vec![3],
        encode_f32_bytes(&[0.2, 0.2, 0.2]),
    );
    add_tensor(
        "blk.1.ffn_retain",
        0,
        "F32",
        vec![3],
        encode_f32_bytes(&[0.5, 0.5, 0.5]),
    );
    add_tensor(
        "blk.1.shexp_up",
        46,
        "MXFP8",
        vec![e, exp_ff],
        make_mxfp8_mat(exp_ff, e, 11),
    );
    add_tensor(
        "blk.1.shexp_down",
        46,
        "MXFP8",
        vec![exp_ff, e],
        make_mxfp8_mat(e, exp_ff, 12),
    );

    add_tensor(
        "blk.3.ffn_read",
        0,
        "F32",
        vec![3],
        encode_f32_bytes(&[0.3, 0.3, 0.3]),
    );
    add_tensor(
        "blk.3.ffn_norm",
        0,
        "F32",
        vec![e],
        encode_f32_bytes(&vec![1.0; e]),
    );
    add_tensor(
        "blk.3.ffn_write",
        0,
        "F32",
        vec![3],
        encode_f32_bytes(&[0.1, 0.1, 0.1]),
    );
    add_tensor(
        "blk.3.ffn_retain",
        0,
        "F32",
        vec![3],
        encode_f32_bytes(&[1.0, 1.0, 1.0]),
    );
    add_tensor(
        "blk.3.ffn_up",
        46,
        "MXFP8",
        vec![e, ff],
        make_mxfp8_mat(ff, e, 13),
    );
    add_tensor(
        "blk.3.ffn_down",
        46,
        "MXFP8",
        vec![ff, e],
        make_mxfp8_mat(e, ff, 14),
    );

    add_tensor(
        "v.patch_embd",
        30,
        "BF16",
        vec![v_patch, v_patch, 3, v_width],
        encode_bf16_bytes(&det_matrix_f32(v_width, pp, 101, 0.2)),
    );
    add_tensor(
        "v.ln_pre",
        0,
        "F32",
        vec![v_width],
        encode_f32_bytes(&vec![1.0f32; v_width]),
    );
    add_tensor(
        "v.pre_proj_norm",
        0,
        "F32",
        vec![v_width],
        encode_f32_bytes(&vec![1.0f32; v_width]),
    );
    add_tensor(
        "v.merger",
        30,
        "BF16",
        vec![4 * v_width, v_width],
        encode_bf16_bytes(&det_matrix_f32(v_width, 4 * v_width, 102, 0.08)),
    );
    add_tensor(
        "v.adapter_in",
        30,
        "BF16",
        vec![v_width, e],
        encode_bf16_bytes(&det_matrix_f32(e, v_width, 103, 0.12)),
    );
    add_tensor(
        "v.adapter_out",
        30,
        "BF16",
        vec![e, e],
        encode_bf16_bytes(&det_matrix_f32(e, e, 104, 0.15)),
    );
    for l in 0..v_layers {
        let pfx = format!("v.blk.{l}.");
        let s = 200 + l * 10;
        add_tensor(
            &format!("{pfx}attn_norm"),
            0,
            "F32",
            vec![v_width],
            encode_f32_bytes(&vec![1.0f32; v_width]),
        );
        add_tensor(
            &format!("{pfx}ffn_norm"),
            0,
            "F32",
            vec![v_width],
            encode_f32_bytes(&vec![1.0f32; v_width]),
        );
        add_tensor(
            &format!("{pfx}attn_qkv"),
            30,
            "BF16",
            vec![v_width, 3 * v_width],
            encode_bf16_bytes(&det_matrix_f32(3 * v_width, v_width, s + 1, 0.15)),
        );
        add_tensor(
            &format!("{pfx}attn_out"),
            30,
            "BF16",
            vec![v_width, v_width],
            encode_bf16_bytes(&det_matrix_f32(v_width, v_width, s + 2, 0.15)),
        );
        add_tensor(
            &format!("{pfx}ffn_gate_up"),
            30,
            "BF16",
            vec![v_width, 2 * v_ff],
            encode_bf16_bytes(&det_matrix_f32(2 * v_ff, v_width, s + 3, 0.12)),
        );
        add_tensor(
            &format!("{pfx}ffn_down"),
            30,
            "BF16",
            vec![v_ff, v_width],
            encode_bf16_bytes(&det_matrix_f32(v_width, v_ff, s + 4, 0.12)),
        );
    }

    let up_bytes = exp_ff * (exp_lat / 32) * 17;
    let down_bytes = exp_lat * (exp_ff / 32) * 17;
    let blob_bytes = up_bytes + down_bytes;
    let mut experts_payload = Vec::new();
    for eid in 0..n_exp {
        for r in 0..exp_ff {
            let mut row = vec![0.0f32; exp_lat];
            row[(r + eid) % exp_lat] = 0.5;
            experts_payload.extend_from_slice(&encode_mxfp4_row(&row));
        }
        for r in 0..exp_lat {
            let mut row = vec![0.0f32; exp_ff];
            row[(r + eid) % exp_ff] = 0.25;
            experts_payload.extend_from_slice(&encode_mxfp4_row(&row));
        }
    }
    let layer_bytes = n_exp * blob_bytes;
    let layout_text = format!(
        "# experts v6: layer gu_type d_type offset blob_bytes (n_expert {n_exp}, total {layer_bytes})\n\
         0 39 39 0 {blob_bytes}\n"
    );

    let meta_str = format!(
        "{{\
            \"format\":\"basalt\",\
            \"version\":2,\
            \"name\":\"Synthetic-Mistral5-Vision\",\
            \"arch\":\"mistral5\",\
            \"gguf_kv\":{{\
                \"general.architecture\":\"mistral5\",\
                \"mistral5.block_count\":4,\
                \"mistral5.layer_pattern\":\"M*E-\",\
                \"mistral5.context_length\":{context_length},\
                \"mistral5.embedding_length\":{e},\
                \"mistral5.feed_forward_length\":{ff},\
                \"mistral5.vocab_size\":{vocab},\
                \"mistral5.attention.layer_norm_rms_epsilon\":1e-5,\
                \"mistral5.attention.head_count\":{attn_h},\
                \"mistral5.attention.head_count_kv\":{attn_kv},\
                \"mistral5.attention.key_length\":{attn_d},\
                \"mistral5.attention.indexer.head_count\":{idx_h},\
                \"mistral5.attention.indexer.key_length\":{idx_d},\
                \"mistral5.attention.indexer.top_k\":4,\
                \"mistral5.attention.indexer.layer_norm_epsilon\":1e-6,\
                \"mistral5.gdp.head_count\":{gdp_h},\
                \"mistral5.gdp.key_length\":{gdp_k},\
                \"mistral5.gdp.value_length\":{gdp_v},\
                \"mistral5.gdp.householder_count\":{gdp_hh},\
                \"mistral5.gdp.conv_kernel\":{gdp_conv_k},\
                \"mistral5.residual.stream_count\":3,\
                \"mistral5.residual.max_forget\":0.1,\
                \"mistral5.expert_count\":{n_exp},\
                \"mistral5.expert_used_count\":{exp_used},\
                \"mistral5.expert_shared_count\":1,\
                \"mistral5.expert_feed_forward_length\":{exp_ff},\
                \"mistral5.expert_latent_length\":{exp_lat},\
                \"mistral5.expert_weights_scale\":3.16,\
                \"mistral5.expert_layer_count\":1,\
                \"mistral5.activation_clamp\":16.0,\
                \"mistral5.nextn_predict_layers\":0,\
                \"mistral5.nextn_depth\":0,\
                \"mistral5.vision.block_count\":{v_layers},\
                \"mistral5.vision.embedding_length\":{v_width},\
                \"mistral5.vision.feed_forward_length\":{v_ff},\
                \"mistral5.vision.head_count\":{v_heads},\
                \"mistral5.vision.patch_size\":{v_patch},\
                \"mistral5.vision.spatial_merge_size\":{v_merge},\
                \"mistral5.vision.image_size\":{v_image_size},\
                \"mistral5.vision.rope.freq_base\":10000.0,\
                \"mistral5.vision.image_token_id\":10,\
                \"mistral5.vision.image_break_token_id\":12,\
                \"mistral5.vision.image_end_token_id\":13\
            }},\
            \"tensors\":{{{}}}\
        }}",
        tensor_entries.join(",")
    );
    let meta_bytes = meta_str.into_bytes();
    let layout_bytes = layout_text.as_bytes().to_vec();

    let off0 = BASALT_SECTION_ALIGN as usize;
    let off1 = align_up(off0 + experts_payload.len(), BASALT_SECTION_ALIGN as usize);
    let off2 = align_up(off1 + layout_bytes.len(), BASALT_SECTION_ALIGN as usize);
    let off3 = align_up(off2 + gguf_payload.len(), BASALT_SECTION_ALIGN as usize);
    let total_len = off3 + meta_bytes.len();

    let sections = [
        ("experts", off0 as u64, experts_payload.as_slice()),
        ("experts.layout", off1 as u64, layout_bytes.as_slice()),
        ("gguf", off2 as u64, gguf_payload.as_slice()),
        ("meta", off3 as u64, meta_bytes.as_slice()),
    ];

    let mut file_buf = vec![0u8; total_len];
    file_buf[0..8].copy_from_slice(&BASALT_MAGIC);
    file_buf[8..12].copy_from_slice(&2u32.to_le_bytes());
    file_buf[12..16].copy_from_slice(&(sections.len() as u32).to_le_bytes());
    file_buf[16..24].copy_from_slice(&(total_len as u64).to_le_bytes());

    for (i, &(name, offset, data)) in sections.iter().enumerate() {
        let entry_off = BASALT_FILE_HEADER_BYTES + i * BASALT_SECTION_ENTRY_BYTES;
        file_buf[entry_off..entry_off + name.len()].copy_from_slice(name.as_bytes());
        file_buf[entry_off + 64..entry_off + 72].copy_from_slice(&offset.to_le_bytes());
        file_buf[entry_off + 72..entry_off + 80]
            .copy_from_slice(&(data.len() as u64).to_le_bytes());
        file_buf[entry_off + 80..entry_off + 112].copy_from_slice(&sha256(data));
        file_buf[offset as usize..offset as usize + data.len()].copy_from_slice(data);
    }
    fs::write(path, file_buf).unwrap();
}

#[test]
fn vision_preprocess_matches_mistral_common_golden_vectors_and_decoders() {
    struct GoldenCase {
        w: usize,
        h: usize,
        exp_rw: usize,
        exp_rh: usize,
        exp_rows: usize,
        exp_sum: f64,
        exp_abs: f64,
        exp_s0: f32,
        exp_s1: f32,
        exp_s2: f32,
    }
    let cases = [
        GoldenCase {
            w: 61,
            h: 37,
            exp_rw: 84,
            exp_rh: 56,
            exp_rows: 8,
            exp_sum: 2087.954102,
            exp_abs: 11963.003900,
            exp_s0: -1.803921,
            exp_s1: 1.271495,
            exp_s2: -1.560959,
        },
        GoldenCase {
            w: 900,
            h: 300,
            exp_rw: 924,
            exp_rh: 308,
            exp_rows: 374,
            exp_sum: 159636.004689,
            exp_abs: 762272.083145,
            exp_s0: -1.793648,
            exp_s1: 0.111563,
            exp_s2: -0.686893,
        },
        GoldenCase {
            w: 2000,
            h: 1000,
            exp_rw: 1540,
            exp_rh: 784,
            exp_rows: 1568,
            exp_sum: 678080.583922,
            exp_abs: 3022614.502745,
            exp_s0: -1.773097,
            exp_s1: 0.114568,
            exp_s2: 1.146504,
        },
    ];

    for c in cases {
        let (w, h) = (c.w, c.h);
        let rgb = make_synth_rgb(w, h);
        let plan = plan_image(w, h, 1540, 14, 2).unwrap();
        assert_eq!(plan.width_px(), c.exp_rw);
        assert_eq!(plan.height_px(), c.exp_rh);
        assert_eq!(plan.block_rows(), c.exp_rows);
        let img = DecodedImage {
            width: w,
            height: h,
            rgb,
        };
        let planar = preprocess_mistral5(&img, plan);
        let mut sum = 0.0f64;
        let mut abs_sum = 0.0f64;
        for &v in &planar {
            sum += v as f64;
            abs_sum += (v as f64).abs();
        }
        let ph = plan.height_px();
        let pw = plan.width_px();
        let s0 = planar[0];
        let s1 = planar[ph * pw + (ph / 2) * pw + pw / 3];
        let s2 = planar[3 * ph * pw - 1];
        assert!(
            (sum - c.exp_sum).abs() < 1e-4 * c.exp_abs,
            "{w}x{h}: sum {sum} vs {}",
            c.exp_sum
        );
        assert!(
            (abs_sum - c.exp_abs).abs() < 1e-4 * c.exp_abs,
            "{w}x{h}: abs_sum {abs_sum} vs {}",
            c.exp_abs
        );
        assert!(
            (s0 - c.exp_s0).abs() < 2e-3,
            "{w}x{h}: s0 {s0} vs {}",
            c.exp_s0
        );
        assert!(
            (s1 - c.exp_s1).abs() < 2e-3,
            "{w}x{h}: s1 {s1} vs {}",
            c.exp_s1
        );
        assert!(
            (s2 - c.exp_s2).abs() < 2e-3,
            "{w}x{h}: s2 {s2} vs {}",
            c.exp_s2
        );
    }

    let rgba = vec![
        200, 0, 0, 128, 0, 200, 0, 255, 0, 0, 200, 0, 50, 100, 150, 255,
    ];
    let png_rgba = encode_png_stored(2, 2, 6, &rgba);
    let dec_rgba = decode_image_bytes(&png_rgba).unwrap();
    assert_eq!((dec_rgba.width, dec_rgba.height), (2, 2));
    assert_eq!(&dec_rgba.rgb[0..3], &[227, 127, 127]);
    assert_eq!(&dec_rgba.rgb[3..6], &[0, 200, 0]);
    assert_eq!(&dec_rgba.rgb[6..9], &[255, 255, 255]);
    assert_eq!(&dec_rgba.rgb[9..12], &[50, 100, 150]);

    let jpeg = encode_solid_baseline_jpeg(24, 16, 220, 40, 30);
    let dec_jpg = decode_image_bytes(&jpeg).unwrap();
    assert_eq!((dec_jpg.width, dec_jpg.height), (24, 16));
    assert!((dec_jpg.rgb[0] as i32 - 220).abs() <= 2);
    assert!((dec_jpg.rgb[1] as i32 - 40).abs() <= 2);
    assert!((dec_jpg.rgb[2] as i32 - 30).abs() <= 2);
}

#[test]
fn synthetic_vision_encoder_gpu_vs_cpu_parity_hd128_and_generic() {
    let cache = shared_nvrtc_cache_dir();
    let gpu = GpuCtx::new(Some(&cache));
    let (rt, _, gemm) = gpu.refs();
    let _warm_vision_kernels =
        caldera_models::common::vision::VisionKernelLib::load(&rt, Some(&cache)).unwrap();
    let tmp = TempDir::new("vision_parity_synth");

    for (label, v_width, v_ff, v_heads, img_w, img_h) in [
        ("hd128_square", 256usize, 512usize, 2usize, 56usize, 56usize),
        ("hd128_rect", 256usize, 512usize, 2usize, 112usize, 84usize),
        ("generic_hd32", 64usize, 128usize, 2usize, 56usize, 56usize),
    ] {
        let path = tmp.path.join(format!("{label}.basalt"));
        write_synthetic_mistral5_with_vision(&path, 2, v_width, v_ff, v_heads, 14, 2, 280);
        let basalt = BasaltFile::open(&path).unwrap();
        let meta = basalt.meta.as_ref().unwrap().mistral5_config().unwrap();
        let v_meta = meta.vision.as_ref().unwrap();
        let v_cfg =
            VisionEncoderConfig::from_pack_meta(v_meta, meta.embedding_length, meta.rms_eps)
                .unwrap();

        let (free_before_load, _) = rt.free_vram().unwrap();
        let enc = VisionEncoder::load_from_basalt(&rt, &basalt, v_cfg, Some(&cache)).unwrap();
        let (free_after_load, _) = rt.free_vram().unwrap();
        assert_eq!(
            free_before_load, free_after_load,
            "{label}: VisionEncoder load must allocate 0 VRAM"
        );

        for (kname, regs, local, smem) in enc.kernels().kernel_resource_stats() {
            assert_eq!(
                local, 0,
                "{label}: kernel {kname} spilled local={local}B (regs={regs}, smem={smem})"
            );
        }

        let cpu_ref = CpuVisionRef::open(&basalt, v_cfg).unwrap();
        let png = make_high_contrast_png(img_w, img_h, false);
        let dec = decode_image_bytes(&png).unwrap();
        let plan = plan_image(
            dec.width,
            dec.height,
            v_cfg.image_size,
            v_cfg.patch_size,
            v_cfg.merge_size,
        )
        .unwrap();
        let planar = preprocess_mistral5(&dec, plan);

        let expected = cpu_ref.forward_planar(&planar, plan);
        let work_bytes = enc.workspace_bytes_for_patches(plan.patch_count());
        let out_bytes = enc.output_bytes_for_plan(plan);
        let work_buf = GpuBuffer::alloc(&rt, work_bytes).unwrap();
        let out_buf = GpuBuffer::alloc(&rt, out_bytes).unwrap();
        let done_ev = enc
            .encode_planar_into_borrowed_arena(
                &gemm,
                work_buf.dev_ptr(),
                work_bytes,
                &planar,
                plan,
                out_buf.dev_ptr(),
            )
            .unwrap();
        rt.synchronize_event(done_ev).unwrap();
        let mut actual = vec![0.0f32; expected.len()];
        rt.copy_dtoh_sync(&mut actual, out_buf.dev_ptr()).unwrap();
        drop(out_buf);
        drop(work_buf);

        let cos = cosine_similarity(&expected, &actual);
        println!(
            "{label}: cos_sim={cos:.6} rows={} elems={}",
            plan.merged_count(),
            actual.len()
        );
        assert!(
            cos >= 0.9999,
            "{label}: GPU vs CPU vision cos_sim {cos:.6} < 0.9999"
        );
    }
}

#[test]
fn synthetic_mistral5_multimodal_borrow_splice_and_zero_leak() {
    let cache = shared_nvrtc_cache_dir();
    let gpu = GpuCtx::new(Some(&cache));
    let (rt, kernels, gemm) = gpu.refs();
    let tmp = TempDir::new("vision_m5_synth");
    let path = tmp.path.join("m5_vis.basalt");
    write_synthetic_mistral5_with_vision(&path, 2, 256, 512, 2, 14, 2, 280);

    let opts = Mistral5LoadOptions {
        nvrtc_cache_dir: Some(cache.clone()),
        kv_dtype: caldera_hal::DType::Bf16,
        ..Default::default()
    };
    let mut model = Mistral5Model::open(&rt, kernels, gemm, &path, opts).unwrap();
    assert!(model.has_vision());
    assert!(model.vision_host_weights_bytes() > 0);

    let arena_before = model.arena_snapshot();
    let (free_before, _) = rt.free_vram().unwrap();

    let png_a = make_high_contrast_png(56, 56, false);
    let png_b = make_high_contrast_png(56, 56, true);

    let (plan_a, rows_a, stats_a) = model.encode_image_borrowed_f32(&png_a).unwrap();
    assert!(!stats_a.cache_hit);
    assert_eq!(model.arena_snapshot(), arena_before);
    assert_eq!(plan_a.merged_count(), 4);

    let (plan_b, _, stats_b) = model.encode_image_borrowed_f32(&png_b).unwrap();
    assert!(!stats_b.cache_hit);
    assert!(
        stats_b.vram_delta_bytes <= 0,
        "encode_image_borrowed_f32 leaked {}B VRAM",
        stats_b.vram_delta_bytes
    );
    assert_eq!(model.arena_snapshot(), arena_before);
    assert_eq!(plan_b.merged_count(), 4);

    let basalt = BasaltFile::open(&path).unwrap();
    let cpu_ref = CpuVisionRef::open(&basalt, *model.vision_config().unwrap()).unwrap();
    let dec_a = decode_image_bytes(&png_a).unwrap();
    let planar_a = preprocess_mistral5(&dec_a, plan_a);
    let exp_a = cpu_ref.forward_planar(&planar_a, plan_a);
    let cos_a = cosine_similarity(&exp_a, &rows_a);
    assert!(cos_a >= 0.9999, "borrowed encode cos_sim {cos_a} < 0.9999");

    let (_, rows_a2, stats_a2) = model.encode_image_borrowed_f32(&png_a).unwrap();
    assert!(stats_a2.cache_hit);
    assert_eq!(rows_a, rows_a2);
    assert_eq!(model.vision_cache_stats(), (2, 1, 2));

    let prompt: Vec<u32> = vec![1, 3, 10, 10, 12, 10, 10, 13, 20, 21, 4];
    let mut tap = EagerDebugTap::disabled();
    let (free_before_mm, _) = rt.free_vram().unwrap();
    model.reset_seq(0).unwrap();
    let out_a = model
        .prefill_seq_multimodal(0, &prompt, &[png_a.as_slice()], &mut tap)
        .unwrap();
    model.reset_seq(0).unwrap();
    let out_b = model
        .prefill_seq_multimodal(0, &prompt, &[png_b.as_slice()], &mut tap)
        .unwrap();
    model.reset_seq(0).unwrap();

    let diff_l2: f64 = out_a
        .logits
        .iter()
        .zip(out_b.logits.iter())
        .map(|(&x, &y)| {
            let d = (x - y) as f64;
            d * d
        })
        .sum::<f64>()
        .sqrt();
    assert!(
        diff_l2 > 1e-2,
        "different images produced nearly identical logits (diff_l2={diff_l2})"
    );
    assert_eq!(model.arena_snapshot(), arena_before);
    let (free_after, _) = rt.free_vram().unwrap();
    assert!(
        free_after >= free_before_mm.min(free_before),
        "multimodal prefill leaked VRAM: before={free_before_mm} after={free_after}"
    );
    assert!(VisionMediaCache::hash_bytes(&png_a) != VisionMediaCache::hash_bytes(&png_b));
}

fn query_process_vram_mib() -> Option<u64> {
    let my_pid = std::process::id().to_string();
    let out = std::process::Command::new("nvidia-smi")
        .args([
            "--query-compute-apps=pid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    for line in text.lines() {
        let mut parts = line.split(',').map(str::trim);
        if let (Some(pid), Some(mem)) = (parts.next(), parts.next())
            && pid == my_pid
            && let Ok(mib) = mem.parse::<u64>()
        {
            return Some(mib);
        }
    }
    None
}

#[test]
fn real_basalt_vision_parity_latency_and_zero_leak() {
    let Some(raw_path) = std::env::var_os("CALDERA_TEST_MISTRAL5_MODEL") else {
        return;
    };
    let path = Path::new(&raw_path);
    if !path.exists() {
        return;
    }
    let cache = shared_nvrtc_cache_dir();
    let gpu = GpuCtx::new(Some(&cache));
    let (rt, kernels, gemm) = gpu.refs();

    let opts = Mistral5LoadOptions {
        nvrtc_cache_dir: Some(cache.clone()),
        ..Default::default()
    };
    let mut model = Mistral5Model::open(&rt, kernels, gemm, path, opts).unwrap();
    assert!(model.has_vision());
    let v_cfg = *model.vision_config().unwrap();
    println!(
        "real vision config: layers={} width={} ff={} heads={} patch={} merge={} host_bytes={:.2} MiB",
        v_cfg.layers,
        v_cfg.width,
        v_cfg.ff_dim,
        v_cfg.heads,
        v_cfg.patch_size,
        v_cfg.merge_size,
        model.vision_host_weights_bytes() as f64 / (1024.0 * 1024.0)
    );

    for (kname, regs, local, smem) in model.vision_kernel_resource_stats() {
        println!("kernel {kname}: regs={regs} local={local}B smem={smem}B");
        assert_eq!(local, 0, "kernel {kname} spilled local={local}B");
    }

    let arena_before = model.arena_snapshot();
    let proc_vram_before = query_process_vram_mib();
    let (free_before, _) = rt.free_vram().unwrap();

    let png56 = make_high_contrast_png(56, 56, false);
    let (plan56, gpu56, st56) = model.encode_image_borrowed_f32(&png56).unwrap();
    assert!(!st56.cache_hit);
    assert_eq!(model.arena_snapshot(), arena_before);

    let basalt = BasaltFile::open(path).unwrap();
    let t_cpu = Instant::now();
    let cpu_ref = CpuVisionRef::open(&basalt, v_cfg).unwrap();
    let dec56 = decode_image_bytes(&png56).unwrap();
    let planar56 = preprocess_mistral5(&dec56, plan56);
    let cpu56 = cpu_ref.forward_planar(&planar56, plan56);
    let cos56 = cosine_similarity(&cpu56, &gpu56);
    println!(
        "real 56x56 parity: cos_sim={cos56:.6} gpu_ms={:.2} cpu_ms={:.1} borrowed_sbs={} shrunk_sbs={} vram_delta={}B",
        st56.encode_ms,
        t_cpu.elapsed().as_secs_f64() * 1000.0,
        st56.borrowed_sbs,
        st56.shrunk_expert_sbs,
        st56.vram_delta_bytes
    );
    assert!(
        cos56 >= 0.9999,
        "real 30-layer ViT GPU vs CPU cos_sim {cos56:.6} < 0.9999"
    );

    let png224 = make_high_contrast_png(224, 224, false);
    let (_, _, st224) = model.encode_image_borrowed_f32(&png224).unwrap();
    assert!(!st224.cache_hit);
    assert_eq!(model.arena_snapshot(), arena_before);
    println!(
        "real 224x224: encode_ms={:.2} borrowed_sbs={} shrunk_sbs={} vram_delta={}B",
        st224.encode_ms, st224.borrowed_sbs, st224.shrunk_expert_sbs, st224.vram_delta_bytes
    );

    let png560 = make_high_contrast_png(560, 560, false);
    let (_, rows560_a, st560_a) = model.encode_image_borrowed_f32(&png560).unwrap();
    assert!(!st560_a.cache_hit);
    assert_eq!(model.arena_snapshot(), arena_before);
    let (_, rows560_b, st560_b) = model.encode_image_borrowed_f32(&png560).unwrap();
    assert!(st560_b.cache_hit);
    assert_eq!(rows560_a, rows560_b);
    println!(
        "real 560x560: miss_ms={:.2} hit_ms={:.3} borrowed_sbs={} shrunk_sbs={} vram_delta={}B",
        st560_a.encode_ms,
        st560_b.encode_ms,
        st560_a.borrowed_sbs,
        st560_a.shrunk_expert_sbs,
        st560_a.vram_delta_bytes
    );

    let proc_vram_after = query_process_vram_mib();
    let (free_after, _) = rt.free_vram().unwrap();
    println!(
        "real vram check: proc_before={proc_vram_before:?}MiB proc_after={proc_vram_after:?}MiB free_delta={}B",
        (free_before as i64) - (free_after as i64)
    );
    if let (Some(b), Some(a)) = (proc_vram_before, proc_vram_after) {
        assert_eq!(
            a, b,
            "real vision encodes leaked process VRAM: before={b} MiB after={a} MiB"
        );
    }
    assert!(
        free_before.saturating_sub(free_after) <= (4 << 20),
        "real vision encodes global VRAM drop exceeded 4 MiB: before={free_before} after={free_after}"
    );
}

#[test]
fn image_crate_webp_gif_exif_limits_and_antialias_downsample() {
    let gif_1x1_red: &[u8] = &[
        b'G', b'I', b'F', b'8', b'9', b'a', 1, 0, 1, 0, 0x80, 0, 0, 250, 10, 20, 0, 0, 0, 0x2c, 0,
        0, 0, 0, 1, 0, 1, 0, 0, 2, 2, 0x44, 0x01, 0, 0x3b,
    ];
    let dec_gif = decode_image_bytes(gif_1x1_red).unwrap();
    assert_eq!((dec_gif.width, dec_gif.height), (1, 1));
    assert_eq!(&dec_gif.rgb, &[250, 10, 20]);

    let mut exif_jpeg = encode_solid_baseline_jpeg(16, 8, 180, 90, 45);
    let exif_app1: &[u8] = &[
        0xff, 0xe1, 0x00, 0x22, b'E', b'x', b'i', b'f', 0x00, 0x00, b'M', b'M', 0x00, 0x2a, 0x00,
        0x00, 0x00, 0x08, 0x00, 0x01, 0x01, 0x12, 0x00, 0x03, 0x00, 0x00, 0x00, 0x01, 0x00, 0x06,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    ];
    exif_jpeg.splice(2..2, exif_app1.iter().copied());
    let dec_exif = decode_image_bytes(&exif_jpeg).unwrap();
    assert_eq!((dec_exif.width, dec_exif.height), (8, 16));

    let mut huge_ihdr = Vec::with_capacity(13);
    huge_ihdr.extend_from_slice(&16384u32.to_be_bytes());
    huge_ihdr.extend_from_slice(&16384u32.to_be_bytes());
    huge_ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    let mut huge_png = Vec::new();
    huge_png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    huge_png.extend_from_slice(&png_chunk(b"IHDR", &huge_ihdr));
    huge_png.extend_from_slice(&png_chunk(b"IEND", &[]));
    assert!(decode_image_bytes(&huge_png).is_err());

    let cw = 560usize;
    let ch = 560usize;
    let mut checker = vec![0u8; cw * ch * 3];
    for y in 0..ch {
        for x in 0..cw {
            let v = if ((x + y) & 1) == 0 { 255u8 } else { 0u8 };
            let p = (y * cw + x) * 3;
            checker[p] = v;
            checker[p + 1] = v;
            checker[p + 2] = v;
        }
    }
    let checker_img = DecodedImage {
        width: cw,
        height: ch,
        rgb: checker,
    };
    let small_plan = plan_image(cw, ch, 56, 14, 2).unwrap();
    assert_eq!((small_plan.width_px(), small_plan.height_px()), (56, 56));
    let aa_planar = preprocess_mistral5(&checker_img, small_plan);
    let plane = 56 * 56;
    let mut max_dev = 0.0f32;
    let mean0 = aa_planar[..plane].iter().sum::<f32>() / (plane as f32);
    for y in 4..52 {
        for x in 4..52 {
            max_dev = max_dev.max((aa_planar[y * 56 + x] - mean0).abs());
        }
    }
    assert!(
        max_dev < 0.05,
        "antialiased downsampling left checkerboard ripple max_dev={max_dev}"
    );
}

#[test]
fn synthetic_mistral5_vision_backend_trait_and_broker_transient() {
    let cache = shared_nvrtc_cache_dir();
    let gpu = GpuCtx::new(Some(&cache));
    let (rt, kernels, gemm) = gpu.refs();
    let tmp = TempDir::new("vision_m5_backend_broker");
    let path = tmp.path.join("m5_vis_broker.basalt");
    write_synthetic_mistral5_with_vision(&path, 2, 256, 512, 2, 14, 2, 280);

    let broker = VramBroker::with_budget(&rt, 1024 << 20, 0).unwrap();
    let opts = Mistral5LoadOptions {
        nvrtc_cache_dir: Some(cache),
        kv_dtype: caldera_hal::DType::Bf16,
        max_vram_arena_bytes: Some(256 << 20),
        vram_broker: Some(Arc::clone(&broker)),
        ..Default::default()
    };
    let mut model = Mistral5Model::open(&rt, kernels, gemm, &path, opts).unwrap();
    assert_eq!(broker.snapshot().total_leased_slabs(), 1);

    let png = make_high_contrast_png(56, 56, false);
    let media_input = MediaInput::Image {
        bytes: png.clone(),
        media_type: "image/png".to_string(),
    };

    let (planned, encoded, break_id, end_id) = {
        let vb = model.as_vision().expect("VisionBackend must be available");
        assert_eq!(vb.placeholder_token_id(), 10);
        assert_eq!(vb.media_break_token_id(), Some(12));
        assert_eq!(vb.media_end_token_id(), Some(13));
        let planned = vb.plan_media(&media_input).unwrap();
        assert_eq!(planned.token_count, 4);
        assert_eq!(
            planned.expanded_placeholder_tokens,
            vec![10, 10, 12, 10, 10, 13]
        );
        assert_eq!(vb.hash_media_input(&media_input), planned.content_hash);
        let encoded = vb.encode_media(&media_input).unwrap();
        assert_eq!(encoded.token_count, 4);
        (
            planned,
            encoded,
            vb.media_break_token_id(),
            vb.media_end_token_id(),
        )
    };
    assert_eq!(broker.snapshot().transient_slabs, 0);

    let mut prompt = vec![1u32, 3];
    let span_start = prompt.len();
    prompt.extend_from_slice(&planned.expanded_placeholder_tokens);
    let span_end = prompt.len();
    prompt.extend_from_slice(&[20, 21, 4]);
    assert_eq!(
        find_delimited_media_spans(&prompt, 10, break_id, end_id),
        vec![(span_start, span_end)]
    );

    let mut tap = EagerDebugTap::disabled();
    model.reset_seq(0).unwrap();
    let direct_out = model
        .prefill_seq_multimodal(0, &prompt, &[png.as_slice()], &mut tap)
        .unwrap();

    ModelBackend::reset_seq(&mut model, 0).unwrap();
    let span = EncodedMediaSpan {
        token_start: span_start,
        token_end: span_end,
        media: encoded,
    };
    let trait_out = ModelBackend::prefill_chunk(&mut model, 0, &prompt, &[span]).unwrap();
    let cos = cosine_similarity(&direct_out.logits, trait_out.logits_f32.as_ref().unwrap());
    assert!(
        cos >= 0.999999,
        "ModelBackend::prefill_chunk media span cos={cos}"
    );
}

#[test]
fn synthetic_mistral5_vision_on_demand_streaming_matches_pinned_exact() {
    let cache = shared_nvrtc_cache_dir();
    let gpu = GpuCtx::new(Some(&cache));
    let (rt, _, gemm) = gpu.refs();
    let tmp = TempDir::new("vision_m5_on_demand_stream");
    let path = tmp.path.join("m5_vis_stream.basalt");
    write_synthetic_mistral5_with_vision(&path, 3, 256, 512, 2, 14, 2, 280);

    let basalt = BasaltFile::open(&path).unwrap();
    let m5_cfg = caldera_models::Mistral5Config::from_basalt(&basalt).unwrap();
    let v_cfg = VisionEncoderConfig::from_pack_meta(
        m5_cfg.vision.as_ref().unwrap(),
        m5_cfg.hidden_size,
        m5_cfg.rms_eps,
    )
    .unwrap();

    let pinned = VisionEncoder::load_from_basalt(&rt, &basalt, v_cfg, Some(&cache)).unwrap();
    let on_demand =
        VisionEncoder::open_on_demand(&rt, &basalt, &path, v_cfg, Some(&cache)).unwrap();
    assert!(!pinned.is_on_demand());
    assert!(pinned.host_weights_bytes() > 0);
    assert!(on_demand.is_on_demand());
    assert_eq!(on_demand.host_weights_bytes(), 0);
    assert_eq!(on_demand.disk_bytes(), 0);

    let broker = VramBroker::with_budget(&rt, 512 << 20, 0).unwrap();
    let png = make_high_contrast_png(56, 56, false);
    let out_pinned = pinned
        .encode_image_with_broker(&broker, &gemm, &png)
        .unwrap();
    let out_stream = on_demand
        .encode_image_with_broker(&broker, &gemm, &png)
        .unwrap();
    assert_eq!(on_demand.host_weights_bytes(), 0);
    assert_eq!(out_pinned.token_count, out_stream.token_count);
    assert_eq!(out_pinned.hidden_size, out_stream.hidden_size);
    assert_eq!(out_pinned.embeddings_f32, out_stream.embeddings_f32);
}
