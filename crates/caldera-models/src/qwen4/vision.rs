pub use crate::common::vision::{
    Qwen3VlVisionConfig as Qwen4VisionConfig, Qwen3VlVisionEncoder as Qwen4VisionEncoder,
    encode_qwen3vl_image_cached as encode_qwen4_image_cached,
    encode_qwen3vl_image_cached_arc as encode_qwen4_image_cached_arc,
    encode_qwen3vl_image_cached_arc_with_broker as encode_qwen4_image_cached_arc_with_broker,
    encode_qwen3vl_image_cached_arc_with_hash as encode_qwen4_image_cached_arc_with_hash,
    preprocess_qwen3vl_merge_patches, read_mmproj_plan_params_from_bytes,
    read_mmproj_plan_params_from_path, read_mmproj_plan_params_from_span,
    try_preprocess_qwen3vl_merge_patches,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ModelError;
    use crate::common::align_up;
    use crate::common::vision::{DecodedImage, ImagePlan, plan_image};
    use caldera_cpu::{bf16_to_f32, f32_to_bf16};
    use caldera_cuda::{CudaRuntime, NvrtcGemmBackend, VramBroker};
    use caldera_formats::GgufFile;
    use std::io::Cursor;
    use std::path::Path;

    fn write_gguf_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn write_gguf_u32_kv(out: &mut Vec<u8>, k: &str, v: u32) {
        write_gguf_str(out, k);
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&v.to_le_bytes());
    }

    fn write_gguf_f32_kv(out: &mut Vec<u8>, k: &str, v: f32) {
        write_gguf_str(out, k);
        out.extend_from_slice(&6u32.to_le_bytes());
        out.extend_from_slice(&v.to_le_bytes());
    }

    struct SynthTensor {
        name: String,
        dims: Vec<u64>,
        ggml_type: u32,
        data: Vec<u8>,
    }

    fn build_synthetic_mmproj(cfg: Qwen4VisionConfig) -> Vec<u8> {
        let mut seed = 0x1234_5678_9abc_def0u64;
        let next_f = |s: &mut u64, scale: f32| -> f32 {
            *s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((*s >> 40) as f32 / 16777216.0) * 2.0 - 1.0;
            u * scale
        };
        let mk_f32 =
            |s: &mut u64, name: String, dims: Vec<u64>, scale: f32, bias: f32| -> SynthTensor {
                let n: usize = dims.iter().map(|&d| d as usize).product();
                let mut data = Vec::with_capacity(n * 4);
                for _ in 0..n {
                    data.extend_from_slice(&(bias + next_f(s, scale)).to_le_bytes());
                }
                SynthTensor {
                    name,
                    dims,
                    ggml_type: 0,
                    data,
                }
            };
        let mk_bf16 = |s: &mut u64, name: String, dims: Vec<u64>, scale: f32| -> SynthTensor {
            let n: usize = dims.iter().map(|&d| d as usize).product();
            let mut data = Vec::with_capacity(n * 2);
            for _ in 0..n {
                data.extend_from_slice(&f32_to_bf16(next_f(s, scale)).to_le_bytes());
            }
            SynthTensor {
                name,
                dims,
                ggml_type: 30,
                data,
            }
        };

        let e = cfg.e_dim as u64;
        let f = cfg.f_dim as u64;
        let pp = cfg.patch_elems() as u64;
        let pg2 = (cfg.pos_grid * cfg.pos_grid) as u64;
        let m4 = 4 * e;
        let th = cfg.target_hidden as u64;

        let mut tensors = vec![
            mk_f32(
                &mut seed,
                "v.patch_embd.weight".into(),
                vec![pp, e],
                0.05,
                0.0,
            ),
            mk_f32(
                &mut seed,
                "v.patch_embd.weight.1".into(),
                vec![pp, e],
                0.05,
                0.0,
            ),
            mk_f32(&mut seed, "v.patch_embd.bias".into(), vec![e], 0.02, 0.0),
            mk_f32(
                &mut seed,
                "v.position_embd.weight".into(),
                vec![e, pg2],
                0.05,
                0.0,
            ),
        ];
        for l in 0..cfg.num_layers {
            let pfx = format!("v.blk.{l}.");
            tensors.push(mk_f32(
                &mut seed,
                format!("{pfx}ln1.weight"),
                vec![e],
                0.1,
                1.0,
            ));
            tensors.push(mk_f32(
                &mut seed,
                format!("{pfx}ln1.bias"),
                vec![e],
                0.02,
                0.0,
            ));
            tensors.push(mk_bf16(
                &mut seed,
                format!("{pfx}attn_qkv.weight"),
                vec![e, 3 * e],
                0.08,
            ));
            tensors.push(mk_f32(
                &mut seed,
                format!("{pfx}attn_qkv.bias"),
                vec![3 * e],
                0.02,
                0.0,
            ));
            tensors.push(mk_bf16(
                &mut seed,
                format!("{pfx}attn_out.weight"),
                vec![e, e],
                0.08,
            ));
            tensors.push(mk_f32(
                &mut seed,
                format!("{pfx}attn_out.bias"),
                vec![e],
                0.02,
                0.0,
            ));
            tensors.push(mk_f32(
                &mut seed,
                format!("{pfx}ln2.weight"),
                vec![e],
                0.1,
                1.0,
            ));
            tensors.push(mk_f32(
                &mut seed,
                format!("{pfx}ln2.bias"),
                vec![e],
                0.02,
                0.0,
            ));
            tensors.push(mk_bf16(
                &mut seed,
                format!("{pfx}ffn_up.weight"),
                vec![e, f],
                0.08,
            ));
            tensors.push(mk_f32(
                &mut seed,
                format!("{pfx}ffn_up.bias"),
                vec![f],
                0.02,
                0.0,
            ));
            tensors.push(mk_bf16(
                &mut seed,
                format!("{pfx}ffn_down.weight"),
                vec![f, e],
                0.08,
            ));
            tensors.push(mk_f32(
                &mut seed,
                format!("{pfx}ffn_down.bias"),
                vec![e],
                0.02,
                0.0,
            ));
        }
        tensors.push(mk_f32(
            &mut seed,
            "v.post_ln.weight".into(),
            vec![e],
            0.1,
            1.0,
        ));
        tensors.push(mk_f32(
            &mut seed,
            "v.post_ln.bias".into(),
            vec![e],
            0.02,
            0.0,
        ));
        tensors.push(mk_bf16(&mut seed, "mm.0.weight".into(), vec![m4, m4], 0.06));
        tensors.push(mk_f32(&mut seed, "mm.0.bias".into(), vec![m4], 0.02, 0.0));
        tensors.push(mk_bf16(&mut seed, "mm.2.weight".into(), vec![m4, th], 0.06));
        tensors.push(mk_f32(&mut seed, "mm.2.bias".into(), vec![th], 0.02, 0.0));

        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&7u64.to_le_bytes());

        write_gguf_u32_kv(&mut out, "clip.vision.image_size", cfg.image_size as u32);
        write_gguf_u32_kv(&mut out, "clip.vision.patch_size", cfg.patch_size as u32);
        write_gguf_u32_kv(
            &mut out,
            "clip.vision.spatial_merge_size",
            cfg.merge_size as u32,
        );
        write_gguf_u32_kv(&mut out, "clip.vision.embedding_length", cfg.e_dim as u32);
        write_gguf_u32_kv(
            &mut out,
            "clip.vision.attention.head_count",
            cfg.heads as u32,
        );
        write_gguf_u32_kv(
            &mut out,
            "clip.vision.feed_forward_length",
            cfg.f_dim as u32,
        );
        write_gguf_f32_kv(
            &mut out,
            "clip.vision.attention.layer_norm_epsilon",
            cfg.eps,
        );

        let mut data_off = 0u64;
        let mut offsets = Vec::with_capacity(tensors.len());
        for t in &tensors {
            data_off = align_up(data_off as usize, 32) as u64;
            offsets.push(data_off);
            data_off += t.data.len() as u64;
        }
        for (t, &off) in tensors.iter().zip(offsets.iter()) {
            write_gguf_str(&mut out, &t.name);
            out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for &d in &t.dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&t.ggml_type.to_le_bytes());
            out.extend_from_slice(&off.to_le_bytes());
        }
        let header_end = align_up(out.len(), 32);
        out.resize(header_end, 0);
        for (t, &off) in tensors.iter().zip(offsets.iter()) {
            let target = header_end + off as usize;
            if out.len() < target {
                out.resize(target, 0);
            }
            out.extend_from_slice(&t.data);
        }
        out
    }

    fn cpu_gelu_exact(x: f32) -> f32 {
        0.5 * x * (1.0 + (0.797_884_6 * x * (1.0 + 0.044_715 * x * x)).tanh())
    }

    fn cpu_layer_norm(
        x: &[f32],
        w: &[f32],
        b: &[f32],
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let xr = &x[r * cols..(r + 1) * cols];
            let yr = &mut out[r * cols..(r + 1) * cols];
            let mean = (xr.iter().map(|&v| v as f64).sum::<f64>() / cols as f64) as f32;
            let sq: f64 = xr.iter().map(|&v| ((v - mean) as f64).powi(2)).sum();
            let inv = 1.0f32 / ((sq / cols as f64) as f32 + eps).sqrt();
            for c in 0..cols {
                yr[c] = (xr[c] - mean) * inv * w[c] + b[c];
            }
        }
        out
    }

    fn cpu_mm_bf16(a: &[f32], w_bf16: &[u8], m: usize, n: usize, k: usize) -> Vec<f32> {
        let a_q: Vec<f32> = a.iter().map(|&v| bf16_to_f32(f32_to_bf16(v))).collect();
        let w_q: Vec<f32> = w_bf16
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16_to_f32(u16::from_le_bytes(c)))
            .collect();
        let mut out = vec![0.0f32; m * n];
        for i in 0..m {
            let ar = &a_q[i * k..(i + 1) * k];
            for j in 0..n {
                let wr = &w_q[j * k..(j + 1) * k];
                let mut acc = 0.0f32;
                for kk in 0..k {
                    acc += ar[kk] * wr[kk];
                }
                out[i * n + j] = acc;
            }
        }
        out
    }

    fn cpu_ref_encode_mmproj(
        mmproj_bytes: &[u8],
        cfg: Qwen4VisionConfig,
        img: &DecodedImage,
        plan: ImagePlan,
    ) -> Vec<f32> {
        let mut cur = Cursor::new(mmproj_bytes);
        let gf = GgufFile::read_from(&mut cur).unwrap();
        let read_f32 = |name: &str| -> Vec<f32> {
            let td = gf.tensors.get(name).unwrap();
            let raw =
                &mmproj_bytes[td.file_offset as usize..(td.file_offset + td.byte_len) as usize];
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect()
        };
        let read_bf16 = |name: &str| -> &[u8] {
            let td = gf.tensors.get(name).unwrap();
            &mmproj_bytes[td.file_offset as usize..(td.file_offset + td.byte_len) as usize]
        };

        let e_dim = cfg.e_dim;
        let heads = cfg.heads;
        let hd = cfg.hd;
        let f_dim = cfg.f_dim;
        let eps = cfg.eps;
        let pp = cfg.patch_elems();
        let pg = cfg.pos_grid;
        let patches = preprocess_qwen3vl_merge_patches(img, plan);
        let gx = plan.grid_x();
        let gy = plan.grid_y();
        let n = gx * gy;

        let w0 = read_f32("v.patch_embd.weight");
        let w1 = read_f32("v.patch_embd.weight.1");
        let bpatch = read_f32("v.patch_embd.bias");
        let pos_tbl = read_f32("v.position_embd.weight");

        let mut x = vec![0.0f32; n * e_dim];
        let half_gx = gx / 2;
        let bilinear_axis = |axis_out: usize, axis_in: usize, i: usize| -> (usize, usize, f32) {
            let sf = if axis_out > 1 && axis_in > 1 {
                (axis_out - 1) as f32 / (axis_in - 1) as f32
            } else {
                axis_out as f32 / axis_in as f32
            };
            let v = (i as f32) / sf;
            let a = (v.floor() as isize).clamp(0, (axis_in - 1) as isize) as usize;
            let b = (a + 1).min(axis_in - 1);
            let d = (v - a as f32).clamp(0.0, 1.0);
            (a, b, d)
        };
        for t in 0..n {
            let prow = &patches[t * pp..(t + 1) * pp];
            let g = t / 4;
            let r = t % 4;
            let py = (g / half_gx) * 2 + r / 2;
            let px = (g % half_gx) * 2 + r % 2;
            let (x0, x1, dx) = bilinear_axis(gx, pg, px);
            let (y0, y1, dy) = bilinear_axis(gy, pg, py);
            for c in 0..e_dim {
                let mut sum = bpatch[c];
                let w0r = &w0[c * pp..(c + 1) * pp];
                let w1r = &w1[c * pp..(c + 1) * pp];
                for k in 0..pp {
                    sum += prow[k] * (w0r[k] + w1r[k]);
                }
                let pa = pos_tbl[(y0 * pg + x0) * e_dim + c];
                let pb = pos_tbl[(y0 * pg + x1) * e_dim + c];
                let pc = pos_tbl[(y1 * pg + x0) * e_dim + c];
                let pd = pos_tbl[(y1 * pg + x1) * e_dim + c];
                let pe = pa * (1.0 - dx) * (1.0 - dy)
                    + pb * dx * (1.0 - dy)
                    + pc * (1.0 - dx) * dy
                    + pd * dx * dy;
                x[t * e_dim + c] = sum + pe;
            }
        }

        let half = hd / 2;
        let quarter = half / 2;
        let mut rc = vec![0.0f32; n * half];
        let mut rs = vec![0.0f32; n * half];
        let ts = 10000.0f32.powf(-2.0 / half as f32);
        for t in 0..n {
            let g = t / 4;
            let r = t % 4;
            let py = (g / half_gx) * 2 + r / 2;
            let px = (g % half_gx) * 2 + r % 2;
            let mut th = py as f32;
            for j in 0..half {
                if j == quarter {
                    th = px as f32;
                }
                rc[t * half + j] = th.cos();
                rs[t * half + j] = th.sin();
                th *= ts;
            }
        }

        let kq_scale = 1.0f32 / (hd as f32).sqrt();
        for l in 0..cfg.num_layers {
            let pfx = format!("v.blk.{l}.");
            let h = cpu_layer_norm(
                &x,
                &read_f32(&format!("{pfx}ln1.weight")),
                &read_f32(&format!("{pfx}ln1.bias")),
                n,
                e_dim,
                eps,
            );
            let mut qkv = cpu_mm_bf16(
                &h,
                read_bf16(&format!("{pfx}attn_qkv.weight")),
                n,
                3 * e_dim,
                e_dim,
            );
            let bqkv = read_f32(&format!("{pfx}attn_qkv.bias"));
            for t in 0..n {
                let row = &mut qkv[t * 3 * e_dim..(t + 1) * 3 * e_dim];
                for i in 0..3 * e_dim {
                    row[i] += bqkv[i];
                }
                for part in 0..2 {
                    for head in 0..heads {
                        let base = part * e_dim + head * hd;
                        for j in 0..half {
                            let c = rc[t * half + j];
                            let s = rs[t * half + j];
                            let a = row[base + j];
                            let b = row[base + j + half];
                            row[base + j] = a * c - b * s;
                            row[base + j + half] = a * s + b * c;
                        }
                    }
                }
            }
            let mut att = vec![0.0f32; n * e_dim];
            let mut scores = vec![0.0f32; n];
            for head in 0..heads {
                let q_off = head * hd;
                let k_off = e_dim + head * hd;
                let v_off = 2 * e_dim + head * hd;
                for qi in 0..n {
                    let qr = &qkv[qi * 3 * e_dim + q_off..qi * 3 * e_dim + q_off + hd];
                    let mut mx = f32::NEG_INFINITY;
                    for ki in 0..n {
                        let kr = &qkv[ki * 3 * e_dim + k_off..ki * 3 * e_dim + k_off + hd];
                        let mut dot = 0.0f32;
                        for d in 0..hd {
                            dot += qr[d] * kr[d];
                        }
                        let sc = dot * kq_scale;
                        scores[ki] = sc;
                        if sc > mx {
                            mx = sc;
                        }
                    }
                    let mut sum = 0.0f32;
                    for sc in &mut scores {
                        *sc = (*sc - mx).exp();
                        sum += *sc;
                    }
                    let inv = 1.0f32 / sum;
                    let dst = &mut att[qi * e_dim + q_off..qi * e_dim + q_off + hd];
                    for (ki, &p_unnorm) in scores.iter().enumerate() {
                        let p = p_unnorm * inv;
                        let vr = &qkv[ki * 3 * e_dim + v_off..ki * 3 * e_dim + v_off + hd];
                        for d in 0..hd {
                            dst[d] += p * vr[d];
                        }
                    }
                }
            }
            let o_proj = cpu_mm_bf16(
                &att,
                read_bf16(&format!("{pfx}attn_out.weight")),
                n,
                e_dim,
                e_dim,
            );
            let bo = read_f32(&format!("{pfx}attn_out.bias"));
            for t in 0..n {
                for c in 0..e_dim {
                    x[t * e_dim + c] += o_proj[t * e_dim + c] + bo[c];
                }
            }
            let h2 = cpu_layer_norm(
                &x,
                &read_f32(&format!("{pfx}ln2.weight")),
                &read_f32(&format!("{pfx}ln2.bias")),
                n,
                e_dim,
                eps,
            );
            let mut ffn = cpu_mm_bf16(
                &h2,
                read_bf16(&format!("{pfx}ffn_up.weight")),
                n,
                f_dim,
                e_dim,
            );
            let bup = read_f32(&format!("{pfx}ffn_up.bias"));
            for t in 0..n {
                let row = &mut ffn[t * f_dim..(t + 1) * f_dim];
                for c in 0..f_dim {
                    row[c] = cpu_gelu_exact(row[c] + bup[c]);
                }
            }
            let d_proj = cpu_mm_bf16(
                &ffn,
                read_bf16(&format!("{pfx}ffn_down.weight")),
                n,
                e_dim,
                f_dim,
            );
            let bdn = read_f32(&format!("{pfx}ffn_down.bias"));
            for t in 0..n {
                for c in 0..e_dim {
                    x[t * e_dim + c] += d_proj[t * e_dim + c] + bdn[c];
                }
            }
        }
        let post = cpu_layer_norm(
            &x,
            &read_f32("v.post_ln.weight"),
            &read_f32("v.post_ln.bias"),
            n,
            e_dim,
            eps,
        );
        let nm = n / 4;
        let mut mid = cpu_mm_bf16(&post, read_bf16("mm.0.weight"), nm, 4 * e_dim, 4 * e_dim);
        let bm0 = read_f32("mm.0.bias");
        for r in 0..nm {
            for c in 0..4 * e_dim {
                mid[r * 4 * e_dim + c] = cpu_gelu_exact(mid[r * 4 * e_dim + c] + bm0[c]);
            }
        }
        let mut out = cpu_mm_bf16(
            &mid,
            read_bf16("mm.2.weight"),
            nm,
            cfg.target_hidden,
            4 * e_dim,
        );
        let bm2 = read_f32("mm.2.bias");
        for r in 0..nm {
            for c in 0..cfg.target_hidden {
                out[r * cfg.target_hidden + c] += bm2[c];
            }
        }
        out
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        dot / (na.sqrt() * nb.sqrt()).max(1e-12)
    }

    fn synthetic_image(w: usize, h: usize) -> DecodedImage {
        let mut rgb = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) * 3;
                rgb[idx] = ((x * 7 + y * 3) & 0xff) as u8;
                rgb[idx + 1] = ((x * 5 + y * 11 + 40) & 0xff) as u8;
                rgb[idx + 2] = ((x * 13 + y * 2 + 120) & 0xff) as u8;
            }
        }
        DecodedImage {
            width: w,
            height: h,
            rgb,
        }
    }

    #[test]
    fn qwen4_vision_gpu_parity_hd72_and_generic() {
        let Ok(rt) = CudaRuntime::new(0) else {
            return;
        };
        let gemm = NvrtcGemmBackend::new(&rt, None).unwrap();

        let cases = [
            (
                Qwen4VisionConfig {
                    image_size: 256,
                    patch_size: 16,
                    merge_size: 2,
                    e_dim: 144,
                    heads: 2,
                    hd: 72,
                    f_dim: 288,
                    eps: 1e-6,
                    pos_grid: 8,
                    num_layers: 3,
                    target_hidden: 192,
                },
                192usize,
                128usize,
            ),
            (
                Qwen4VisionConfig {
                    image_size: 256,
                    patch_size: 16,
                    merge_size: 2,
                    e_dim: 144,
                    heads: 2,
                    hd: 72,
                    f_dim: 288,
                    eps: 1e-6,
                    pos_grid: 8,
                    num_layers: 2,
                    target_hidden: 192,
                },
                192usize,
                192usize,
            ),
            (
                Qwen4VisionConfig {
                    image_size: 128,
                    patch_size: 8,
                    merge_size: 2,
                    e_dim: 64,
                    heads: 4,
                    hd: 16,
                    f_dim: 128,
                    eps: 1e-6,
                    pos_grid: 4,
                    num_layers: 2,
                    target_hidden: 96,
                },
                64usize,
                48usize,
            ),
        ];

        for (ci, (cfg, w, h)) in cases.into_iter().enumerate() {
            let mmproj = build_synthetic_mmproj(cfg);
            let mut enc =
                Qwen4VisionEncoder::from_mmproj_bytes(&rt, &mmproj, cfg.target_hidden, None)
                    .unwrap();
            if ci == 0 {
                for (name, regs, local, smem) in enc.kernel_resource_stats() {
                    assert_eq!(
                        local, 0,
                        "kernel {name} spilled {local}B local memory (regs={regs} smem={smem})"
                    );
                }
            }
            let img = synthetic_image(w, h);
            let plan = plan_image(
                img.width,
                img.height,
                cfg.image_size,
                cfg.patch_size,
                cfg.merge_size,
            )
            .unwrap();
            let gpu = enc.encode_decoded(&gemm, &img, plan, None).unwrap();
            let cpu = cpu_ref_encode_mmproj(&mmproj, cfg, &img, plan);
            assert_eq!(gpu.len(), cpu.len());
            let cos = cosine_sim(&gpu, &cpu);
            let max_abs = gpu
                .iter()
                .zip(cpu.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                cos > 0.9995,
                "case {ci} hd={} cos={cos:.6} max_abs={max_abs:.6}",
                cfg.hd
            );
            assert!(
                max_abs < 0.05,
                "case {ci} hd={} cos={cos:.6} max_abs={max_abs:.6}",
                cfg.hd
            );
            if ci == 0 {
                let broker = VramBroker::new(
                    &rt,
                    caldera_cuda::VramBrokerConfig {
                        budget_bytes: Some(64 << 20),
                        headroom_bytes: 0,
                        slab_bytes: 2 << 20,
                        enforce_live_headroom: false,
                    },
                )
                .unwrap();
                let gpu_b = enc
                    .encode_decoded_with_broker(&broker, &gemm, &img, plan)
                    .unwrap();
                let snap = broker.snapshot();
                assert_eq!(snap.transient_slabs, 0);
                assert_eq!(snap.total_leased_slabs(), 0);
                assert!(cosine_sim(&gpu_b, &gpu) > 0.999999);
                let _ = broker.release_all_free_slabs().unwrap();
                assert_eq!(broker.snapshot().total_physical_slabs, 0);
            }
        }
    }

    #[test]
    #[ignore]
    fn qwen4_vision_real_mmproj_bench() {
        use caldera_formats::BasaltFile;
        use std::time::Instant;

        let Ok(raw_path) = std::env::var("CALDERA_TEST_QWEN4_MODEL")
            .or_else(|_| std::env::var("CALDERA_QWEN4_BASALT"))
        else {
            return;
        };
        let path = Path::new(&raw_path);
        if !path.exists() {
            return;
        }
        let bf = BasaltFile::open(path).unwrap();
        let sec = bf.section("vision/mmproj").unwrap();
        let part_path = bf.part_paths[sec.part as usize].clone();
        let rt = CudaRuntime::new(0).unwrap();
        let gemm = NvrtcGemmBackend::new(&rt, None).unwrap();

        let t_load = Instant::now();
        let mut enc = Qwen4VisionEncoder::load_from_span(
            &rt,
            &part_path,
            sec.offset,
            sec.bytes as usize,
            2048,
            None,
        )
        .unwrap();
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
        let cfg = enc.config();
        let img = synthetic_image(768, 768);
        let plan = plan_image(
            img.width,
            img.height,
            cfg.image_size,
            cfg.patch_size,
            cfg.merge_size,
        )
        .unwrap();
        let ws_mib = enc.workspace_bytes_for_patches(plan.patch_count()) as f64 / (1024.0 * 1024.0);
        let _ = enc.encode_decoded(&gemm, &img, plan, None).unwrap();
        let t1 = Instant::now();
        let out = enc.encode_decoded(&gemm, &img, plan, None).unwrap();
        let enc_ms = t1.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(out.len(), plan.merged_count() * 2048);
        assert!(out.iter().all(|v| v.is_finite()));
        println!(
            "qwen4 real mmproj: load={load_ms:.1}ms ws={ws_mib:.1}MiB patches={} encode_768x768={enc_ms:.1}ms",
            plan.patch_count()
        );
    }

    #[test]
    fn qwen4_vision_odd_grid_rejected_without_panic() {
        let img = synthetic_image(64, 64);
        let odd_gx_plan = ImagePlan {
            cols: 1,
            rows: 4,
            patch_size: 16,
            merge_size: 1,
        };
        let err = try_preprocess_qwen3vl_merge_patches(&img, odd_gx_plan).unwrap_err();
        assert!(matches!(err, ModelError::InvalidConfig(_)));

        let odd_gy_plan = ImagePlan {
            cols: 4,
            rows: 3,
            patch_size: 16,
            merge_size: 1,
        };
        let err2 = try_preprocess_qwen3vl_merge_patches(&img, odd_gy_plan).unwrap_err();
        assert!(matches!(err2, ModelError::InvalidConfig(_)));
    }

    #[test]
    fn qwen4_vision_spatial_grounding_and_bicubic_math() {
        let mut const_rgb = vec![0u8; 96 * 64 * 3];
        for px in const_rgb.as_chunks_mut::<3>().0 {
            px[0] = 200;
            px[1] = 100;
            px[2] = 50;
        }
        let const_img = DecodedImage {
            width: 96,
            height: 64,
            rgb: const_rgb,
        };
        let plan = ImagePlan {
            cols: 3,
            rows: 2,
            patch_size: 16,
            merge_size: 2,
        };
        let patches = try_preprocess_qwen3vl_merge_patches(&const_img, plan).unwrap();
        let pp = 3 * 16 * 16;
        assert_eq!(patches.len(), 24 * pp);
        for blk in patches.chunks_exact(pp) {
            for &r in &blk[0..256] {
                assert!((r - (200.0 - 127.5) / 127.5).abs() < 1e-6);
            }
            for &g in &blk[256..512] {
                assert!((g - (100.0 - 127.5) / 127.5).abs() < 1e-6);
            }
            for &b in &blk[512..768] {
                assert!((b - (50.0 - 127.5) / 127.5).abs() < 1e-6);
            }
        }

        let gx = plan.grid_x();
        let gy = plan.grid_y();
        assert_eq!((gx, gy), (6, 4));
        let mut seen = vec![false; gy * gx];
        let expected_coords = [
            (0, 0),
            (0, 1),
            (1, 0),
            (1, 1),
            (0, 2),
            (0, 3),
            (1, 2),
            (1, 3),
            (0, 4),
            (0, 5),
            (1, 4),
            (1, 5),
            (2, 0),
            (2, 1),
            (3, 0),
            (3, 1),
        ];
        let half_gx = gx / 2;
        for t in 0..(gx * gy) {
            let g = t / 4;
            let r = t % 4;
            let py = (g / half_gx) * 2 + (r / 2);
            let px = (g % half_gx) * 2 + (r % 2);
            if t < expected_coords.len() {
                assert_eq!((py, px), expected_coords[t]);
            }
            seen[py * gx + px] = true;
        }
        assert!(seen.into_iter().all(|v| v));

        let mut quadrant_rgb = vec![0u8; 64 * 64 * 3];
        for y in 0..64 {
            for x in 0..64 {
                let off = (y * 64 + x) * 3;
                quadrant_rgb[off] = if x >= 32 { 255 } else { 0 };
                quadrant_rgb[off + 1] = if y >= 32 { 255 } else { 0 };
                quadrant_rgb[off + 2] = 128;
            }
        }
        let quad_img = DecodedImage {
            width: 64,
            height: 64,
            rgb: quadrant_rgb,
        };
        let qplan = ImagePlan {
            cols: 2,
            rows: 2,
            patch_size: 16,
            merge_size: 2,
        };
        let qpatches = try_preprocess_qwen3vl_merge_patches(&quad_img, qplan).unwrap();
        assert!((qpatches[0] - (-1.0)).abs() < 1e-5);
        assert!((qpatches[256] - (-1.0)).abs() < 1e-5);
        assert!((qpatches[4 * pp] - 1.0).abs() < 1e-5);
        assert!((qpatches[4 * pp + 256] - (-1.0)).abs() < 1e-5);
        assert!((qpatches[8 * pp] - (-1.0)).abs() < 1e-5);
        assert!((qpatches[8 * pp + 256] - 1.0).abs() < 1e-5);
        assert!((qpatches[12 * pp] - 1.0).abs() < 1e-5);
        assert!((qpatches[12 * pp + 256] - 1.0).abs() < 1e-5);

        let cols = 3usize;
        let rows = 2usize;
        let n = cols * rows;
        let p0 = 5i32;
        let mut pos3 = Vec::with_capacity(n);
        for j in 0..n {
            pos3.push((p0, p0 + (j / cols) as i32, p0 + (j % cols) as i32));
        }
        assert_eq!(
            pos3,
            vec![
                (5, 5, 5),
                (5, 5, 6),
                (5, 5, 7),
                (5, 6, 5),
                (5, 6, 6),
                (5, 6, 7),
            ]
        );
        let delta = (cols.max(rows) as i32) - (n as i32);
        assert_eq!(delta, -3);
        let next_text_token_idx = 5 + (n as i32);
        assert_eq!(next_text_token_idx + delta, 8);
    }

    #[test]
    fn qwen3vl_vision_open_on_demand_matches_eager_bit_for_bit() {
        let Ok(rt) = CudaRuntime::new(0) else {
            return;
        };
        let gemm = NvrtcGemmBackend::new(&rt, None).unwrap();
        let broker = VramBroker::new(
            &rt,
            caldera_cuda::VramBrokerConfig {
                budget_bytes: Some(64 << 20),
                headroom_bytes: 0,
                slab_bytes: 2 << 20,
                enforce_live_headroom: false,
            },
        )
        .unwrap();

        let cfg = Qwen4VisionConfig {
            image_size: 128,
            patch_size: 8,
            merge_size: 2,
            e_dim: 64,
            heads: 4,
            hd: 16,
            f_dim: 128,
            eps: 1e-6,
            pos_grid: 4,
            num_layers: 2,
            target_hidden: 96,
        };
        let mmproj = build_synthetic_mmproj(cfg);
        let gguf_path = std::env::temp_dir().join(format!(
            "caldera_qwen3vl_ondemand_{}.gguf",
            std::process::id()
        ));
        std::fs::write(&gguf_path, &mmproj).unwrap();

        let span_off = 517u64;
        let mut container = vec![0xabu8; span_off as usize + mmproj.len() + 33];
        container[span_off as usize..span_off as usize + mmproj.len()].copy_from_slice(&mmproj);
        let container_path = std::env::temp_dir().join(format!(
            "caldera_qwen3vl_ondemand_span_{}.bin",
            std::process::id()
        ));
        std::fs::write(&container_path, &container).unwrap();

        let params_path = read_mmproj_plan_params_from_path(&gguf_path).unwrap();
        let params_span =
            read_mmproj_plan_params_from_span(&container_path, span_off, mmproj.len()).unwrap();
        assert_eq!(
            params_path,
            (cfg.image_size, cfg.patch_size, cfg.merge_size)
        );
        assert_eq!(params_span, params_path);

        let mut eager_path =
            Qwen4VisionEncoder::load_from_gguf_path(&rt, &gguf_path, cfg.target_hidden, None)
                .unwrap();
        let mut eager_span = Qwen4VisionEncoder::load_from_span(
            &rt,
            &container_path,
            span_off,
            mmproj.len(),
            cfg.target_hidden,
            None,
        )
        .unwrap();
        let mut od_path = Qwen4VisionEncoder::open_on_demand_from_gguf_path(
            &rt,
            &gguf_path,
            cfg.target_hidden,
            None,
        )
        .unwrap();
        let mut od_span = Qwen4VisionEncoder::open_on_demand_from_span(
            &rt,
            &container_path,
            span_off,
            mmproj.len(),
            cfg.target_hidden,
            None,
        )
        .unwrap();

        assert!(!eager_path.is_on_demand());
        assert!(!eager_span.is_on_demand());
        assert!(eager_path.host_pinned_bytes() > 0);
        assert!(eager_span.host_pinned_bytes() > 0);
        assert!(od_path.is_on_demand());
        assert!(od_span.is_on_demand());
        assert_eq!(od_path.host_pinned_bytes(), 0);
        assert_eq!(od_span.host_pinned_bytes(), 0);

        let img = synthetic_image(64, 48);
        let plan = plan_image(
            img.width,
            img.height,
            cfg.image_size,
            cfg.patch_size,
            cfg.merge_size,
        )
        .unwrap();

        let out_eager_path = eager_path.encode_decoded(&gemm, &img, plan, None).unwrap();
        let out_eager_span = eager_span.encode_decoded(&gemm, &img, plan, None).unwrap();
        let out_od_path = od_path.encode_decoded(&gemm, &img, plan, None).unwrap();
        let out_od_span = od_span
            .encode_decoded_with_broker(&broker, &gemm, &img, plan)
            .unwrap();

        assert_eq!(od_path.host_pinned_bytes(), 0);
        assert_eq!(od_span.host_pinned_bytes(), 0);
        assert_eq!(broker.snapshot().transient_slabs, 0);

        let assert_exact = |label: &str, got: &[f32], expected: &[f32]| {
            assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
            for (i, (&a, &b)) in got.iter().zip(expected.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{label}: bit mismatch at {i}: got={a} expected={b}"
                );
            }
        };
        assert_exact("eager_span vs eager_path", &out_eager_span, &out_eager_path);
        assert_exact("od_path vs eager_path", &out_od_path, &out_eager_path);
        assert_exact("od_span vs eager_path", &out_od_span, &out_eager_path);

        let _ = std::fs::remove_file(&gguf_path);
        let _ = std::fs::remove_file(&container_path);
    }
}
