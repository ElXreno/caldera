use crate::ModelError;
use crate::common::vision::{
    CachedVisionEmbedding, DecodedImage, ImagePlan, VisionMediaCache, decode_image_bytes,
};
use crate::common::{TENSOR_ALIGN, align_up, check_cu};
use crate::muse_glimmer::MuseGlimmerVisionConfig;
use crate::muse_glimmer::loader::MuseGlimmerModel;
use caldera_cpu::bf16_to_f32;
use caldera_cuda::{
    CuDevicePtr, CuEvent, CudaRuntime, GemmExOp, HostMmapBuffer, MxFp8DensePlanesParams,
    PinnedHostMmap, mxfp8_planes_bytes, mxfp8_planes_scale_offset, nvfp4_planes_bytes,
};
use caldera_formats::BasaltFile;
use caldera_hal::DType;
use caldera_io::{DIRECT_IO_ALIGN, DirectFile, DirectUringReader};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

const GLIMMER_VISION_CHUNK_SMALL: usize = 4800;
const GLIMMER_VISION_CHUNK_LARGE: usize = 2304;

fn glimmer_vision_chunk_for_patches(n_patches: usize) -> usize {
    if n_patches <= GLIMMER_VISION_CHUNK_SMALL {
        n_patches.max(1)
    } else {
        GLIMMER_VISION_CHUNK_LARGE
    }
}

fn tuple_hash_py(a: i64, b: i64) -> u64 {
    let p1 = 11_400_714_785_074_694_791u64;
    let p2 = 14_029_467_366_897_019_727u64;
    let p5 = 2_870_177_450_012_600_261u64;
    let mut acc = p5;
    for lane in [a as u64, b as u64] {
        acc = acc.wrapping_add(lane.wrapping_mul(p2));
        acc = acc.rotate_left(31);
        acc = acc.wrapping_mul(p1);
    }
    acc = acc.wrapping_add(2u64 ^ (p5 ^ 3_527_539u64));
    if acc == u64::MAX {
        1_546_275_796u64
    } else {
        acc
    }
}

pub fn plan_glimmer_image(w: usize, h: usize, max_cells: usize) -> (usize, usize) {
    let cell = 28.0f64;
    let mut ih = (h as f64) / cell;
    let mut iw = (w as f64) / cell;
    let ratio = if ih > 0.0 { iw / ih } else { 1.0 };
    if ih * iw > (max_cells as f64) {
        ih = ((max_cells as f64) / ratio).sqrt();
        iw = ih * ratio;
    }
    let fh = ih.floor() as i64;
    let ch = ih.ceil() as i64;
    let fw = iw.floor() as i64;
    let cw = iw.ceil() as i64;
    let raw = [(fh, fw), (fh, cw), (ch, fw), (ch, cw)];
    let mut slot = [(0i64, 0i64); 8];
    let mut used = [false; 8];
    for c in raw {
        let hash = tuple_hash_py(c.0, c.1);
        let mut perturb = hash;
        let mut i = (hash & 7) as usize;
        loop {
            if !used[i] {
                used[i] = true;
                slot[i] = c;
                break;
            }
            if slot[i] == c {
                break;
            }
            perturb >>= 5;
            i = ((i * 5 + 1) + (perturb as usize)) & 7;
        }
    }
    let mut ok = Vec::with_capacity(4);
    for idx in 0..8 {
        if used[idx] {
            let (rh, rw) = slot[idx];
            if rh >= 1 && rw >= 1 && (rh as usize) * (rw as usize) <= max_cells {
                ok.push((rh as usize, rw as usize));
            }
        }
    }
    if ok.is_empty() {
        ok.push((
            (ih.round_ties_even() as isize).max(1) as usize,
            (iw.round_ties_even() as isize).max(1) as usize,
        ));
    }
    let want = (h as f64) / (w.max(1) as f64);
    let mut best = ok[0];
    let mut bd = ((best.0 as f64) / (best.1 as f64) - want).abs();
    for c in ok {
        let d = ((c.0 as f64) / (c.1 as f64) - want).abs();
        if d < bd {
            bd = d;
            best = c;
        }
    }
    best
}

fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        let px = x * std::f64::consts::PI;
        px.sin() / px
    }
}

fn lanczos3(x: f64) -> f64 {
    if (-3.0..3.0).contains(&x) {
        sinc(x) * sinc(x / 3.0)
    } else {
        0.0
    }
}

struct LanczosAxis {
    start: Vec<usize>,
    size: Vec<usize>,
    weights: Vec<i32>,
    taps: usize,
    precision: u32,
}

fn build_torchvision_axis(in_len: usize, out_len: usize) -> LanczosAxis {
    let scale = (in_len as f64) / (out_len as f64);
    let support = if scale >= 1.0 { 3.0 * scale } else { 3.0 };
    let inv = if scale >= 1.0 { 1.0 / scale } else { 1.0 };
    let taps = (support.ceil() as usize) * 2 + 1;
    let mut wd = vec![0.0f64; out_len * taps];
    let mut start = vec![0usize; out_len];
    let mut size = vec![0usize; out_len];
    let mut wmax = 0.0f64;
    for i in 0..out_len {
        let c = scale * (i as f64 + 0.5);
        let xmin = ((c - support + 0.5).max(0.0)) as usize;
        let xmax = ((c + support + 0.5) as usize).min(in_len);
        let n = xmax.saturating_sub(xmin).min(taps);
        let mut total = 0.0f64;
        for j in 0..n {
            let v = lanczos3(((xmin + j) as f64 - c + 0.5) * inv);
            wd[i * taps + j] = v;
            total += v;
        }
        for j in 0..n {
            if total != 0.0 {
                wd[i * taps + j] /= total;
            }
            wmax = wmax.max(wd[i * taps + j]);
        }
        start[i] = xmin;
        size[i] = n;
    }
    let mut precision = 0u32;
    while precision < 22 {
        if ((0.5 + wmax * ((1u64 << (precision + 1)) as f64)) as i64) >= (1 << 15) {
            break;
        }
        precision += 1;
    }
    let one = (1u64 << precision) as f64;
    let weights = wd
        .into_iter()
        .map(|v| {
            if v < 0.0 {
                (-0.5 + v * one) as i32
            } else {
                (0.5 + v * one) as i32
            }
        })
        .collect();
    LanczosAxis {
        start,
        size,
        weights,
        taps,
        precision,
    }
}

type GlimmerVisionMiss = (usize, [u8; 32], DecodedImage, usize, usize);

fn resample_horiz_rows(
    src: &[u8],
    sw: usize,
    ow: usize,
    ax: &LanczosAxis,
    y_base: usize,
    dst: &mut [u8],
) {
    let init = if ax.precision > 0 {
        1i64 << (ax.precision - 1)
    } else {
        0
    };
    let rows = dst.len() / (ow * 3);
    for r in 0..rows {
        let src_row = &src[(y_base + r) * sw * 3..(y_base + r + 1) * sw * 3];
        let dst_row = &mut dst[r * ow * 3..(r + 1) * ow * 3];
        for x in 0..ow {
            let w_row = &ax.weights[x * ax.taps..];
            let x0 = ax.start[x];
            let n = ax.size[x];
            let mut s0 = init;
            let mut s1 = init;
            let mut s2 = init;
            for k in 0..n {
                let wk = w_row[k] as i64;
                let p = &src_row[(x0 + k) * 3..];
                s0 += (p[0] as i64) * wk;
                s1 += (p[1] as i64) * wk;
                s2 += (p[2] as i64) * wk;
            }
            dst_row[x * 3] = ((s0 >> ax.precision).clamp(0, 255)) as u8;
            dst_row[x * 3 + 1] = ((s1 >> ax.precision).clamp(0, 255)) as u8;
            dst_row[x * 3 + 2] = ((s2 >> ax.precision).clamp(0, 255)) as u8;
        }
    }
}

fn resample_vert_rows(src: &[u8], cur_w: usize, ax: &LanczosAxis, y_base: usize, dst: &mut [u8]) {
    let init = if ax.precision > 0 {
        1i64 << (ax.precision - 1)
    } else {
        0
    };
    let row_stride = cur_w * 3;
    let rows = dst.len() / row_stride;
    let mut acc = vec![0i64; row_stride];
    for r in 0..rows {
        let y = y_base + r;
        let w_row = &ax.weights[y * ax.taps..];
        let y0 = ax.start[y];
        let n = ax.size[y];
        acc.fill(init);
        for k in 0..n {
            let wk = w_row[k] as i64;
            let sr = &src[(y0 + k) * row_stride..(y0 + k + 1) * row_stride];
            for (a, &px) in acc.iter_mut().zip(sr.iter()) {
                *a += (px as i64) * wk;
            }
        }
        let dr = &mut dst[r * row_stride..(r + 1) * row_stride];
        for (d, &a) in dr.iter_mut().zip(acc.iter()) {
            *d = ((a >> ax.precision).clamp(0, 255)) as u8;
        }
    }
}

fn resize_glimmer_rgb(src: &DecodedImage, ow: usize, oh: usize) -> Vec<u8> {
    let sw = src.width;
    let sh = src.height;
    if ow == sw && oh == sh {
        return src.rgb.clone();
    }
    let threads = thread::available_parallelism()
        .map(|n| n.get().clamp(1, 8))
        .unwrap_or(4);
    let mut cur_w = sw;
    let mut cur = if ow != sw {
        let ax = build_torchvision_axis(sw, ow);
        let mut nxt = vec![0u8; ow * sh * 3];
        if sh * ow >= 131_072 && threads > 1 && sh >= threads {
            let chunk_rows = sh.div_ceil(threads);
            let src_ref = src.rgb.as_slice();
            let ax_ref = &ax;
            thread::scope(|s| {
                for (ti, out_chunk) in nxt.chunks_mut(chunk_rows * ow * 3).enumerate() {
                    let y0 = ti * chunk_rows;
                    s.spawn(move || {
                        resample_horiz_rows(src_ref, sw, ow, ax_ref, y0, out_chunk);
                    });
                }
            });
        } else {
            resample_horiz_rows(&src.rgb, sw, ow, &ax, 0, &mut nxt);
        }
        cur_w = ow;
        nxt
    } else {
        src.rgb.clone()
    };

    if oh != sh {
        let ax = build_torchvision_axis(sh, oh);
        let mut nxt = vec![0u8; cur_w * oh * 3];
        if oh * cur_w >= 131_072 && threads > 1 && oh >= threads {
            let chunk_rows = oh.div_ceil(threads);
            let cur_ref = cur.as_slice();
            let ax_ref = &ax;
            thread::scope(|s| {
                for (ti, out_chunk) in nxt.chunks_mut(chunk_rows * cur_w * 3).enumerate() {
                    let y0 = ti * chunk_rows;
                    s.spawn(move || {
                        resample_vert_rows(cur_ref, cur_w, ax_ref, y0, out_chunk);
                    });
                }
            });
        } else {
            resample_vert_rows(&cur, cur_w, &ax, 0, &mut nxt);
        }
        cur = nxt;
    }
    cur
}

fn build_window_order(gh: usize, gw: usize, window: usize) -> (Vec<u32>, Vec<usize>) {
    let nh = gh.div_ceil(window);
    let nw = gw.div_ceil(window);
    let mut order = Vec::with_capacity(gh * gw);
    let mut wins = Vec::new();
    for wy in 0..nh {
        for wx in 0..nw {
            let mut cnt = 0usize;
            for y in (wy * window)..((wy + 1) * window).min(gh) {
                for x in (wx * window)..((wx + 1) * window).min(gw) {
                    order.push((y * gw + x) as u32);
                    cnt += 1;
                }
            }
            if cnt > 0 {
                wins.push(cnt);
            }
        }
    }
    (order, wins)
}

fn read_direct_tensor_vision(
    ring: &mut DirectUringReader,
    basalt: &BasaltFile,
    parts: &mut HashMap<u8, DirectFile>,
    stage: &mut HostMmapBuffer,
    name: &str,
) -> Result<Vec<u8>, ModelError> {
    let loc = basalt.tensor_disk_location(name)?;
    if let std::collections::hash_map::Entry::Vacant(e) = parts.entry(loc.part) {
        let df = DirectFile::open_readonly(&loc.part_path)
            .map_err(|err| ModelError::InvalidConfig(err.to_string()))?;
        e.insert(df);
    }
    let df = parts.get(&loc.part).unwrap();
    let flen = df
        .file_len()
        .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
    let len = loc.byte_len as usize;
    let mut out = vec![0u8; len];
    let a = DIRECT_IO_ALIGN;
    let cap = stage.len() - 2 * a;
    let mut done = 0usize;
    while done < len {
        let cur_off = loc.file_offset + done as u64;
        let aligned = (cur_off / (a as u64)) * (a as u64);
        let pad = (cur_off - aligned) as usize;
        let take = (len - done).min(cap);
        let raw_need = ((cur_off + take as u64).min(flen) - aligned) as usize;
        let got = unsafe {
            ring.read_fd_direct_into_raw(df, aligned, stage.as_mut_ptr(), stage.len(), raw_need)
        }
        .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
        if pad + take > got {
            return Err(ModelError::InvalidConfig(format!(
                "short direct read on {name}"
            )));
        }
        out[done..done + take].copy_from_slice(&stage.as_slice()[pad..pad + take]);
        done += take;
    }
    Ok(out)
}

fn widen_bf16_bytes_to_f32_into(raw: &[u8], dst: &mut [u8]) {
    for (i, &c) in raw.as_chunks::<2>().0.iter().enumerate() {
        let v = bf16_to_f32(u16::from_le_bytes(c));
        dst[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
    }
}

fn widen_bf16_bytes_to_f32_bytes(raw: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; raw.len() * 2];
    widen_bf16_bytes_to_f32_into(raw, &mut out);
    out
}

#[derive(Clone, Copy)]
struct GlimmerVisionLayerLayout {
    ln1w: usize,
    ln1b: usize,
    ln2w: usize,
    ln2b: usize,
    qkv_b: usize,
    out_b: usize,
    up_b: usize,
    down_b: usize,
    qkv_w: usize,
    qkv_w_bytes: usize,
    out_w: usize,
    out_w_bytes: usize,
    up_w: usize,
    up_w_bytes: usize,
    down_w: usize,
    f_pad: usize,
    total_bytes: usize,
}

impl GlimmerVisionLayerLayout {
    fn compute(w: usize, f: usize) -> Self {
        let mut cur = 0usize;
        let mut take = |b: usize| -> usize {
            let off = align_up(cur, TENSOR_ALIGN);
            cur = off + b.max(TENSOR_ALIGN);
            off
        };
        let f_pad = align_up(f, 512);
        let qkv_w_bytes = (3 * w) * (w / 128) * 132;
        let out_w_bytes = w * (w / 128) * 132;
        let up_w_bytes = nvfp4_planes_bytes(f as u32, w as u32);
        let down_w_bytes = w * (f_pad / 128) * 132;

        let ln1w = take(w * 4);
        let ln1b = take(w * 4);
        let ln2w = take(w * 4);
        let ln2b = take(w * 4);
        let qkv_b = take(3 * w * 4);
        let out_b = take(w * 4);
        let up_b = take(f * 4);
        let down_b = take(w * 4);
        let qkv_w = take(qkv_w_bytes);
        let out_w = take(out_w_bytes);
        let up_w = take(up_w_bytes);
        let down_w = take(down_w_bytes);
        let total_bytes = align_up(cur, TENSOR_ALIGN);
        Self {
            ln1w,
            ln1b,
            ln2w,
            ln2b,
            qkv_b,
            out_b,
            up_b,
            down_b,
            qkv_w,
            qkv_w_bytes,
            out_w,
            out_w_bytes,
            up_w,
            up_w_bytes,
            down_w,
            f_pad,
            total_bytes,
        }
    }
}

#[derive(Clone, Copy)]
struct GlimmerVisionGlobalLayout {
    g_patch: usize,
    g_pos: usize,
    g_pre_w: usize,
    g_pre_b: usize,
    g_post_w: usize,
    g_post_b: usize,
    g_inv_freq: usize,
    small_bytes: usize,
    g_fc1_host: usize,
    g_fc1_bytes: usize,
    g_fc2_host: usize,
    g_fc2_bytes: usize,
    g_proj_host: usize,
    g_proj_bytes: usize,
    layers_host_base: usize,
    total_host_bytes: usize,
}

impl GlimmerVisionGlobalLayout {
    fn compute(
        vcfg: &MuseGlimmerVisionConfig,
        text_hidden: usize,
        ls: &GlimmerVisionLayerLayout,
    ) -> Self {
        let w = vcfg.embedding_length;
        let p_dim = vcfg.projector_hidden_size;
        let grid = vcfg.position_grid;
        let patch_row = 2 * 3 * 14 * 14;
        let mut cur = 0usize;
        let take = |c: &mut usize, b: usize| -> usize {
            let off = align_up(*c, TENSOR_ALIGN);
            *c = off + b.max(TENSOR_ALIGN);
            off
        };
        let g_patch = take(&mut cur, w * patch_row * 4);
        let g_pos = take(&mut cur, grid * grid * w * 4);
        let g_pre_w = take(&mut cur, w * 4);
        let g_pre_b = take(&mut cur, w * 4);
        let g_post_w = take(&mut cur, w * 4);
        let g_post_b = take(&mut cur, w * 4);
        let g_inv_freq = take(&mut cur, 24 * 4);
        let small_bytes = align_up(cur, TENSOR_ALIGN);
        cur = small_bytes;

        let g_fc1_bytes = p_dim * 4 * w * 2;
        let g_fc1_host = take(&mut cur, g_fc1_bytes);
        let g_fc2_bytes = p_dim * p_dim * 2;
        let g_fc2_host = take(&mut cur, g_fc2_bytes);
        let g_proj_bytes = text_hidden * p_dim * 2;
        let g_proj_host = take(&mut cur, g_proj_bytes);

        let layers_host_base = align_up(cur, TENSOR_ALIGN);
        let total_host_bytes = align_up(
            layers_host_base + vcfg.block_count * ls.total_bytes,
            DIRECT_IO_ALIGN,
        );
        Self {
            g_patch,
            g_pos,
            g_pre_w,
            g_pre_b,
            g_post_w,
            g_post_b,
            g_inv_freq,
            small_bytes,
            g_fc1_host,
            g_fc1_bytes,
            g_fc2_host,
            g_fc2_bytes,
            g_proj_host,
            g_proj_bytes,
            layers_host_base,
            total_host_bytes,
        }
    }
}

#[derive(Clone, Copy)]
struct GlimmerVisionWorkspace {
    small_globals: CuDevicePtr,
    proj_stage: CuDevicePtr,
    layer: [CuDevicePtr; 2],
    w_bf16_up: CuDevicePtr,
    mx8_scratch: CuDevicePtr,
    x: CuDevicePtr,
    big1: CuDevicePtr,
    big1_bytes: usize,
    big2: CuDevicePtr,
    big2_bytes: usize,
    cbuf: CuDevicePtr,
    hb: CuDevicePtr,
    rgb: CuDevicePtr,
    order: CuDevicePtr,
    at: CuDevicePtr,
    blocks: CuDevicePtr,
    chunk_rows: usize,
    max_blocks_cap: usize,
    total_bytes: usize,
}

pub(crate) struct MuseGlimmerVisionState<'a> {
    rt: &'a CudaRuntime,
    gs: GlimmerVisionGlobalLayout,
    ls: GlimmerVisionLayerLayout,
    up_scales: Vec<f32>,
    weights_host: PinnedHostMmap<'a>,
    io_host: PinnedHostMmap<'a>,
    ready_evs: [CuEvent; 2],
    freed_evs: [CuEvent; 2],
    small_ready_ev: CuEvent,
    proj_ready_ev: CuEvent,
    start_ev: CuEvent,
    done_ev: CuEvent,
}

enum VisionJobKind {
    Copy {
        dst_off: usize,
    },
    PadMx8Cols {
        dst_off: usize,
        rows: usize,
        src_cols: usize,
        dst_cols: usize,
    },
    WidenBf16 {
        dst_off: usize,
    },
    UpScale {
        layer: usize,
    },
}

struct VisionDiskJob {
    name: String,
    part: u8,
    file_offset: u64,
    byte_len: usize,
    kind: VisionJobKind,
}

impl<'a> MuseGlimmerVisionState<'a> {
    fn load(
        rt: &'a CudaRuntime,
        basalt: &BasaltFile,
        vcfg: &MuseGlimmerVisionConfig,
        text_hidden: usize,
    ) -> Result<Self, ModelError> {
        let w = vcfg.embedding_length;
        let f = vcfg.feed_forward_length;
        let p_dim = vcfg.projector_hidden_size;
        let grid = vcfg.position_grid;
        let patch_row = 2 * 3 * 14 * 14;
        if w == 0 || f == 0 || p_dim == 0 || grid == 0 || vcfg.head_count == 0 {
            return Err(ModelError::InvalidConfig(
                "invalid museglimmer.vision geometry".to_string(),
            ));
        }
        if w != vcfg.head_count * 96 || !w.is_multiple_of(128) || !f.is_multiple_of(128) {
            return Err(ModelError::InvalidConfig(format!(
                "unsupported museglimmer.vision dims w={w} f={f} heads={}",
                vcfg.head_count
            )));
        }

        let ls = GlimmerVisionLayerLayout::compute(w, f);
        let gs = GlimmerVisionGlobalLayout::compute(vcfg, text_hidden, &ls);

        let mut jobs: Vec<VisionDiskJob> = Vec::with_capacity(9 + vcfg.block_count * 13);
        let mut add_job =
            |name: String, expected_bytes: usize, kind: VisionJobKind| -> Result<(), ModelError> {
                let loc = basalt.tensor_disk_location(&name)?;
                if (loc.byte_len as usize) != expected_bytes {
                    return Err(ModelError::ShapeMismatch(format!(
                        "vision tensor {name} expected {expected_bytes}B, got {}B",
                        loc.byte_len
                    )));
                }
                jobs.push(VisionDiskJob {
                    name,
                    part: loc.part,
                    file_offset: loc.file_offset,
                    byte_len: expected_bytes,
                    kind,
                });
                Ok(())
            };

        add_job(
            "v.patch_embd".into(),
            w * patch_row * 2,
            VisionJobKind::WidenBf16 {
                dst_off: gs.g_patch,
            },
        )?;
        add_job(
            "v.position_embd".into(),
            grid * grid * w * 2,
            VisionJobKind::WidenBf16 { dst_off: gs.g_pos },
        )?;
        add_job(
            "v.ln_pre.weight".into(),
            w * 2,
            VisionJobKind::WidenBf16 {
                dst_off: gs.g_pre_w,
            },
        )?;
        add_job(
            "v.ln_pre.bias".into(),
            w * 2,
            VisionJobKind::WidenBf16 {
                dst_off: gs.g_pre_b,
            },
        )?;
        add_job(
            "v.ln_post.weight".into(),
            w * 2,
            VisionJobKind::WidenBf16 {
                dst_off: gs.g_post_w,
            },
        )?;
        add_job(
            "v.ln_post.bias".into(),
            w * 2,
            VisionJobKind::WidenBf16 {
                dst_off: gs.g_post_b,
            },
        )?;
        add_job(
            "v.adapter_fc1".into(),
            gs.g_fc1_bytes,
            VisionJobKind::Copy {
                dst_off: gs.g_fc1_host,
            },
        )?;
        add_job(
            "v.adapter_fc2".into(),
            gs.g_fc2_bytes,
            VisionJobKind::Copy {
                dst_off: gs.g_fc2_host,
            },
        )?;
        add_job(
            "v.projection".into(),
            gs.g_proj_bytes,
            VisionJobKind::Copy {
                dst_off: gs.g_proj_host,
            },
        )?;

        for l in 0..vcfg.block_count {
            let b = gs.layers_host_base + l * ls.total_bytes;
            let pfx = format!("v.blk.{l}");
            add_job(
                format!("{pfx}.ln1.weight"),
                w * 2,
                VisionJobKind::WidenBf16 {
                    dst_off: b + ls.ln1w,
                },
            )?;
            add_job(
                format!("{pfx}.ln1.bias"),
                w * 2,
                VisionJobKind::WidenBf16 {
                    dst_off: b + ls.ln1b,
                },
            )?;
            add_job(
                format!("{pfx}.ln2.weight"),
                w * 2,
                VisionJobKind::WidenBf16 {
                    dst_off: b + ls.ln2w,
                },
            )?;
            add_job(
                format!("{pfx}.ln2.bias"),
                w * 2,
                VisionJobKind::WidenBf16 {
                    dst_off: b + ls.ln2b,
                },
            )?;
            add_job(
                format!("{pfx}.attn_qkv.bias"),
                3 * w * 2,
                VisionJobKind::WidenBf16 {
                    dst_off: b + ls.qkv_b,
                },
            )?;
            add_job(
                format!("{pfx}.attn_out.bias"),
                w * 2,
                VisionJobKind::WidenBf16 {
                    dst_off: b + ls.out_b,
                },
            )?;
            add_job(
                format!("{pfx}.ffn_up.bias"),
                f * 2,
                VisionJobKind::WidenBf16 {
                    dst_off: b + ls.up_b,
                },
            )?;
            add_job(
                format!("{pfx}.ffn_down.bias"),
                w * 2,
                VisionJobKind::WidenBf16 {
                    dst_off: b + ls.down_b,
                },
            )?;
            add_job(
                format!("{pfx}.attn_qkv.weight"),
                ls.qkv_w_bytes,
                VisionJobKind::Copy {
                    dst_off: b + ls.qkv_w,
                },
            )?;
            add_job(
                format!("{pfx}.attn_out.weight"),
                ls.out_w_bytes,
                VisionJobKind::Copy {
                    dst_off: b + ls.out_w,
                },
            )?;
            add_job(
                format!("{pfx}.ffn_up.weight"),
                ls.up_w_bytes,
                VisionJobKind::Copy {
                    dst_off: b + ls.up_w,
                },
            )?;
            add_job(
                format!("{pfx}.ffn_up.scale"),
                4,
                VisionJobKind::UpScale { layer: l },
            )?;
            let down_disk_bytes = w * (f / 128) * 132;
            let down_kind = if ls.f_pad == f {
                VisionJobKind::Copy {
                    dst_off: b + ls.down_w,
                }
            } else {
                VisionJobKind::PadMx8Cols {
                    dst_off: b + ls.down_w,
                    rows: w,
                    src_cols: f,
                    dst_cols: ls.f_pad,
                }
            };
            add_job(format!("{pfx}.ffn_down.weight"), down_disk_bytes, down_kind)?;
        }

        jobs.sort_by_key(|j| (j.part, j.file_offset));

        let mut host_buf = HostMmapBuffer::alloc(gs.total_host_bytes, 0)?;
        for j in 0..24 {
            let freq = 1.0f32 / (vcfg.rope_theta as f32).powf((2 * j) as f32 / 48.0f32);
            let off = gs.g_inv_freq + j * 4;
            host_buf.as_mut_slice()[off..off + 4].copy_from_slice(&freq.to_le_bytes());
        }

        let mut up_scales = vec![0.0f32; vcfg.block_count];
        let mut ring = DirectUringReader::new(16, 64 << 10)
            .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
        let mut part_files: HashMap<u8, (DirectFile, u64)> = HashMap::new();
        for (p_idx, pp) in basalt.part_paths.iter().enumerate() {
            let df = DirectFile::open_readonly(pp)
                .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
            let flen = df
                .file_len()
                .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
            part_files.insert(p_idx as u8, (df, flen));
        }

        let win_cap = 32 << 20;
        let mut stage = HostMmapBuffer::alloc(win_cap + 2 * DIRECT_IO_ALIGN, 0)?;
        let mut idx = 0usize;
        while idx < jobs.len() {
            let p = jobs[idx].part;
            let (df, flen) = &part_files[&p];
            if jobs[idx].byte_len > win_cap {
                let job = &jobs[idx];
                let dst_off = match job.kind {
                    VisionJobKind::Copy { dst_off } => dst_off,
                    VisionJobKind::PadMx8Cols { .. }
                    | VisionJobKind::WidenBf16 { .. }
                    | VisionJobKind::UpScale { .. } => {
                        return Err(ModelError::InvalidConfig(format!(
                            "oversized widened vision tensor {}",
                            job.name
                        )));
                    }
                };
                let mut done = 0usize;
                while done < job.byte_len {
                    let cur_off = job.file_offset + done as u64;
                    let aligned = cur_off & !((DIRECT_IO_ALIGN as u64) - 1);
                    let pad = (cur_off - aligned) as usize;
                    let take = (job.byte_len - done).min(win_cap);
                    let raw_need = align_up(pad + take, DIRECT_IO_ALIGN)
                        .min((flen.saturating_sub(aligned)) as usize);
                    let got = unsafe {
                        ring.read_fd_direct_into_raw(
                            df,
                            aligned,
                            stage.as_mut_ptr(),
                            stage.len(),
                            raw_need,
                        )
                    }
                    .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
                    if pad + take > got {
                        return Err(ModelError::InvalidConfig(format!(
                            "short direct read on {}",
                            job.name
                        )));
                    }
                    host_buf.as_mut_slice()[dst_off + done..dst_off + done + take]
                        .copy_from_slice(&stage.as_slice()[pad..pad + take]);
                    done += take;
                }
                idx += 1;
                continue;
            }

            let win_off = jobs[idx].file_offset & !((DIRECT_IO_ALIGN as u64) - 1);
            let mut raw_end = jobs[idx].file_offset + jobs[idx].byte_len as u64;
            let mut end_idx = idx + 1;
            while end_idx < jobs.len() && jobs[end_idx].part == p {
                let cand_end =
                    raw_end.max(jobs[end_idx].file_offset + jobs[end_idx].byte_len as u64);
                let gap = jobs[end_idx].file_offset.saturating_sub(raw_end);
                let span = align_up((cand_end - win_off) as usize, DIRECT_IO_ALIGN);
                if gap <= (1 << 20) && span <= win_cap {
                    raw_end = cand_end;
                    end_idx += 1;
                } else {
                    break;
                }
            }
            let read_len = align_up((raw_end - win_off) as usize, DIRECT_IO_ALIGN)
                .min((flen.saturating_sub(win_off)) as usize);
            let got = unsafe {
                ring.read_fd_direct_into_raw(df, win_off, stage.as_mut_ptr(), stage.len(), read_len)
            }
            .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
            if got < (raw_end - win_off) as usize {
                return Err(ModelError::InvalidConfig(
                    "short direct window read loading vision weights".to_string(),
                ));
            }
            let src_win = stage.as_slice();
            let dst_all = host_buf.as_mut_slice();
            for job in &jobs[idx..end_idx] {
                let rel = (job.file_offset - win_off) as usize;
                let slice = &src_win[rel..rel + job.byte_len];
                match job.kind {
                    VisionJobKind::Copy { dst_off } => {
                        dst_all[dst_off..dst_off + job.byte_len].copy_from_slice(slice);
                    }
                    VisionJobKind::PadMx8Cols {
                        dst_off,
                        rows,
                        src_cols,
                        dst_cols,
                    } => {
                        let sr = (src_cols / 128) * 132;
                        let dr = (dst_cols / 128) * 132;
                        dst_all[dst_off..dst_off + rows * dr].fill(0);
                        for r in 0..rows {
                            dst_all[dst_off + r * dr..dst_off + r * dr + sr]
                                .copy_from_slice(&slice[r * sr..(r + 1) * sr]);
                        }
                    }
                    VisionJobKind::WidenBf16 { dst_off } => {
                        widen_bf16_bytes_to_f32_into(
                            slice,
                            &mut dst_all[dst_off..dst_off + job.byte_len * 2],
                        );
                    }
                    VisionJobKind::UpScale { layer } => {
                        if slice.len() < 4 {
                            return Err(ModelError::ShapeMismatch(format!(
                                "{} expected >= 4B, got {}B",
                                job.name,
                                slice.len()
                            )));
                        }
                        let sc = f32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]);
                        if !sc.is_finite() || sc <= 0.0 {
                            return Err(ModelError::InvalidConfig(format!(
                                "{} has invalid scale {sc}",
                                job.name
                            )));
                        }
                        up_scales[layer] = sc;
                    }
                }
            }
            idx = end_idx;
        }

        let weights_host = PinnedHostMmap::register_existing(rt, host_buf)?;
        let max_toks = vcfg.max_image_tokens.max(1024);
        let init_io = align_up((max_toks * text_hidden * 4).max(32 << 20), DIRECT_IO_ALIGN);
        let io_host = PinnedHostMmap::alloc_and_register(rt, init_io, 0)?;

        let mut evs: [CuEvent; 8] = [std::ptr::null_mut(); 8];
        for slot in &mut evs {
            match rt.create_event_disable_timing() {
                Ok(ev) => *slot = ev,
                Err(err) => {
                    for &prev in &evs {
                        if !prev.is_null() {
                            let _ = rt.destroy_event(prev);
                        }
                    }
                    return Err(ModelError::Cuda(err));
                }
            }
        }

        Ok(Self {
            rt,
            gs,
            ls,
            up_scales,
            weights_host,
            io_host,
            ready_evs: [evs[0], evs[1]],
            freed_evs: [evs[2], evs[3]],
            small_ready_ev: evs[4],
            proj_ready_ev: evs[5],
            start_ev: evs[6],
            done_ev: evs[7],
        })
    }

    fn carve_workspace(
        &self,
        base: CuDevicePtr,
        max_patches: usize,
        vcfg: &MuseGlimmerVisionConfig,
        text_hidden: usize,
    ) -> GlimmerVisionWorkspace {
        let w = vcfg.embedding_length;
        let f = vcfg.feed_forward_length;
        let p_dim = vcfg.projector_hidden_size;
        let patch_row = 2 * 3 * 14 * 14;
        let max_nm = (max_patches / 4).max(1);
        let chunk_rows = glimmer_vision_chunk_for_patches(max_patches);
        let max_blocks_cap =
            2 * (max_patches / 64 + 2 * (max_patches / 1024 + 2) + max_patches / 32 + 64);

        let mut cur = 0usize;
        let mut take = |bytes: usize| -> CuDevicePtr {
            let off = align_up(cur, TENSOR_ALIGN);
            cur = off + bytes.max(TENSOR_ALIGN);
            base + off as u64
        };

        let small_globals = take(self.gs.small_bytes);
        let proj_all_bytes = (self.gs.g_proj_host + self.gs.g_proj_bytes) - self.gs.g_fc1_host;
        let proj_stage = take(proj_all_bytes);
        let stage_bytes = 2 * self.ls.total_bytes;
        let stage = take(stage_bytes);
        let layer0 = stage;
        let layer1 = stage + self.ls.total_bytes as u64;

        let w_bf16_up = take(f * w * 2);
        let mx8_scratch = take(align_up(
            mxfp8_planes_bytes(chunk_rows as u32, w.max(self.ls.f_pad) as u32),
            TENSOR_ALIGN,
        ));
        let x = take((max_patches * w * 4).max(max_nm * p_dim * 2));

        let big1_bytes = (3 * max_patches * w * 2)
            .max(max_patches * patch_row * 4)
            .max(max_nm * 4 * w * 2)
            .max(max_nm * text_hidden * 4);
        let big1 = take(big1_bytes);

        let big2_bytes = (max_patches * w * 4)
            .max(max_patches * w * 2)
            .max(max_nm * p_dim * 4);
        let big2 = take(big2_bytes);

        let cbuf = take((chunk_rows * (3 * w) * 4).max(f * 4));
        let hb = take(chunk_rows * w * 2);
        let rgb = take(max_patches * 14 * 14 * 3);
        let order = take(max_patches * 4);
        let at = take(max_patches * 4);
        let blocks = take(max_blocks_cap * 16);
        let total_bytes = align_up(cur, TENSOR_ALIGN);

        GlimmerVisionWorkspace {
            small_globals,
            proj_stage,
            layer: [layer0, layer1],
            w_bf16_up,
            mx8_scratch,
            x,
            big1,
            big1_bytes,
            big2,
            big2_bytes,
            cbuf,
            hb,
            rgb,
            order,
            at,
            blocks,
            chunk_rows,
            max_blocks_cap,
            total_bytes,
        }
    }
}

impl Drop for MuseGlimmerVisionState<'_> {
    fn drop(&mut self) {
        let _ = self.rt.blocking_sync_compute();
        let _ = self.rt.blocking_sync_copy();
        for ev in self.ready_evs {
            if !ev.is_null() {
                let _ = self.rt.destroy_event(ev);
            }
        }
        for ev in self.freed_evs {
            if !ev.is_null() {
                let _ = self.rt.destroy_event(ev);
            }
        }
        if !self.small_ready_ev.is_null() {
            let _ = self.rt.destroy_event(self.small_ready_ev);
        }
        if !self.proj_ready_ev.is_null() {
            let _ = self.rt.destroy_event(self.proj_ready_ev);
        }
        if !self.start_ev.is_null() {
            let _ = self.rt.destroy_event(self.start_ev);
        }
        if !self.done_ev.is_null() {
            let _ = self.rt.destroy_event(self.done_ev);
        }
    }
}

impl<'a> MuseGlimmerModel<'a> {
    pub fn vision_arena_bytes_for_patches(&self, n_patches: usize) -> Result<usize, ModelError> {
        let vcfg = self.cfg.vision.as_ref().ok_or_else(|| {
            ModelError::InvalidConfig("model pack has no museglimmer.vision metadata".to_string())
        })?;
        if let Some(state) = self.vision_state.as_ref() {
            return Ok(state
                .carve_workspace(0, n_patches, vcfg, self.cfg.hidden_size)
                .total_bytes);
        }
        let ls = GlimmerVisionLayerLayout::compute(vcfg.embedding_length, vcfg.feed_forward_length);
        let gs = GlimmerVisionGlobalLayout::compute(vcfg, self.cfg.hidden_size, &ls);
        let w = vcfg.embedding_length;
        let f = vcfg.feed_forward_length;
        let p_dim = vcfg.projector_hidden_size;
        let e = self.cfg.hidden_size;
        let patch_row = 2 * 3 * 14 * 14;
        let max_nm = (n_patches / 4).max(1);
        let chunk_rows = glimmer_vision_chunk_for_patches(n_patches);
        let max_blocks_cap =
            2 * (n_patches / 64 + 2 * (n_patches / 1024 + 2) + n_patches / 32 + 64);

        let mut cur = 0usize;
        let mut take = |bytes: usize| {
            let off = align_up(cur, TENSOR_ALIGN);
            cur = off + bytes.max(TENSOR_ALIGN);
        };
        take(gs.small_bytes);
        take((gs.g_proj_host + gs.g_proj_bytes) - gs.g_fc1_host);
        take(2 * ls.total_bytes);
        take(f * w * 2);
        take(align_up(
            mxfp8_planes_bytes(chunk_rows as u32, w.max(ls.f_pad) as u32),
            TENSOR_ALIGN,
        ));
        take((n_patches * w * 4).max(max_nm * p_dim * 2));
        take(
            (3 * n_patches * w * 2)
                .max(n_patches * patch_row * 4)
                .max(max_nm * 4 * w * 2)
                .max(max_nm * e * 4),
        );
        take(
            (n_patches * w * 4)
                .max(n_patches * w * 2)
                .max(max_nm * p_dim * 4),
        );
        take((chunk_rows * (3 * w) * 4).max(f * 4));
        take(chunk_rows * w * 2);
        take(n_patches * 14 * 14 * 3);
        take(n_patches * 4);
        take(n_patches * 4);
        take(max_blocks_cap * 16);
        Ok(align_up(cur, TENSOR_ALIGN))
    }

    pub fn encode_images_cached(
        &mut self,
        image_bytes: &[&[u8]],
    ) -> Result<Vec<Arc<CachedVisionEmbedding>>, ModelError> {
        if image_bytes.is_empty() {
            return Ok(Vec::new());
        }
        let vcfg: MuseGlimmerVisionConfig = self.cfg.vision.clone().ok_or_else(|| {
            ModelError::InvalidConfig("model pack has no museglimmer.vision metadata".to_string())
        })?;
        let t0 = Instant::now();
        self.rt.bind_current_thread()?;

        let mut results: Vec<Option<Arc<CachedVisionEmbedding>>> = vec![None; image_bytes.len()];
        let mut misses: Vec<GlimmerVisionMiss> = Vec::new();
        let mut max_patches = 0usize;
        let mut max_src_rgb_bytes = 0usize;

        for (idx, &raw_bytes) in image_bytes.iter().enumerate() {
            let h = VisionMediaCache::hash_bytes(raw_bytes);
            if let Some(cached) = self.vision_cache.get(&h) {
                results[idx] = Some(cached);
                continue;
            }
            let dec = decode_image_bytes(raw_bytes)?;
            let (rows_cells, cols_cells) =
                plan_glimmer_image(dec.width, dec.height, vcfg.max_image_tokens);
            let n_patches = rows_cells * cols_cells * 4;
            max_patches = max_patches.max(n_patches);
            max_src_rgb_bytes = max_src_rgb_bytes.max(dec.rgb.len() + (512 << 10));
            misses.push((idx, h, dec, rows_cells, cols_cells));
        }

        if misses.is_empty() {
            return Ok(results.into_iter().map(|r| r.unwrap()).collect());
        }

        if self.vision_state.is_none() {
            self.vision_state = Some(MuseGlimmerVisionState::load(
                self.rt,
                &self.basalt,
                &vcfg,
                self.cfg.hidden_size,
            )?);
        }

        let w = vcfg.embedding_length;
        let f = vcfg.feed_forward_length;
        let p_dim = vcfg.projector_hidden_size;
        let e = self.cfg.hidden_size;
        let grid = vcfg.position_grid;
        let heads = vcfg.head_count;
        let patch_row = 2 * 3 * 14 * 14;
        let max_nm = max_patches / 4;

        let arena_bytes = {
            let state = self.vision_state.as_ref().unwrap();
            state.carve_workspace(0, max_patches, &vcfg, e).total_bytes
        };
        let arena = self.rt.alloc_bytes(arena_bytes)?;

        let run_res = (|| -> Result<(), ModelError> {
            let state = self.vision_state.as_mut().unwrap();
            let ws = state.carve_workspace(arena, max_patches, &vcfg, e);
            let max_rgb_bytes = (max_patches * 14 * 14 * 3).max(max_src_rgb_bytes);
            let max_meta_bytes = align_up(max_patches * 4, 16) * 2 + ws.max_blocks_cap * 16;
            let max_in_bytes = align_up(max_rgb_bytes, 16) + max_meta_bytes;
            let max_out_bytes = max_nm * e * 4;
            let need_io = align_up(max_in_bytes.max(max_out_bytes), DIRECT_IO_ALIGN);
            if state.io_host.len() < need_io {
                self.rt.blocking_sync_compute()?;
                self.rt.blocking_sync_copy()?;
                state.io_host = PinnedHostMmap::alloc_and_register(self.rt, need_io, 0)?;
            }

            let st = self.rt.compute_stream;
            let cs = self.rt.copy_stream;
            let gs = state.gs;
            let ls = state.ls;
            let w_base = state.weights_host.as_ptr();
            let proj_all_bytes = (gs.g_proj_host + gs.g_proj_bytes) - gs.g_fc1_host;
            let proj_chunks = 4usize;
            let proj_step = align_up(proj_all_bytes.div_ceil(proj_chunks), DIRECT_IO_ALIGN);

            for (miss_ord, (idx, h, dec, rows_cells, cols_cells)) in misses.into_iter().enumerate()
            {
                let gh = rows_cells * 2;
                let gw = cols_cells * 2;
                let n = gh * gw;
                let nm = rows_cells * cols_cells;
                let ow = cols_cells * 28;
                let oh = rows_cells * 28;
                let sw = dec.width;
                let sh = dec.height;
                let mut proj_copied = if miss_ord == 0 {
                    0usize
                } else {
                    proj_all_bytes
                };

                let queue_proj_chunk = |copied: &mut usize| -> Result<(), ModelError> {
                    if *copied >= proj_all_bytes {
                        return Ok(());
                    }
                    let take_b = (proj_all_bytes - *copied).min(proj_step);
                    unsafe {
                        self.rt.copy_htod_raw_async(
                            ws.proj_stage + (*copied as u64),
                            w_base.add(gs.g_fc1_host + *copied),
                            take_b,
                            cs,
                        )?;
                    }
                    *copied += take_b;
                    if *copied >= proj_all_bytes {
                        self.rt.record_event(state.proj_ready_ev, cs)?;
                    }
                    Ok(())
                };

                let fetch_layer = |l: usize| -> Result<(), ModelError> {
                    let bi = l & 1;
                    if l >= 2 {
                        self.rt.stream_wait_event(cs, state.freed_evs[bi])?;
                    }
                    let src_off = gs.layers_host_base + l * ls.total_bytes;
                    unsafe {
                        self.rt.copy_htod_raw_async(
                            ws.layer[bi],
                            w_base.add(src_off),
                            ls.total_bytes,
                            cs,
                        )?;
                    }
                    self.rt.record_event(state.ready_evs[bi], cs)?;
                    Ok(())
                };

                if miss_ord > 0 {
                    self.rt.record_event(state.start_ev, st)?;
                    self.rt.stream_wait_event(cs, state.start_ev)?;
                } else {
                    self.rt.copy_htod_async_raw(
                        ws.small_globals,
                        w_base as *const c_void,
                        gs.small_bytes,
                        cs,
                    )?;
                    self.rt.record_event(state.small_ready_ev, cs)?;
                }
                if vcfg.block_count > 0 {
                    fetch_layer(0)?;
                }
                if vcfg.block_count > 1 {
                    fetch_layer(1)?;
                }
                if miss_ord == 0 && vcfg.block_count <= 2 {
                    while proj_copied < proj_all_bytes {
                        queue_proj_chunk(&mut proj_copied)?;
                    }
                }

                let (order, wins) = build_window_order(gh, gw, 32);
                let mut at_place = vec![0u32; n];
                for (i, &orig) in order.iter().enumerate() {
                    at_place[orig as usize] = i as u32;
                }
                let mut tab_win: Vec<u32> = Vec::with_capacity(ws.max_blocks_cap * 4);
                let mut cur_at = 0u32;
                for len in wins {
                    let l32 = len as u32;
                    let mut q0 = 0u32;
                    while q0 < l32 {
                        tab_win.extend_from_slice(&[
                            cur_at + q0,
                            cur_at + (q0 + 64).min(l32),
                            cur_at,
                            cur_at + l32,
                        ]);
                        q0 += 64;
                    }
                    cur_at += l32;
                }
                let n_win_blocks = tab_win.len() / 4;
                let mut q0 = 0u32;
                while (q0 as usize) < n {
                    tab_win.extend_from_slice(&[q0, (q0 + 64).min(n as u32), 0, n as u32]);
                    q0 += 64;
                }
                let n_full_blocks = (tab_win.len() / 4) - n_win_blocks;
                if tab_win.len() / 4 > ws.max_blocks_cap {
                    return Err(ModelError::InvalidConfig(
                        "vision attention block table exceeded capacity".to_string(),
                    ));
                }

                let ax_x = if ow != sw {
                    Some(build_torchvision_axis(sw, ow))
                } else {
                    None
                };
                let ax_y = if oh != sh {
                    Some(build_torchvision_axis(sh, oh))
                } else {
                    None
                };
                let calc_axis_bytes = |ax: &LanczosAxis| -> usize {
                    align_up(ax.start.len() * 4, 16)
                        + align_up(ax.size.len() * 4, 16)
                        + align_up(ax.weights.len() * 4, 16)
                };
                let ax_x_bytes = ax_x.as_ref().map_or(0, calc_axis_bytes);
                let ax_y_bytes = ax_y.as_ref().map_or(0, calc_axis_bytes);
                let src_rgb_len = sw * sh * 3;
                let src_plus_axes = align_up(src_rgb_len, 16) + ax_x_bytes + ax_y_bytes;
                let mid_rgb_len = if ax_x.is_some() && ax_y.is_some() {
                    sh * ow * 3
                } else {
                    0
                };
                let use_gpu_resize = (ax_x.is_some() || ax_y.is_some())
                    && src_plus_axes <= ws.big1_bytes
                    && mid_rgb_len <= ws.big2_bytes
                    && src_plus_axes + max_meta_bytes <= state.io_host.len();

                if use_gpu_resize {
                    let pack_axis = |dst_base: *mut u8,
                                     base_off: usize,
                                     ax: &LanczosAxis|
                     -> (usize, usize, usize, usize) {
                        let start_u32: Vec<u32> = ax.start.iter().map(|&v| v as u32).collect();
                        let cnt_u32: Vec<u32> = ax.size.iter().map(|&v| v as u32).collect();
                        let s_off = base_off;
                        let s_len = start_u32.len() * 4;
                        let c_off = align_up(s_off + s_len, 16);
                        let c_len = cnt_u32.len() * 4;
                        let w_off = align_up(c_off + c_len, 16);
                        let w_len = ax.weights.len() * 4;
                        let end_off = align_up(w_off + w_len, 16);
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                start_u32.as_ptr() as *const u8,
                                dst_base.add(s_off),
                                s_len,
                            );
                            std::ptr::copy_nonoverlapping(
                                cnt_u32.as_ptr() as *const u8,
                                dst_base.add(c_off),
                                c_len,
                            );
                            std::ptr::copy_nonoverlapping(
                                ax.weights.as_ptr() as *const u8,
                                dst_base.add(w_off),
                                w_len,
                            );
                        }
                        (s_off, c_off, w_off, end_off)
                    };

                    let io_dst = state.io_host.as_mut_ptr();
                    unsafe {
                        std::ptr::copy_nonoverlapping(dec.rgb.as_ptr(), io_dst, src_rgb_len);
                    }
                    let mut cur_io = align_up(src_rgb_len, 16);
                    let x_offs = ax_x.as_ref().map(|ax| {
                        let (s, c, w_o, end) = pack_axis(io_dst, cur_io, ax);
                        cur_io = end;
                        (s, c, w_o)
                    });
                    let y_offs = ax_y.as_ref().map(|ax| {
                        let (s, c, w_o, end) = pack_axis(io_dst, cur_io, ax);
                        cur_io = end;
                        (s, c, w_o)
                    });
                    let big1_copy_len = cur_io;

                    let ord_off = cur_io;
                    let ord_len = order.len() * 4;
                    let at_off = align_up(ord_off + ord_len, 16);
                    let at_len = at_place.len() * 4;
                    let tab_off = align_up(at_off + at_len, 16);
                    let tab_len = tab_win.len() * 4;
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            order.as_ptr() as *const u8,
                            io_dst.add(ord_off),
                            ord_len,
                        );
                        std::ptr::copy_nonoverlapping(
                            at_place.as_ptr() as *const u8,
                            io_dst.add(at_off),
                            at_len,
                        );
                        std::ptr::copy_nonoverlapping(
                            tab_win.as_ptr() as *const u8,
                            io_dst.add(tab_off),
                            tab_len,
                        );
                        let io_src = state.io_host.as_ptr();
                        self.rt
                            .copy_htod_raw_async(ws.big1, io_src, big1_copy_len, st)?;
                        self.rt
                            .copy_htod_raw_async(ws.order, io_src.add(ord_off), ord_len, st)?;
                        self.rt
                            .copy_htod_raw_async(ws.at, io_src.add(at_off), at_len, st)?;
                        self.rt
                            .copy_htod_raw_async(ws.blocks, io_src.add(tab_off), tab_len, st)?;
                    }

                    let launch_h = |src_p: CuDevicePtr,
                                    dst_p: CuDevicePtr,
                                    ax: &LanczosAxis,
                                    offs: (usize, usize, usize)|
                     -> Result<(), ModelError> {
                        let mut p_src = src_p;
                        let mut p_dst = dst_p;
                        let mut p_st = ws.big1 + offs.0 as u64;
                        let mut p_cn = ws.big1 + offs.1 as u64;
                        let mut p_wt = ws.big1 + offs.2 as u64;
                        let mut p_sw = sw as u32;
                        let mut p_sh = sh as u32;
                        let mut p_ow = ow as u32;
                        let mut p_taps = ax.taps as u32;
                        let mut p_prec = ax.precision;
                        let mut args: [*mut c_void; 10] = [
                            &mut p_src as *mut CuDevicePtr as *mut c_void,
                            &mut p_dst as *mut CuDevicePtr as *mut c_void,
                            &mut p_st as *mut CuDevicePtr as *mut c_void,
                            &mut p_cn as *mut CuDevicePtr as *mut c_void,
                            &mut p_wt as *mut CuDevicePtr as *mut c_void,
                            &mut p_sw as *mut u32 as *mut c_void,
                            &mut p_sh as *mut u32 as *mut c_void,
                            &mut p_ow as *mut u32 as *mut c_void,
                            &mut p_taps as *mut u32 as *mut c_void,
                            &mut p_prec as *mut u32 as *mut c_void,
                        ];
                        unsafe {
                            check_cu((self.rt.api.cu_launch_kernel)(
                                self.gl_kernels.vis_lanczos_h,
                                (ow as u32).div_ceil(256),
                                sh as u32,
                                1,
                                256,
                                1,
                                1,
                                0,
                                st,
                                args.as_mut_ptr(),
                                std::ptr::null_mut(),
                            ))?;
                        }
                        Ok(())
                    };

                    let launch_v = |src_p: CuDevicePtr,
                                    dst_p: CuDevicePtr,
                                    cur_w: usize,
                                    ax: &LanczosAxis,
                                    offs: (usize, usize, usize)|
                     -> Result<(), ModelError> {
                        let row_stride = (cur_w * 3) as u32;
                        let mut p_src = src_p;
                        let mut p_dst = dst_p;
                        let mut p_st = ws.big1 + offs.0 as u64;
                        let mut p_cn = ws.big1 + offs.1 as u64;
                        let mut p_wt = ws.big1 + offs.2 as u64;
                        let mut p_rs = row_stride;
                        let mut p_oh = oh as u32;
                        let mut p_taps = ax.taps as u32;
                        let mut p_prec = ax.precision;
                        let mut args: [*mut c_void; 9] = [
                            &mut p_src as *mut CuDevicePtr as *mut c_void,
                            &mut p_dst as *mut CuDevicePtr as *mut c_void,
                            &mut p_st as *mut CuDevicePtr as *mut c_void,
                            &mut p_cn as *mut CuDevicePtr as *mut c_void,
                            &mut p_wt as *mut CuDevicePtr as *mut c_void,
                            &mut p_rs as *mut u32 as *mut c_void,
                            &mut p_oh as *mut u32 as *mut c_void,
                            &mut p_taps as *mut u32 as *mut c_void,
                            &mut p_prec as *mut u32 as *mut c_void,
                        ];
                        unsafe {
                            check_cu((self.rt.api.cu_launch_kernel)(
                                self.gl_kernels.vis_lanczos_v,
                                row_stride.div_ceil(256),
                                oh as u32,
                                1,
                                256,
                                1,
                                1,
                                0,
                                st,
                                args.as_mut_ptr(),
                                std::ptr::null_mut(),
                            ))?;
                        }
                        Ok(())
                    };

                    match (&ax_x, &ax_y) {
                        (Some(axh), Some(axv)) => {
                            launch_h(ws.big1, ws.big2, axh, x_offs.unwrap())?;
                            launch_v(ws.big2, ws.rgb, ow, axv, y_offs.unwrap())?;
                        }
                        (Some(axh), None) => {
                            launch_h(ws.big1, ws.rgb, axh, x_offs.unwrap())?;
                        }
                        (None, Some(axv)) => {
                            launch_v(ws.big1, ws.rgb, sw, axv, y_offs.unwrap())?;
                        }
                        (None, None) => unreachable!(),
                    }
                } else {
                    let rgb = if ow == sw && oh == sh {
                        dec.rgb
                    } else {
                        resize_glimmer_rgb(&dec, ow, oh)
                    };
                    let rgb_len = rgb.len();
                    let ord_off = align_up(rgb_len, 16);
                    let ord_len = order.len() * 4;
                    let at_off = align_up(ord_off + ord_len, 16);
                    let at_len = at_place.len() * 4;
                    let tab_off = align_up(at_off + at_len, 16);
                    let tab_len = tab_win.len() * 4;
                    unsafe {
                        let io_dst = state.io_host.as_mut_ptr();
                        std::ptr::copy_nonoverlapping(rgb.as_ptr(), io_dst, rgb_len);
                        std::ptr::copy_nonoverlapping(
                            order.as_ptr() as *const u8,
                            io_dst.add(ord_off),
                            ord_len,
                        );
                        std::ptr::copy_nonoverlapping(
                            at_place.as_ptr() as *const u8,
                            io_dst.add(at_off),
                            at_len,
                        );
                        std::ptr::copy_nonoverlapping(
                            tab_win.as_ptr() as *const u8,
                            io_dst.add(tab_off),
                            tab_len,
                        );
                        let io_src = state.io_host.as_ptr();
                        self.rt.copy_htod_raw_async(ws.rgb, io_src, rgb_len, st)?;
                        self.rt
                            .copy_htod_raw_async(ws.order, io_src.add(ord_off), ord_len, st)?;
                        self.rt
                            .copy_htod_raw_async(ws.at, io_src.add(at_off), at_len, st)?;
                        self.rt
                            .copy_htod_raw_async(ws.blocks, io_src.add(tab_off), tab_len, st)?;
                    }
                }

                let patch_rows_dev = ws.big1;
                let emb_dev = ws.big2;
                {
                    let mut p_rgb_a = ws.rgb;
                    let mut p_rgb_b: CuDevicePtr = 0;
                    let mut p_gw = gw as u32;
                    let mut p_out = patch_rows_dev;
                    let mut args: [*mut c_void; 4] = [
                        &mut p_rgb_a as *mut CuDevicePtr as *mut c_void,
                        &mut p_rgb_b as *mut CuDevicePtr as *mut c_void,
                        &mut p_gw as *mut u32 as *mut c_void,
                        &mut p_out as *mut CuDevicePtr as *mut c_void,
                    ];
                    unsafe {
                        check_cu((self.rt.api.cu_launch_kernel)(
                            self.gl_kernels.vis_patch_rows,
                            n as u32,
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            st,
                            args.as_mut_ptr(),
                            std::ptr::null_mut(),
                        ))?;
                    }
                }

                if miss_ord == 0 {
                    self.rt.stream_wait_event(st, state.small_ready_ev)?;
                }
                self.gemm.matmul_ex(
                    st,
                    GemmExOp {
                        m: n,
                        n: w,
                        k: patch_row,
                        a: patch_rows_dev,
                        b: ws.small_globals + gs.g_patch as u64,
                        c: emb_dev,
                        d: emb_dev,
                        a_dtype: DType::F32,
                        b_dtype: DType::F32,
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
                )?;

                {
                    let mut p_emb = emb_dev;
                    let mut p_ord = ws.order;
                    let mut p_pos = ws.small_globals + gs.g_pos as u64;
                    let mut p_lnw = ws.small_globals + gs.g_pre_w as u64;
                    let mut p_lnb = ws.small_globals + gs.g_pre_b as u64;
                    let mut p_x = ws.x;
                    let mut p_grid = grid as u32;
                    let mut p_w = w as u32;
                    let mut p_gh = gh as u32;
                    let mut p_gw = gw as u32;
                    let mut p_eps = vcfg.layer_norm_eps as f32;
                    let mut args: [*mut c_void; 11] = [
                        &mut p_emb as *mut CuDevicePtr as *mut c_void,
                        &mut p_ord as *mut CuDevicePtr as *mut c_void,
                        &mut p_pos as *mut CuDevicePtr as *mut c_void,
                        &mut p_lnw as *mut CuDevicePtr as *mut c_void,
                        &mut p_lnb as *mut CuDevicePtr as *mut c_void,
                        &mut p_x as *mut CuDevicePtr as *mut c_void,
                        &mut p_grid as *mut u32 as *mut c_void,
                        &mut p_w as *mut u32 as *mut c_void,
                        &mut p_gh as *mut u32 as *mut c_void,
                        &mut p_gw as *mut u32 as *mut c_void,
                        &mut p_eps as *mut f32 as *mut c_void,
                    ];
                    unsafe {
                        check_cu((self.rt.api.cu_launch_kernel)(
                            self.gl_kernels.vis_pos_ln_pre,
                            n as u32,
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            st,
                            args.as_mut_ptr(),
                            std::ptr::null_mut(),
                        ))?;
                    }
                }

                let q_dev = ws.big1;
                let k_dev = q_dev + (n * w * 2) as u64;
                let v_dev = k_dev + (n * w * 2) as u64;
                let att_out_dev = ws.big2;

                let run_mx8_1term = |x_ptr: CuDevicePtr,
                                     bias_ptr: CuDevicePtr,
                                     w_ptr: CuDevicePtr,
                                     y_ptr: CuDevicePtr,
                                     rows: usize,
                                     out_rows: usize,
                                     valid_cols: usize,
                                     pad_cols: usize,
                                     apply_gelu: u32|
                 -> Result<(), ModelError> {
                    let sc_off = mxfp8_planes_scale_offset(rows as u32, pad_cols as u32) as u64;
                    let codes = ws.mx8_scratch;
                    let scales = codes + sc_off;
                    let mut p_x = x_ptr;
                    let mut p_b = bias_ptr;
                    let mut p_c = codes;
                    let mut p_s = scales;
                    let mut p_rows = rows as u32;
                    let mut p_vc = valid_cols as u32;
                    let mut p_pc = pad_cols as u32;
                    let mut p_gelu = apply_gelu;
                    let mut args: [*mut c_void; 8] = [
                        &mut p_x as *mut CuDevicePtr as *mut c_void,
                        &mut p_b as *mut CuDevicePtr as *mut c_void,
                        &mut p_c as *mut CuDevicePtr as *mut c_void,
                        &mut p_s as *mut CuDevicePtr as *mut c_void,
                        &mut p_rows as *mut u32 as *mut c_void,
                        &mut p_vc as *mut u32 as *mut c_void,
                        &mut p_pc as *mut u32 as *mut c_void,
                        &mut p_gelu as *mut u32 as *mut c_void,
                    ];
                    let bx = ((pad_cols / 128) as u32).div_ceil(8);
                    unsafe {
                        check_cu((self.rt.api.cu_launch_kernel)(
                            self.gl_kernels.vis_quant_mx8_1term,
                            bx,
                            rows as u32,
                            1,
                            256,
                            1,
                            1,
                            0,
                            st,
                            args.as_mut_ptr(),
                            std::ptr::null_mut(),
                        ))?;
                    }
                    self.kernels.mxfp8_dense_planes(
                        st,
                        MxFp8DensePlanesParams {
                            a_codes: codes,
                            a_scales: scales,
                            w: w_ptr,
                            y: y_ptr,
                            y_dtype: DType::F32,
                            ld_y: out_rows as u64,
                            m: rows as u32,
                            n: out_rows as u32,
                            k: pad_cols as u32,
                            enable_pdl: true,
                        },
                    )?;
                    Ok(())
                };

                for l in 0..vcfg.block_count {
                    let bi = l & 1;
                    self.rt.stream_wait_event(st, state.ready_evs[bi])?;
                    let lb = ws.layer[bi];
                    let up_scale = state.up_scales[l];

                    let mut r0 = 0usize;
                    while r0 < n {
                        let rc = (n - r0).min(ws.chunk_rows);
                        let sc_off = mxfp8_planes_scale_offset(rc as u32, w as u32) as u64;
                        let codes = ws.mx8_scratch;
                        let scales = codes + sc_off;
                        {
                            let mut p_x = ws.x + (r0 * w * 4) as u64;
                            let mut p_w_ln = lb + ls.ln1w as u64;
                            let mut p_b_ln = lb + ls.ln1b as u64;
                            let mut p_c = codes;
                            let mut p_s = scales;
                            let mut p_wdim = w as u32;
                            let mut p_eps = vcfg.layer_norm_eps as f32;
                            let mut args: [*mut c_void; 7] = [
                                &mut p_x as *mut CuDevicePtr as *mut c_void,
                                &mut p_w_ln as *mut CuDevicePtr as *mut c_void,
                                &mut p_b_ln as *mut CuDevicePtr as *mut c_void,
                                &mut p_c as *mut CuDevicePtr as *mut c_void,
                                &mut p_s as *mut CuDevicePtr as *mut c_void,
                                &mut p_wdim as *mut u32 as *mut c_void,
                                &mut p_eps as *mut f32 as *mut c_void,
                            ];
                            unsafe {
                                check_cu((self.rt.api.cu_launch_kernel)(
                                    self.gl_kernels.vis_ln_mx8,
                                    rc as u32,
                                    1,
                                    1,
                                    256,
                                    1,
                                    1,
                                    0,
                                    st,
                                    args.as_mut_ptr(),
                                    std::ptr::null_mut(),
                                ))?;
                            }
                        }

                        self.kernels.mxfp8_dense_planes(
                            st,
                            MxFp8DensePlanesParams {
                                a_codes: codes,
                                a_scales: scales,
                                w: lb + ls.qkv_w as u64,
                                y: ws.cbuf,
                                y_dtype: DType::F32,
                                ld_y: (3 * w) as u64,
                                m: rc as u32,
                                n: (3 * w) as u32,
                                k: w as u32,
                                enable_pdl: true,
                            },
                        )?;

                        {
                            let mut p_qkv = ws.cbuf;
                            let mut p_bias = lb + ls.qkv_b as u64;
                            let mut p_ord = ws.order;
                            let mut p_inv = ws.small_globals + gs.g_inv_freq as u64;
                            let mut p_q = q_dev;
                            let mut p_k = k_dev;
                            let mut p_v = v_dev;
                            let mut p_gw = gw as u32;
                            let mut p_r0 = r0 as u32;
                            let mut p_nt = n as u32;
                            let mut p_heads = heads as u32;
                            let mut args: [*mut c_void; 11] = [
                                &mut p_qkv as *mut CuDevicePtr as *mut c_void,
                                &mut p_bias as *mut CuDevicePtr as *mut c_void,
                                &mut p_ord as *mut CuDevicePtr as *mut c_void,
                                &mut p_inv as *mut CuDevicePtr as *mut c_void,
                                &mut p_q as *mut CuDevicePtr as *mut c_void,
                                &mut p_k as *mut CuDevicePtr as *mut c_void,
                                &mut p_v as *mut CuDevicePtr as *mut c_void,
                                &mut p_gw as *mut u32 as *mut c_void,
                                &mut p_r0 as *mut u32 as *mut c_void,
                                &mut p_nt as *mut u32 as *mut c_void,
                                &mut p_heads as *mut u32 as *mut c_void,
                            ];
                            unsafe {
                                check_cu((self.rt.api.cu_launch_kernel)(
                                    self.gl_kernels.vis_qkv_rope2d_bf16,
                                    rc as u32,
                                    1,
                                    1,
                                    256,
                                    1,
                                    1,
                                    0,
                                    st,
                                    args.as_mut_ptr(),
                                    std::ptr::null_mut(),
                                ))?;
                            }
                        }
                        r0 += rc;
                    }

                    let is_full = vcfg.full_attention_pattern.get(l).copied().unwrap_or(false);
                    let (tab_ptr, blk_cnt) = if is_full {
                        (ws.blocks + (n_win_blocks * 16) as u64, n_full_blocks as u32)
                    } else {
                        (ws.blocks, n_win_blocks as u32)
                    };
                    {
                        let mut p_q = q_dev;
                        let mut p_k = k_dev;
                        let mut p_v = v_dev;
                        let mut p_tab = tab_ptr;
                        let mut p_out = att_out_dev;
                        let mut p_nt = n as u32;
                        let mut p_heads = heads as u32;
                        let mut p_scale = 1.0f32 / (96.0f32).sqrt();
                        let mut args: [*mut c_void; 8] = [
                            &mut p_q as *mut CuDevicePtr as *mut c_void,
                            &mut p_k as *mut CuDevicePtr as *mut c_void,
                            &mut p_v as *mut CuDevicePtr as *mut c_void,
                            &mut p_tab as *mut CuDevicePtr as *mut c_void,
                            &mut p_out as *mut CuDevicePtr as *mut c_void,
                            &mut p_nt as *mut u32 as *mut c_void,
                            &mut p_heads as *mut u32 as *mut c_void,
                            &mut p_scale as *mut f32 as *mut c_void,
                        ];
                        unsafe {
                            check_cu((self.rt.api.cu_launch_kernel)(
                                self.gl_kernels.vis_attn_hd96_tc,
                                blk_cnt.max(1),
                                heads as u32,
                                1,
                                128,
                                1,
                                1,
                                0,
                                st,
                                args.as_mut_ptr(),
                                std::ptr::null_mut(),
                            ))?;
                        }
                    }

                    {
                        let mut p_src = lb + ls.up_w as u64;
                        let mut p_dst = ws.w_bf16_up;
                        let mut p_rows = f as u32;
                        let mut p_cols = w as u32;
                        let work_items = if (w & 63) == 0 {
                            ((f * w) / 16) as u64
                        } else {
                            ((f * w) / 2) as u64
                        };
                        let mut args: [*mut c_void; 4] = [
                            &mut p_src as *mut CuDevicePtr as *mut c_void,
                            &mut p_dst as *mut CuDevicePtr as *mut c_void,
                            &mut p_rows as *mut u32 as *mut c_void,
                            &mut p_cols as *mut u32 as *mut c_void,
                        ];
                        unsafe {
                            check_cu((self.rt.api.cu_launch_kernel)(
                                self.gl_kernels.vis_nvfp4_to_bf16,
                                work_items.div_ceil(256) as u32,
                                1,
                                1,
                                256,
                                1,
                                1,
                                0,
                                st,
                                args.as_mut_ptr(),
                                std::ptr::null_mut(),
                            ))?;
                        }
                    }

                    let mut fr0 = 0usize;
                    while fr0 < n {
                        let rc = (n - fr0).min(ws.chunk_rows);
                        run_mx8_1term(
                            att_out_dev + (fr0 * w * 4) as u64,
                            0,
                            lb + ls.out_w as u64,
                            ws.cbuf,
                            rc,
                            w,
                            w,
                            w,
                            0,
                        )?;
                        {
                            let mut p_x = ws.x + (fr0 * w * 4) as u64;
                            let mut p_g = ws.cbuf;
                            let mut p_rb = lb + ls.out_b as u64;
                            let mut p_w_ln = lb + ls.ln2w as u64;
                            let mut p_b_ln = lb + ls.ln2b as u64;
                            let mut p_hb = ws.hb;
                            let mut p_wdim = w as u32;
                            let mut p_eps = vcfg.layer_norm_eps as f32;
                            let mut args: [*mut c_void; 8] = [
                                &mut p_x as *mut CuDevicePtr as *mut c_void,
                                &mut p_g as *mut CuDevicePtr as *mut c_void,
                                &mut p_rb as *mut CuDevicePtr as *mut c_void,
                                &mut p_w_ln as *mut CuDevicePtr as *mut c_void,
                                &mut p_b_ln as *mut CuDevicePtr as *mut c_void,
                                &mut p_hb as *mut CuDevicePtr as *mut c_void,
                                &mut p_wdim as *mut u32 as *mut c_void,
                                &mut p_eps as *mut f32 as *mut c_void,
                            ];
                            unsafe {
                                check_cu((self.rt.api.cu_launch_kernel)(
                                    self.gl_kernels.vis_bias_res_ln_bf16,
                                    rc as u32,
                                    1,
                                    1,
                                    256,
                                    1,
                                    1,
                                    0,
                                    st,
                                    args.as_mut_ptr(),
                                    std::ptr::null_mut(),
                                ))?;
                            }
                        }

                        let sc_off = mxfp8_planes_scale_offset(rc as u32, ls.f_pad as u32) as u64;
                        let codes = ws.mx8_scratch;
                        let scales = codes + sc_off;
                        {
                            let mut p_a = ws.hb;
                            let mut p_b = ws.w_bf16_up;
                            let mut p_ub = lb + ls.up_b as u64;
                            let mut p_c = codes;
                            let mut p_s = scales;
                            let mut p_m = rc as u32;
                            let mut p_n = f as u32;
                            let mut p_k = w as u32;
                            let mut p_pc = ls.f_pad as u32;
                            let mut p_al = up_scale;
                            let grid_up = (rc as u32).div_ceil(128) * ((f as u32) / 128);
                            let mut args: [*mut c_void; 10] = [
                                &mut p_a as *mut CuDevicePtr as *mut c_void,
                                &mut p_b as *mut CuDevicePtr as *mut c_void,
                                &mut p_ub as *mut CuDevicePtr as *mut c_void,
                                &mut p_c as *mut CuDevicePtr as *mut c_void,
                                &mut p_s as *mut CuDevicePtr as *mut c_void,
                                &mut p_m as *mut u32 as *mut c_void,
                                &mut p_n as *mut u32 as *mut c_void,
                                &mut p_k as *mut u32 as *mut c_void,
                                &mut p_pc as *mut u32 as *mut c_void,
                                &mut p_al as *mut f32 as *mut c_void,
                            ];
                            unsafe {
                                check_cu((self.rt.api.cu_launch_kernel)(
                                    self.gl_kernels.vis_bf16_up_gelu_mx8,
                                    grid_up,
                                    1,
                                    1,
                                    256,
                                    1,
                                    1,
                                    0,
                                    st,
                                    args.as_mut_ptr(),
                                    std::ptr::null_mut(),
                                ))?;
                            }
                        }

                        self.kernels.mxfp8_dense_planes(
                            st,
                            MxFp8DensePlanesParams {
                                a_codes: codes,
                                a_scales: scales,
                                w: lb + ls.down_w as u64,
                                y: ws.cbuf,
                                y_dtype: DType::F32,
                                ld_y: w as u64,
                                m: rc as u32,
                                n: w as u32,
                                k: ls.f_pad as u32,
                                enable_pdl: true,
                            },
                        )?;

                        {
                            let mut p_x = ws.x + (fr0 * w * 4) as u64;
                            let mut p_g = ws.cbuf;
                            let mut p_b = lb + ls.down_b as u64;
                            let mut p_tot = (rc * w) as u64;
                            let mut p_cols = w as u32;
                            let mut args: [*mut c_void; 5] = [
                                &mut p_x as *mut CuDevicePtr as *mut c_void,
                                &mut p_g as *mut CuDevicePtr as *mut c_void,
                                &mut p_b as *mut CuDevicePtr as *mut c_void,
                                &mut p_tot as *mut u64 as *mut c_void,
                                &mut p_cols as *mut u32 as *mut c_void,
                            ];
                            unsafe {
                                check_cu((self.rt.api.cu_launch_kernel)(
                                    self.gl_kernels.vis_bias_res,
                                    p_tot.div_ceil(256) as u32,
                                    1,
                                    1,
                                    256,
                                    1,
                                    1,
                                    0,
                                    st,
                                    args.as_mut_ptr(),
                                    std::ptr::null_mut(),
                                ))?;
                            }
                        }
                        fr0 += rc;
                    }

                    self.rt.record_event(state.freed_evs[bi], st)?;
                    if l + 2 < vcfg.block_count {
                        fetch_layer(l + 2)?;
                    }
                    if miss_ord == 0 && proj_copied < proj_all_bytes && (l & 1) == 1 {
                        queue_proj_chunk(&mut proj_copied)?;
                    }
                    if miss_ord == 0 && l + 1 == vcfg.block_count {
                        while proj_copied < proj_all_bytes {
                            queue_proj_chunk(&mut proj_copied)?;
                        }
                    }
                }

                if miss_ord == 0 {
                    self.rt.stream_wait_event(st, state.proj_ready_ev)?;
                }
                let fc1_dev = ws.proj_stage;
                let fc2_dev = ws.proj_stage + (gs.g_fc2_host - gs.g_fc1_host) as u64;
                let proj_w_dev = ws.proj_stage + (gs.g_proj_host - gs.g_fc1_host) as u64;

                let shuf_dev = ws.big1;
                {
                    let mut p_x = ws.x;
                    let mut p_at = ws.at;
                    let mut p_w_ln = ws.small_globals + gs.g_post_w as u64;
                    let mut p_b_ln = ws.small_globals + gs.g_post_b as u64;
                    let mut p_shuf = shuf_dev;
                    let mut p_wdim = w as u32;
                    let mut p_gw = gw as u32;
                    let mut p_eps = vcfg.layer_norm_eps as f32;
                    let mut args: [*mut c_void; 8] = [
                        &mut p_x as *mut CuDevicePtr as *mut c_void,
                        &mut p_at as *mut CuDevicePtr as *mut c_void,
                        &mut p_w_ln as *mut CuDevicePtr as *mut c_void,
                        &mut p_b_ln as *mut CuDevicePtr as *mut c_void,
                        &mut p_shuf as *mut CuDevicePtr as *mut c_void,
                        &mut p_wdim as *mut u32 as *mut c_void,
                        &mut p_gw as *mut u32 as *mut c_void,
                        &mut p_eps as *mut f32 as *mut c_void,
                    ];
                    unsafe {
                        check_cu((self.rt.api.cu_launch_kernel)(
                            self.gl_kernels.vis_post_shuffle,
                            n as u32,
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            st,
                            args.as_mut_ptr(),
                            std::ptr::null_mut(),
                        ))?;
                    }
                }

                let proj_f32_dev = ws.big2;
                let proj_bf16_dev = ws.x;
                self.gemm.matmul_ex(
                    st,
                    GemmExOp {
                        m: nm,
                        n: p_dim,
                        k: 4 * w,
                        a: shuf_dev,
                        b: fc1_dev,
                        c: proj_f32_dev,
                        d: proj_f32_dev,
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
                )?;
                {
                    let mut p_x = proj_f32_dev;
                    let mut p_b: CuDevicePtr = 0;
                    let mut p_hb = proj_bf16_dev;
                    let mut p_tot = (nm * p_dim) as u64;
                    let mut p_cols = p_dim as u32;
                    let mut args: [*mut c_void; 5] = [
                        &mut p_x as *mut CuDevicePtr as *mut c_void,
                        &mut p_b as *mut CuDevicePtr as *mut c_void,
                        &mut p_hb as *mut CuDevicePtr as *mut c_void,
                        &mut p_tot as *mut u64 as *mut c_void,
                        &mut p_cols as *mut u32 as *mut c_void,
                    ];
                    unsafe {
                        check_cu((self.rt.api.cu_launch_kernel)(
                            self.gl_kernels.vis_bias_gelu_bf16,
                            p_tot.div_ceil(256) as u32,
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            st,
                            args.as_mut_ptr(),
                            std::ptr::null_mut(),
                        ))?;
                    }
                }

                self.gemm.matmul_ex(
                    st,
                    GemmExOp {
                        m: nm,
                        n: p_dim,
                        k: p_dim,
                        a: proj_bf16_dev,
                        b: fc2_dev,
                        c: proj_f32_dev,
                        d: proj_f32_dev,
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
                )?;
                {
                    let mut p_x = proj_f32_dev;
                    let mut p_b: CuDevicePtr = 0;
                    let mut p_hb = proj_bf16_dev;
                    let mut p_tot = (nm * p_dim) as u64;
                    let mut p_cols = p_dim as u32;
                    let mut args: [*mut c_void; 5] = [
                        &mut p_x as *mut CuDevicePtr as *mut c_void,
                        &mut p_b as *mut CuDevicePtr as *mut c_void,
                        &mut p_hb as *mut CuDevicePtr as *mut c_void,
                        &mut p_tot as *mut u64 as *mut c_void,
                        &mut p_cols as *mut u32 as *mut c_void,
                    ];
                    unsafe {
                        check_cu((self.rt.api.cu_launch_kernel)(
                            self.gl_kernels.vis_bias_gelu_bf16,
                            p_tot.div_ceil(256) as u32,
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            st,
                            args.as_mut_ptr(),
                            std::ptr::null_mut(),
                        ))?;
                    }
                }

                let out_dev = ws.big1;
                self.gemm.matmul_ex(
                    st,
                    GemmExOp {
                        m: nm,
                        n: e,
                        k: p_dim,
                        a: proj_bf16_dev,
                        b: proj_w_dev,
                        c: out_dev,
                        d: out_dev,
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
                )?;
                {
                    let mut p_y = out_dev;
                    let mut p_cols = e as u32;
                    let mut p_eps = self.cfg.rms_eps as f32;
                    let mut args: [*mut c_void; 3] = [
                        &mut p_y as *mut CuDevicePtr as *mut c_void,
                        &mut p_cols as *mut u32 as *mut c_void,
                        &mut p_eps as *mut f32 as *mut c_void,
                    ];
                    unsafe {
                        check_cu((self.rt.api.cu_launch_kernel)(
                            self.gl_kernels.vis_rms_inplace,
                            nm as u32,
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            st,
                            args.as_mut_ptr(),
                            std::ptr::null_mut(),
                        ))?;
                    }
                }

                let out_elems = nm * e;
                let out_bytes = out_elems * 4;
                self.rt.copy_dtoh_async_raw(
                    state.io_host.as_mut_ptr() as *mut c_void,
                    out_dev,
                    out_bytes,
                    st,
                )?;
                self.rt.record_event(state.done_ev, st)?;
                let mut out_rows: Vec<f32> = Vec::with_capacity(out_elems);
                self.rt.synchronize_event(state.done_ev)?;

                unsafe {
                    std::ptr::copy_nonoverlapping(
                        state.io_host.as_ptr() as *const f32,
                        out_rows.as_mut_ptr(),
                        out_elems,
                    );
                    out_rows.set_len(out_elems);
                }

                let arc_entry = Arc::new(CachedVisionEmbedding {
                    hash: h,
                    plan: ImagePlan {
                        rows: rows_cells,
                        cols: cols_cells,
                        patch_size: 14,
                        merge_size: 2,
                    },
                    hidden_size: e,
                    rows_f32: out_rows,
                });
                self.vision_cache.insert(Arc::clone(&arc_entry));
                results[idx] = Some(arc_entry);
            }

            Ok(())
        })();

        let _ = self.rt.blocking_sync_compute();
        let _ = self.rt.blocking_sync_copy();
        let _ = self.rt.free_bytes(arena);
        run_res?;

        self.profile.vision_ns = self
            .profile
            .vision_ns
            .saturating_add(t0.elapsed().as_nanos() as u64);
        Ok(results.into_iter().map(|r| r.unwrap()).collect())
    }

    pub fn clear_vision_cache(&mut self) {
        self.vision_cache = VisionMediaCache::default();
    }

    pub fn encode_images_dynamic(
        &mut self,
        image_bytes: &[&[u8]],
    ) -> Result<Vec<Vec<f32>>, ModelError> {
        let arcs = self.encode_images_cached(image_bytes)?;
        Ok(arcs
            .into_iter()
            .map(|a| match Arc::try_unwrap(a) {
                Ok(inner) => inner.rows_f32,
                Err(shared) => shared.rows_f32.clone(),
            })
            .collect())
    }

    #[doc(hidden)]
    pub fn encode_images_basalt_ref_unbuffered(
        &mut self,
        image_bytes: &[&[u8]],
    ) -> Result<Vec<Vec<f32>>, ModelError> {
        if image_bytes.is_empty() {
            return Ok(Vec::new());
        }
        let vcfg: MuseGlimmerVisionConfig = self.cfg.vision.clone().ok_or_else(|| {
            ModelError::InvalidConfig("model pack has no museglimmer.vision metadata".to_string())
        })?;
        self.rt.bind_current_thread()?;
        if self.vision_state.is_none() {
            self.vision_state = Some(MuseGlimmerVisionState::load(
                self.rt,
                &self.basalt,
                &vcfg,
                self.cfg.hidden_size,
            )?);
        }

        let mut misses: Vec<(usize, usize, usize, Vec<u8>)> = Vec::with_capacity(image_bytes.len());
        let mut max_patches = 0usize;
        for (idx, &raw_bytes) in image_bytes.iter().enumerate() {
            let dec = decode_image_bytes(raw_bytes)?;
            let (rows_cells, cols_cells) =
                plan_glimmer_image(dec.width, dec.height, vcfg.max_image_tokens);
            let ow = cols_cells * 28;
            let oh = rows_cells * 28;
            let rgb = if ow == dec.width && oh == dec.height {
                dec.rgb
            } else {
                resize_glimmer_rgb(&dec, ow, oh)
            };
            let n_patches = rows_cells * cols_cells * 4;
            max_patches = max_patches.max(n_patches);
            misses.push((idx, rows_cells, cols_cells, rgb));
        }

        let w = vcfg.embedding_length;
        let f = vcfg.feed_forward_length;
        let p_dim = vcfg.projector_hidden_size;
        let e = self.cfg.hidden_size;
        let grid = vcfg.position_grid;
        let heads = vcfg.head_count;
        let patch_row = 2 * 3 * 14 * 14;

        let arena_bytes = {
            let state = self.vision_state.as_ref().unwrap();
            state.carve_workspace(0, max_patches, &vcfg, e).total_bytes
        };
        let arena = self.rt.alloc_bytes(arena_bytes)?;
        let mut out_all: Vec<Option<Vec<f32>>> = vec![None; image_bytes.len()];

        let run_res = (|| -> Result<(), ModelError> {
            let state = self.vision_state.as_mut().unwrap();
            let ws = state.carve_workspace(arena, max_patches, &vcfg, e);
            let st = self.rt.compute_stream;
            let gs = state.gs;
            let ls = state.ls;
            let w_base = state.weights_host.as_ptr();

            self.rt.copy_htod_async_raw(
                ws.small_globals,
                w_base as *const c_void,
                gs.small_bytes,
                st,
            )?;
            let proj_all_bytes = (gs.g_proj_host + gs.g_proj_bytes) - gs.g_fc1_host;
            unsafe {
                self.rt.copy_htod_raw_async(
                    ws.proj_stage,
                    w_base.add(gs.g_fc1_host),
                    proj_all_bytes,
                    st,
                )?;
            }
            self.rt.blocking_sync_compute()?;
            let d_res = ws.small_globals;
            let fc1_dev = ws.proj_stage;
            let fc2_dev = ws.proj_stage + (gs.g_fc2_host - gs.g_fc1_host) as u64;
            let proj_w_dev = ws.proj_stage + (gs.g_proj_host - gs.g_fc1_host) as u64;

            for (idx, rows_cells, cols_cells, rgb) in misses {
                let gh = rows_cells * 2;
                let gw = cols_cells * 2;
                let n = gh * gw;
                let nm = rows_cells * cols_cells;
                let (order, wins) = build_window_order(gh, gw, 32);
                let mut at_place = vec![0u32; n];
                for (i, &orig) in order.iter().enumerate() {
                    at_place[orig as usize] = i as u32;
                }
                let mut tab_win: Vec<u32> = Vec::with_capacity(ws.max_blocks_cap * 4);
                let mut cur_at = 0u32;
                for len in wins {
                    let l32 = len as u32;
                    let mut q0 = 0u32;
                    while q0 < l32 {
                        tab_win.extend_from_slice(&[
                            cur_at + q0,
                            cur_at + (q0 + 64).min(l32),
                            cur_at,
                            cur_at + l32,
                        ]);
                        q0 += 64;
                    }
                    cur_at += l32;
                }
                let n_win_blocks = tab_win.len() / 4;
                let mut q0 = 0u32;
                while (q0 as usize) < n {
                    tab_win.extend_from_slice(&[q0, (q0 + 64).min(n as u32), 0, n as u32]);
                    q0 += 64;
                }
                let n_full_blocks = (tab_win.len() / 4) - n_win_blocks;

                self.rt.copy_htod_async_raw(
                    ws.rgb,
                    rgb.as_ptr() as *const c_void,
                    rgb.len(),
                    st,
                )?;
                self.rt.copy_htod_async_raw(
                    ws.order,
                    order.as_ptr() as *const c_void,
                    order.len() * 4,
                    st,
                )?;
                self.rt.copy_htod_async_raw(
                    ws.at,
                    at_place.as_ptr() as *const c_void,
                    at_place.len() * 4,
                    st,
                )?;
                self.rt.copy_htod_async_raw(
                    ws.blocks,
                    tab_win.as_ptr() as *const c_void,
                    tab_win.len() * 4,
                    st,
                )?;
                self.rt.blocking_sync_compute()?;

                {
                    let mut p_rgb_a = ws.rgb;
                    let mut p_rgb_b: CuDevicePtr = 0;
                    let mut p_gw = gw as u32;
                    let mut p_out = ws.big1;
                    let mut args: [*mut c_void; 4] = [
                        &mut p_rgb_a as *mut CuDevicePtr as *mut c_void,
                        &mut p_rgb_b as *mut CuDevicePtr as *mut c_void,
                        &mut p_gw as *mut u32 as *mut c_void,
                        &mut p_out as *mut CuDevicePtr as *mut c_void,
                    ];
                    unsafe {
                        check_cu((self.rt.api.cu_launch_kernel)(
                            self.gl_kernels.vis_patch_rows,
                            n as u32,
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            st,
                            args.as_mut_ptr(),
                            std::ptr::null_mut(),
                        ))?;
                    }
                }
                self.gemm.matmul_ex(
                    st,
                    GemmExOp {
                        m: n,
                        n: w,
                        k: patch_row,
                        a: ws.big1,
                        b: d_res + gs.g_patch as u64,
                        c: ws.big2,
                        d: ws.big2,
                        a_dtype: DType::F32,
                        b_dtype: DType::F32,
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
                )?;
                {
                    let mut p_emb = ws.big2;
                    let mut p_ord = ws.order;
                    let mut p_pos = d_res + gs.g_pos as u64;
                    let mut p_lnw = d_res + gs.g_pre_w as u64;
                    let mut p_lnb = d_res + gs.g_pre_b as u64;
                    let mut p_x = ws.x;
                    let mut p_grid = grid as u32;
                    let mut p_w = w as u32;
                    let mut p_gh = gh as u32;
                    let mut p_gw = gw as u32;
                    let mut p_eps = vcfg.layer_norm_eps as f32;
                    let mut args: [*mut c_void; 11] = [
                        &mut p_emb as *mut CuDevicePtr as *mut c_void,
                        &mut p_ord as *mut CuDevicePtr as *mut c_void,
                        &mut p_pos as *mut CuDevicePtr as *mut c_void,
                        &mut p_lnw as *mut CuDevicePtr as *mut c_void,
                        &mut p_lnb as *mut CuDevicePtr as *mut c_void,
                        &mut p_x as *mut CuDevicePtr as *mut c_void,
                        &mut p_grid as *mut u32 as *mut c_void,
                        &mut p_w as *mut u32 as *mut c_void,
                        &mut p_gh as *mut u32 as *mut c_void,
                        &mut p_gw as *mut u32 as *mut c_void,
                        &mut p_eps as *mut f32 as *mut c_void,
                    ];
                    unsafe {
                        check_cu((self.rt.api.cu_launch_kernel)(
                            self.gl_kernels.vis_pos_ln_pre,
                            n as u32,
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            st,
                            args.as_mut_ptr(),
                            std::ptr::null_mut(),
                        ))?;
                    }
                }

                let q_dev = ws.big1;
                let k_dev = q_dev + (n * w * 2) as u64;
                let v_dev = k_dev + (n * w * 2) as u64;
                let att_out_dev = ws.big2;
                let ref_chunk = ((ws.chunk_rows * 3 * w) / f.max(1)).clamp(1, 1024);

                for l in 0..vcfg.block_count {
                    let lb = ws.layer[0];
                    unsafe {
                        self.rt.copy_htod_raw_async(
                            lb,
                            w_base.add(gs.layers_host_base + l * ls.total_bytes),
                            ls.total_bytes,
                            st,
                        )?;
                    }
                    self.rt.blocking_sync_compute()?;
                    let up_scale = state.up_scales[l];

                    let mut r0 = 0usize;
                    while r0 < n {
                        let rc = (n - r0).min(ref_chunk);
                        let sc_off = mxfp8_planes_scale_offset(rc as u32, w as u32) as u64;
                        let codes = ws.mx8_scratch;
                        let scales = codes + sc_off;
                        {
                            let mut p_x = ws.x + (r0 * w * 4) as u64;
                            let mut p_w_ln = lb + ls.ln1w as u64;
                            let mut p_b_ln = lb + ls.ln1b as u64;
                            let mut p_c = codes;
                            let mut p_s = scales;
                            let mut p_wdim = w as u32;
                            let mut p_eps = vcfg.layer_norm_eps as f32;
                            let mut args: [*mut c_void; 7] = [
                                &mut p_x as *mut CuDevicePtr as *mut c_void,
                                &mut p_w_ln as *mut CuDevicePtr as *mut c_void,
                                &mut p_b_ln as *mut CuDevicePtr as *mut c_void,
                                &mut p_c as *mut CuDevicePtr as *mut c_void,
                                &mut p_s as *mut CuDevicePtr as *mut c_void,
                                &mut p_wdim as *mut u32 as *mut c_void,
                                &mut p_eps as *mut f32 as *mut c_void,
                            ];
                            unsafe {
                                check_cu((self.rt.api.cu_launch_kernel)(
                                    self.gl_kernels.vis_ln_mx8,
                                    rc as u32,
                                    1,
                                    1,
                                    256,
                                    1,
                                    1,
                                    0,
                                    st,
                                    args.as_mut_ptr(),
                                    std::ptr::null_mut(),
                                ))?;
                            }
                        }
                        self.kernels.mxfp8_dense_planes(
                            st,
                            MxFp8DensePlanesParams {
                                a_codes: codes,
                                a_scales: scales,
                                w: lb + ls.qkv_w as u64,
                                y: ws.cbuf,
                                y_dtype: DType::F32,
                                ld_y: (3 * w) as u64,
                                m: rc as u32,
                                n: (3 * w) as u32,
                                k: w as u32,
                                enable_pdl: false,
                            },
                        )?;
                        {
                            let mut p_qkv = ws.cbuf;
                            let mut p_bias = lb + ls.qkv_b as u64;
                            let mut p_ord = ws.order;
                            let mut p_inv = ws.small_globals + gs.g_inv_freq as u64;
                            let mut p_q = q_dev;
                            let mut p_k = k_dev;
                            let mut p_v = v_dev;
                            let mut p_gw = gw as u32;
                            let mut p_r0 = r0 as u32;
                            let mut p_nt = n as u32;
                            let mut p_heads = heads as u32;
                            let mut args: [*mut c_void; 11] = [
                                &mut p_qkv as *mut CuDevicePtr as *mut c_void,
                                &mut p_bias as *mut CuDevicePtr as *mut c_void,
                                &mut p_ord as *mut CuDevicePtr as *mut c_void,
                                &mut p_inv as *mut CuDevicePtr as *mut c_void,
                                &mut p_q as *mut CuDevicePtr as *mut c_void,
                                &mut p_k as *mut CuDevicePtr as *mut c_void,
                                &mut p_v as *mut CuDevicePtr as *mut c_void,
                                &mut p_gw as *mut u32 as *mut c_void,
                                &mut p_r0 as *mut u32 as *mut c_void,
                                &mut p_nt as *mut u32 as *mut c_void,
                                &mut p_heads as *mut u32 as *mut c_void,
                            ];
                            unsafe {
                                check_cu((self.rt.api.cu_launch_kernel)(
                                    self.gl_kernels.vis_qkv_rope2d_bf16,
                                    rc as u32,
                                    1,
                                    1,
                                    256,
                                    1,
                                    1,
                                    0,
                                    st,
                                    args.as_mut_ptr(),
                                    std::ptr::null_mut(),
                                ))?;
                            }
                        }
                        r0 += rc;
                    }

                    let is_full = vcfg.full_attention_pattern.get(l).copied().unwrap_or(false);
                    let (tab_ptr, blk_cnt) = if is_full {
                        (ws.blocks + (n_win_blocks * 16) as u64, n_full_blocks as u32)
                    } else {
                        (ws.blocks, n_win_blocks as u32)
                    };
                    {
                        let mut p_q = q_dev;
                        let mut p_k = k_dev;
                        let mut p_v = v_dev;
                        let mut p_tab = tab_ptr;
                        let mut p_out = att_out_dev;
                        let mut p_nt = n as u32;
                        let mut p_heads = heads as u32;
                        let mut p_scale = 1.0f32 / (96.0f32).sqrt();
                        let mut args: [*mut c_void; 8] = [
                            &mut p_q as *mut CuDevicePtr as *mut c_void,
                            &mut p_k as *mut CuDevicePtr as *mut c_void,
                            &mut p_v as *mut CuDevicePtr as *mut c_void,
                            &mut p_tab as *mut CuDevicePtr as *mut c_void,
                            &mut p_out as *mut CuDevicePtr as *mut c_void,
                            &mut p_nt as *mut u32 as *mut c_void,
                            &mut p_heads as *mut u32 as *mut c_void,
                            &mut p_scale as *mut f32 as *mut c_void,
                        ];
                        unsafe {
                            check_cu((self.rt.api.cu_launch_kernel)(
                                self.gl_kernels.vis_attn_hd96_tc,
                                blk_cnt.max(1),
                                heads as u32,
                                1,
                                128,
                                1,
                                1,
                                0,
                                st,
                                args.as_mut_ptr(),
                                std::ptr::null_mut(),
                            ))?;
                        }
                    }

                    let mut ar0 = 0usize;
                    while ar0 < n {
                        let rc = (n - ar0).min(ref_chunk);
                        let sc_off = mxfp8_planes_scale_offset(rc as u32, w as u32) as u64;
                        let codes = ws.mx8_scratch;
                        let scales = codes + sc_off;
                        {
                            let mut p_x = att_out_dev + (ar0 * w * 4) as u64;
                            let mut p_b: CuDevicePtr = 0;
                            let mut p_c = codes;
                            let mut p_s = scales;
                            let mut p_rows = rc as u32;
                            let mut p_vc = w as u32;
                            let mut p_pc = w as u32;
                            let mut p_gelu = 0u32;
                            let mut args: [*mut c_void; 8] = [
                                &mut p_x as *mut CuDevicePtr as *mut c_void,
                                &mut p_b as *mut CuDevicePtr as *mut c_void,
                                &mut p_c as *mut CuDevicePtr as *mut c_void,
                                &mut p_s as *mut CuDevicePtr as *mut c_void,
                                &mut p_rows as *mut u32 as *mut c_void,
                                &mut p_vc as *mut u32 as *mut c_void,
                                &mut p_pc as *mut u32 as *mut c_void,
                                &mut p_gelu as *mut u32 as *mut c_void,
                            ];
                            let bx = ((w / 128) as u32).div_ceil(8);
                            unsafe {
                                check_cu((self.rt.api.cu_launch_kernel)(
                                    self.gl_kernels.vis_quant_mx8_1term,
                                    bx,
                                    rc as u32,
                                    1,
                                    256,
                                    1,
                                    1,
                                    0,
                                    st,
                                    args.as_mut_ptr(),
                                    std::ptr::null_mut(),
                                ))?;
                            }
                        }
                        self.kernels.mxfp8_dense_planes(
                            st,
                            MxFp8DensePlanesParams {
                                a_codes: codes,
                                a_scales: scales,
                                w: lb + ls.out_w as u64,
                                y: ws.cbuf,
                                y_dtype: DType::F32,
                                ld_y: w as u64,
                                m: rc as u32,
                                n: w as u32,
                                k: w as u32,
                                enable_pdl: false,
                            },
                        )?;
                        {
                            let mut p_x = ws.x + (ar0 * w * 4) as u64;
                            let mut p_g = ws.cbuf;
                            let mut p_b = lb + ls.out_b as u64;
                            let mut p_tot = (rc * w) as u64;
                            let mut p_cols = w as u32;
                            let mut args: [*mut c_void; 5] = [
                                &mut p_x as *mut CuDevicePtr as *mut c_void,
                                &mut p_g as *mut CuDevicePtr as *mut c_void,
                                &mut p_b as *mut CuDevicePtr as *mut c_void,
                                &mut p_tot as *mut u64 as *mut c_void,
                                &mut p_cols as *mut u32 as *mut c_void,
                            ];
                            unsafe {
                                check_cu((self.rt.api.cu_launch_kernel)(
                                    self.gl_kernels.vis_bias_res,
                                    p_tot.div_ceil(256) as u32,
                                    1,
                                    1,
                                    256,
                                    1,
                                    1,
                                    0,
                                    st,
                                    args.as_mut_ptr(),
                                    std::ptr::null_mut(),
                                ))?;
                            }
                        }
                        ar0 += rc;
                    }

                    {
                        let mut p_src = lb + ls.up_w as u64;
                        let mut p_dst = ws.w_bf16_up;
                        let mut p_rows = f as u32;
                        let mut p_cols = w as u32;
                        let pairs = ((f * w) / 2) as u64;
                        let mut args: [*mut c_void; 4] = [
                            &mut p_src as *mut CuDevicePtr as *mut c_void,
                            &mut p_dst as *mut CuDevicePtr as *mut c_void,
                            &mut p_rows as *mut u32 as *mut c_void,
                            &mut p_cols as *mut u32 as *mut c_void,
                        ];
                        unsafe {
                            check_cu((self.rt.api.cu_launch_kernel)(
                                self.gl_kernels.vis_nvfp4_to_bf16,
                                pairs.div_ceil(256) as u32,
                                1,
                                1,
                                256,
                                1,
                                1,
                                0,
                                st,
                                args.as_mut_ptr(),
                                std::ptr::null_mut(),
                            ))?;
                        }
                    }

                    let mut fr0 = 0usize;
                    while fr0 < n {
                        let rc = (n - fr0).min(ref_chunk);
                        {
                            let mut p_x = ws.x + (fr0 * w * 4) as u64;
                            let mut p_w_ln = lb + ls.ln2w as u64;
                            let mut p_b_ln = lb + ls.ln2b as u64;
                            let mut p_hb = ws.hb;
                            let mut p_wdim = w as u32;
                            let mut p_eps = vcfg.layer_norm_eps as f32;
                            let mut args: [*mut c_void; 6] = [
                                &mut p_x as *mut CuDevicePtr as *mut c_void,
                                &mut p_w_ln as *mut CuDevicePtr as *mut c_void,
                                &mut p_b_ln as *mut CuDevicePtr as *mut c_void,
                                &mut p_hb as *mut CuDevicePtr as *mut c_void,
                                &mut p_wdim as *mut u32 as *mut c_void,
                                &mut p_eps as *mut f32 as *mut c_void,
                            ];
                            unsafe {
                                check_cu((self.rt.api.cu_launch_kernel)(
                                    self.gl_kernels.vis_ln_bf16,
                                    rc as u32,
                                    1,
                                    1,
                                    256,
                                    1,
                                    1,
                                    0,
                                    st,
                                    args.as_mut_ptr(),
                                    std::ptr::null_mut(),
                                ))?;
                            }
                        }
                        self.gemm.matmul_ex(
                            st,
                            GemmExOp {
                                m: rc,
                                n: f,
                                k: w,
                                a: ws.hb,
                                b: ws.w_bf16_up,
                                c: ws.cbuf,
                                d: ws.cbuf,
                                a_dtype: DType::Bf16,
                                b_dtype: DType::Bf16,
                                c_dtype: DType::F32,
                                d_dtype: DType::F32,
                                trans_a: false,
                                trans_b: true,
                                alpha: up_scale,
                                beta: 0.0,
                                a_scale: None,
                                b_scale: None,
                                d_scale: None,
                            },
                        )?;
                        let sc_off = mxfp8_planes_scale_offset(rc as u32, ls.f_pad as u32) as u64;
                        let codes = ws.mx8_scratch;
                        let scales = codes + sc_off;
                        {
                            let mut p_x = ws.cbuf;
                            let mut p_b = lb + ls.up_b as u64;
                            let mut p_c = codes;
                            let mut p_s = scales;
                            let mut p_rows = rc as u32;
                            let mut p_vc = f as u32;
                            let mut p_pc = ls.f_pad as u32;
                            let mut p_gelu = 1u32;
                            let mut args: [*mut c_void; 8] = [
                                &mut p_x as *mut CuDevicePtr as *mut c_void,
                                &mut p_b as *mut CuDevicePtr as *mut c_void,
                                &mut p_c as *mut CuDevicePtr as *mut c_void,
                                &mut p_s as *mut CuDevicePtr as *mut c_void,
                                &mut p_rows as *mut u32 as *mut c_void,
                                &mut p_vc as *mut u32 as *mut c_void,
                                &mut p_pc as *mut u32 as *mut c_void,
                                &mut p_gelu as *mut u32 as *mut c_void,
                            ];
                            let bx = ((ls.f_pad / 128) as u32).div_ceil(8);
                            unsafe {
                                check_cu((self.rt.api.cu_launch_kernel)(
                                    self.gl_kernels.vis_quant_mx8_1term,
                                    bx,
                                    rc as u32,
                                    1,
                                    256,
                                    1,
                                    1,
                                    0,
                                    st,
                                    args.as_mut_ptr(),
                                    std::ptr::null_mut(),
                                ))?;
                            }
                        }
                        self.kernels.mxfp8_dense_planes(
                            st,
                            MxFp8DensePlanesParams {
                                a_codes: codes,
                                a_scales: scales,
                                w: lb + ls.down_w as u64,
                                y: ws.cbuf,
                                y_dtype: DType::F32,
                                ld_y: w as u64,
                                m: rc as u32,
                                n: w as u32,
                                k: ls.f_pad as u32,
                                enable_pdl: false,
                            },
                        )?;
                        {
                            let mut p_x = ws.x + (fr0 * w * 4) as u64;
                            let mut p_g = ws.cbuf;
                            let mut p_b = lb + ls.down_b as u64;
                            let mut p_tot = (rc * w) as u64;
                            let mut p_cols = w as u32;
                            let mut args: [*mut c_void; 5] = [
                                &mut p_x as *mut CuDevicePtr as *mut c_void,
                                &mut p_g as *mut CuDevicePtr as *mut c_void,
                                &mut p_b as *mut CuDevicePtr as *mut c_void,
                                &mut p_tot as *mut u64 as *mut c_void,
                                &mut p_cols as *mut u32 as *mut c_void,
                            ];
                            unsafe {
                                check_cu((self.rt.api.cu_launch_kernel)(
                                    self.gl_kernels.vis_bias_res,
                                    p_tot.div_ceil(256) as u32,
                                    1,
                                    1,
                                    256,
                                    1,
                                    1,
                                    0,
                                    st,
                                    args.as_mut_ptr(),
                                    std::ptr::null_mut(),
                                ))?;
                            }
                        }
                        fr0 += rc;
                    }
                    self.rt.blocking_sync_compute()?;
                }

                let shuf_dev = ws.big1;
                {
                    let mut p_x = ws.x;
                    let mut p_at = ws.at;
                    let mut p_w_ln = d_res + gs.g_post_w as u64;
                    let mut p_b_ln = d_res + gs.g_post_b as u64;
                    let mut p_shuf = shuf_dev;
                    let mut p_wdim = w as u32;
                    let mut p_gw = gw as u32;
                    let mut p_eps = vcfg.layer_norm_eps as f32;
                    let mut args: [*mut c_void; 8] = [
                        &mut p_x as *mut CuDevicePtr as *mut c_void,
                        &mut p_at as *mut CuDevicePtr as *mut c_void,
                        &mut p_w_ln as *mut CuDevicePtr as *mut c_void,
                        &mut p_b_ln as *mut CuDevicePtr as *mut c_void,
                        &mut p_shuf as *mut CuDevicePtr as *mut c_void,
                        &mut p_wdim as *mut u32 as *mut c_void,
                        &mut p_gw as *mut u32 as *mut c_void,
                        &mut p_eps as *mut f32 as *mut c_void,
                    ];
                    unsafe {
                        check_cu((self.rt.api.cu_launch_kernel)(
                            self.gl_kernels.vis_post_shuffle,
                            n as u32,
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            st,
                            args.as_mut_ptr(),
                            std::ptr::null_mut(),
                        ))?;
                    }
                }
                let proj_f32_dev = ws.big2;
                let proj_bf16_dev = ws.x;
                self.gemm.matmul_ex(
                    st,
                    GemmExOp {
                        m: nm,
                        n: p_dim,
                        k: 4 * w,
                        a: shuf_dev,
                        b: fc1_dev,
                        c: proj_f32_dev,
                        d: proj_f32_dev,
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
                )?;
                {
                    let mut p_x = proj_f32_dev;
                    let mut p_b: CuDevicePtr = 0;
                    let mut p_hb = proj_bf16_dev;
                    let mut p_tot = (nm * p_dim) as u64;
                    let mut p_cols = p_dim as u32;
                    let mut args: [*mut c_void; 5] = [
                        &mut p_x as *mut CuDevicePtr as *mut c_void,
                        &mut p_b as *mut CuDevicePtr as *mut c_void,
                        &mut p_hb as *mut CuDevicePtr as *mut c_void,
                        &mut p_tot as *mut u64 as *mut c_void,
                        &mut p_cols as *mut u32 as *mut c_void,
                    ];
                    unsafe {
                        check_cu((self.rt.api.cu_launch_kernel)(
                            self.gl_kernels.vis_bias_gelu_bf16,
                            p_tot.div_ceil(256) as u32,
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            st,
                            args.as_mut_ptr(),
                            std::ptr::null_mut(),
                        ))?;
                    }
                }
                self.gemm.matmul_ex(
                    st,
                    GemmExOp {
                        m: nm,
                        n: p_dim,
                        k: p_dim,
                        a: proj_bf16_dev,
                        b: fc2_dev,
                        c: proj_f32_dev,
                        d: proj_f32_dev,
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
                )?;
                {
                    let mut p_x = proj_f32_dev;
                    let mut p_b: CuDevicePtr = 0;
                    let mut p_hb = proj_bf16_dev;
                    let mut p_tot = (nm * p_dim) as u64;
                    let mut p_cols = p_dim as u32;
                    let mut args: [*mut c_void; 5] = [
                        &mut p_x as *mut CuDevicePtr as *mut c_void,
                        &mut p_b as *mut CuDevicePtr as *mut c_void,
                        &mut p_hb as *mut CuDevicePtr as *mut c_void,
                        &mut p_tot as *mut u64 as *mut c_void,
                        &mut p_cols as *mut u32 as *mut c_void,
                    ];
                    unsafe {
                        check_cu((self.rt.api.cu_launch_kernel)(
                            self.gl_kernels.vis_bias_gelu_bf16,
                            p_tot.div_ceil(256) as u32,
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            st,
                            args.as_mut_ptr(),
                            std::ptr::null_mut(),
                        ))?;
                    }
                }
                let out_dev = ws.big1;
                self.gemm.matmul_ex(
                    st,
                    GemmExOp {
                        m: nm,
                        n: e,
                        k: p_dim,
                        a: proj_bf16_dev,
                        b: proj_w_dev,
                        c: out_dev,
                        d: out_dev,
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
                )?;
                {
                    let mut p_y = out_dev;
                    let mut p_cols = e as u32;
                    let mut p_eps = self.cfg.rms_eps as f32;
                    let mut args: [*mut c_void; 3] = [
                        &mut p_y as *mut CuDevicePtr as *mut c_void,
                        &mut p_cols as *mut u32 as *mut c_void,
                        &mut p_eps as *mut f32 as *mut c_void,
                    ];
                    unsafe {
                        check_cu((self.rt.api.cu_launch_kernel)(
                            self.gl_kernels.vis_rms_inplace,
                            nm as u32,
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            st,
                            args.as_mut_ptr(),
                            std::ptr::null_mut(),
                        ))?;
                    }
                }
                let mut out_rows = vec![0.0f32; nm * e];
                self.rt.copy_dtoh_async_raw(
                    out_rows.as_mut_ptr() as *mut c_void,
                    out_dev,
                    out_rows.len() * 4,
                    st,
                )?;
                self.rt.blocking_sync_compute()?;
                out_all[idx] = Some(out_rows);
            }
            Ok(())
        })();

        let _ = self.rt.blocking_sync_compute();
        let _ = self.rt.free_bytes(arena);
        run_res?;
        Ok(out_all.into_iter().map(|r| r.unwrap()).collect())
    }

    #[doc(hidden)]
    pub fn encode_images_legacy_unbuffered(
        &mut self,
        image_bytes: &[&[u8]],
    ) -> Result<(Vec<Vec<f32>>, usize), ModelError> {
        if image_bytes.is_empty() {
            return Ok((Vec::new(), 0));
        }
        let vcfg: MuseGlimmerVisionConfig = self.cfg.vision.clone().ok_or_else(|| {
            ModelError::InvalidConfig("model pack has no museglimmer.vision metadata".to_string())
        })?;
        self.rt.bind_current_thread()?;

        let mut misses: Vec<(usize, usize, usize, Vec<u8>)> = Vec::with_capacity(image_bytes.len());
        let mut max_patches = 0usize;
        for (idx, &raw_bytes) in image_bytes.iter().enumerate() {
            let dec = decode_image_bytes(raw_bytes)?;
            let (rows_cells, cols_cells) =
                plan_glimmer_image(dec.width, dec.height, vcfg.max_image_tokens);
            let rgb = resize_glimmer_rgb(&dec, cols_cells * 28, rows_cells * 28);
            let n_patches = rows_cells * cols_cells * 4;
            max_patches = max_patches.max(n_patches);
            misses.push((idx, rows_cells, cols_cells, rgb));
        }

        let w = vcfg.embedding_length;
        let f = vcfg.feed_forward_length;
        let p_dim = vcfg.projector_hidden_size;
        let e = self.cfg.hidden_size;
        let grid = vcfg.position_grid;
        let heads = vcfg.head_count;
        let patch_row = 2 * 3 * 14 * 14;
        let max_nm = max_patches / 4;

        let mut cur = 0usize;
        let mut take = |b: usize| -> usize {
            let off = align_up(cur, TENSOR_ALIGN);
            cur = off + b.max(TENSOR_ALIGN);
            off
        };

        let o_g_patch = take(w * patch_row * 4);
        let o_g_pos = take(grid * grid * w * 4);
        let o_g_pre_w = take(w * 4);
        let o_g_pre_b = take(w * 4);
        let o_g_post_w = take(w * 4);
        let o_g_post_b = take(w * 4);
        let o_g_fc1 = take(p_dim * 4 * w * 2);
        let o_g_fc2 = take(p_dim * p_dim * 2);
        let o_g_proj = take(e * p_dim * 2);
        let o_inv_freq = take(24 * 4);

        let mx8_qkv_bytes = mxfp8_planes_bytes((3 * w) as u32, w as u32);
        let mx8_out_bytes = mxfp8_planes_bytes(w as u32, w as u32);
        let nv4_up_bytes = nvfp4_planes_bytes(f as u32, w as u32);
        let mx8_down_bytes = mxfp8_planes_bytes(w as u32, f as u32);
        let raw_w_max = mx8_qkv_bytes
            .max(mx8_out_bytes)
            .max(nv4_up_bytes)
            .max(mx8_down_bytes);

        let o_l_ln1w = take(w * 4);
        let o_l_ln1b = take(w * 4);
        let o_l_ln2w = take(w * 4);
        let o_l_ln2b = take(w * 4);
        let o_l_qkv_b = take(3 * w * 4);
        let o_l_out_b = take(w * 4);
        let o_l_up_b = take(f * 4);
        let o_l_down_b = take(w * 4);
        let o_l_raw = take(raw_w_max);
        let o_w_bf16 = take((3 * w).max(f) * w.max(f) * 2);

        let max_tab_bytes =
            2 * (max_patches / 64 + 2 * (max_patches / 1024 + 2) + max_patches / 32 + 64) * 16;
        let o_rgb = take(max_patches * 14 * 14 * 3);
        let o_order = take(max_patches * 4);
        let o_at = take(max_patches * 4);
        let o_blocks = take(max_tab_bytes);
        let o_patch_rows = take(max_patches * patch_row * 4);
        let o_emb = take(max_patches * w * 4);
        let o_x = take(max_patches * w * 4);
        let o_hb = take(max_patches * w.max(f).max(p_dim) * 2);
        let o_cbuf = take(max_patches * (3 * w).max(f).max(p_dim).max(e) * 4);
        let o_q = take(max_patches * w * 4);
        let o_k = take(max_patches * w * 4);
        let o_v = take(max_patches * w * 4);
        let o_shuf = take(max_nm * 4 * w * 2);

        let arena_bytes = align_up(cur, TENSOR_ALIGN);
        let arena = self.rt.alloc_bytes(arena_bytes)?;
        let mut results: Vec<Option<Vec<f32>>> = vec![None; image_bytes.len()];

        let run_res = (|| -> Result<(), ModelError> {
            let mut ring = DirectUringReader::new(8, 64 << 10)
                .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
            let mut parts: HashMap<u8, DirectFile> = HashMap::new();
            let mut io_stage = HostMmapBuffer::alloc((16 << 20) + 2 * DIRECT_IO_ALIGN, 0)?;
            let pinned_cap = align_up(
                raw_w_max
                    .max(w * patch_row * 4)
                    .max(p_dim * 4 * w * 2)
                    .max(p_dim * p_dim * 2)
                    .max(e * p_dim * 2)
                    .max(grid * grid * w * 4)
                    .max(max_patches * 14 * 14 * 3)
                    .max(max_patches * 4)
                    .max(max_tab_bytes),
                DIRECT_IO_ALIGN,
            );
            let mut pinned = PinnedHostMmap::alloc_and_register(self.rt, pinned_cap, 0)?;
            let st = self.rt.compute_stream;

            let mut upload_sync = |dst: CuDevicePtr, bytes: &[u8]| -> Result<(), ModelError> {
                pinned.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
                self.rt.copy_htod_async_raw(
                    dst,
                    pinned.as_ptr() as *const c_void,
                    bytes.len(),
                    st,
                )?;
                self.rt.blocking_sync_compute()?;
                Ok(())
            };

            let patch_w = widen_bf16_bytes_to_f32_bytes(&read_direct_tensor_vision(
                &mut ring,
                &self.basalt,
                &mut parts,
                &mut io_stage,
                "v.patch_embd",
            )?);
            upload_sync(arena + o_g_patch as u64, &patch_w)?;

            let pos_w = widen_bf16_bytes_to_f32_bytes(&read_direct_tensor_vision(
                &mut ring,
                &self.basalt,
                &mut parts,
                &mut io_stage,
                "v.position_embd",
            )?);
            upload_sync(arena + o_g_pos as u64, &pos_w)?;

            for (tname, off) in [
                ("v.ln_pre.weight", o_g_pre_w),
                ("v.ln_pre.bias", o_g_pre_b),
                ("v.ln_post.weight", o_g_post_w),
                ("v.ln_post.bias", o_g_post_b),
            ] {
                let fbytes = widen_bf16_bytes_to_f32_bytes(&read_direct_tensor_vision(
                    &mut ring,
                    &self.basalt,
                    &mut parts,
                    &mut io_stage,
                    tname,
                )?);
                upload_sync(arena + off as u64, &fbytes)?;
            }

            for (tname, off) in [
                ("v.adapter_fc1", o_g_fc1),
                ("v.adapter_fc2", o_g_fc2),
                ("v.projection", o_g_proj),
            ] {
                let raw = read_direct_tensor_vision(
                    &mut ring,
                    &self.basalt,
                    &mut parts,
                    &mut io_stage,
                    tname,
                )?;
                upload_sync(arena + off as u64, &raw)?;
            }

            let mut inv_bytes = Vec::with_capacity(24 * 4);
            for j in 0..24 {
                let freq = 1.0f32 / (vcfg.rope_theta as f32).powf((2 * j) as f32 / 48.0f32);
                inv_bytes.extend_from_slice(&freq.to_le_bytes());
            }
            upload_sync(arena + o_inv_freq as u64, &inv_bytes)?;

            for (idx, rows_cells, cols_cells, rgb) in misses {
                let gh = rows_cells * 2;
                let gw = cols_cells * 2;
                let n = gh * gw;
                let nm = rows_cells * cols_cells;
                let (order, wins) = build_window_order(gh, gw, 32);
                let mut at_place = vec![0u32; n];
                for (i, &orig) in order.iter().enumerate() {
                    at_place[orig as usize] = i as u32;
                }
                let mut tab_win: Vec<u32> = Vec::new();
                let mut cur_at = 0u32;
                for len in wins {
                    let l32 = len as u32;
                    let mut q0 = 0u32;
                    while q0 < l32 {
                        tab_win.extend_from_slice(&[
                            cur_at + q0,
                            cur_at + (q0 + 64).min(l32),
                            cur_at,
                            cur_at + l32,
                        ]);
                        q0 += 64;
                    }
                    cur_at += l32;
                }
                let n_win_blocks = tab_win.len() / 4;
                let mut q0 = 0u32;
                while (q0 as usize) < n {
                    tab_win.extend_from_slice(&[q0, (q0 + 64).min(n as u32), 0, n as u32]);
                    q0 += 64;
                }
                let n_full_blocks = (tab_win.len() / 4) - n_win_blocks;

                upload_sync(arena + o_rgb as u64, &rgb)?;
                let order_bytes: Vec<u8> = order.iter().flat_map(|v| v.to_le_bytes()).collect();
                upload_sync(arena + o_order as u64, &order_bytes)?;
                let at_bytes: Vec<u8> = at_place.iter().flat_map(|v| v.to_le_bytes()).collect();
                upload_sync(arena + o_at as u64, &at_bytes)?;
                let tab_bytes: Vec<u8> = tab_win.iter().flat_map(|v| v.to_le_bytes()).collect();
                upload_sync(arena + o_blocks as u64, &tab_bytes)?;

                {
                    let mut p_rgb_a = arena + o_rgb as u64;
                    let mut p_rgb_b: CuDevicePtr = 0;
                    let mut p_gw = gw as u32;
                    let mut p_out = arena + o_patch_rows as u64;
                    let mut args: [*mut c_void; 4] = [
                        &mut p_rgb_a as *mut CuDevicePtr as *mut c_void,
                        &mut p_rgb_b as *mut CuDevicePtr as *mut c_void,
                        &mut p_gw as *mut u32 as *mut c_void,
                        &mut p_out as *mut CuDevicePtr as *mut c_void,
                    ];
                    unsafe {
                        check_cu((self.rt.api.cu_launch_kernel)(
                            self.gl_kernels.vis_patch_rows,
                            n as u32,
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            st,
                            args.as_mut_ptr(),
                            std::ptr::null_mut(),
                        ))?;
                    }
                }

                self.gemm.matmul_ex(
                    st,
                    GemmExOp {
                        m: n,
                        n: w,
                        k: patch_row,
                        a: arena + o_patch_rows as u64,
                        b: arena + o_g_patch as u64,
                        c: arena + o_emb as u64,
                        d: arena + o_emb as u64,
                        a_dtype: DType::F32,
                        b_dtype: DType::F32,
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
                )?;

                {
                    let mut p_emb = arena + o_emb as u64;
                    let mut p_ord = arena + o_order as u64;
                    let mut p_pos = arena + o_g_pos as u64;
                    let mut p_lnw = arena + o_g_pre_w as u64;
                    let mut p_lnb = arena + o_g_pre_b as u64;
                    let mut p_x = arena + o_x as u64;
                    let mut p_grid = grid as u32;
                    let mut p_w = w as u32;
                    let mut p_gh = gh as u32;
                    let mut p_gw = gw as u32;
                    let mut p_eps = vcfg.layer_norm_eps as f32;
                    let mut args: [*mut c_void; 11] = [
                        &mut p_emb as *mut CuDevicePtr as *mut c_void,
                        &mut p_ord as *mut CuDevicePtr as *mut c_void,
                        &mut p_pos as *mut CuDevicePtr as *mut c_void,
                        &mut p_lnw as *mut CuDevicePtr as *mut c_void,
                        &mut p_lnb as *mut CuDevicePtr as *mut c_void,
                        &mut p_x as *mut CuDevicePtr as *mut c_void,
                        &mut p_grid as *mut u32 as *mut c_void,
                        &mut p_w as *mut u32 as *mut c_void,
                        &mut p_gh as *mut u32 as *mut c_void,
                        &mut p_gw as *mut u32 as *mut c_void,
                        &mut p_eps as *mut f32 as *mut c_void,
                    ];
                    unsafe {
                        check_cu((self.rt.api.cu_launch_kernel)(
                            self.gl_kernels.vis_pos_ln_pre,
                            n as u32,
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            st,
                            args.as_mut_ptr(),
                            std::ptr::null_mut(),
                        ))?;
                    }
                }

                for l in 0..vcfg.block_count {
                    let pfx = format!("v.blk.{l}");
                    for (sub, off) in [
                        ("ln1.weight", o_l_ln1w),
                        ("ln1.bias", o_l_ln1b),
                        ("ln2.weight", o_l_ln2w),
                        ("ln2.bias", o_l_ln2b),
                        ("attn_qkv.bias", o_l_qkv_b),
                        ("attn_out.bias", o_l_out_b),
                        ("ffn_up.bias", o_l_up_b),
                        ("ffn_down.bias", o_l_down_b),
                    ] {
                        let fb = widen_bf16_bytes_to_f32_bytes(&read_direct_tensor_vision(
                            &mut ring,
                            &self.basalt,
                            &mut parts,
                            &mut io_stage,
                            &format!("{pfx}.{sub}"),
                        )?);
                        upload_sync(arena + off as u64, &fb)?;
                    }

                    let qkv_raw = read_direct_tensor_vision(
                        &mut ring,
                        &self.basalt,
                        &mut parts,
                        &mut io_stage,
                        &format!("{pfx}.attn_qkv.weight"),
                    )?;
                    upload_sync(arena + o_l_raw as u64, &qkv_raw)?;

                    {
                        let mut p_x = arena + o_x as u64;
                        let mut p_w_ln = arena + o_l_ln1w as u64;
                        let mut p_b_ln = arena + o_l_ln1b as u64;
                        let mut p_hb = arena + o_hb as u64;
                        let mut p_wdim = w as u32;
                        let mut p_eps = vcfg.layer_norm_eps as f32;
                        let mut args: [*mut c_void; 6] = [
                            &mut p_x as *mut CuDevicePtr as *mut c_void,
                            &mut p_w_ln as *mut CuDevicePtr as *mut c_void,
                            &mut p_b_ln as *mut CuDevicePtr as *mut c_void,
                            &mut p_hb as *mut CuDevicePtr as *mut c_void,
                            &mut p_wdim as *mut u32 as *mut c_void,
                            &mut p_eps as *mut f32 as *mut c_void,
                        ];
                        unsafe {
                            check_cu((self.rt.api.cu_launch_kernel)(
                                self.gl_kernels.vis_ln_bf16,
                                n as u32,
                                1,
                                1,
                                256,
                                1,
                                1,
                                0,
                                st,
                                args.as_mut_ptr(),
                                std::ptr::null_mut(),
                            ))?;
                        }
                    }

                    {
                        let mut p_src = arena + o_l_raw as u64;
                        let mut p_dst = arena + o_w_bf16 as u64;
                        let mut p_rows = (3 * w) as u32;
                        let mut p_cols = w as u32;
                        let total = (3 * w * w) as u64;
                        let mut args: [*mut c_void; 4] = [
                            &mut p_src as *mut CuDevicePtr as *mut c_void,
                            &mut p_dst as *mut CuDevicePtr as *mut c_void,
                            &mut p_rows as *mut u32 as *mut c_void,
                            &mut p_cols as *mut u32 as *mut c_void,
                        ];
                        unsafe {
                            check_cu((self.rt.api.cu_launch_kernel)(
                                self.gl_kernels.vis_mxfp8_to_bf16,
                                total.div_ceil(256) as u32,
                                1,
                                1,
                                256,
                                1,
                                1,
                                0,
                                st,
                                args.as_mut_ptr(),
                                std::ptr::null_mut(),
                            ))?;
                        }
                    }

                    self.gemm.matmul_ex(
                        st,
                        GemmExOp {
                            m: n,
                            n: 3 * w,
                            k: w,
                            a: arena + o_hb as u64,
                            b: arena + o_w_bf16 as u64,
                            c: arena + o_cbuf as u64,
                            d: arena + o_cbuf as u64,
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
                    )?;

                    {
                        let mut p_qkv = arena + o_cbuf as u64;
                        let mut p_bias = arena + o_l_qkv_b as u64;
                        let mut p_ord = arena + o_order as u64;
                        let mut p_inv = arena + o_inv_freq as u64;
                        let mut p_q = arena + o_q as u64;
                        let mut p_k = arena + o_k as u64;
                        let mut p_v = arena + o_v as u64;
                        let mut p_gw = gw as u32;
                        let mut p_r0 = 0u32;
                        let mut p_nt = n as u32;
                        let mut p_heads = heads as u32;
                        let mut args: [*mut c_void; 11] = [
                            &mut p_qkv as *mut CuDevicePtr as *mut c_void,
                            &mut p_bias as *mut CuDevicePtr as *mut c_void,
                            &mut p_ord as *mut CuDevicePtr as *mut c_void,
                            &mut p_inv as *mut CuDevicePtr as *mut c_void,
                            &mut p_q as *mut CuDevicePtr as *mut c_void,
                            &mut p_k as *mut CuDevicePtr as *mut c_void,
                            &mut p_v as *mut CuDevicePtr as *mut c_void,
                            &mut p_gw as *mut u32 as *mut c_void,
                            &mut p_r0 as *mut u32 as *mut c_void,
                            &mut p_nt as *mut u32 as *mut c_void,
                            &mut p_heads as *mut u32 as *mut c_void,
                        ];
                        unsafe {
                            check_cu((self.rt.api.cu_launch_kernel)(
                                self.gl_kernels.vis_qkv_rope2d,
                                n as u32,
                                1,
                                1,
                                256,
                                1,
                                1,
                                0,
                                st,
                                args.as_mut_ptr(),
                                std::ptr::null_mut(),
                            ))?;
                        }
                    }

                    let is_full = vcfg.full_attention_pattern.get(l).copied().unwrap_or(false);
                    let (tab_ptr, blk_cnt) = if is_full {
                        (
                            arena + o_blocks as u64 + (n_win_blocks * 16) as u64,
                            n_full_blocks as u32,
                        )
                    } else {
                        (arena + o_blocks as u64, n_win_blocks as u32)
                    };
                    {
                        let mut p_q = arena + o_q as u64;
                        let mut p_k = arena + o_k as u64;
                        let mut p_v = arena + o_v as u64;
                        let mut p_tab = tab_ptr;
                        let mut p_out = arena + o_hb as u64;
                        let mut p_nt = n as u32;
                        let mut p_heads = heads as u32;
                        let mut p_scale = 1.0f32 / (96.0f32).sqrt();
                        let mut args: [*mut c_void; 8] = [
                            &mut p_q as *mut CuDevicePtr as *mut c_void,
                            &mut p_k as *mut CuDevicePtr as *mut c_void,
                            &mut p_v as *mut CuDevicePtr as *mut c_void,
                            &mut p_tab as *mut CuDevicePtr as *mut c_void,
                            &mut p_out as *mut CuDevicePtr as *mut c_void,
                            &mut p_nt as *mut u32 as *mut c_void,
                            &mut p_heads as *mut u32 as *mut c_void,
                            &mut p_scale as *mut f32 as *mut c_void,
                        ];
                        unsafe {
                            check_cu((self.rt.api.cu_launch_kernel)(
                                self.gl_kernels.vis_attn_hd96,
                                blk_cnt.max(1),
                                heads as u32,
                                1,
                                96,
                                1,
                                1,
                                0,
                                st,
                                args.as_mut_ptr(),
                                std::ptr::null_mut(),
                            ))?;
                        }
                    }

                    let out_raw = read_direct_tensor_vision(
                        &mut ring,
                        &self.basalt,
                        &mut parts,
                        &mut io_stage,
                        &format!("{pfx}.attn_out.weight"),
                    )?;
                    upload_sync(arena + o_l_raw as u64, &out_raw)?;
                    {
                        let mut p_src = arena + o_l_raw as u64;
                        let mut p_dst = arena + o_w_bf16 as u64;
                        let mut p_rows = w as u32;
                        let mut p_cols = w as u32;
                        let total = (w * w) as u64;
                        let mut args: [*mut c_void; 4] = [
                            &mut p_src as *mut CuDevicePtr as *mut c_void,
                            &mut p_dst as *mut CuDevicePtr as *mut c_void,
                            &mut p_rows as *mut u32 as *mut c_void,
                            &mut p_cols as *mut u32 as *mut c_void,
                        ];
                        unsafe {
                            check_cu((self.rt.api.cu_launch_kernel)(
                                self.gl_kernels.vis_mxfp8_to_bf16,
                                total.div_ceil(256) as u32,
                                1,
                                1,
                                256,
                                1,
                                1,
                                0,
                                st,
                                args.as_mut_ptr(),
                                std::ptr::null_mut(),
                            ))?;
                        }
                    }
                    self.gemm.matmul_ex(
                        st,
                        GemmExOp {
                            m: n,
                            n: w,
                            k: w,
                            a: arena + o_hb as u64,
                            b: arena + o_w_bf16 as u64,
                            c: arena + o_cbuf as u64,
                            d: arena + o_cbuf as u64,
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
                    )?;
                    {
                        let mut p_x = arena + o_x as u64;
                        let mut p_g = arena + o_cbuf as u64;
                        let mut p_b = arena + o_l_out_b as u64;
                        let mut p_tot = (n * w) as u64;
                        let mut p_cols = w as u32;
                        let mut args: [*mut c_void; 5] = [
                            &mut p_x as *mut CuDevicePtr as *mut c_void,
                            &mut p_g as *mut CuDevicePtr as *mut c_void,
                            &mut p_b as *mut CuDevicePtr as *mut c_void,
                            &mut p_tot as *mut u64 as *mut c_void,
                            &mut p_cols as *mut u32 as *mut c_void,
                        ];
                        unsafe {
                            check_cu((self.rt.api.cu_launch_kernel)(
                                self.gl_kernels.vis_bias_res,
                                p_tot.div_ceil(256) as u32,
                                1,
                                1,
                                256,
                                1,
                                1,
                                0,
                                st,
                                args.as_mut_ptr(),
                                std::ptr::null_mut(),
                            ))?;
                        }
                    }

                    let up_raw = read_direct_tensor_vision(
                        &mut ring,
                        &self.basalt,
                        &mut parts,
                        &mut io_stage,
                        &format!("{pfx}.ffn_up.weight"),
                    )?;
                    let up_sc_bytes = read_direct_tensor_vision(
                        &mut ring,
                        &self.basalt,
                        &mut parts,
                        &mut io_stage,
                        &format!("{pfx}.ffn_up.scale"),
                    )?;
                    if up_sc_bytes.len() < 4 {
                        return Err(ModelError::ShapeMismatch(format!(
                            "{pfx}.ffn_up.scale expected >= 4B, got {}B",
                            up_sc_bytes.len()
                        )));
                    }
                    let up_scale = f32::from_le_bytes([
                        up_sc_bytes[0],
                        up_sc_bytes[1],
                        up_sc_bytes[2],
                        up_sc_bytes[3],
                    ]);
                    upload_sync(arena + o_l_raw as u64, &up_raw)?;

                    {
                        let mut p_x = arena + o_x as u64;
                        let mut p_w_ln = arena + o_l_ln2w as u64;
                        let mut p_b_ln = arena + o_l_ln2b as u64;
                        let mut p_hb = arena + o_hb as u64;
                        let mut p_wdim = w as u32;
                        let mut p_eps = vcfg.layer_norm_eps as f32;
                        let mut args: [*mut c_void; 6] = [
                            &mut p_x as *mut CuDevicePtr as *mut c_void,
                            &mut p_w_ln as *mut CuDevicePtr as *mut c_void,
                            &mut p_b_ln as *mut CuDevicePtr as *mut c_void,
                            &mut p_hb as *mut CuDevicePtr as *mut c_void,
                            &mut p_wdim as *mut u32 as *mut c_void,
                            &mut p_eps as *mut f32 as *mut c_void,
                        ];
                        unsafe {
                            check_cu((self.rt.api.cu_launch_kernel)(
                                self.gl_kernels.vis_ln_bf16,
                                n as u32,
                                1,
                                1,
                                256,
                                1,
                                1,
                                0,
                                st,
                                args.as_mut_ptr(),
                                std::ptr::null_mut(),
                            ))?;
                        }
                    }

                    {
                        let mut p_src = arena + o_l_raw as u64;
                        let mut p_dst = arena + o_w_bf16 as u64;
                        let mut p_rows = f as u32;
                        let mut p_cols = w as u32;
                        let pairs = ((f * w) / 2) as u64;
                        let mut args: [*mut c_void; 4] = [
                            &mut p_src as *mut CuDevicePtr as *mut c_void,
                            &mut p_dst as *mut CuDevicePtr as *mut c_void,
                            &mut p_rows as *mut u32 as *mut c_void,
                            &mut p_cols as *mut u32 as *mut c_void,
                        ];
                        unsafe {
                            check_cu((self.rt.api.cu_launch_kernel)(
                                self.gl_kernels.vis_nvfp4_to_bf16,
                                pairs.div_ceil(256) as u32,
                                1,
                                1,
                                256,
                                1,
                                1,
                                0,
                                st,
                                args.as_mut_ptr(),
                                std::ptr::null_mut(),
                            ))?;
                        }
                    }

                    self.gemm.matmul_ex(
                        st,
                        GemmExOp {
                            m: n,
                            n: f,
                            k: w,
                            a: arena + o_hb as u64,
                            b: arena + o_w_bf16 as u64,
                            c: arena + o_cbuf as u64,
                            d: arena + o_cbuf as u64,
                            a_dtype: DType::Bf16,
                            b_dtype: DType::Bf16,
                            c_dtype: DType::F32,
                            d_dtype: DType::F32,
                            trans_a: false,
                            trans_b: true,
                            alpha: up_scale,
                            beta: 0.0,
                            a_scale: None,
                            b_scale: None,
                            d_scale: None,
                        },
                    )?;

                    {
                        let mut p_x = arena + o_cbuf as u64;
                        let mut p_b = arena + o_l_up_b as u64;
                        let mut p_hb = arena + o_hb as u64;
                        let mut p_tot = (n * f) as u64;
                        let mut p_cols = f as u32;
                        let mut args: [*mut c_void; 5] = [
                            &mut p_x as *mut CuDevicePtr as *mut c_void,
                            &mut p_b as *mut CuDevicePtr as *mut c_void,
                            &mut p_hb as *mut CuDevicePtr as *mut c_void,
                            &mut p_tot as *mut u64 as *mut c_void,
                            &mut p_cols as *mut u32 as *mut c_void,
                        ];
                        unsafe {
                            check_cu((self.rt.api.cu_launch_kernel)(
                                self.gl_kernels.vis_bias_gelu_bf16,
                                p_tot.div_ceil(256) as u32,
                                1,
                                1,
                                256,
                                1,
                                1,
                                0,
                                st,
                                args.as_mut_ptr(),
                                std::ptr::null_mut(),
                            ))?;
                        }
                    }

                    let down_raw = read_direct_tensor_vision(
                        &mut ring,
                        &self.basalt,
                        &mut parts,
                        &mut io_stage,
                        &format!("{pfx}.ffn_down.weight"),
                    )?;
                    upload_sync(arena + o_l_raw as u64, &down_raw)?;
                    {
                        let mut p_src = arena + o_l_raw as u64;
                        let mut p_dst = arena + o_w_bf16 as u64;
                        let mut p_rows = w as u32;
                        let mut p_cols = f as u32;
                        let total = (w * f) as u64;
                        let mut args: [*mut c_void; 4] = [
                            &mut p_src as *mut CuDevicePtr as *mut c_void,
                            &mut p_dst as *mut CuDevicePtr as *mut c_void,
                            &mut p_rows as *mut u32 as *mut c_void,
                            &mut p_cols as *mut u32 as *mut c_void,
                        ];
                        unsafe {
                            check_cu((self.rt.api.cu_launch_kernel)(
                                self.gl_kernels.vis_mxfp8_to_bf16,
                                total.div_ceil(256) as u32,
                                1,
                                1,
                                256,
                                1,
                                1,
                                0,
                                st,
                                args.as_mut_ptr(),
                                std::ptr::null_mut(),
                            ))?;
                        }
                    }
                    self.gemm.matmul_ex(
                        st,
                        GemmExOp {
                            m: n,
                            n: w,
                            k: f,
                            a: arena + o_hb as u64,
                            b: arena + o_w_bf16 as u64,
                            c: arena + o_cbuf as u64,
                            d: arena + o_cbuf as u64,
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
                    )?;
                    {
                        let mut p_x = arena + o_x as u64;
                        let mut p_g = arena + o_cbuf as u64;
                        let mut p_b = arena + o_l_down_b as u64;
                        let mut p_tot = (n * w) as u64;
                        let mut p_cols = w as u32;
                        let mut args: [*mut c_void; 5] = [
                            &mut p_x as *mut CuDevicePtr as *mut c_void,
                            &mut p_g as *mut CuDevicePtr as *mut c_void,
                            &mut p_b as *mut CuDevicePtr as *mut c_void,
                            &mut p_tot as *mut u64 as *mut c_void,
                            &mut p_cols as *mut u32 as *mut c_void,
                        ];
                        unsafe {
                            check_cu((self.rt.api.cu_launch_kernel)(
                                self.gl_kernels.vis_bias_res,
                                p_tot.div_ceil(256) as u32,
                                1,
                                1,
                                256,
                                1,
                                1,
                                0,
                                st,
                                args.as_mut_ptr(),
                                std::ptr::null_mut(),
                            ))?;
                        }
                    }
                }

                {
                    let mut p_x = arena + o_x as u64;
                    let mut p_at = arena + o_at as u64;
                    let mut p_w_ln = arena + o_g_post_w as u64;
                    let mut p_b_ln = arena + o_g_post_b as u64;
                    let mut p_shuf = arena + o_shuf as u64;
                    let mut p_wdim = w as u32;
                    let mut p_gw = gw as u32;
                    let mut p_eps = vcfg.layer_norm_eps as f32;
                    let mut args: [*mut c_void; 8] = [
                        &mut p_x as *mut CuDevicePtr as *mut c_void,
                        &mut p_at as *mut CuDevicePtr as *mut c_void,
                        &mut p_w_ln as *mut CuDevicePtr as *mut c_void,
                        &mut p_b_ln as *mut CuDevicePtr as *mut c_void,
                        &mut p_shuf as *mut CuDevicePtr as *mut c_void,
                        &mut p_wdim as *mut u32 as *mut c_void,
                        &mut p_gw as *mut u32 as *mut c_void,
                        &mut p_eps as *mut f32 as *mut c_void,
                    ];
                    unsafe {
                        check_cu((self.rt.api.cu_launch_kernel)(
                            self.gl_kernels.vis_post_shuffle,
                            n as u32,
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            st,
                            args.as_mut_ptr(),
                            std::ptr::null_mut(),
                        ))?;
                    }
                }

                self.gemm.matmul_ex(
                    st,
                    GemmExOp {
                        m: nm,
                        n: p_dim,
                        k: 4 * w,
                        a: arena + o_shuf as u64,
                        b: arena + o_g_fc1 as u64,
                        c: arena + o_cbuf as u64,
                        d: arena + o_cbuf as u64,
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
                )?;
                {
                    let mut p_x = arena + o_cbuf as u64;
                    let mut p_b: CuDevicePtr = 0;
                    let mut p_hb = arena + o_hb as u64;
                    let mut p_tot = (nm * p_dim) as u64;
                    let mut p_cols = p_dim as u32;
                    let mut args: [*mut c_void; 5] = [
                        &mut p_x as *mut CuDevicePtr as *mut c_void,
                        &mut p_b as *mut CuDevicePtr as *mut c_void,
                        &mut p_hb as *mut CuDevicePtr as *mut c_void,
                        &mut p_tot as *mut u64 as *mut c_void,
                        &mut p_cols as *mut u32 as *mut c_void,
                    ];
                    unsafe {
                        check_cu((self.rt.api.cu_launch_kernel)(
                            self.gl_kernels.vis_bias_gelu_bf16,
                            p_tot.div_ceil(256) as u32,
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            st,
                            args.as_mut_ptr(),
                            std::ptr::null_mut(),
                        ))?;
                    }
                }

                self.gemm.matmul_ex(
                    st,
                    GemmExOp {
                        m: nm,
                        n: p_dim,
                        k: p_dim,
                        a: arena + o_hb as u64,
                        b: arena + o_g_fc2 as u64,
                        c: arena + o_cbuf as u64,
                        d: arena + o_cbuf as u64,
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
                )?;
                {
                    let mut p_x = arena + o_cbuf as u64;
                    let mut p_b: CuDevicePtr = 0;
                    let mut p_hb = arena + o_hb as u64;
                    let mut p_tot = (nm * p_dim) as u64;
                    let mut p_cols = p_dim as u32;
                    let mut args: [*mut c_void; 5] = [
                        &mut p_x as *mut CuDevicePtr as *mut c_void,
                        &mut p_b as *mut CuDevicePtr as *mut c_void,
                        &mut p_hb as *mut CuDevicePtr as *mut c_void,
                        &mut p_tot as *mut u64 as *mut c_void,
                        &mut p_cols as *mut u32 as *mut c_void,
                    ];
                    unsafe {
                        check_cu((self.rt.api.cu_launch_kernel)(
                            self.gl_kernels.vis_bias_gelu_bf16,
                            p_tot.div_ceil(256) as u32,
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            st,
                            args.as_mut_ptr(),
                            std::ptr::null_mut(),
                        ))?;
                    }
                }

                self.gemm.matmul_ex(
                    st,
                    GemmExOp {
                        m: nm,
                        n: e,
                        k: p_dim,
                        a: arena + o_hb as u64,
                        b: arena + o_g_proj as u64,
                        c: arena + o_cbuf as u64,
                        d: arena + o_cbuf as u64,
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
                )?;
                {
                    let mut p_y = arena + o_cbuf as u64;
                    let mut p_cols = e as u32;
                    let mut p_eps = self.cfg.rms_eps as f32;
                    let mut args: [*mut c_void; 3] = [
                        &mut p_y as *mut CuDevicePtr as *mut c_void,
                        &mut p_cols as *mut u32 as *mut c_void,
                        &mut p_eps as *mut f32 as *mut c_void,
                    ];
                    unsafe {
                        check_cu((self.rt.api.cu_launch_kernel)(
                            self.gl_kernels.vis_rms_inplace,
                            nm as u32,
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            st,
                            args.as_mut_ptr(),
                            std::ptr::null_mut(),
                        ))?;
                    }
                }

                let mut out_rows = vec![0.0f32; nm * e];
                self.rt.copy_dtoh_async_raw(
                    out_rows.as_mut_ptr() as *mut c_void,
                    arena + o_cbuf as u64,
                    out_rows.len() * 4,
                    st,
                )?;
                self.rt.blocking_sync_compute()?;
                results[idx] = Some(out_rows);
            }

            Ok(())
        })();

        let _ = self.rt.blocking_sync_compute();
        let _ = self.rt.free_bytes(arena);
        run_res?;

        Ok((
            results.into_iter().map(|r| r.unwrap()).collect(),
            arena_bytes,
        ))
    }
}
