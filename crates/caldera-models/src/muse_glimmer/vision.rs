use crate::ModelError;
use crate::common::vision::{
    CachedVisionEmbedding, DecodedImage, ImagePlan, VisionMediaCache, decode_image_bytes,
};
use crate::common::{TENSOR_ALIGN, align_up, check_cu};
use crate::muse_glimmer::MuseGlimmerVisionConfig;
use crate::muse_glimmer::loader::MuseGlimmerModel;
use caldera_cpu::bf16_to_f32;
use caldera_cuda::{CuDevicePtr, GemmExOp, HostMmapBuffer, PinnedHostMmap};
use caldera_formats::BasaltFile;
use caldera_hal::DType;
use caldera_io::{DIRECT_IO_ALIGN, DirectFile, DirectUringReader};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Arc;
use std::time::Instant;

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

type GlimmerVisionMiss = (usize, [u8; 32], DecodedImage, usize, usize, Vec<u8>);

fn resize_glimmer_rgb(src: &DecodedImage, ow: usize, oh: usize) -> Vec<u8> {
    let sw = src.width;
    let sh = src.height;
    if ow == sw && oh == sh {
        return src.rgb.clone();
    }
    let mut cur_w = sw;
    let mut cur = src.rgb.clone();
    if ow != sw {
        let ax = build_torchvision_axis(sw, ow);
        let mut nxt = vec![0u8; ow * sh * 3];
        let half = 1i64 << (ax.precision.saturating_sub(1));
        for y in 0..sh {
            for x in 0..ow {
                let w_row = &ax.weights[x * ax.taps..];
                for c in 0..3 {
                    let mut s = if ax.precision > 0 { half } else { 0 };
                    for k in 0..ax.size[x] {
                        s += (cur[((y * sw + ax.start[x] + k) * 3) + c] as i64) * (w_row[k] as i64);
                    }
                    nxt[((y * ow + x) * 3) + c] = ((s >> ax.precision).clamp(0, 255)) as u8;
                }
            }
        }
        cur = nxt;
        cur_w = ow;
    }
    if oh != sh {
        let ax = build_torchvision_axis(sh, oh);
        let mut nxt = vec![0u8; cur_w * oh * 3];
        let half = 1i64 << (ax.precision.saturating_sub(1));
        for y in 0..oh {
            let w_row = &ax.weights[y * ax.taps..];
            for x in 0..cur_w {
                for c in 0..3 {
                    let mut s = if ax.precision > 0 { half } else { 0 };
                    for k in 0..ax.size[y] {
                        s += (cur[(((ax.start[y] + k) * cur_w + x) * 3) + c] as i64)
                            * (w_row[k] as i64);
                    }
                    nxt[((y * cur_w + x) * 3) + c] = ((s >> ax.precision).clamp(0, 255)) as u8;
                }
            }
        }
        cur = nxt;
    }
    cur
}

fn build_window_order(gh: usize, gw: usize, window: usize) -> (Vec<u32>, Vec<usize>) {
    let nh = (gh + window - (gh % window)) / window;
    let nw = (gw + window - (gw % window)) / window;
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

fn widen_bf16_bytes_to_f32_bytes(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len() * 2);
    for &c in raw.as_chunks::<2>().0 {
        let v = bf16_to_f32(u16::from_le_bytes(c));
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

impl<'a> MuseGlimmerModel<'a> {
    pub fn encode_images_dynamic(
        &mut self,
        image_bytes: &[&[u8]],
    ) -> Result<Vec<Vec<f32>>, ModelError> {
        if image_bytes.is_empty() {
            return Ok(Vec::new());
        }
        let vcfg: MuseGlimmerVisionConfig = self.cfg.vision.clone().ok_or_else(|| {
            ModelError::InvalidConfig("model pack has no museglimmer.vision metadata".to_string())
        })?;
        let t0 = Instant::now();
        self.rt.bind_current_thread()?;

        let mut results: Vec<Option<Vec<f32>>> = vec![None; image_bytes.len()];
        let mut misses: Vec<GlimmerVisionMiss> = Vec::new();
        let mut max_patches = 0usize;

        for (idx, &raw_bytes) in image_bytes.iter().enumerate() {
            let h = VisionMediaCache::hash_bytes(raw_bytes);
            if let Some(cached) = self.vision_cache.get(&h) {
                results[idx] = Some(cached.rows_f32.clone());
                continue;
            }
            let dec = decode_image_bytes(raw_bytes)?;
            let (rows_cells, cols_cells) =
                plan_glimmer_image(dec.width, dec.height, vcfg.max_image_tokens);
            let rgb = resize_glimmer_rgb(&dec, cols_cells * 28, rows_cells * 28);
            let n_patches = rows_cells * cols_cells * 4;
            max_patches = max_patches.max(n_patches);
            misses.push((idx, h, dec, rows_cells, cols_cells, rgb));
        }

        if misses.is_empty() {
            return Ok(results.into_iter().map(|r| r.unwrap()).collect());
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

        let mx8_qkv_bytes = 3 * w * (w / 128) * 132;
        let mx8_out_bytes = w * (w / 128) * 132;
        let nv4_up_bytes = (f * w / 2) + (f * w / 16);
        let mx8_down_bytes = w * (f / 128) * 132;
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

        let o_rgb = take(max_patches * 14 * 14 * 3);
        let o_order = take(max_patches * 4);
        let o_at = take(max_patches * 4);
        let o_blocks = take((max_patches / 16 + 256) * 16);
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

        let run_res = (|| -> Result<(), ModelError> {
            let mut ring = DirectUringReader::new(8, 64 << 10)
                .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
            let mut parts: HashMap<u8, DirectFile> = HashMap::new();
            let mut io_stage = HostMmapBuffer::alloc((16 << 20) + 2 * DIRECT_IO_ALIGN, 0)?;
            let pinned_cap = align_up(
                raw_w_max
                    .max(p_dim * 4 * w * 2)
                    .max(p_dim * p_dim * 2)
                    .max(e * p_dim * 2)
                    .max(grid * grid * w * 4)
                    .max(max_patches * 14 * 14 * 3),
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

            for (idx, h, _dec, rows_cells, cols_cells, rgb) in misses {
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

                self.vision_cache.insert(Arc::new(CachedVisionEmbedding {
                    hash: h,
                    plan: ImagePlan {
                        rows: rows_cells,
                        cols: cols_cells,
                        patch_size: 14,
                        merge_size: 2,
                    },
                    hidden_size: e,
                    rows_f32: out_rows.clone(),
                }));
                results[idx] = Some(out_rows);
            }

            Ok(())
        })();

        let _ = self.rt.blocking_sync_compute();
        let _ = self.rt.free_bytes(arena);
        run_res?;

        self.profile.vision_ns = self
            .profile
            .vision_ns
            .saturating_add(t0.elapsed().as_nanos() as u64);
        Ok(results.into_iter().map(|r| r.unwrap()).collect())
    }
}
