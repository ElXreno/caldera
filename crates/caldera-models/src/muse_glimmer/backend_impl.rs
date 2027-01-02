use crate::backend::{
    DraftProposal, EncodedMedia, EncodedMediaSpan, ForwardStepOutput, MediaInput, ModelBackend,
    ModelProfileDetail, ModelTopology, ParkedRunningStateBlob, PlannedMedia, PrefixParkable,
    SpeculativeBackend, StepBatchItem, VerifyOutcome, VisionBackend, VramShrinkable,
    WarmRamStandby, compute_argmax_and_pmax,
};
use crate::common::arena_host::upload_dense_slab_from_basalt;
use crate::common::dflash2::{
    chain_to_rooted_tree, greedy_accept_chain, tree_primary_chain, validate_rooted_tree,
};
use crate::common::vision::{VisionEmbeddingCache, decode_image_bytes};
use crate::common::{TENSOR_ALIGN, align_up};
use crate::muse_glimmer::dflash2::build_pending_tree_from_explicit;
use crate::muse_glimmer::loader::{
    MuseGlimmerModel, kv_bytes_for_near_cells, near_cells_for_mapped_bytes,
};
use crate::muse_glimmer::vision::plan_glimmer_image;
use crate::muse_glimmer::{GLIMMER_ABL4_SLOT_BYTES, GLIMMER_MAX_BATCH, GLIMMER_MAX_VERIFY_ROWS};
use crate::{Model, ModelConfig, ModelError};
use caldera_cuda::{CudaError, EagerDebugTap, GpuBuffer, WarmGpuSlice};
use std::sync::Arc;

const GLIMMER_PARK_PAGE_MAGIC: [u8; 8] = *b"GLKVPAG1";
const GLIMMER_PARK_STATE_MAGIC: [u8; 8] = *b"GLKVSTA1";
const GLIMMER_PARK_PAGE_HDR_BYTES: usize = 56;
const GLIMMER_PARK_STATE_HDR_BYTES: usize = 88;

fn read_u32_le(src: &[u8], off: &mut usize) -> Result<u32, ModelError> {
    let end = off
        .checked_add(4)
        .ok_or_else(|| ModelError::InvalidConfig("parked state truncated u32".into()))?;
    if end > src.len() {
        return Err(ModelError::InvalidConfig(
            "parked state truncated u32".into(),
        ));
    }
    let mut arr = [0u8; 4];
    arr.copy_from_slice(&src[*off..end]);
    *off = end;
    Ok(u32::from_le_bytes(arr))
}

fn read_u64_le(src: &[u8], off: &mut usize) -> Result<u64, ModelError> {
    let end = off
        .checked_add(8)
        .ok_or_else(|| ModelError::InvalidConfig("parked state truncated u64".into()))?;
    if end > src.len() {
        return Err(ModelError::InvalidConfig(
            "parked state truncated u64".into(),
        ));
    }
    let mut arr = [0u8; 8];
    arr.copy_from_slice(&src[*off..end]);
    *off = end;
    Ok(u64::from_le_bytes(arr))
}

fn read_len_prefixed_slice<'a>(src: &'a [u8], off: &mut usize) -> Result<&'a [u8], ModelError> {
    let len = read_u64_le(src, off)? as usize;
    let end = off
        .checked_add(len)
        .ok_or_else(|| ModelError::InvalidConfig("parked state blob length overflow".into()))?;
    if end > src.len() {
        return Err(ModelError::InvalidConfig(
            "parked state blob truncated".into(),
        ));
    }
    let slice = &src[*off..end];
    *off = end;
    Ok(slice)
}

fn fast_max_logit(logits: &[f32], banned_tokens: &[u32]) -> (usize, f32) {
    let n = logits.len();
    if n == 0 {
        return (0, f32::NEG_INFINITY);
    }
    if banned_tokens.is_empty() {
        let mut best_max = f32::NEG_INFINITY;
        let (chunks, rem) = logits.as_chunks::<8>();
        for c in chunks {
            let m0 = if c[0] > c[1] { c[0] } else { c[1] };
            let m1 = if c[2] > c[3] { c[2] } else { c[3] };
            let m2 = if c[4] > c[5] { c[4] } else { c[5] };
            let m3 = if c[6] > c[7] { c[6] } else { c[7] };
            let m01 = if m0 > m1 { m0 } else { m1 };
            let m23 = if m2 > m3 { m2 } else { m3 };
            let mc = if m01 > m23 { m01 } else { m23 };
            if mc > best_max && mc.is_finite() {
                best_max = mc;
            }
        }
        for &v in rem {
            if v > best_max && v.is_finite() {
                best_max = v;
            }
        }
        if !best_max.is_finite() {
            best_max = f32::NEG_INFINITY;
            for &v in logits {
                if v.is_finite() && v > best_max {
                    best_max = v;
                }
            }
        }
        let best_idx = logits.iter().position(|&v| v == best_max).unwrap_or(0);
        return (best_idx, best_max);
    }
    let mut best_max = f32::NEG_INFINITY;
    let mut best_idx = 0usize;
    for (idx, &v) in logits.iter().enumerate() {
        if v > best_max && v.is_finite() && !banned_tokens.contains(&(idx as u32)) {
            best_max = v;
            best_idx = idx;
        }
    }
    (best_idx, best_max)
}

fn build_sparse_target_probs(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    banned_tokens: &[u32],
) -> (Vec<(u32, f32)>, f32) {
    let n = logits.len();
    if n == 0 {
        return (Vec::new(), 0.0);
    }
    let (best_idx, max_val) = fast_max_logit(logits, banned_tokens);
    if !max_val.is_finite() {
        return (vec![(best_idx as u32, 1.0)], 1.0);
    }
    let temp = temperature.max(1e-6);
    let inv_t = 1.0f32 / temp;
    let t_cutoff = max_val - 14.0 * temp;
    let raw_cutoff = max_val - 12.0;
    let scan_cutoff = t_cutoff.min(raw_cutoff);

    let mut cands: Vec<(u32, f32)> = Vec::with_capacity(128);
    let mut t_sum = 0.0f64;
    let mut raw_sum = 0.0f64;
    let has_ban = !banned_tokens.is_empty();
    for (idx, &v) in logits.iter().enumerate() {
        if v < scan_cutoff || !v.is_finite() {
            continue;
        }
        let id = idx as u32;
        if has_ban && banned_tokens.contains(&id) {
            continue;
        }
        if v >= raw_cutoff {
            raw_sum += ((v - max_val) as f64).exp();
        }
        if v >= t_cutoff {
            let w = ((v - max_val) * inv_t).exp();
            if w > 0.0 && w.is_finite() {
                cands.push((id, w));
                t_sum += w as f64;
            }
        }
    }
    let raw_pmax = if raw_sum > 0.0 && raw_sum.is_finite() {
        (1.0 / raw_sum) as f32
    } else {
        1.0
    };
    if cands.is_empty() || t_sum <= 0.0 || !t_sum.is_finite() {
        return (vec![(best_idx as u32, 1.0)], raw_pmax);
    }
    let inv_sum = (1.0 / t_sum) as f32;
    for (_, w) in &mut cands {
        *w *= inv_sum;
    }
    if top_p > 0.0 && top_p < 1.0 && cands.len() > 1 {
        cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        let mut cum = 0.0f64;
        let mut keep = 0usize;
        for &(_, w) in &cands {
            cum += w as f64;
            keep += 1;
            if cum >= top_p as f64 {
                break;
            }
        }
        cands.truncate(keep.max(1));
        let kept_sum: f64 = cands.iter().map(|&(_, w)| w as f64).sum();
        if kept_sum > 0.0 {
            let inv_k = (1.0 / kept_sum) as f32;
            for (_, w) in &mut cands {
                *w *= inv_k;
            }
        }
    }
    (cands, raw_pmax)
}

fn sample_sparse_categorical(probs: &[(u32, f32)], u: f32) -> u32 {
    if probs.is_empty() {
        return 0;
    }
    let target = u.clamp(0.0, 0.999_999_94) as f64;
    let mut cum = 0.0f64;
    let mut last = probs[0].0;
    for &(tok, p) in probs {
        if p > 0.0 {
            last = tok;
            cum += p as f64;
            if target < cum {
                return tok;
            }
        }
    }
    last
}

impl MuseGlimmerModel {
    fn next_spec_rand_f32(&mut self, slot: usize) -> f32 {
        let s = &mut self.seqs[slot].spec_rng_state;
        let mut x = *s;
        if x == 0 {
            x = 0x9e37_79b9_7f4a_7c15;
        }
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        *s = x;
        let v = x.wrapping_mul(0x2545_f491_4f6c_dd1d);
        ((v >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
    }

    fn export_global_kv_range(
        &mut self,
        seq_slot: usize,
        start_pos: usize,
        count: usize,
    ) -> Result<Vec<u8>, ModelError> {
        let global_count = self.kv_ring_layout.global_count;
        let cell_bytes = self.global_cell_bytes;
        let plane_bytes = count * cell_bytes;
        let total_bytes = global_count * 2 * plane_bytes;
        if count == 0 || total_bytes == 0 {
            return Ok(Vec::new());
        }
        self.rt.bind_current_thread()?;
        let end_pos = start_pos + count;
        let near_base = self.seqs[seq_slot].global_near_base_pos;
        let mut out = vec![0u8; total_bytes];

        if start_pos < near_base {
            let far_end = end_pos.min(near_base);
            for fc in &self.seqs[seq_slot].far_chunks {
                let fc_start = fc.kv_base_pos as usize;
                let fc_end = fc_start + (fc.num_cells as usize);
                let ov0 = start_pos.max(fc_start);
                let ov1 = far_end.min(fc_end);
                if ov0 >= ov1 {
                    continue;
                }
                let copy_cells = ov1 - ov0;
                let copy_bytes = copy_cells * cell_bytes;
                let src_cell_off = (ov0 - fc_start) * cell_bytes;
                let dst_cell_off = (ov0 - start_pos) * cell_bytes;
                let fc_bytes = fc.buf.as_bytes();
                for g in 0..global_count {
                    let (k_off, v_off) = fc.layer_offsets(g);
                    let dst_k = (g * 2) * plane_bytes + dst_cell_off;
                    let dst_v = (g * 2 + 1) * plane_bytes + dst_cell_off;
                    out[dst_k..dst_k + copy_bytes].copy_from_slice(
                        &fc_bytes[k_off + src_cell_off..k_off + src_cell_off + copy_bytes],
                    );
                    out[dst_v..dst_v + copy_bytes].copy_from_slice(
                        &fc_bytes[v_off + src_cell_off..v_off + src_cell_off + copy_bytes],
                    );
                }
            }
        }

        let near_p0 = start_pos.max(near_base);
        if end_pos > near_p0 {
            let near_cells = end_pos - near_p0;
            let near_bytes = near_cells * cell_bytes;
            let src_off = ((near_p0 - near_base) * cell_bytes) as u64;
            let dst_cell_off = (near_p0 - start_pos) * cell_bytes;
            let st = self.rt.compute_stream;
            let mut stage = vec![0u8; near_bytes];
            for g in 0..global_count {
                let k_ptr = self.seqs[seq_slot].global_near_k[g] + src_off;
                let v_ptr = self.seqs[seq_slot].global_near_v[g] + src_off;
                self.rt.copy_dtoh_slice_async(&mut stage, k_ptr, st)?;
                self.rt.blocking_sync_compute()?;
                let dst_k = (g * 2) * plane_bytes + dst_cell_off;
                out[dst_k..dst_k + near_bytes].copy_from_slice(&stage);

                self.rt.copy_dtoh_slice_async(&mut stage, v_ptr, st)?;
                self.rt.blocking_sync_compute()?;
                let dst_v = (g * 2 + 1) * plane_bytes + dst_cell_off;
                out[dst_v..dst_v + near_bytes].copy_from_slice(&stage);
            }
        }

        Ok(out)
    }

    fn append_global_kv_range(
        &mut self,
        seq_slot: usize,
        payload: &[u8],
        count: usize,
    ) -> Result<(), ModelError> {
        if count == 0 {
            return Ok(());
        }
        let global_count = self.kv_ring_layout.global_count;
        let cell_bytes = self.global_cell_bytes;
        let plane_bytes = count * cell_bytes;
        let expected = global_count * 2 * plane_bytes;
        if payload.len() != expected {
            return Err(ModelError::ShapeMismatch(format!(
                "parked global KV range expected {expected}B, got {}B",
                payload.len()
            )));
        }
        self.ensure_near_kv_room(seq_slot, count)?;
        let pos0 = self.seqs[seq_slot].seq_len;
        let near_base = self.seqs[seq_slot].global_near_base_pos;
        let dst_off = ((pos0 - near_base) * cell_bytes) as u64;
        let st = self.rt.compute_stream;
        for g in 0..global_count {
            let k_src = &payload[(g * 2) * plane_bytes..(g * 2 + 1) * plane_bytes];
            let v_src = &payload[(g * 2 + 1) * plane_bytes..(g * 2 + 2) * plane_bytes];
            let k_dst = self.seqs[seq_slot].global_near_k[g] + dst_off;
            let v_dst = self.seqs[seq_slot].global_near_v[g] + dst_off;
            self.rt.copy_htod_slice_async(k_dst, k_src, st)?;
            self.rt.copy_htod_slice_async(v_dst, v_src, st)?;
        }
        self.rt.blocking_sync_compute()?;
        self.seqs[seq_slot].seq_len += count;
        Ok(())
    }

    fn truncate_global_kv_for_restore(&mut self, seq_slot: usize, keep_tokens: usize) {
        self.clear_spec_state(seq_slot);
        if keep_tokens == 0 {
            let _ = self.reset_seq(seq_slot);
            return;
        }
        let s = &mut self.seqs[seq_slot];
        s.far_chunks
            .retain(|fc| (fc.kv_base_pos as usize) < keep_tokens);
        for fc in &mut s.far_chunks {
            let base = fc.kv_base_pos as usize;
            let end = base + (fc.num_cells as usize);
            if end > keep_tokens {
                fc.num_cells = (keep_tokens - base) as u32;
            }
        }
        s.global_near_base_pos = s.global_near_base_pos.min(keep_tokens);
        s.seq_len = keep_tokens;
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_chain_proposal(
        &mut self,
        seq_slot: usize,
        anchor: u32,
        drafts: &[u32],
        proposal_probs: Option<&[f32]>,
        temperature: f32,
        top_p: f32,
        banned_tokens: &[u32],
    ) -> Result<VerifyOutcome, ModelError> {
        if 1 + drafts.len() > GLIMMER_MAX_VERIFY_ROWS {
            return Err(ModelError::InvalidConfig(format!(
                "draft chain length {} + 1 exceeds {}",
                drafts.len(),
                GLIMMER_MAX_VERIFY_ROWS
            )));
        }
        self.clear_spec_state(seq_slot);
        let mut vtoks = Vec::with_capacity(1 + drafts.len());
        vtoks.push(anchor);
        vtoks.extend_from_slice(drafts);

        if temperature <= 0.0 && banned_tokens.len() <= 16 {
            let banned_per_slot = if seq_slot == 0 {
                [banned_tokens, &[][..]]
            } else {
                [&[][..], banned_tokens]
            };
            let outs = self.forward_decode_segments_per_slot(
                &[(seq_slot, vtoks.as_slice())],
                banned_per_slot,
                false,
                false,
            )?;
            let res = greedy_accept_chain(drafts, &outs[0].greedy_tokens, &outs[0].greedy_pmax)?;
            let kept = 1 + res.accepted_tokens.len();
            self.commit_verified_segment(seq_slot, 0, kept)?;
            return Ok(VerifyOutcome {
                accepted_tokens: res.accepted_tokens,
                bonus_token: res.bonus_token,
                p_max_values: res.p_max_values,
                expert_hits: 0,
                expert_misses: 0,
            });
        }

        let vs = self.cfg.vocab_size;
        let _ = self.forward_decode_single_pinned_logits(seq_slot, vtoks.as_slice())?;

        if temperature <= 0.0 {
            let all_logits = &self.scratch.host_logits.as_f32_slice()[..vtoks.len() * vs];
            let mut picks = Vec::with_capacity(vtoks.len());
            let mut pmaxs = Vec::with_capacity(vtoks.len());
            for r in 0..vtoks.len() {
                let row = &all_logits[r * vs..(r + 1) * vs];
                let (pick, pm) = compute_argmax_and_pmax(row, banned_tokens);
                picks.push(pick);
                pmaxs.push(pm);
            }
            let res = greedy_accept_chain(drafts, &picks, &pmaxs)?;
            let kept = 1 + res.accepted_tokens.len();
            self.commit_verified_segment(seq_slot, 0, kept)?;
            return Ok(VerifyOutcome {
                accepted_tokens: res.accepted_tokens,
                bonus_token: res.bonus_token,
                p_max_values: res.p_max_values,
                expert_hits: 0,
                expert_misses: 0,
            });
        }

        let mut accepted_tokens = Vec::with_capacity(drafts.len());
        let mut p_max_values = Vec::with_capacity(drafts.len() + 1);
        let mut bonus_token = 0u32;
        let mut all_accepted = true;

        for (i, &d_tok) in drafts.iter().enumerate() {
            let (mut p_dist, pm) = {
                let all_logits = &self.scratch.host_logits.as_f32_slice()[..vtoks.len() * vs];
                let row = &all_logits[i * vs..(i + 1) * vs];
                build_sparse_target_probs(row, temperature, top_p, banned_tokens)
            };
            p_max_values.push(pm);
            if let Some(q_d) = proposal_probs.and_then(|ps| ps.get(i)).copied() {
                let q_d = q_d.clamp(1e-6, 1.0);
                let p_d = p_dist
                    .iter()
                    .find(|&&(id, _)| id == d_tok)
                    .map_or(0.0, |&(_, p)| p);
                let accept_prob = (p_d / q_d).min(1.0);
                let r = self.next_spec_rand_f32(seq_slot);
                if r < accept_prob && p_d > 0.0 {
                    accepted_tokens.push(d_tok);
                } else {
                    let u = self.next_spec_rand_f32(seq_slot);
                    let orig_fallback = sample_sparse_categorical(&p_dist, u);
                    let mut r_sum = 0.0f64;
                    for (id, p) in &mut p_dist {
                        if *id == d_tok {
                            *p = (*p - q_d).max(0.0);
                        }
                        r_sum += *p as f64;
                    }
                    if r_sum > 1e-8 {
                        let inv = (1.0 / r_sum) as f32;
                        for (_, p) in &mut p_dist {
                            *p *= inv;
                        }
                        bonus_token = sample_sparse_categorical(&p_dist, u);
                    } else {
                        bonus_token = orig_fallback;
                    }
                    all_accepted = false;
                    break;
                }
            } else {
                let u = self.next_spec_rand_f32(seq_slot);
                let pick = sample_sparse_categorical(&p_dist, u);
                if pick == d_tok {
                    accepted_tokens.push(d_tok);
                } else {
                    bonus_token = pick;
                    all_accepted = false;
                    break;
                }
            }
        }

        if all_accepted {
            let (p_dist, pm) = {
                let all_logits = &self.scratch.host_logits.as_f32_slice()[..vtoks.len() * vs];
                let last_row = &all_logits[drafts.len() * vs..(drafts.len() + 1) * vs];
                build_sparse_target_probs(last_row, temperature, top_p, banned_tokens)
            };
            p_max_values.push(pm);
            let u = self.next_spec_rand_f32(seq_slot);
            bonus_token = sample_sparse_categorical(&p_dist, u);
        }

        let kept = 1 + accepted_tokens.len();
        self.commit_verified_segment(seq_slot, 0, kept)?;
        Ok(VerifyOutcome {
            accepted_tokens,
            bonus_token,
            p_max_values,
            expert_hits: 0,
            expert_misses: 0,
        })
    }
}

impl Model for MuseGlimmerModel {
    fn config(&self) -> &ModelConfig {
        &self.model_cfg
    }

    fn estimated_cold_weights_bytes(&self) -> u64 {
        0
    }

    fn estimated_kv_bytes_per_token(&self) -> usize {
        self.kv_ring_layout.global_count * 2 * self.global_cell_bytes
            + self.seqs[0].swa_k.len() * 2 * self.swa_cell_bytes
            + self.seqs[0].df_k.len() * 2 * self.df_cell_bytes
    }
}

impl MuseGlimmerModel {
    fn desired_kv_slabs(&self) -> usize {
        let slab_bytes = self.kv_arena.slab_bytes().max(1);
        let num_global_planes = GLIMMER_MAX_BATCH * self.kv_ring_layout.global_count * 2;
        let full_kv_bytes = kv_bytes_for_near_cells(
            self.kv_ring_layout.rings_end_off,
            num_global_planes,
            self.global_cell_bytes,
            self.configured_near_kv_cells,
        );
        let full_kv_slabs = full_kv_bytes.div_ceil(slab_bytes).max(self.min_kv_slabs);
        full_kv_slabs
            .max(self.initial_kv_slabs)
            .min(self.kv_arena.slab_count())
    }
}

impl VramShrinkable for MuseGlimmerModel {
    fn shrink_vram_bytes(&mut self, target_bytes: usize) -> Result<usize, ModelError> {
        if target_bytes == 0 || self.demoted {
            return Ok(0);
        }
        self.rt.bind_current_thread()?;
        self.rt.blocking_sync_compute()?;
        let cur_mapped = self.kv_arena.mapped_slabs();
        if cur_mapped <= self.min_kv_slabs {
            return Ok(0);
        }
        let slab_bytes = self.kv_arena.slab_bytes();
        let want_unmap = target_bytes
            .div_ceil(slab_bytes)
            .min(cur_mapped - self.min_kv_slabs);
        if want_unmap == 0 {
            return Ok(0);
        }
        let target_mapped = cur_mapped - want_unmap;
        let num_global_planes = GLIMMER_MAX_BATCH * self.kv_ring_layout.global_count * 2;
        let new_near_cap = near_cells_for_mapped_bytes(
            target_mapped * slab_bytes,
            self.kv_ring_layout.rings_end_off,
            num_global_planes,
            self.global_cell_bytes,
            self.configured_near_kv_cells,
        );

        for slot in 0..GLIMMER_MAX_BATCH {
            self.clear_spec_state(slot);
            let cur_committed_near = self.seqs[slot]
                .seq_len
                .saturating_sub(self.seqs[slot].global_near_base_pos);
            if cur_committed_near > new_near_cap {
                let need_spill = cur_committed_near - new_near_cap;
                self.spill_near_kv_cells(slot, need_spill, cur_committed_near)?;
            }
        }

        if new_near_cap != self.near_kv_cells {
            self.repack_global_near_planes(new_near_cap)?;
        }
        self.rt.blocking_sync_compute()?;

        let mut unmapped_slabs = 0usize;
        for idx in (target_mapped..self.kv_arena.slab_count()).rev() {
            if self.kv_arena.is_slab_mapped(idx) {
                self.kv_arena.unmap_slab(idx)?;
                unmapped_slabs += 1;
            }
        }

        if unmapped_slabs > 0 {
            self.decode_graphs.clear();
            self.seen_decode_keys.clear();
            self.profile.kv_vram_bytes = self.kv_arena.mapped_bytes();
        }
        Ok(unmapped_slabs * slab_bytes)
    }

    fn regrow_vram_bytes(&mut self, target_bytes: usize) -> Result<usize, ModelError> {
        if target_bytes == 0 || self.demoted {
            return Ok(0);
        }
        let desired_slabs = self.desired_kv_slabs();
        if self.kv_arena.mapped_slabs() >= desired_slabs {
            return Ok(0);
        }
        self.rt.bind_current_thread()?;
        let slab_bytes = self.kv_arena.slab_bytes();
        let mut added = 0usize;
        for idx in 0..desired_slabs {
            if added >= target_bytes || self.kv_arena.mapped_slabs() >= desired_slabs {
                break;
            }
            if !self.kv_arena.is_slab_mapped(idx) {
                match self.kv_arena.map_slab(idx) {
                    Ok(addr) => {
                        self.rt
                            .memset_async(addr, 0, slab_bytes, self.rt.compute_stream)?;
                        added += slab_bytes;
                    }
                    Err(CudaError::OutOfArena) => break,
                    Err(e) => return Err(ModelError::Cuda(e)),
                }
            }
        }
        if added > 0 {
            let num_global_planes = GLIMMER_MAX_BATCH * self.kv_ring_layout.global_count * 2;
            let new_near_cap = near_cells_for_mapped_bytes(
                self.kv_arena.mapped_bytes(),
                self.kv_ring_layout.rings_end_off,
                num_global_planes,
                self.global_cell_bytes,
                self.configured_near_kv_cells,
            );
            if new_near_cap != self.near_kv_cells {
                self.repack_global_near_planes(new_near_cap)?;
            } else {
                self.rt.blocking_sync_compute()?;
            }
            self.profile.kv_vram_bytes = self.kv_arena.mapped_bytes();
        }
        Ok(added)
    }

    fn vram_min_resident_bytes(&self) -> usize {
        self.dense_slab_bytes
            + self.norms_slab_bytes
            + GLIMMER_ABL4_SLOT_BYTES
            + self.scratch.slab_bytes
            + self.min_kv_slabs * self.kv_arena.slab_bytes()
    }

    fn vram_elastic_bytes(&self) -> usize {
        self.kv_arena
            .mapped_bytes()
            .saturating_sub(self.min_kv_slabs * self.kv_arena.slab_bytes())
    }

    fn has_unmapped_elastic_vram(&self) -> bool {
        if self.demoted {
            return false;
        }
        let desired_slabs = self.desired_kv_slabs();
        if self.kv_arena.mapped_slabs() >= desired_slabs {
            return false;
        }
        let snap = self.vram_broker.snapshot();
        self.vram_broker
            .max_slabs()
            .saturating_sub(snap.total_leased_slabs() + snap.transient_slabs)
            > 0
    }
}

impl WarmRamStandby for MuseGlimmerModel {
    fn is_demoted(&self) -> bool {
        self.demoted
    }

    fn warm_ram_demote_extra_bytes(&self) -> usize {
        if self.demoted {
            return 0;
        }
        let dense_needed = self.dense_buf.len().saturating_add(self.norms_buf.len());
        let adapter_needed = self
            .abl4_host_shadow
            .len()
            .clamp(16, GLIMMER_ABL4_SLOT_BYTES)
            .min(self.abl4_buf.len());
        dense_needed
            .saturating_sub(self.dense_warm_bundle.shadow_bytes())
            .saturating_add(adapter_needed.saturating_sub(self.adapter_warm_bundle.shadow_bytes()))
    }

    fn demote_to_warm_ram(&mut self) -> Result<usize, ModelError> {
        if self.demoted {
            return Ok(0);
        }
        self.rt.bind_current_thread()?;
        self.rt.blocking_sync_compute()?;
        self.rt.blocking_sync_copy()?;

        for slot in 0..GLIMMER_MAX_BATCH {
            self.reset_seq(slot)?;
        }
        self.decode_graphs.clear();
        self.seen_decode_keys.clear();
        self.dflash_graphs.clear();

        let dense_slices = [
            WarmGpuSlice::new(self.dense_buf.dev_ptr(), self.dense_buf.len()),
            WarmGpuSlice::new(self.norms_buf.dev_ptr(), self.norms_buf.len()),
        ];
        self.dense_warm_bundle
            .demote_gpu_slices_to_warm_ram(&dense_slices, self.rt.copy_stream)?;

        let abl_pay_len = self
            .abl4_host_shadow
            .len()
            .clamp(16, GLIMMER_ABL4_SLOT_BYTES)
            .min(self.abl4_buf.len());
        let adapter_slices = [WarmGpuSlice::new(self.abl4_buf.dev_ptr(), abl_pay_len)];
        self.adapter_warm_bundle
            .demote_gpu_slices_to_warm_ram(&adapter_slices, self.rt.copy_stream)?;

        let freed_bytes = self.dense_buf.len()
            + self.norms_buf.len()
            + self.abl4_buf.len()
            + self.scratch.slab_buf.len()
            + self.kv_arena.mapped_bytes();

        self.kv_arena.unmap_all()?;
        if self.owns_private_vram_broker {
            let _ = self.vram_broker.release_all_free_slabs();
        }
        self.dense_buf = GpuBuffer::empty(&self.rt);
        self.norms_buf = GpuBuffer::empty(&self.rt);
        self.abl4_buf = GpuBuffer::empty(&self.rt);
        self.scratch.release_device(&self.rt);
        self.demoted = true;
        self.profile.kv_vram_bytes = 0;
        Ok(freed_bytes)
    }

    fn promote_from_warm_ram(&mut self) -> Result<usize, ModelError> {
        if !self.demoted {
            return Ok(0);
        }
        self.rt.bind_current_thread()?;

        let promote_res = (|| -> Result<usize, ModelError> {
            let new_dense =
                GpuBuffer::alloc_zeroed(&self.rt, self.dense_slab_bytes, self.rt.copy_stream)?;
            let new_norms =
                GpuBuffer::alloc_zeroed(&self.rt, self.norms_slab_bytes, self.rt.copy_stream)?;
            let new_abl4 =
                GpuBuffer::alloc_zeroed(&self.rt, GLIMMER_ABL4_SLOT_BYTES, self.rt.copy_stream)?;
            self.rt.blocking_sync_copy()?;
            self.scratch.realloc_device(&self.rt)?;

            let target_slabs = self
                .initial_kv_slabs
                .max(self.min_kv_slabs)
                .min(self.kv_arena.slab_count());
            let mut mapped_cnt = 0usize;
            for sidx in 0..target_slabs {
                match self.kv_arena.map_slab(sidx) {
                    Ok(_) => mapped_cnt += 1,
                    Err(CudaError::OutOfArena) if mapped_cnt >= self.min_kv_slabs => break,
                    Err(e) => return Err(ModelError::Cuda(e)),
                }
            }
            let kv_mapped_bytes = self.kv_arena.mapped_bytes();
            self.rt.memset_async(
                self.kv_arena.base_ptr(),
                0,
                kv_mapped_bytes,
                self.rt.compute_stream,
            )?;

            let new_dense_ptr = new_dense.dev_ptr();
            let new_norms_ptr = new_norms.dev_ptr();
            let new_abl4_ptr = new_abl4.dev_ptr();
            self.dense_buf = new_dense;
            self.norms_buf = new_norms;
            self.abl4_buf = new_abl4;
            self.rebase_dense_ptrs(new_dense_ptr);
            self.rebase_norms_ptrs(new_norms_ptr);

            let dense_slices = [
                WarmGpuSlice::new(new_dense_ptr, self.dense_slab_bytes),
                WarmGpuSlice::new(new_norms_ptr, self.norms_slab_bytes),
            ];
            if self
                .dense_warm_bundle
                .try_promote_warm_ram_to_gpu(&dense_slices, self.rt.copy_stream)?
                .is_none()
            {
                upload_dense_slab_from_basalt(
                    &self.rt,
                    &self.basalt,
                    &self.dense_planner,
                    new_dense_ptr,
                )?;
                self.norms_buf.copy_from_slice_async(
                    0,
                    &self.norms_host_shadow,
                    self.rt.compute_stream,
                )?;
            }

            let abl_pay_len = self
                .abl4_host_shadow
                .len()
                .clamp(16, GLIMMER_ABL4_SLOT_BYTES)
                .min(self.abl4_buf.len());
            let adapter_slices = [WarmGpuSlice::new(new_abl4_ptr, abl_pay_len)];
            if self
                .adapter_warm_bundle
                .try_promote_warm_ram_to_gpu(&adapter_slices, self.rt.copy_stream)?
                .is_none()
                && !self.abl4_host_shadow.is_empty()
            {
                self.abl4_buf.copy_from_slice_async(
                    0,
                    &self.abl4_host_shadow,
                    self.rt.compute_stream,
                )?;
            }
            let global_count = self.kv_ring_layout.global_count;
            let num_global_planes = GLIMMER_MAX_BATCH * global_count * 2;
            self.near_kv_cells = near_cells_for_mapped_bytes(
                kv_mapped_bytes,
                self.kv_ring_layout.rings_end_off,
                num_global_planes,
                self.global_cell_bytes,
                self.configured_near_kv_cells,
            );
            let va_base = self.kv_arena.base_ptr();
            let rings_end = self.kv_ring_layout.rings_end_off;
            let near_stride = align_up(
                (self.near_kv_cells * self.global_cell_bytes).max(TENSOR_ALIGN),
                TENSOR_ALIGN,
            );
            for slot in 0..GLIMMER_MAX_BATCH {
                for g in 0..global_count {
                    let p_k = slot * (global_count * 2) + g * 2;
                    let p_v = p_k + 1;
                    self.seqs[slot].global_near_k[g] =
                        va_base + (rings_end + p_k * near_stride) as u64;
                    self.seqs[slot].global_near_v[g] =
                        va_base + (rings_end + p_v * near_stride) as u64;
                }
            }
            self.sync_device_kv_ptrs()?;
            self.gl_kernels.tree.clear_tma_cache();
            self.prewarm_tma_descriptors()?;
            self.rt.blocking_sync_copy()?;
            self.rt.blocking_sync_compute()?;
            Ok(kv_mapped_bytes)
        })();
        let kv_mapped_bytes = match promote_res {
            Ok(v) => v,
            Err(e) => {
                let _ = self.rt.blocking_sync_copy();
                let _ = self.rt.blocking_sync_compute();
                let _ = self.kv_arena.unmap_all();
                self.scratch.release_device(&self.rt);
                self.dense_buf = GpuBuffer::empty(&self.rt);
                self.norms_buf = GpuBuffer::empty(&self.rt);
                self.abl4_buf = GpuBuffer::empty(&self.rt);
                return Err(e);
            }
        };

        self.demoted = false;
        self.profile.kv_vram_bytes = kv_mapped_bytes;
        let restored = self.dense_buf.len()
            + self.norms_buf.len()
            + self.abl4_buf.len()
            + self.scratch.slab_buf.len()
            + kv_mapped_bytes;
        Ok(restored)
    }
}

impl PrefixParkable for MuseGlimmerModel {
    fn park_schema_hash(&self) -> [u8; 32] {
        self.topology.v3_schema_hash()
    }

    fn park_page_tokens(&self) -> usize {
        self.park_page_tokens
    }

    fn export_kv_page(&mut self, seq_slot: usize, page_idx: usize) -> Result<Vec<u8>, ModelError> {
        self.ensure_not_demoted()?;
        if seq_slot >= GLIMMER_MAX_BATCH {
            return Err(ModelError::InvalidConfig(format!(
                "invalid sequence slot {seq_slot}"
            )));
        }
        self.clear_spec_state(seq_slot);
        let page_tokens = self.park_page_tokens;
        let start_pos = page_idx
            .checked_mul(page_tokens)
            .ok_or_else(|| ModelError::InvalidConfig("page_idx overflow".into()))?;
        let end_pos = start_pos
            .checked_add(page_tokens)
            .ok_or_else(|| ModelError::InvalidConfig("page end overflow".into()))?;
        if end_pos > self.seqs[seq_slot].seq_len {
            return Err(ModelError::InvalidConfig(format!(
                "export_kv_page({page_idx}) end {end_pos} > seq_len {}",
                self.seqs[seq_slot].seq_len
            )));
        }
        let payload = self.export_global_kv_range(seq_slot, start_pos, page_tokens)?;
        let mut blob = Vec::with_capacity(GLIMMER_PARK_PAGE_HDR_BYTES + payload.len());
        blob.extend_from_slice(&GLIMMER_PARK_PAGE_MAGIC);
        blob.extend_from_slice(&self.park_schema_hash());
        blob.extend_from_slice(&(page_idx as u64).to_le_bytes());
        blob.extend_from_slice(&(page_tokens as u32).to_le_bytes());
        blob.extend_from_slice(&(self.kv_ring_layout.global_count as u32).to_le_bytes());
        blob.extend_from_slice(&payload);
        Ok(blob)
    }

    fn export_running_state(
        &mut self,
        seq_slot: usize,
    ) -> Result<ParkedRunningStateBlob, ModelError> {
        self.ensure_not_demoted()?;
        if seq_slot >= GLIMMER_MAX_BATCH {
            return Err(ModelError::InvalidConfig(format!(
                "invalid sequence slot {seq_slot}"
            )));
        }
        self.rt.bind_current_thread()?;
        self.clear_spec_state(seq_slot);
        let seq_len = self.seqs[seq_slot].seq_len;
        let page_tokens = self.park_page_tokens;
        let full_pages = seq_len / page_tokens;
        let tail_start = full_pages * page_tokens;
        let tail_tokens = seq_len - tail_start;
        let tail_kv = if tail_tokens > 0 {
            self.export_global_kv_range(seq_slot, tail_start, tail_tokens)?
        } else {
            Vec::new()
        };

        let swa_plane_bytes = (self.swa_ring_cells as usize) * self.swa_cell_bytes;
        let swa_layers = self.seqs[seq_slot].swa_k.len();
        let mut swa_bytes = vec![0u8; swa_layers * 2 * swa_plane_bytes];
        let st = self.rt.compute_stream;
        if swa_plane_bytes > 0 {
            for i in 0..swa_layers {
                let k_off = (i * 2) * swa_plane_bytes;
                let v_off = k_off + swa_plane_bytes;
                let k_ptr = self.seqs[seq_slot].swa_k[i];
                let v_ptr = self.seqs[seq_slot].swa_v[i];
                self.rt.copy_dtoh_slice_async(
                    &mut swa_bytes[k_off..k_off + swa_plane_bytes],
                    k_ptr,
                    st,
                )?;
                self.rt.copy_dtoh_slice_async(
                    &mut swa_bytes[v_off..v_off + swa_plane_bytes],
                    v_ptr,
                    st,
                )?;
            }
        }

        let df_plane_bytes = (self.df_ring_cap as usize) * self.df_cell_bytes;
        let df_layers = self.seqs[seq_slot].df_k.len();
        let mut df_bytes = vec![0u8; df_layers * 2 * df_plane_bytes];
        if df_plane_bytes > 0 {
            for i in 0..df_layers {
                let k_off = (i * 2) * df_plane_bytes;
                let v_off = k_off + df_plane_bytes;
                let k_ptr = self.seqs[seq_slot].df_k[i];
                let v_ptr = self.seqs[seq_slot].df_v[i];
                self.rt.copy_dtoh_slice_async(
                    &mut df_bytes[k_off..k_off + df_plane_bytes],
                    k_ptr,
                    st,
                )?;
                self.rt.copy_dtoh_slice_async(
                    &mut df_bytes[v_off..v_off + df_plane_bytes],
                    v_ptr,
                    st,
                )?;
            }
        }
        self.rt.blocking_sync_compute()?;

        let s = &self.seqs[seq_slot];
        let hist_len = s.token_history.len();
        let mut out = Vec::with_capacity(
            GLIMMER_PARK_STATE_HDR_BYTES
                + hist_len * 4
                + 24
                + tail_kv.len()
                + swa_bytes.len()
                + df_bytes.len(),
        );
        out.extend_from_slice(&GLIMMER_PARK_STATE_MAGIC);
        out.extend_from_slice(&self.park_schema_hash());
        out.extend_from_slice(&(seq_len as u64).to_le_bytes());
        out.extend_from_slice(&(s.swa_max_written as u64).to_le_bytes());
        out.extend_from_slice(&(s.df_min_pos as u64).to_le_bytes());
        out.extend_from_slice(&(s.df_end_pos as u64).to_le_bytes());
        out.extend_from_slice(&(s.df_max_written as u64).to_le_bytes());
        out.extend_from_slice(&(tail_tokens as u32).to_le_bytes());
        out.extend_from_slice(&(hist_len as u32).to_le_bytes());
        for &tok in &s.token_history {
            out.extend_from_slice(&tok.to_le_bytes());
        }
        out.extend_from_slice(&(tail_kv.len() as u64).to_le_bytes());
        out.extend_from_slice(&tail_kv);
        out.extend_from_slice(&(swa_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&swa_bytes);
        out.extend_from_slice(&(df_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&df_bytes);

        Ok(ParkedRunningStateBlob {
            token_count: seq_len,
            running_state_bytes: out,
        })
    }

    fn restore_kv_pages_and_state(
        &mut self,
        seq_slot: usize,
        keep_pages: usize,
        pages: &[&[u8]],
        state: &ParkedRunningStateBlob,
    ) -> Result<usize, ModelError> {
        self.ensure_not_demoted()?;
        if seq_slot >= GLIMMER_MAX_BATCH {
            return Err(ModelError::InvalidConfig(format!(
                "invalid sequence slot {seq_slot}"
            )));
        }
        let raw = state.running_state_bytes.as_slice();
        if raw.len() < GLIMMER_PARK_STATE_HDR_BYTES || raw[0..8] != GLIMMER_PARK_STATE_MAGIC {
            return Err(ModelError::InvalidConfig(
                "invalid parked running state magic".into(),
            ));
        }
        let expected_hash = self.park_schema_hash();
        if raw[8..40] != expected_hash {
            return Err(ModelError::InvalidConfig(
                "parked running state v3_schema_hash mismatch".into(),
            ));
        }
        let mut off = 40usize;
        let stored_seq_len = read_u64_le(raw, &mut off)? as usize;
        let swa_max_written = read_u64_le(raw, &mut off)? as usize;
        let df_min_pos = read_u64_le(raw, &mut off)? as usize;
        let df_end_pos = read_u64_le(raw, &mut off)? as usize;
        let df_max_written = read_u64_le(raw, &mut off)? as usize;
        let tail_tokens = read_u32_le(raw, &mut off)? as usize;
        let hist_len = read_u32_le(raw, &mut off)? as usize;

        if stored_seq_len != state.token_count {
            return Err(ModelError::InvalidConfig(format!(
                "parked running state token_count {} != header {stored_seq_len}",
                state.token_count
            )));
        }
        let page_tokens = self.park_page_tokens;
        let expected_total = (keep_pages + pages.len())
            .checked_mul(page_tokens)
            .and_then(|v| v.checked_add(tail_tokens))
            .ok_or_else(|| ModelError::InvalidConfig("restored seq_len overflow".into()))?;
        if expected_total != stored_seq_len {
            return Err(ModelError::InvalidConfig(format!(
                "restore page count mismatch: ({keep_pages} + {}) * {page_tokens} + {tail_tokens} != {stored_seq_len}",
                pages.len()
            )));
        }
        let keep_tokens = keep_pages * page_tokens;
        if keep_tokens > self.seqs[seq_slot].seq_len {
            return Err(ModelError::InvalidConfig(format!(
                "keep_pages {keep_pages} ({keep_tokens} tokens) > current seq_len {}",
                self.seqs[seq_slot].seq_len
            )));
        }

        let mut token_history = Vec::with_capacity(hist_len);
        for _ in 0..hist_len {
            token_history.push(read_u32_le(raw, &mut off)?);
        }
        let tail_kv = read_len_prefixed_slice(raw, &mut off)?;
        let swa_bytes = read_len_prefixed_slice(raw, &mut off)?;
        let df_bytes = read_len_prefixed_slice(raw, &mut off)?;

        let swa_plane_bytes = (self.swa_ring_cells as usize) * self.swa_cell_bytes;
        let swa_layers = self.seqs[seq_slot].swa_k.len();
        if swa_bytes.len() != swa_layers * 2 * swa_plane_bytes {
            return Err(ModelError::ShapeMismatch(
                "parked swa_ring byte length mismatch".into(),
            ));
        }
        let df_plane_bytes = (self.df_ring_cap as usize) * self.df_cell_bytes;
        let df_layers = self.seqs[seq_slot].df_k.len();
        if df_bytes.len() != df_layers * 2 * df_plane_bytes {
            return Err(ModelError::ShapeMismatch(
                "parked dflash_ring byte length mismatch".into(),
            ));
        }

        let global_count = self.kv_ring_layout.global_count;
        for (i, &page_blob) in pages.iter().enumerate() {
            if page_blob.len() < GLIMMER_PARK_PAGE_HDR_BYTES
                || page_blob[0..8] != GLIMMER_PARK_PAGE_MAGIC
            {
                return Err(ModelError::InvalidConfig(
                    "invalid parked KV page magic".into(),
                ));
            }
            if page_blob[8..40] != expected_hash {
                return Err(ModelError::InvalidConfig(
                    "parked KV page v3_schema_hash mismatch".into(),
                ));
            }
            let mut poff = 40usize;
            let p_idx = read_u64_le(page_blob, &mut poff)? as usize;
            let p_toks = read_u32_le(page_blob, &mut poff)? as usize;
            let p_gcnt = read_u32_le(page_blob, &mut poff)? as usize;
            if p_idx != keep_pages + i || p_toks != page_tokens || p_gcnt != global_count {
                return Err(ModelError::InvalidConfig(format!(
                    "parked KV page metadata mismatch at page {i} (got idx={p_idx}, toks={p_toks}, global={p_gcnt})"
                )));
            }
        }

        self.rt.bind_current_thread()?;
        self.truncate_global_kv_for_restore(seq_slot, keep_tokens);
        let restore_io: Result<(), ModelError> = (|| {
            for &page_blob in pages {
                let payload = &page_blob[GLIMMER_PARK_PAGE_HDR_BYTES..];
                self.append_global_kv_range(seq_slot, payload, page_tokens)?;
            }
            if tail_tokens > 0 {
                self.append_global_kv_range(seq_slot, tail_kv, tail_tokens)?;
            }

            let st = self.rt.compute_stream;
            if swa_plane_bytes > 0 {
                for i in 0..swa_layers {
                    let k_off = (i * 2) * swa_plane_bytes;
                    let v_off = k_off + swa_plane_bytes;
                    let k_ptr = self.seqs[seq_slot].swa_k[i];
                    let v_ptr = self.seqs[seq_slot].swa_v[i];
                    self.rt.copy_htod_slice_async(
                        k_ptr,
                        &swa_bytes[k_off..k_off + swa_plane_bytes],
                        st,
                    )?;
                    self.rt.copy_htod_slice_async(
                        v_ptr,
                        &swa_bytes[v_off..v_off + swa_plane_bytes],
                        st,
                    )?;
                }
            }
            if df_plane_bytes > 0 {
                for i in 0..df_layers {
                    let k_off = (i * 2) * df_plane_bytes;
                    let v_off = k_off + df_plane_bytes;
                    let k_ptr = self.seqs[seq_slot].df_k[i];
                    let v_ptr = self.seqs[seq_slot].df_v[i];
                    self.rt.copy_htod_slice_async(
                        k_ptr,
                        &df_bytes[k_off..k_off + df_plane_bytes],
                        st,
                    )?;
                    self.rt.copy_htod_slice_async(
                        v_ptr,
                        &df_bytes[v_off..v_off + df_plane_bytes],
                        st,
                    )?;
                }
            }
            self.rt.blocking_sync_compute()?;
            Ok(())
        })();
        if let Err(e) = restore_io {
            let _ = self.reset_seq(seq_slot);
            return Err(e);
        }

        let s = &mut self.seqs[seq_slot];
        s.seq_len = stored_seq_len;
        s.swa_max_written = swa_max_written.max(stored_seq_len);
        s.df_min_pos = df_min_pos;
        s.df_end_pos = df_end_pos;
        s.df_max_written = df_max_written.max(df_end_pos);
        s.token_history = token_history;
        s.last_linear_row_off = 0;
        s.last_linear_tokens.clear();
        s.last_draft_anchor = None;
        s.last_draft_chain.clear();
        Ok(stored_seq_len)
    }
}

impl VisionBackend for MuseGlimmerModel {
    fn placeholder_token_id(&self) -> u32 {
        self.cfg.patch_token_id
    }

    fn plan_media(&self, input: &MediaInput) -> Result<PlannedMedia, ModelError> {
        let vcfg = self.cfg.vision.as_ref().ok_or_else(|| {
            ModelError::UnsupportedArch("MuseGlimmer pack has no vision tower".into())
        })?;
        match input {
            MediaInput::Image { bytes, .. } => {
                let content_hash = VisionEmbeddingCache::hash_bytes(bytes);
                let dec = decode_image_bytes(bytes)?;
                let (rows_cells, cols_cells) =
                    plan_glimmer_image(dec.width, dec.height, vcfg.max_image_tokens);
                let token_count = rows_cells * cols_cells;
                Ok(PlannedMedia {
                    token_count,
                    grid_thw: [1, rows_cells * 2, cols_cells * 2],
                    content_hash,
                    expanded_placeholder_tokens: vec![self.cfg.patch_token_id; token_count],
                })
            }
            MediaInput::VideoFrames { .. } => Err(ModelError::UnsupportedArch(
                "MuseGlimmer vision does not support VideoFrames".into(),
            )),
        }
    }

    fn encode_media(&mut self, input: &MediaInput) -> Result<Arc<EncodedMedia>, ModelError> {
        match input {
            MediaInput::Image { bytes, .. } => self.encode_vision_image(bytes),
            MediaInput::VideoFrames { .. } => Err(ModelError::UnsupportedArch(
                "MuseGlimmer vision does not support VideoFrames".into(),
            )),
        }
    }
}

impl SpeculativeBackend for MuseGlimmerModel {
    fn max_draft_depth(&self) -> usize {
        if self.has_dflash() { 15 } else { 0 }
    }

    fn owns_kv_cache(&self) -> bool {
        true
    }

    fn draft_proposal(
        &mut self,
        seq_slot: usize,
        last_token: u32,
        depth: usize,
    ) -> Result<DraftProposal, ModelError> {
        self.ensure_not_demoted()?;
        if seq_slot >= GLIMMER_MAX_BATCH {
            return Err(ModelError::InvalidConfig(format!(
                "invalid sequence slot {seq_slot}"
            )));
        }
        self.seqs[seq_slot].last_draft_anchor = Some(last_token);
        self.seqs[seq_slot].last_draft_chain.clear();
        let cap = depth.min(self.max_draft_depth());
        if cap == 0 || !self.has_dflash() {
            return Ok(DraftProposal::Chain {
                tokens: Vec::new(),
                proposal_probs: Some(Vec::new()),
            });
        }

        if self.seqs[seq_slot].lookahead.is_some() {
            self.clear_spec_state(seq_slot);
        }
        let pairs = self.draft_dflash2_slot(seq_slot, last_token, cap)?;
        if pairs.is_empty() {
            return Ok(DraftProposal::Chain {
                tokens: Vec::new(),
                proposal_probs: Some(Vec::new()),
            });
        }
        self.seqs[seq_slot].last_draft_chain = pairs.iter().map(|&(t, _)| t).collect();

        if let Some(ref tree) = self.seqs[seq_slot].pending_tree
            && tree.valid_nodes > 1
        {
            let n = tree.valid_nodes.min(GLIMMER_MAX_VERIFY_ROWS);
            let mut tokens = tree.tokens[..n].to_vec();
            let mut parent_indices = tree.parent[..n].to_vec();
            let mut depths = tree.depth[..n].to_vec();

            let mut cur = 0usize;
            for &(walk_tok, _) in pairs.iter().take(cap) {
                if (depths[cur] as usize) >= cap {
                    break;
                }
                let existing = ((cur + 1)..tokens.len())
                    .find(|&c| parent_indices[c] == cur as i32 && tokens[c] == walk_tok);
                if let Some(c) = existing {
                    cur = c;
                } else if tokens.len() < GLIMMER_MAX_VERIFY_ROWS {
                    let nc = tokens.len();
                    tokens.push(walk_tok);
                    parent_indices.push(cur as i32);
                    depths.push(depths[cur] + 1);
                    cur = nc;
                } else {
                    break;
                }
            }

            validate_rooted_tree(&tokens, &parent_indices, &depths)?;
            return Ok(DraftProposal::Tree {
                tokens,
                parent_indices,
                depths,
            });
        }

        let mut tokens = Vec::with_capacity(pairs.len());
        let mut probs = Vec::with_capacity(pairs.len());
        for (t, p) in pairs {
            tokens.push(t);
            probs.push(p);
        }
        Ok(DraftProposal::Chain {
            tokens,
            proposal_probs: Some(probs),
        })
    }

    fn verify_proposal(
        &mut self,
        seq_slot: usize,
        proposal: &DraftProposal,
        temperature: f32,
        top_p: f32,
        banned_tokens: &[u32],
    ) -> Result<VerifyOutcome, ModelError> {
        self.ensure_not_demoted()?;
        if seq_slot >= GLIMMER_MAX_BATCH {
            return Err(ModelError::InvalidConfig(format!(
                "invalid sequence slot {seq_slot}"
            )));
        }

        match proposal {
            DraftProposal::Chain {
                tokens,
                proposal_probs,
            } => {
                let anchor = self.seqs[seq_slot]
                    .last_draft_anchor
                    .take()
                    .ok_or_else(|| {
                        ModelError::InvalidConfig(
                            "verify_proposal Chain requires prior draft_proposal anchor".into(),
                        )
                    })?;
                self.verify_chain_proposal(
                    seq_slot,
                    anchor,
                    tokens,
                    proposal_probs.as_deref(),
                    temperature,
                    top_p,
                    banned_tokens,
                )
            }
            DraftProposal::Tree { tokens, depths, .. } => {
                let rooted = if depths.first() == Some(&0) && !tokens.is_empty() {
                    self.seqs[seq_slot].last_draft_anchor = None;
                    chain_to_rooted_tree(tokens[0], proposal)?
                } else {
                    let anchor = self.seqs[seq_slot]
                        .last_draft_anchor
                        .take()
                        .ok_or_else(|| {
                            ModelError::InvalidConfig(
                            "verify_proposal unrooted Tree requires prior draft_proposal anchor"
                                .into(),
                        )
                        })?;
                    chain_to_rooted_tree(anchor, proposal)?
                };

                let DraftProposal::Tree {
                    tokens: rt_tokens,
                    parent_indices: rt_parents,
                    depths: rt_depths,
                } = &rooted
                else {
                    unreachable!();
                };

                if rt_tokens.len() <= 1 || temperature > 0.0 || banned_tokens.len() > 16 {
                    let saved_chain = std::mem::take(&mut self.seqs[seq_slot].last_draft_chain);
                    if !saved_chain.is_empty() {
                        let eff_len = if temperature >= 0.25 {
                            saved_chain.len().min(7)
                        } else {
                            saved_chain.len()
                        };
                        return self.verify_chain_proposal(
                            seq_slot,
                            rt_tokens[0],
                            &saved_chain[..eff_len],
                            None,
                            temperature,
                            top_p,
                            banned_tokens,
                        );
                    }
                    let chain = tree_primary_chain(&rooted)?;
                    let c_toks = chain.tokens();
                    let eff_len = if temperature >= 0.25 {
                        c_toks.len().min(7)
                    } else {
                        c_toks.len()
                    };
                    return self.verify_chain_proposal(
                        seq_slot,
                        rt_tokens[0],
                        &c_toks[..eff_len],
                        None,
                        temperature,
                        top_p,
                        banned_tokens,
                    );
                }

                self.clear_spec_state(seq_slot);
                let pos0 = self.seqs[seq_slot].seq_len;
                let room = self
                    .max_ctx_cells
                    .saturating_sub(pos0)
                    .min(self.configured_near_kv_cells.max(1));
                let n_valid = rt_tokens
                    .len()
                    .min(GLIMMER_MAX_VERIFY_ROWS)
                    .min(room.max(1));
                if n_valid <= 1 {
                    return self.verify_chain_proposal(
                        seq_slot,
                        rt_tokens[0],
                        &[],
                        None,
                        temperature,
                        top_p,
                        banned_tokens,
                    );
                }
                let pad_nodes = if n_valid <= 8 && room >= 8 {
                    8
                } else if n_valid <= 12 && room >= 12 {
                    12
                } else if n_valid <= 16 && room >= 16 {
                    16
                } else if n_valid <= 24 && room >= 24 {
                    24
                } else {
                    n_valid
                };
                let explicit_tree = build_pending_tree_from_explicit(
                    pos0,
                    &rt_tokens[..n_valid],
                    &rt_parents[..n_valid],
                    &rt_depths[..n_valid],
                    pad_nodes,
                )?;
                let prim_chain: Vec<u32> = explicit_tree.tokens[..=explicit_tree.prim_len].to_vec();
                self.seqs[seq_slot].pending_tree = Some(explicit_tree);

                let banned_per_slot = if seq_slot == 0 {
                    [banned_tokens, &[][..]]
                } else {
                    [&[][..], banned_tokens]
                };
                let _ = self.forward_decode_segments_per_slot(
                    &[(seq_slot, prim_chain.as_slice())],
                    banned_per_slot,
                    false,
                    false,
                )?;

                let pc = self.seqs[seq_slot].pending_commit.as_ref().ok_or_else(|| {
                    ModelError::InvalidConfig(
                        "missing pending tree commit after UBTree decode".into(),
                    )
                })?;
                let accepted_tokens = if pc.fresh_path_tokens.len() > 1 {
                    pc.fresh_path_tokens[1..].to_vec()
                } else {
                    Vec::new()
                };
                let bonus_token = pc.fresh_path_picks.last().map(|&(t, _)| t).unwrap_or(0);
                let p_max_values: Vec<f32> = pc.fresh_path_picks.iter().map(|&(_, p)| p).collect();
                let kept_rows = pc.prefix_committed + pc.fresh_compacted_len;
                self.commit_verified_segment(seq_slot, 0, kept_rows)?;

                Ok(VerifyOutcome {
                    accepted_tokens,
                    bonus_token,
                    p_max_values,
                    expert_hits: 0,
                    expert_misses: 0,
                })
            }
        }
    }
}

impl ModelBackend for MuseGlimmerModel {
    fn topology(&self) -> &ModelTopology {
        &self.topology
    }

    fn seq_len(&self, seq_slot: usize) -> usize {
        MuseGlimmerModel::seq_len(self, seq_slot)
    }

    fn reset_seq(&mut self, seq_slot: usize) -> Result<(), ModelError> {
        MuseGlimmerModel::reset_seq(self, seq_slot)
    }

    fn rewind_seq(&mut self, seq_slot: usize, target_len: usize) -> Result<bool, ModelError> {
        if seq_slot >= GLIMMER_MAX_BATCH {
            return Err(ModelError::InvalidConfig(format!(
                "invalid sequence slot {seq_slot}"
            )));
        }
        if !self.can_reuse_prefix(seq_slot, target_len) {
            return Ok(false);
        }
        self.truncate_seq(seq_slot, target_len)?;
        Ok(true)
    }

    fn clone_seq_prefix(
        &mut self,
        src_slot: usize,
        dst_slot: usize,
        prefix_len: usize,
    ) -> Result<bool, ModelError> {
        self.ensure_not_demoted()?;
        if src_slot >= GLIMMER_MAX_BATCH || dst_slot >= GLIMMER_MAX_BATCH {
            return Err(ModelError::InvalidConfig(
                "invalid sequence slot in clone_seq_prefix".into(),
            ));
        }
        if src_slot == dst_slot {
            return ModelBackend::rewind_seq(self, src_slot, prefix_len);
        }
        if prefix_len > self.seqs[src_slot].seq_len
            || self.swa_ring_wrapped_for(src_slot, prefix_len)
        {
            return Ok(false);
        }
        self.copy_seq_prefix(src_slot, dst_slot, prefix_len)?;
        Ok(true)
    }

    fn prefill_chunk(
        &mut self,
        seq_slot: usize,
        tokens: &[u32],
        media: &[EncodedMediaSpan],
    ) -> Result<ForwardStepOutput, ModelError> {
        let tap = EagerDebugTap::disabled();
        let pf = self.prefill_tokens_with_media_spans(seq_slot, tokens, media, &[], true, &tap)?;
        Ok(ForwardStepOutput {
            logits_f32: pf.logits,
            argmax_token: pf.greedy_token,
            p_max: pf.greedy_pmax,
            expert_hits: 0,
            expert_misses: 0,
        })
    }

    fn decode_one(
        &mut self,
        seq_slot: usize,
        token: u32,
        want_logits: bool,
    ) -> Result<ForwardStepOutput, ModelError> {
        let seg = self.forward_decode(seq_slot, &[token], want_logits)?;
        Ok(ForwardStepOutput {
            logits_f32: seg.full_logits,
            argmax_token: seg.greedy_tokens[0],
            p_max: seg.greedy_pmax[0],
            expert_hits: 0,
            expert_misses: 0,
        })
    }

    fn decode_batch(
        &mut self,
        items: &[StepBatchItem<'_>],
        want_logits: bool,
    ) -> Result<Vec<ForwardStepOutput>, ModelError> {
        self.ensure_not_demoted()?;
        if items.is_empty() {
            return Ok(Vec::new());
        }
        if items.len() == 2
            && items[0].seq_slot < GLIMMER_MAX_BATCH
            && items[1].seq_slot < GLIMMER_MAX_BATCH
            && items[0].seq_slot != items[1].seq_slot
            && items[0].banned_tokens.len() <= 16
            && items[1].banned_tokens.len() <= 16
        {
            let t0 = [items[0].token];
            let t1 = [items[1].token];
            let mut banned_per_slot: [&[u32]; GLIMMER_MAX_BATCH] = [&[], &[]];
            banned_per_slot[items[0].seq_slot] = items[0].banned_tokens;
            banned_per_slot[items[1].seq_slot] = items[1].banned_tokens;
            let segs = self.forward_decode_segments_per_slot(
                &[(items[0].seq_slot, &t0), (items[1].seq_slot, &t1)],
                banned_per_slot,
                want_logits,
                true,
            )?;
            let mut outs = Vec::with_capacity(2);
            for (it, seg) in items.iter().zip(segs) {
                let mut logits_opt = seg.full_logits;
                if !it.banned_tokens.is_empty()
                    && let Some(ref mut logits) = logits_opt
                {
                    for &b in it.banned_tokens {
                        if let Some(slot_l) = logits.get_mut(b as usize) {
                            *slot_l = f32::NEG_INFINITY;
                        }
                    }
                }
                outs.push(ForwardStepOutput {
                    logits_f32: logits_opt,
                    argmax_token: seg.greedy_tokens[0],
                    p_max: seg.greedy_pmax[0],
                    expert_hits: 0,
                    expert_misses: 0,
                });
            }
            return Ok(outs);
        }

        let mut outs = Vec::with_capacity(items.len());
        for item in items {
            if item.banned_tokens.len() <= 16 && !want_logits {
                let t = [item.token];
                let mut banned_per_slot: [&[u32]; GLIMMER_MAX_BATCH] = [&[], &[]];
                if item.seq_slot < GLIMMER_MAX_BATCH {
                    banned_per_slot[item.seq_slot] = item.banned_tokens;
                }
                let mut segs = self.forward_decode_segments_per_slot(
                    &[(item.seq_slot, &t)],
                    banned_per_slot,
                    false,
                    true,
                )?;
                let seg = segs.remove(0);
                outs.push(ForwardStepOutput {
                    logits_f32: None,
                    argmax_token: seg.greedy_tokens[0],
                    p_max: seg.greedy_pmax[0],
                    expert_hits: 0,
                    expert_misses: 0,
                });
            } else {
                let mut step = self.decode_one(item.seq_slot, item.token, true)?;
                if !item.banned_tokens.is_empty()
                    && let Some(ref mut logits) = step.logits_f32
                {
                    for &b in item.banned_tokens {
                        if let Some(slot_l) = logits.get_mut(b as usize) {
                            *slot_l = f32::NEG_INFINITY;
                        }
                    }
                    let (am, pm) = compute_argmax_and_pmax(logits, &[]);
                    step.argmax_token = am;
                    step.p_max = pm;
                }
                if !want_logits {
                    step.logits_f32 = None;
                }
                outs.push(step);
            }
        }
        Ok(outs)
    }

    fn bind_current_thread(&self) -> Result<(), ModelError> {
        self.rt.bind_current_thread()?;
        Ok(())
    }

    fn sync_streams(&self) -> Result<(), ModelError> {
        self.rt.blocking_sync_compute()?;
        self.rt.blocking_sync_copy()?;
        self.rt.blocking_sync_side()?;
        Ok(())
    }

    fn vram_used_bytes(&self) -> usize {
        self.dense_buf.len()
            + self.norms_buf.len()
            + self.abl4_buf.len()
            + self.scratch.slab_buf.len()
            + self.kv_arena.mapped_bytes()
    }

    fn host_ram_used_bytes(&self) -> usize {
        let far_bytes: usize = self
            .seqs
            .iter()
            .flat_map(|s| s.far_chunks.iter())
            .map(|fc| fc.buf.len())
            .sum();
        let vis_bytes = self.vision_state.as_ref().map_or(0, |vs| vs.host_bytes());
        self.embed_pinned.len()
            + self.scratch.host_io.len()
            + self.scratch.host_logits.len()
            + self.norms_host_shadow.len()
            + self.abl4_host_shadow.len()
            + self.dense_warm_bundle.shadow_bytes()
            + self.adapter_warm_bundle.shadow_bytes()
            + self.vision_embed_cache.byte_len()
            + far_bytes
            + vis_bytes
    }

    fn profile_detail(&self) -> Option<ModelProfileDetail> {
        Some(MuseGlimmerModel::profile_detail(self))
    }

    fn reset_profile_detail(&mut self) {
        MuseGlimmerModel::reset_phase_profile(self);
    }

    fn as_speculative(&mut self) -> Option<&mut dyn SpeculativeBackend> {
        if self.has_dflash() { Some(self) } else { None }
    }

    fn as_vision(&mut self) -> Option<&mut dyn VisionBackend> {
        if self.has_vision() { Some(self) } else { None }
    }

    fn as_prefix_parkable(&mut self) -> Option<&mut dyn PrefixParkable> {
        Some(self)
    }

    fn as_vram_shrinkable(&mut self) -> Option<&mut dyn VramShrinkable> {
        Some(self)
    }

    fn as_warm_ram_standby(&mut self) -> Option<&mut dyn WarmRamStandby> {
        Some(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::muse_glimmer::{
        MuseGlimmerLoadOptions, make_synthetic_muse_glimmer, write_synthetic_muse_glimmer_basalt,
    };
    use caldera_cuda::{
        CudaRuntime, KernelLibrary, NvrtcGemmBackend, VramBroker, VramBrokerConfig,
    };
    use caldera_hal::DType;

    #[test]
    fn glimmer_has_unmapped_elastic_vram_respects_desired_cap_and_demote() {
        let Ok(rt) = CudaRuntime::new(0) else {
            return;
        };
        if !rt.caps().mxfp_block_tc {
            return;
        }
        let dir = std::env::temp_dir().join(format!(
            "caldera_glimmer_elastic_unit_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let (cfg, synth) = make_synthetic_muse_glimmer(2, false);
        let basalt_path = write_synthetic_muse_glimmer_basalt(&dir, &cfg, &synth).unwrap();

        let kernels = Arc::new(KernelLibrary::load(&rt, None).unwrap());
        let gemm = Arc::new(NvrtcGemmBackend::new(&rt, None).unwrap());
        let slab = 4usize << 20;
        let broker = VramBroker::new(
            &rt,
            VramBrokerConfig {
                budget_bytes: Some(4 * slab),
                headroom_bytes: 0,
                slab_bytes: slab,
                enforce_live_headroom: false,
            },
        )
        .unwrap();

        let mut at_cap_model = MuseGlimmerModel::load_basalt(
            Arc::clone(&rt),
            Arc::clone(&kernels),
            Arc::clone(&gemm),
            &basalt_path,
            MuseGlimmerLoadOptions {
                ctx_size: 128,
                near_kv_cells: Some(64),
                farkv_chunk_cells: Some(32),
                nvrtc_cache_dir: None,
                abl4: None,
                kv_dtype: DType::NvFp4,
                vram_broker: Some(Arc::clone(&broker)),
                shared_uring: None,
                host_memory_broker: None,
                elastic_kv_initial_slabs: None,
            },
        )
        .unwrap();
        assert!(at_cap_model.kv_arena.slab_count() >= 2);
        assert_eq!(at_cap_model.kv_arena.mapped_slabs(), 1);
        assert!(!at_cap_model.has_unmapped_elastic_vram());
        assert_eq!(at_cap_model.regrow_vram_bytes(slab).unwrap(), 0);
        drop(at_cap_model);

        let mut elastic_model = MuseGlimmerModel::load_basalt(
            Arc::clone(&rt),
            kernels,
            gemm,
            &basalt_path,
            MuseGlimmerLoadOptions {
                ctx_size: 128,
                near_kv_cells: Some(64),
                farkv_chunk_cells: Some(32),
                nvrtc_cache_dir: None,
                abl4: None,
                kv_dtype: DType::NvFp4,
                vram_broker: Some(Arc::clone(&broker)),
                shared_uring: None,
                host_memory_broker: None,
                elastic_kv_initial_slabs: Some(2),
            },
        )
        .unwrap();
        assert!(!elastic_model.has_unmapped_elastic_vram());
        let shrunk = elastic_model.shrink_vram_bytes(slab).unwrap();
        assert_eq!(shrunk, slab);
        assert!(elastic_model.has_unmapped_elastic_vram());
        let regrown = elastic_model.regrow_vram_bytes(slab).unwrap();
        assert_eq!(regrown, slab);
        assert!(!elastic_model.has_unmapped_elastic_vram());
        let _ = elastic_model.shrink_vram_bytes(slab).unwrap();
        assert!(elastic_model.has_unmapped_elastic_vram());
        let _ = elastic_model.demote_to_warm_ram().unwrap();
        assert!(!elastic_model.has_unmapped_elastic_vram());
        drop(elastic_model);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
