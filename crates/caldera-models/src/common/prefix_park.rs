use crate::ModelError;
use crate::backend::{ModelTopology, ParkedRunningStateBlob};
use caldera_cuda::{CuDevicePtr, CudaRuntimeRef, PinnedHostMmap};

pub const RUNNING_STATE_BLOB_VERSION: u32 = 1;
pub const RUNNING_STATE_FIXED_HEADER_BYTES: usize = 52;
const MAX_PARK_STAGING_BYTES: usize = 64 << 20;
const MIN_PARK_STAGING_BYTES: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RunningStateHeader {
    pub magic: [u8; 4],
    pub version: u32,
    pub schema_hash: [u8; 32],
    pub token_count: usize,
    pub num_sections: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagedKvLayerSpan {
    pub k_ptr: CuDevicePtr,
    pub v_ptr: CuDevicePtr,
    pub page_bytes: usize,
}

impl PagedKvLayerSpan {
    pub const fn new(k_ptr: CuDevicePtr, v_ptr: CuDevicePtr, page_bytes: usize) -> Self {
        Self {
            k_ptr,
            v_ptr,
            page_bytes,
        }
    }
}

impl From<(CuDevicePtr, CuDevicePtr, usize)> for PagedKvLayerSpan {
    fn from((k_ptr, v_ptr, page_bytes): (CuDevicePtr, CuDevicePtr, usize)) -> Self {
        Self {
            k_ptr,
            v_ptr,
            page_bytes,
        }
    }
}

pub fn encode_running_state_blob(
    magic: [u8; 4],
    schema_hash: &[u8; 32],
    token_count: usize,
    sections: &[&[u8]],
) -> Vec<u8> {
    let table_bytes = sections
        .len()
        .checked_mul(8)
        .expect("running state section count overflow");
    let payload_bytes = sections
        .iter()
        .try_fold(0usize, |acc, s| acc.checked_add(s.len()))
        .expect("running state payload size overflow");
    let total = RUNNING_STATE_FIXED_HEADER_BYTES
        .checked_add(table_bytes)
        .and_then(|v| v.checked_add(payload_bytes))
        .expect("running state total size overflow");
    let num_sections = u32::try_from(sections.len()).expect("running state section count u32");

    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&magic);
    out.extend_from_slice(&RUNNING_STATE_BLOB_VERSION.to_le_bytes());
    out.extend_from_slice(schema_hash);
    out.extend_from_slice(&(token_count as u64).to_le_bytes());
    out.extend_from_slice(&num_sections.to_le_bytes());
    for section in sections {
        out.extend_from_slice(&(section.len() as u64).to_le_bytes());
    }
    for section in sections {
        out.extend_from_slice(section);
    }
    out
}

pub fn decode_running_state_header(
    raw: &[u8],
    expected_magic: [u8; 4],
    expected_schema_hash: &[u8; 32],
) -> Result<RunningStateHeader, ModelError> {
    if raw.len() < RUNNING_STATE_FIXED_HEADER_BYTES {
        return Err(ModelError::InvalidConfig(format!(
            "running state blob too small: {} < {RUNNING_STATE_FIXED_HEADER_BYTES}",
            raw.len()
        )));
    }
    let magic: [u8; 4] = raw[0..4].try_into().expect("4-byte magic slice");
    if magic != expected_magic {
        return Err(ModelError::InvalidConfig(
            "running state blob magic mismatch".into(),
        ));
    }
    let version = u32::from_le_bytes(raw[4..8].try_into().expect("4-byte version slice"));
    if version != RUNNING_STATE_BLOB_VERSION {
        return Err(ModelError::InvalidConfig(format!(
            "unsupported running state blob version {version}"
        )));
    }
    let schema_hash: [u8; 32] = raw[8..40].try_into().expect("32-byte schema slice");
    if &schema_hash != expected_schema_hash {
        return Err(ModelError::InvalidConfig(
            "running state blob schema hash mismatch".into(),
        ));
    }
    let token_count_u64 = u64::from_le_bytes(raw[40..48].try_into().expect("8-byte token count"));
    let token_count = usize::try_from(token_count_u64)
        .map_err(|_| ModelError::InvalidConfig("running state token_count overflow".into()))?;
    let num_sections =
        u32::from_le_bytes(raw[48..52].try_into().expect("4-byte section count")) as usize;
    Ok(RunningStateHeader {
        magic,
        version,
        schema_hash,
        token_count,
        num_sections,
    })
}

pub fn decode_running_state_blob<'a>(
    raw: &'a [u8],
    expected_magic: [u8; 4],
    expected_schema_hash: &[u8; 32],
) -> Result<(usize, Vec<&'a [u8]>), ModelError> {
    let hdr = decode_running_state_header(raw, expected_magic, expected_schema_hash)?;
    let table_bytes = hdr
        .num_sections
        .checked_mul(8)
        .ok_or_else(|| ModelError::InvalidConfig("running state section table overflow".into()))?;
    let payload_start = RUNNING_STATE_FIXED_HEADER_BYTES
        .checked_add(table_bytes)
        .ok_or_else(|| ModelError::InvalidConfig("running state header overflow".into()))?;
    if payload_start > raw.len() {
        return Err(ModelError::InvalidConfig(format!(
            "running state blob truncated before section table end: {} < {payload_start}",
            raw.len()
        )));
    }
    let mut sections = Vec::with_capacity(hdr.num_sections);
    let mut cursor = payload_start;
    for i in 0..hdr.num_sections {
        let len_off = RUNNING_STATE_FIXED_HEADER_BYTES + i * 8;
        let sec_len_u64 = u64::from_le_bytes(
            raw[len_off..len_off + 8]
                .try_into()
                .expect("8-byte section length"),
        );
        let sec_len = usize::try_from(sec_len_u64).map_err(|_| {
            ModelError::InvalidConfig(format!("running state section[{i}] length overflow"))
        })?;
        let end = cursor.checked_add(sec_len).ok_or_else(|| {
            ModelError::InvalidConfig(format!("running state section[{i}] end offset overflow"))
        })?;
        if end > raw.len() {
            return Err(ModelError::InvalidConfig(format!(
                "running state section[{i}] exceeds blob length: {end} > {}",
                raw.len()
            )));
        }
        sections.push(&raw[cursor..end]);
        cursor = end;
    }
    if cursor != raw.len() {
        return Err(ModelError::InvalidConfig(format!(
            "running state blob trailing bytes: parsed {cursor} != len {}",
            raw.len()
        )));
    }
    Ok((hdr.token_count, sections))
}

pub fn encode_parked_running_state(
    magic: [u8; 4],
    topology: &ModelTopology,
    token_count: usize,
    sections: &[&[u8]],
) -> ParkedRunningStateBlob {
    let schema = topology.v3_schema_hash();
    let running_state_bytes = encode_running_state_blob(magic, &schema, token_count, sections);
    ParkedRunningStateBlob {
        token_count,
        running_state_bytes,
    }
}

pub fn decode_parked_running_state<'a>(
    blob: &'a ParkedRunningStateBlob,
    magic: [u8; 4],
    topology: &ModelTopology,
) -> Result<Vec<&'a [u8]>, ModelError> {
    let schema = topology.v3_schema_hash();
    let (decoded_tokens, sections) =
        decode_running_state_blob(&blob.running_state_bytes, magic, &schema)?;
    if decoded_tokens != blob.token_count {
        return Err(ModelError::InvalidConfig(format!(
            "running state token_count {decoded_tokens} != blob token_count {}",
            blob.token_count
        )));
    }
    Ok(sections)
}

pub fn validate_restore_page_counts(
    topology: &ModelTopology,
    keep_pages: usize,
    new_pages: usize,
    token_count: usize,
    live_seq_len: usize,
    page_tokens: usize,
) -> Result<(), ModelError> {
    if page_tokens == 0 {
        return Err(ModelError::InvalidConfig(
            "prefix park page_tokens must be non-zero".into(),
        ));
    }
    if token_count > topology.max_context_len {
        return Err(ModelError::InvalidConfig(format!(
            "restore token_count {token_count} exceeds max_context_len {}",
            topology.max_context_len
        )));
    }
    let keep_tokens = keep_pages
        .checked_mul(page_tokens)
        .ok_or_else(|| ModelError::InvalidConfig("restore keep_pages overflow".into()))?;
    if keep_pages > 0 && keep_tokens > live_seq_len {
        return Err(ModelError::InvalidConfig(format!(
            "restore keep_pages={keep_pages} ({keep_tokens} tokens) exceeds live seq_len {live_seq_len}"
        )));
    }
    let total_pages = keep_pages
        .checked_add(new_pages)
        .ok_or_else(|| ModelError::InvalidConfig("restore page count overflow".into()))?;
    let expected_pages = token_count.div_ceil(page_tokens);
    if total_pages != expected_pages {
        return Err(ModelError::ShapeMismatch(format!(
            "restore page count {total_pages} != expected {expected_pages} for {token_count} tokens"
        )));
    }
    Ok(())
}

pub fn paged_kv_page_bytes(layers: &[PagedKvLayerSpan]) -> Result<usize, ModelError> {
    let mut total = 0usize;
    for span in layers {
        let pair = span
            .page_bytes
            .checked_mul(2)
            .ok_or_else(|| ModelError::InvalidConfig("paged KV layer bytes overflow".into()))?;
        total = total.checked_add(pair).ok_or_else(|| {
            ModelError::InvalidConfig("paged KV total page bytes overflow".into())
        })?;
    }
    Ok(total)
}

fn ensure_staging_buf(
    rt: impl CudaRuntimeRef,
    staging: &mut Option<PinnedHostMmap>,
    desired_bytes: usize,
) -> Result<&mut PinnedHostMmap, ModelError> {
    let target = desired_bytes.clamp(MIN_PARK_STAGING_BYTES, MAX_PARK_STAGING_BYTES);
    let need_alloc = staging.as_ref().is_none_or(|b| b.len() < target);
    if need_alloc {
        *staging = None;
        *staging = Some(PinnedHostMmap::alloc_and_register(rt, target, 0)?);
    }
    Ok(staging.as_mut().expect("staging buffer allocated"))
}

pub fn export_paged_kv_pages_staged(
    rt: impl CudaRuntimeRef,
    staging: &mut Option<PinnedHostMmap>,
    pages: &[&[PagedKvLayerSpan]],
) -> Result<Vec<Vec<u8>>, ModelError> {
    if pages.is_empty() {
        return Ok(Vec::new());
    }
    let mut page_totals = Vec::with_capacity(pages.len());
    let mut max_page_bytes = 0usize;
    for &layers in pages {
        for span in layers {
            if span.page_bytes > 0 && (span.k_ptr == 0 || span.v_ptr == 0) {
                return Err(ModelError::InvalidConfig(
                    "export_paged_kv_pages null device pointer with non-zero page_bytes".into(),
                ));
            }
        }
        let total = paged_kv_page_bytes(layers)?;
        max_page_bytes = max_page_bytes.max(total);
        page_totals.push(total);
    }

    let rt = rt.into_runtime_arc();
    rt.bind_current_thread()?;
    rt.blocking_sync_compute()?;

    if max_page_bytes == 0 {
        return Ok(page_totals.into_iter().map(|n| vec![0u8; n]).collect());
    }

    let stage = ensure_staging_buf(&rt, staging, max_page_bytes)?;
    let stage_cap = stage.len();
    let mut out_pages = Vec::with_capacity(pages.len());
    let mut pending: Vec<(usize, usize, usize)> = Vec::new();

    for (&layers, &total) in pages.iter().zip(page_totals.iter()) {
        let mut page_buf = vec![0u8; total];
        let mut cursor = 0usize;
        let mut stage_used = 0usize;
        pending.clear();

        for span in layers {
            for src_ptr in [span.k_ptr, span.v_ptr] {
                let mut copied = 0usize;
                while copied < span.page_bytes {
                    let rem = span.page_bytes - copied;
                    if stage_used == stage_cap {
                        rt.blocking_sync_copy()?;
                        let raw = stage.as_bytes();
                        for &(dst_off, st_off, len) in &pending {
                            page_buf[dst_off..dst_off + len]
                                .copy_from_slice(&raw[st_off..st_off + len]);
                        }
                        pending.clear();
                        stage_used = 0;
                    }
                    let take = rem.min(stage_cap - stage_used);
                    if let Err(e) = rt.copy_dtoh_pinned_async(
                        stage,
                        stage_used,
                        src_ptr + copied as u64,
                        take,
                        rt.copy_stream,
                    ) {
                        let _ = rt.blocking_sync_copy();
                        return Err(ModelError::Cuda(e));
                    }
                    pending.push((cursor + copied, stage_used, take));
                    stage_used += take;
                    copied += take;
                }
                cursor += span.page_bytes;
            }
        }

        if !pending.is_empty() {
            rt.blocking_sync_copy()?;
            let raw = stage.as_bytes();
            for &(dst_off, st_off, len) in &pending {
                page_buf[dst_off..dst_off + len].copy_from_slice(&raw[st_off..st_off + len]);
            }
            pending.clear();
        }
        out_pages.push(page_buf);
    }

    Ok(out_pages)
}

pub fn export_paged_kv_pages(
    rt: impl CudaRuntimeRef,
    pages: &[&[PagedKvLayerSpan]],
) -> Result<Vec<Vec<u8>>, ModelError> {
    let mut staging = None;
    export_paged_kv_pages_staged(rt, &mut staging, pages)
}

pub fn export_paged_kv_page(
    rt: impl CudaRuntimeRef,
    layers: &[PagedKvLayerSpan],
) -> Result<Vec<u8>, ModelError> {
    let mut pages = export_paged_kv_pages(rt, &[layers])?;
    Ok(pages.pop().unwrap_or_default())
}

pub fn import_paged_kv_pages_staged(
    rt: impl CudaRuntimeRef,
    staging: &mut Option<PinnedHostMmap>,
    pages: &[(&[u8], &[PagedKvLayerSpan])],
) -> Result<(), ModelError> {
    if pages.is_empty() {
        return Ok(());
    }
    let mut total_bytes = 0usize;
    for (i, &(blob, layers)) in pages.iter().enumerate() {
        for span in layers {
            if span.page_bytes > 0 && (span.k_ptr == 0 || span.v_ptr == 0) {
                return Err(ModelError::InvalidConfig(format!(
                    "import_paged_kv_pages page[{i}] null device pointer with non-zero page_bytes"
                )));
            }
        }
        let expected = paged_kv_page_bytes(layers)?;
        if blob.len() != expected {
            return Err(ModelError::ShapeMismatch(format!(
                "import_paged_kv_pages page[{i}] len {} != expected {expected}",
                blob.len()
            )));
        }
        total_bytes = total_bytes.saturating_add(expected);
    }
    if total_bytes == 0 {
        return Ok(());
    }

    let rt = rt.into_runtime_arc();
    rt.bind_current_thread()?;
    rt.blocking_sync_compute()?;

    let stage = ensure_staging_buf(&rt, staging, total_bytes)?;
    let stage_cap = stage.len();
    let mut stage_used = 0usize;

    for &(blob, layers) in pages {
        let mut cursor = 0usize;
        for span in layers {
            for dst_ptr in [span.k_ptr, span.v_ptr] {
                let mut copied = 0usize;
                while copied < span.page_bytes {
                    if stage_used == stage_cap {
                        rt.blocking_sync_copy()?;
                        stage_used = 0;
                    }
                    let take = (span.page_bytes - copied).min(stage_cap - stage_used);
                    if let Err(e) = stage.copy_from_slice_at(
                        stage_used,
                        &blob[cursor + copied..cursor + copied + take],
                    ) {
                        let _ = rt.blocking_sync_copy();
                        return Err(ModelError::Cuda(e));
                    }
                    if let Err(e) = rt.copy_htod_pinned_async(
                        dst_ptr + copied as u64,
                        stage,
                        stage_used,
                        take,
                        rt.copy_stream,
                    ) {
                        let _ = rt.blocking_sync_copy();
                        return Err(ModelError::Cuda(e));
                    }
                    stage_used += take;
                    copied += take;
                }
                cursor += span.page_bytes;
            }
        }
    }

    if stage_used > 0 {
        rt.blocking_sync_copy()?;
    }
    Ok(())
}

pub fn import_paged_kv_pages(
    rt: impl CudaRuntimeRef,
    pages: &[(&[u8], &[PagedKvLayerSpan])],
) -> Result<(), ModelError> {
    let mut staging = None;
    import_paged_kv_pages_staged(rt, &mut staging, pages)
}

pub fn import_paged_kv_page(
    rt: impl CudaRuntimeRef,
    blob: &[u8],
    layers: &[PagedKvLayerSpan],
) -> Result<(), ModelError> {
    import_paged_kv_pages(rt, &[(blob, layers)])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::PosEncodingKind;
    use caldera_kv::RunningStateSchema;

    fn sample_topology(max_context_len: usize) -> ModelTopology {
        ModelTopology {
            model_id: "test-dense".to_string(),
            num_weight_layers: 2,
            num_exec_slots: 2,
            residual_streams: 1,
            max_batch_slots: 2,
            max_context_len,
            vocab_size: 256,
            pos_encoding: PosEncodingKind::Linear1D,
            kv_slots: Vec::new(),
            running_state: RunningStateSchema::default(),
            side_tables: Vec::new(),
            expert_layout: None,
        }
    }

    #[test]
    fn running_state_blob_roundtrip_and_validation() {
        let magic = *b"DGRS";
        let schema = [0x5au8; 32];

        let empty = encode_running_state_blob(magic, &schema, 64, &[]);
        let (toks, secs) = decode_running_state_blob(&empty, magic, &schema).unwrap();
        assert_eq!(toks, 64);
        assert!(secs.is_empty());

        let s0 = b"alpha-state";
        let s1 = b"";
        let s2 = [7u8; 37];
        let multi = encode_running_state_blob(magic, &schema, 128, &[s0, s1, &s2]);
        let (toks2, secs2) = decode_running_state_blob(&multi, magic, &schema).unwrap();
        assert_eq!(toks2, 128);
        assert_eq!(secs2.len(), 3);
        assert_eq!(secs2[0], s0);
        assert_eq!(secs2[1], s1);
        assert_eq!(secs2[2], &s2[..]);

        assert!(decode_running_state_blob(&multi[..20], magic, &schema).is_err());
        assert!(decode_running_state_blob(&multi, *b"XXXX", &schema).is_err());
        assert!(decode_running_state_blob(&multi, magic, &[0x11u8; 32]).is_err());

        let mut bad_ver = multi.clone();
        bad_ver[4..8].copy_from_slice(&2u32.to_le_bytes());
        assert!(decode_running_state_blob(&bad_ver, magic, &schema).is_err());

        let mut trailing = multi.clone();
        trailing.push(0);
        assert!(decode_running_state_blob(&trailing, magic, &schema).is_err());

        let mut huge_sec_count = empty.clone();
        huge_sec_count[48..52].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(decode_running_state_blob(&huge_sec_count, magic, &schema).is_err());

        let mut huge_sec_len = multi.clone();
        huge_sec_len[RUNNING_STATE_FIXED_HEADER_BYTES..RUNNING_STATE_FIXED_HEADER_BYTES + 8]
            .copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(decode_running_state_blob(&huge_sec_len, magic, &schema).is_err());
    }

    #[test]
    fn parked_running_state_and_page_count_checks() {
        let topo = sample_topology(256);
        let blob = encode_parked_running_state(*b"DGRS", &topo, 96, &[]);
        assert_eq!(blob.token_count, 96);
        assert!(
            decode_parked_running_state(&blob, *b"DGRS", &topo)
                .unwrap()
                .is_empty()
        );

        let mut mismatched = blob.clone();
        mismatched.token_count = 97;
        assert!(decode_parked_running_state(&mismatched, *b"DGRS", &topo).is_err());

        assert!(validate_restore_page_counts(&topo, 0, 0, 0, 0, 32).is_ok());
        assert!(validate_restore_page_counts(&topo, 0, 3, 96, 0, 32).is_ok());
        assert!(validate_restore_page_counts(&topo, 1, 2, 80, 32, 32).is_ok());
        assert!(validate_restore_page_counts(&topo, 2, 1, 80, 32, 32).is_err());
        assert!(validate_restore_page_counts(&topo, 0, 2, 80, 0, 32).is_err());
        assert!(validate_restore_page_counts(&topo, 0, 9, 288, 0, 32).is_err());
        assert!(validate_restore_page_counts(&topo, 0, 0, 0, 0, 0).is_err());
    }
}
