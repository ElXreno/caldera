use crate::CodecError;
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

pub const MAX_IMAGE_PIXELS: u64 = 64 << 20;
pub const MAX_IMAGE_PAYLOAD_BYTES: usize = 32 << 20;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageAttachment {
    pub media_type: String,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ChatContentPart {
    Text { text: String },
    Image { image: ImageAttachment },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MistralVisionTokenSpec {
    pub image_size: usize,
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub image_token_id: u32,
    pub image_break_token_id: u32,
    pub image_end_token_id: u32,
}

impl Default for MistralVisionTokenSpec {
    fn default() -> Self {
        Self::mistral5_default()
    }
}

impl MistralVisionTokenSpec {
    pub const fn mistral5_default() -> Self {
        Self {
            image_size: 1540,
            patch_size: 14,
            spatial_merge_size: 2,
            image_token_id: 10,
            image_break_token_id: 12,
            image_end_token_id: 13,
        }
    }

    pub const fn cell_pixels(self) -> usize {
        self.patch_size * self.spatial_merge_size
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingImageEntry {
    pub cols: usize,
    pub rows: usize,
    pub image: ImageAttachment,
}

impl PendingImageEntry {
    pub fn block_tokens(&self) -> usize {
        self.rows * (self.cols + 1)
    }
}

pub fn decode_base64(input: &str) -> Result<Vec<u8>, CodecError> {
    let mut vals = Vec::with_capacity(input.len());
    for b in input.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        vals.push(b);
    }
    if vals.is_empty() {
        return Err(CodecError::Invalid("empty base64 payload".to_string()));
    }
    if !vals.len().is_multiple_of(4) {
        return Err(CodecError::Invalid(
            "invalid base64 length (must be multiple of 4)".to_string(),
        ));
    }
    let approx_out = (vals.len() / 4) * 3;
    if approx_out > MAX_IMAGE_PAYLOAD_BYTES + 3 {
        return Err(CodecError::Invalid(
            "base64 payload exceeds maximum image size".to_string(),
        ));
    }
    let mut out = Vec::with_capacity(approx_out);
    let mut i = 0usize;
    while i < vals.len() {
        let c0 = vals[i];
        let c1 = vals[i + 1];
        let c2 = vals[i + 2];
        let c3 = vals[i + 3];
        let is_last = i + 4 == vals.len();
        let v0 = b64_val(c0)?;
        let v1 = b64_val(c1)?;
        if c2 == b'=' {
            if !is_last || c3 != b'=' {
                return Err(CodecError::Invalid("invalid base64 padding".to_string()));
            }
            out.push((v0 << 2) | (v1 >> 4));
        } else if c3 == b'=' {
            if !is_last {
                return Err(CodecError::Invalid("invalid base64 padding".to_string()));
            }
            let v2 = b64_val(c2)?;
            out.push((v0 << 2) | (v1 >> 4));
            out.push(((v1 & 0x0f) << 4) | (v2 >> 2));
        } else {
            let v2 = b64_val(c2)?;
            let v3 = b64_val(c3)?;
            out.push((v0 << 2) | (v1 >> 4));
            out.push(((v1 & 0x0f) << 4) | (v2 >> 2));
            out.push(((v2 & 0x03) << 6) | v3);
        }
        i += 4;
    }
    if out.len() > MAX_IMAGE_PAYLOAD_BYTES {
        return Err(CodecError::Invalid(
            "decoded image exceeds maximum payload size".to_string(),
        ));
    }
    Ok(out)
}

fn b64_val(b: u8) -> Result<u8, CodecError> {
    match b {
        b'A'..=b'Z' => Ok(b - b'A'),
        b'a'..=b'z' => Ok(b - b'a' + 26),
        b'0'..=b'9' => Ok(b - b'0' + 52),
        b'+' | b'-' => Ok(62),
        b'/' | b'_' => Ok(63),
        _ => Err(CodecError::Invalid(format!(
            "invalid base64 byte 0x{b:02x}"
        ))),
    }
}

pub fn normalize_image_media_type(raw: &str) -> Result<String, CodecError> {
    let lower = raw.trim().to_ascii_lowercase();
    match lower.as_str() {
        "image/png" => Ok("image/png".to_string()),
        "image/jpeg" | "image/jpg" => Ok("image/jpeg".to_string()),
        other => Err(CodecError::Invalid(format!(
            "unsupported image media_type '{other}' (expected image/png or image/jpeg)"
        ))),
    }
}

pub fn decode_image_base64(media_type: &str, data: &str) -> Result<ImageAttachment, CodecError> {
    let norm = normalize_image_media_type(media_type)?;
    let bytes = decode_base64(data)?;
    let _ = probe_image_dimensions(&bytes)?;
    Ok(ImageAttachment {
        media_type: norm,
        bytes,
    })
}

pub fn parse_data_uri_image(url: &str) -> Result<ImageAttachment, CodecError> {
    let trimmed = url.trim();
    let Some(rest) = trimmed.strip_prefix("data:") else {
        return Err(CodecError::Invalid(
            "image_url must be a base64 data URI (data:image/png;base64,... or data:image/jpeg;base64,...)"
                .to_string(),
        ));
    };
    let Some((header, payload)) = rest.split_once(',') else {
        return Err(CodecError::Invalid(
            "malformed data URI missing comma".to_string(),
        ));
    };
    let mut parts = header.split(';');
    let raw_media = parts.next().unwrap_or("");
    let is_base64 = parts.any(|p| p.trim().eq_ignore_ascii_case("base64"));
    if !is_base64 {
        return Err(CodecError::Invalid(
            "image data URI must specify ;base64".to_string(),
        ));
    }
    decode_image_base64(raw_media, payload)
}

pub fn probe_image_dimensions(bytes: &[u8]) -> Result<(u32, u32), CodecError> {
    if bytes.len() >= 24 && &bytes[..8] == b"\x89PNG\r\n\x1a\n" && &bytes[12..16] == b"IHDR" {
        let w = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let h = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
        validate_image_dims(w, h)?;
        return Ok((w, h));
    }
    if bytes.len() >= 4 && bytes[0] == 0xff && bytes[1] == 0xd8 {
        let mut i = 2usize;
        while i + 1 < bytes.len() {
            if bytes[i] != 0xff {
                i += 1;
                continue;
            }
            while i < bytes.len() && bytes[i] == 0xff {
                i += 1;
            }
            if i >= bytes.len() {
                break;
            }
            let marker = bytes[i];
            i += 1;
            if marker == 0xd9 || marker == 0xda {
                break;
            }
            if marker == 0x00 || marker == 0x01 || (0xd0..=0xd8).contains(&marker) {
                continue;
            }
            if i + 2 > bytes.len() {
                break;
            }
            let seg_len = u16::from_be_bytes([bytes[i], bytes[i + 1]]) as usize;
            if seg_len < 2 || i + seg_len > bytes.len() {
                return Err(CodecError::Invalid("truncated JPEG segment".to_string()));
            }
            if matches!(marker, 0xc0..=0xc2) {
                if seg_len < 7 {
                    return Err(CodecError::Invalid(
                        "truncated JPEG SOF segment".to_string(),
                    ));
                }
                let h = u16::from_be_bytes([bytes[i + 3], bytes[i + 4]]) as u32;
                let w = u16::from_be_bytes([bytes[i + 5], bytes[i + 6]]) as u32;
                validate_image_dims(w, h)?;
                return Ok((w, h));
            }
            i += seg_len;
        }
        return Err(CodecError::Invalid(
            "JPEG missing SOF dimension marker".to_string(),
        ));
    }
    Err(CodecError::Invalid(
        "unsupported or corrupt image header (expected PNG or JPEG)".to_string(),
    ))
}

fn validate_image_dims(w: u32, h: u32) -> Result<(), CodecError> {
    if w == 0 || h == 0 {
        return Err(CodecError::Invalid("image has zero dimension".to_string()));
    }
    if (w as u64).saturating_mul(h as u64) > MAX_IMAGE_PIXELS {
        return Err(CodecError::Invalid(format!(
            "image dimensions {w}x{h} exceed pixel limit {MAX_IMAGE_PIXELS}"
        )));
    }
    Ok(())
}

pub fn plan_mistral_image_cells(
    w: u32,
    h: u32,
    spec: MistralVisionTokenSpec,
) -> Result<(usize, usize), CodecError> {
    validate_image_dims(w, h)?;
    let cell = spec.cell_pixels();
    if cell == 0 || spec.image_size == 0 {
        return Err(CodecError::Invalid("invalid vision token spec".to_string()));
    }
    let image_size = spec.image_size as f64;
    let mut fw = w as f64;
    let mut fh = h as f64;
    let ratio = (fh / image_size).max(fw / image_size);
    if ratio > 1.0 {
        fw = (fw / ratio).round_ties_even().max(1.0);
        fh = (fh / ratio).round_ties_even().max(1.0);
    }
    let cols = ((fw as usize).saturating_sub(1)) / cell + 1;
    let rows = ((fh as usize).saturating_sub(1)) / cell + 1;
    Ok((cols, rows))
}

pub fn format_mistral_image_block_str(cols: usize, rows: usize) -> String {
    let mut out = String::with_capacity(rows * (cols * 5 + 11));
    for r in 0..rows {
        for _ in 0..cols {
            out.push_str("[IMG]");
        }
        if r + 1 == rows {
            out.push_str("[IMG_END]");
        } else {
            out.push_str("[IMG_BREAK]");
        }
    }
    out
}

pub fn expand_mistral_image_block_tokens(
    cols: usize,
    rows: usize,
    spec: MistralVisionTokenSpec,
) -> Vec<u32> {
    let mut out = Vec::with_capacity(rows * (cols + 1));
    for r in 0..rows {
        for _ in 0..cols {
            out.push(spec.image_token_id);
        }
        if r + 1 == rows {
            out.push(spec.image_end_token_id);
        } else {
            out.push(spec.image_break_token_id);
        }
    }
    out
}

fn hash_bytes_64(data: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn hash_tokens_64(tokens: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &t in tokens {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

thread_local! {
    static TL_RENDERED_IMAGES: RefCell<Option<(u64, Vec<PendingImageEntry>)>> = const { RefCell::new(None) };
}

static PENDING_TOKEN_IMAGE_COUNT: AtomicUsize = AtomicUsize::new(0);
static PENDING_TOKEN_IMAGES: OnceLock<Mutex<PendingTokenImageStore>> = OnceLock::new();

#[derive(Default)]
struct PendingTokenImageStore {
    queue: VecDeque<(u64, Vec<PendingImageEntry>)>,
    total_bytes: usize,
}

impl PendingTokenImageStore {
    fn entry_bytes(entries: &[PendingImageEntry]) -> usize {
        entries.iter().map(|e| e.image.bytes.len()).sum()
    }

    fn trim_budget(&mut self) {
        while self.queue.len() > 16 || self.total_bytes > (64 << 20) {
            if let Some((_, old)) = self.queue.pop_front() {
                self.total_bytes = self.total_bytes.saturating_sub(Self::entry_bytes(&old));
            } else {
                break;
            }
        }
        PENDING_TOKEN_IMAGE_COUNT.store(self.queue.len(), Ordering::Release);
    }
}

pub fn stage_rendered_images(rendered_prompt: &str, entries: Vec<PendingImageEntry>) {
    if entries.is_empty() {
        return;
    }
    let key = hash_bytes_64(rendered_prompt.as_bytes());
    TL_RENDERED_IMAGES.with(|cell| {
        *cell.borrow_mut() = Some((key, entries));
    });
}

pub fn promote_staged_images_for_tokens(rendered_prompt: &str, tokens: &[u32]) {
    let key = hash_bytes_64(rendered_prompt.as_bytes());
    let entries = TL_RENDERED_IMAGES.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.as_ref().is_some_and(|(k, _)| *k == key) {
            slot.take().map(|(_, v)| v)
        } else {
            None
        }
    });
    let Some(entries) = entries else {
        return;
    };
    let tok_key = hash_tokens_64(tokens);
    let store = PENDING_TOKEN_IMAGES.get_or_init(|| Mutex::new(PendingTokenImageStore::default()));
    let mut guard = store.lock().unwrap();
    guard.total_bytes = guard
        .total_bytes
        .saturating_add(PendingTokenImageStore::entry_bytes(&entries));
    guard.queue.push_back((tok_key, entries));
    guard.trim_budget();
}

pub fn has_pending_token_images() -> bool {
    PENDING_TOKEN_IMAGE_COUNT.load(Ordering::Acquire) > 0
}

pub fn take_pending_images_for_tokens(tokens: &[u32]) -> Option<Vec<PendingImageEntry>> {
    if !has_pending_token_images() {
        return None;
    }
    let tok_key = hash_tokens_64(tokens);
    let store = PENDING_TOKEN_IMAGES.get_or_init(|| Mutex::new(PendingTokenImageStore::default()));
    let mut guard = store.lock().unwrap();
    if let Some(pos) = guard.queue.iter().position(|(k, _)| *k == tok_key) {
        let (_, entries) = guard.queue.remove(pos).unwrap();
        guard.total_bytes = guard
            .total_bytes
            .saturating_sub(PendingTokenImageStore::entry_bytes(&entries));
        guard.trim_budget();
        return Some(entries);
    }
    None
}
