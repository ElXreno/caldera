use crate::CodecError;
use crate::dialect::ChatDialect;
use image::{ImageFormat, ImageReader, Limits};
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::collections::VecDeque;
use std::io::Cursor;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

pub const MAX_IMAGE_PIXELS: u64 = 64 << 20;
pub const MAX_IMAGE_PAYLOAD_BYTES: usize = 32 << 20;
const MAX_IMAGE_DIM: u32 = 65_536;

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

    pub const fn qwen_default() -> Self {
        Self {
            image_size: 768,
            patch_size: 16,
            spatial_merge_size: 2,
            image_token_id: 248056,
            image_break_token_id: 248053,
            image_end_token_id: 248054,
        }
    }

    pub const fn default_for_dialect(dialect: ChatDialect) -> Self {
        match dialect {
            ChatDialect::Qwen => Self::qwen_default(),
            _ => Self::mistral5_default(),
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
    let est_out = (input.len() / 4)
        .saturating_mul(3)
        .min(MAX_IMAGE_PAYLOAD_BYTES);
    let mut out = Vec::with_capacity(est_out);
    let mut quartet = [0u8; 4];
    let mut q_len = 0usize;
    let mut saw_padding = false;
    let mut saw_any = false;

    for b in input.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if saw_padding {
            return Err(CodecError::Invalid("invalid base64 padding".to_string()));
        }
        quartet[q_len] = b;
        q_len += 1;
        if q_len == 4 {
            saw_any = true;
            let [c0, c1, c2, c3] = quartet;
            let v0 = b64_val(c0)?;
            let v1 = b64_val(c1)?;
            if c2 == b'=' {
                if c3 != b'=' {
                    return Err(CodecError::Invalid("invalid base64 padding".to_string()));
                }
                out.push((v0 << 2) | (v1 >> 4));
                saw_padding = true;
            } else if c3 == b'=' {
                let v2 = b64_val(c2)?;
                out.push((v0 << 2) | (v1 >> 4));
                out.push(((v1 & 0x0f) << 4) | (v2 >> 2));
                saw_padding = true;
            } else {
                let v2 = b64_val(c2)?;
                let v3 = b64_val(c3)?;
                out.push((v0 << 2) | (v1 >> 4));
                out.push(((v1 & 0x0f) << 4) | (v2 >> 2));
                out.push(((v2 & 0x03) << 6) | v3);
            }
            if out.len() > MAX_IMAGE_PAYLOAD_BYTES {
                return Err(CodecError::Invalid(
                    "decoded image exceeds maximum payload size".to_string(),
                ));
            }
            q_len = 0;
        }
    }

    if q_len != 0 {
        return Err(CodecError::Invalid(
            "invalid base64 length (must be multiple of 4)".to_string(),
        ));
    }
    if !saw_any {
        return Err(CodecError::Invalid("empty base64 payload".to_string()));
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
        "image/webp" => Ok("image/webp".to_string()),
        "image/gif" => Ok("image/gif".to_string()),
        other => Err(CodecError::Invalid(format!(
            "unsupported image media_type '{other}' (expected image/png, image/jpeg, image/webp, or image/gif)"
        ))),
    }
}

fn supported_image_format(fmt: ImageFormat) -> Option<(&'static str, &'static str)> {
    match fmt {
        ImageFormat::Png => Some(("image/png", "png")),
        ImageFormat::Jpeg => Some(("image/jpeg", "jpeg")),
        ImageFormat::WebP => Some(("image/webp", "webp")),
        ImageFormat::Gif => Some(("image/gif", "gif")),
        _ => None,
    }
}

fn image_decode_limits() -> Limits {
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_IMAGE_DIM);
    limits.max_image_height = Some(MAX_IMAGE_DIM);
    limits.max_alloc = Some(MAX_IMAGE_PIXELS.saturating_mul(8));
    limits
}

fn probe_image_header(bytes: &[u8]) -> Result<(u32, u32, ImageFormat), CodecError> {
    let mut reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| CodecError::Invalid(format!("failed to read image header: {e}")))?;
    let fmt = reader.format().ok_or_else(|| {
        CodecError::Invalid(
            "unsupported or corrupt image header (expected PNG, JPEG, WebP, or GIF)".to_string(),
        )
    })?;
    if supported_image_format(fmt).is_none() {
        return Err(CodecError::Invalid(format!(
            "unsupported image format '{fmt:?}' (expected PNG, JPEG, WebP, or GIF)"
        )));
    }
    reader.limits(image_decode_limits());
    let (w, h) = reader
        .into_dimensions()
        .map_err(|e| CodecError::Invalid(format!("corrupt or invalid image header: {e}")))?;
    validate_image_dims(w, h)?;
    Ok((w, h, fmt))
}

pub fn validate_image_bytes(bytes: &[u8]) -> Result<(u32, u32, &'static str), CodecError> {
    let (w, h, fmt) = probe_image_header(bytes)?;
    let (media_type, _) = supported_image_format(fmt)
        .ok_or_else(|| CodecError::Invalid("unsupported image format".to_string()))?;
    let mut reader = ImageReader::with_format(Cursor::new(bytes), fmt);
    reader.limits(image_decode_limits());
    let decoded = reader
        .decode()
        .map_err(|e| CodecError::Invalid(format!("corrupt or undecodable image payload: {e}")))?;
    let (dw, dh) = (decoded.width(), decoded.height());
    validate_image_dims(dw, dh)?;
    Ok((w.max(dw), h.max(dh), media_type))
}

pub fn probe_image_dimensions(bytes: &[u8]) -> Result<(u32, u32), CodecError> {
    let (w, h, _) = probe_image_header(bytes)?;
    Ok((w, h))
}

pub fn probe_image_info(bytes: &[u8]) -> Result<(u32, u32, &'static str), CodecError> {
    let (w, h, fmt) = probe_image_header(bytes)?;
    let (_, short) = supported_image_format(fmt)
        .ok_or_else(|| CodecError::Invalid("unsupported image format".to_string()))?;
    Ok((w, h, short))
}

pub fn decode_image_base64(media_type: &str, data: &str) -> Result<ImageAttachment, CodecError> {
    let _ = normalize_image_media_type(media_type)?;
    let bytes = decode_base64(data)?;
    let (_, _, detected_media) = validate_image_bytes(&bytes)?;
    Ok(ImageAttachment {
        media_type: detected_media.to_string(),
        bytes,
    })
}

pub fn parse_data_uri_image(url: &str) -> Result<ImageAttachment, CodecError> {
    let trimmed = url.trim();
    let Some(rest) = trimmed.strip_prefix("data:") else {
        return Err(CodecError::Invalid(
            "image_url must be a base64 data URI (data:image/png|jpeg|webp|gif;base64,...)"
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

pub fn blake3_hex_prefix(bytes: &[u8], hex_chars: usize) -> String {
    let hash = blake3::hash(bytes);
    let full = hash.to_hex();
    let take = hex_chars.min(full.len());
    full[..take].to_string()
}

fn format_byte_size(len: usize) -> String {
    if len >= 1024 * 1024 {
        format!("{:.1} MiB", len as f64 / (1024.0 * 1024.0))
    } else if len >= 1024 {
        format!("{:.1} KiB", len as f64 / 1024.0)
    } else {
        format!("{len} B")
    }
}

pub fn format_image_placeholder(bytes: &[u8], declared_media_type: Option<&str>) -> String {
    let digest = blake3_hex_prefix(bytes, 8);
    let size = format_byte_size(bytes.len());
    match probe_image_info(bytes) {
        Ok((w, h, fmt)) => format!("[image: {w}x{h} {fmt}, {size}, blake3:{digest}]"),
        Err(_) => {
            let fmt = declared_media_type
                .and_then(|m| m.strip_prefix("image/"))
                .unwrap_or("unknown");
            format!("[image: ?x? {fmt}, {size}, blake3:{digest}]")
        }
    }
}

pub fn summarize_data_uri_image(uri: &str) -> String {
    let trimmed = uri.trim();
    if let Some(rest) = trimmed.strip_prefix("data:")
        && let Some((header, payload)) = rest.split_once(',')
    {
        let raw_media = header.split(';').next().unwrap_or("");
        if let Ok(bytes) = decode_base64(payload) {
            return format_image_placeholder(&bytes, Some(raw_media));
        }
        let digest = blake3_hex_prefix(payload.as_bytes(), 8);
        let fmt = raw_media.strip_prefix("image/").unwrap_or("unknown");
        return format!(
            "[image: ?x? {fmt}, {}, blake3:{digest}]",
            format_byte_size(payload.len())
        );
    }
    let digest = blake3_hex_prefix(trimmed.as_bytes(), 8);
    format!(
        "[image: ?x? unknown, {}, blake3:{digest}]",
        format_byte_size(trimmed.len())
    )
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
