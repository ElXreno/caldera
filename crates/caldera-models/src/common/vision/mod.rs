pub mod mistral5;
pub mod qwen3_vl;

pub use mistral5::*;
pub use qwen3_vl::*;

use crate::ModelError;
use crate::backend::{EncodedMedia, MediaInput};
use caldera_cuda::{TransientVramLease, VramBroker};
use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader, Limits};
use std::collections::VecDeque;
use std::io::Cursor;
use std::sync::Arc;

pub const MAX_VISION_IMAGE_PIXELS: u64 = 64 << 20;
pub const MAX_IMAGE_PIXELS: u64 = MAX_VISION_IMAGE_PIXELS;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedImage {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImagePlan {
    pub cols: usize,
    pub rows: usize,
    pub patch_size: usize,
    pub merge_size: usize,
}

impl ImagePlan {
    pub const fn cell_pixels(self) -> usize {
        self.patch_size * self.merge_size
    }

    pub const fn width_px(self) -> usize {
        self.cols * self.cell_pixels()
    }

    pub const fn height_px(self) -> usize {
        self.rows * self.cell_pixels()
    }

    pub const fn grid_x(self) -> usize {
        self.cols * self.merge_size
    }

    pub const fn grid_y(self) -> usize {
        self.rows * self.merge_size
    }

    pub const fn patch_count(self) -> usize {
        self.grid_x() * self.grid_y()
    }

    pub const fn merged_count(self) -> usize {
        self.cols * self.rows
    }

    pub const fn block_rows(self) -> usize {
        self.rows * (self.cols + 1)
    }
}

pub fn plan_image(
    width: usize,
    height: usize,
    image_size: usize,
    patch_size: usize,
    merge_size: usize,
) -> Result<ImagePlan, ModelError> {
    let cell = patch_size * merge_size;
    if width == 0 || height == 0 || cell == 0 || image_size == 0 {
        return Err(ModelError::InvalidConfig(
            "invalid image or encoder geometry".to_string(),
        ));
    }
    let mut fw = width as f64;
    let mut fh = height as f64;
    let img_sz = image_size as f64;
    let ratio = (fh / img_sz).max(fw / img_sz);
    if ratio > 1.0 {
        fw = (fw / ratio).round_ties_even().max(1.0);
        fh = (fh / ratio).round_ties_even().max(1.0);
    }
    let cols = ((fw as usize).saturating_sub(1)) / cell + 1;
    let rows = ((fh as usize).saturating_sub(1)) / cell + 1;
    Ok(ImagePlan {
        cols,
        rows,
        patch_size,
        merge_size,
    })
}

pub fn decode_image_bytes(bytes: &[u8]) -> Result<DecodedImage, ModelError> {
    let mut reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| ModelError::InvalidConfig(format!("failed to read image header: {e}")))?;
    let fmt = reader.format().ok_or_else(|| {
        ModelError::InvalidConfig(
            "unsupported image format (expected PNG, JPEG, WebP, or GIF)".to_string(),
        )
    })?;
    if !matches!(
        fmt,
        ImageFormat::Png | ImageFormat::Jpeg | ImageFormat::WebP | ImageFormat::Gif
    ) {
        return Err(ModelError::InvalidConfig(format!(
            "unsupported image format '{fmt:?}' (expected PNG, JPEG, WebP, or GIF)"
        )));
    }
    let mut limits = Limits::default();
    limits.max_image_width = Some(65_536);
    limits.max_image_height = Some(65_536);
    limits.max_alloc = Some(MAX_IMAGE_PIXELS.saturating_mul(8));
    reader.limits(limits.clone());

    let mut decoder = reader
        .into_decoder()
        .map_err(|e| ModelError::InvalidConfig(format!("invalid image header: {e}")))?;
    let (raw_w, raw_h) = decoder.dimensions();
    if raw_w == 0 || raw_h == 0 || (raw_w as u64).saturating_mul(raw_h as u64) > MAX_IMAGE_PIXELS {
        return Err(ModelError::InvalidConfig(format!(
            "invalid or oversized image dimensions {raw_w}x{raw_h}"
        )));
    }
    decoder
        .set_limits(limits)
        .map_err(|e| ModelError::InvalidConfig(format!("image exceeds decode limits: {e}")))?;
    let orientation = decoder
        .orientation()
        .unwrap_or(image::metadata::Orientation::NoTransforms);
    let mut dyn_img = DynamicImage::from_decoder(decoder)
        .map_err(|e| ModelError::InvalidConfig(format!("corrupt or undecodable image: {e}")))?;
    dyn_img.apply_orientation(orientation);

    let width = dyn_img.width() as usize;
    let height = dyn_img.height() as usize;
    if width == 0 || height == 0 || (width as u64).saturating_mul(height as u64) > MAX_IMAGE_PIXELS
    {
        return Err(ModelError::InvalidConfig(format!(
            "invalid or oversized oriented image dimensions {width}x{height}"
        )));
    }

    let rgb = if dyn_img.color().has_alpha() {
        let rgba = dyn_img.into_rgba8().into_raw();
        let mut out = Vec::with_capacity(width * height * 3);
        for px in rgba.as_chunks::<4>().0 {
            let a = px[3] as i32;
            if a == 255 {
                out.push(px[0]);
                out.push(px[1]);
                out.push(px[2]);
            } else if a == 0 {
                out.extend_from_slice(&[255, 255, 255]);
            } else {
                let inv = 255 - a;
                for &ch in &px[..3] {
                    let t = 255 * inv + (ch as i32) * a + 128;
                    out.push((((t >> 8) + t) >> 8) as u8);
                }
            }
        }
        out
    } else {
        dyn_img.into_rgb8().into_raw()
    };

    Ok(DecodedImage { width, height, rgb })
}

pub fn borrow_vision_transient_workspace(
    broker: &VramBroker,
    required_bytes: usize,
) -> Result<TransientVramLease, ModelError> {
    let slab_bytes = broker.slab_bytes().max(1);
    let n_slabs = required_bytes.max(1).div_ceil(slab_bytes).max(1);
    Ok(broker.borrow_transient(n_slabs)?)
}

#[derive(Debug, Clone)]
pub struct CachedVisionEmbedding {
    pub hash: [u8; 32],
    pub plan: ImagePlan,
    pub hidden_size: usize,
    pub rows_f32: Vec<f32>,
}

impl CachedVisionEmbedding {
    pub fn byte_len(&self) -> usize {
        self.rows_f32.len() * 4
    }

    pub fn to_encoded_media(&self) -> EncodedMedia {
        let token_count = self
            .rows_f32
            .len()
            .checked_div(self.hidden_size)
            .unwrap_or(0);
        EncodedMedia {
            embeddings_f32: self.rows_f32.clone(),
            token_count,
            hidden_size: self.hidden_size,
            mrope_positions: None,
            content_hash: self.hash,
        }
    }
}

pub struct VisionEmbeddingCache {
    max_entries: usize,
    max_bytes: usize,
    cur_bytes: usize,
    entries: VecDeque<Arc<EncodedMedia>>,
    hits: u64,
    misses: u64,
}

impl Default for VisionEmbeddingCache {
    fn default() -> Self {
        Self::new(16, 128 << 20)
    }
}

impl VisionEmbeddingCache {
    pub fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            max_bytes: max_bytes.max(1 << 20),
            cur_bytes: 0,
            entries: VecDeque::new(),
            hits: 0,
            misses: 0,
        }
    }

    pub fn hash_bytes(raw: &[u8]) -> [u8; 32] {
        *blake3::hash(raw).as_bytes()
    }

    pub fn hash_media_input(input: &MediaInput) -> [u8; 32] {
        match input {
            MediaInput::Image { bytes, .. } => Self::hash_bytes(bytes),
            MediaInput::VideoFrames { frames, fps } => {
                let mut h = blake3::Hasher::new();
                h.update(b"caldera.video_frames.v1");
                h.update(&fps.to_bits().to_le_bytes());
                h.update(&(frames.len() as u64).to_le_bytes());
                for frame in frames {
                    h.update(&(frame.len() as u64).to_le_bytes());
                    h.update(frame);
                }
                *h.finalize().as_bytes()
            }
        }
    }

    pub fn get(&mut self, hash: &[u8; 32]) -> Option<Arc<EncodedMedia>> {
        if let Some(pos) = self.entries.iter().position(|e| &e.content_hash == hash) {
            let item = self.entries.remove(pos).expect("checked above");
            self.entries.push_back(Arc::clone(&item));
            self.hits += 1;
            Some(item)
        } else {
            self.misses += 1;
            None
        }
    }

    pub fn insert(&mut self, entry: Arc<EncodedMedia>) {
        let bytes = entry.byte_len();
        if bytes > self.max_bytes {
            return;
        }
        if let Some(pos) = self
            .entries
            .iter()
            .position(|e| e.content_hash == entry.content_hash)
            && let Some(old) = self.entries.remove(pos)
        {
            self.cur_bytes = self.cur_bytes.saturating_sub(old.byte_len());
        }
        while self.entries.len() >= self.max_entries
            || self.cur_bytes.saturating_add(bytes) > self.max_bytes
        {
            if let Some(old) = self.entries.pop_front() {
                self.cur_bytes = self.cur_bytes.saturating_sub(old.byte_len());
            } else {
                break;
            }
        }
        self.cur_bytes = self.cur_bytes.saturating_add(bytes);
        self.entries.push_back(entry);
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.cur_bytes = 0;
    }

    pub fn byte_len(&self) -> usize {
        self.cur_bytes
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn hits(&self) -> u64 {
        self.hits
    }

    pub fn misses(&self) -> u64 {
        self.misses
    }
}

pub struct VisionMediaCache {
    max_entries: usize,
    max_bytes: usize,
    cur_bytes: usize,
    entries: VecDeque<Arc<CachedVisionEmbedding>>,
    hits: u64,
    misses: u64,
}

impl Default for VisionMediaCache {
    fn default() -> Self {
        Self::new(16, 128 << 20)
    }
}

impl VisionMediaCache {
    pub fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            max_bytes: max_bytes.max(1 << 20),
            cur_bytes: 0,
            entries: VecDeque::new(),
            hits: 0,
            misses: 0,
        }
    }

    pub fn hash_bytes(raw: &[u8]) -> [u8; 32] {
        *blake3::hash(raw).as_bytes()
    }

    pub fn get(&mut self, hash: &[u8; 32]) -> Option<Arc<CachedVisionEmbedding>> {
        if let Some(pos) = self.entries.iter().position(|e| &e.hash == hash) {
            let item = self.entries.remove(pos).expect("checked above");
            self.entries.push_back(Arc::clone(&item));
            self.hits += 1;
            Some(item)
        } else {
            self.misses += 1;
            None
        }
    }

    pub fn insert(&mut self, entry: Arc<CachedVisionEmbedding>) {
        let bytes = entry.byte_len();
        if bytes > self.max_bytes {
            return;
        }
        if let Some(pos) = self.entries.iter().position(|e| e.hash == entry.hash)
            && let Some(old) = self.entries.remove(pos)
        {
            self.cur_bytes = self.cur_bytes.saturating_sub(old.byte_len());
        }
        while self.entries.len() >= self.max_entries
            || self.cur_bytes.saturating_add(bytes) > self.max_bytes
        {
            if let Some(old) = self.entries.pop_front() {
                self.cur_bytes = self.cur_bytes.saturating_sub(old.byte_len());
            } else {
                break;
            }
        }
        self.cur_bytes = self.cur_bytes.saturating_add(bytes);
        self.entries.push_back(entry);
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn hits(&self) -> u64 {
        self.hits
    }

    pub fn misses(&self) -> u64 {
        self.misses
    }
}
