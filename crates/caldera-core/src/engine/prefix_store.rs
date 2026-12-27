use crate::EngineError;
use crate::engine::slots::SeqSlotTracker;
use caldera_cuda::TwoSidedSuperblockArena;
use caldera_hal::{BrokerClientId, EvictionTier, HostEvictionCallback, HostMemoryBroker, log_warn};
use caldera_io::{
    DirectUringReader, MISTRAL5_GDP_CHECKPOINT_BYTES, MmapBlob, PrefixParkReader, park_bundle_path,
};
use caldera_kv::{
    BlockHash, KvPageHandle, MISTRAL5_SDSA_TOKENS_PER_PAGE, PagedKvAllocator, PrefixDag,
    PrefixNode, schema_hex8, v3_ckpt_rel_path, v3_page_rel_path,
};
use caldera_models::{ParkedRunningStateBlob, PrefixParkable};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak, mpsc};
use std::thread::{self, JoinHandle};
use std::time::SystemTime;

static V3_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

pub const V3_CKPT_MAGIC: &[u8; 8] = b"CLDV3CKP";
pub const V3_PAGE_MAGIC: &[u8; 8] = b"CLDV3KVP";
pub const V3_CKPT_HEADER_BYTES: usize = 88;
pub const V3_PAGE_HEADER_BYTES: usize = 76;
pub const V3_CHECKSUM_BYTES: usize = 32;
pub const MAX_PARKED_PREFIX_BUNDLES: usize = 64;
pub const V3_RAM_PAGES_DEFAULT_MAX_BYTES: usize = 6 << 30;
pub const V3_RAM_CKPTS_DEFAULT_MAX: usize = 32;
pub const V3_DISK_CKPT_GAP_TOKENS: usize = 8_192;

pub fn sanitize_model_id(model_id: &str) -> String {
    let mut out = String::with_capacity(model_id.len().max(1));
    for (idx, ch) in model_id.chars().enumerate() {
        let ok = ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' || (ch == '.' && idx > 0);
        out.push(if ok { ch } else { '_' });
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        "default_model".to_string()
    } else {
        trimmed.to_string()
    }
}

pub fn v3_model_root(park_dir: &Path, model_id: &str) -> PathBuf {
    park_dir.join(sanitize_model_id(model_id))
}

pub fn v3_page_path(
    park_dir: &Path,
    model_id: &str,
    schema_hash: &[u8; 32],
    page_hash: &BlockHash,
) -> PathBuf {
    v3_model_root(park_dir, model_id).join(v3_page_rel_path(schema_hash, page_hash))
}

pub fn v3_ckpt_path(
    park_dir: &Path,
    model_id: &str,
    schema_hash: &[u8; 32],
    tip_hash: &BlockHash,
) -> PathBuf {
    v3_model_root(park_dir, model_id).join(v3_ckpt_rel_path(schema_hash, tip_hash))
}

pub fn parse_hex_hash(hex: &str) -> Option<BlockHash> {
    if hex.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).ok()?;
    }
    Some(BlockHash(out))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct V3CheckpointHeader {
    pub schema_hash: [u8; 32],
    pub model_id_hash: [u8; 32],
    pub page_tokens: usize,
    pub token_count: usize,
    pub page_hashes: Vec<BlockHash>,
    pub running_state_bytes: usize,
}

pub fn encode_v3_ckpt_bytes(
    schema_hash: &[u8; 32],
    model_id_hash: &[u8; 32],
    page_tokens: u32,
    token_count: u32,
    page_hashes: &[BlockHash],
    running_state_payload: &[u8],
) -> Vec<u8> {
    let num_pages = page_hashes.len() as u32;
    let rs_len = running_state_payload.len() as u32;
    let total = V3_CKPT_HEADER_BYTES
        + page_hashes.len() * 32
        + running_state_payload.len()
        + V3_CHECKSUM_BYTES;
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(V3_CKPT_MAGIC);
    out.extend_from_slice(schema_hash);
    out.extend_from_slice(model_id_hash);
    out.extend_from_slice(&page_tokens.to_le_bytes());
    out.extend_from_slice(&token_count.to_le_bytes());
    out.extend_from_slice(&num_pages.to_le_bytes());
    out.extend_from_slice(&rs_len.to_le_bytes());
    for h in page_hashes {
        out.extend_from_slice(&h.0);
    }
    out.extend_from_slice(running_state_payload);
    let checksum = BlockHash::hash_bytes(&out);
    out.extend_from_slice(&checksum);
    out
}

pub fn decode_v3_ckpt_bytes(
    data: &[u8],
    expected_schema_hash: Option<&[u8; 32]>,
    expected_model_id_hash: Option<&[u8; 32]>,
    expected_page_tokens: Option<usize>,
) -> Option<(V3CheckpointHeader, Vec<u8>)> {
    if data.len() < V3_CKPT_HEADER_BYTES + V3_CHECKSUM_BYTES || &data[0..8] != V3_CKPT_MAGIC {
        return None;
    }
    let payload_end = data.len() - V3_CHECKSUM_BYTES;
    let checksum = BlockHash::hash_bytes(&data[..payload_end]);
    if checksum.as_slice() != &data[payload_end..] {
        return None;
    }
    let schema_hash: [u8; 32] = data[8..40].try_into().ok()?;
    let model_id_hash: [u8; 32] = data[40..72].try_into().ok()?;
    if let Some(exp_s) = expected_schema_hash
        && &schema_hash != exp_s
    {
        return None;
    }
    if let Some(exp_m) = expected_model_id_hash
        && &model_id_hash != exp_m
    {
        return None;
    }
    let page_tokens = u32::from_le_bytes(data[72..76].try_into().ok()?) as usize;
    let token_count = u32::from_le_bytes(data[76..80].try_into().ok()?) as usize;
    let num_pages = u32::from_le_bytes(data[80..84].try_into().ok()?) as usize;
    let running_state_bytes = u32::from_le_bytes(data[84..88].try_into().ok()?) as usize;
    if page_tokens == 0 || num_pages == 0 || token_count != num_pages.checked_mul(page_tokens)? {
        return None;
    }
    if let Some(exp_pt) = expected_page_tokens
        && page_tokens != exp_pt
    {
        return None;
    }
    let hashes_end = V3_CKPT_HEADER_BYTES.checked_add(num_pages.checked_mul(32)?)?;
    if hashes_end.checked_add(running_state_bytes)? != payload_end {
        return None;
    }
    let mut page_hashes = Vec::with_capacity(num_pages);
    for &arr in data[V3_CKPT_HEADER_BYTES..hashes_end].as_chunks::<32>().0 {
        page_hashes.push(BlockHash(arr));
    }
    let running_state = data[hashes_end..payload_end].to_vec();
    Some((
        V3CheckpointHeader {
            schema_hash,
            model_id_hash,
            page_tokens,
            token_count,
            page_hashes,
            running_state_bytes,
        },
        running_state,
    ))
}

pub fn encode_v3_page_bytes(
    schema_hash: &[u8; 32],
    page_hash: &BlockHash,
    payload: &[u8],
) -> Vec<u8> {
    let total = V3_PAGE_HEADER_BYTES + payload.len() + V3_CHECKSUM_BYTES;
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(V3_PAGE_MAGIC);
    out.extend_from_slice(schema_hash);
    out.extend_from_slice(&page_hash.0);
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
    let checksum = BlockHash::hash_bytes(&out);
    out.extend_from_slice(&checksum);
    out
}

pub fn decode_v3_page_bytes(
    data: &[u8],
    expected_schema_hash: &[u8; 32],
    expected_page_hash: &BlockHash,
) -> Option<Vec<u8>> {
    if data.len() < V3_PAGE_HEADER_BYTES + V3_CHECKSUM_BYTES || &data[0..8] != V3_PAGE_MAGIC {
        return None;
    }
    let payload_end = data.len() - V3_CHECKSUM_BYTES;
    let checksum = BlockHash::hash_bytes(&data[..payload_end]);
    if checksum.as_slice() != &data[payload_end..] {
        return None;
    }
    if &data[8..40] != expected_schema_hash || &data[40..72] != expected_page_hash.0.as_slice() {
        return None;
    }
    let payload_len = u32::from_le_bytes(data[72..76].try_into().ok()?) as usize;
    if V3_PAGE_HEADER_BYTES.checked_add(payload_len)? != payload_end {
        return None;
    }
    Some(data[V3_PAGE_HEADER_BYTES..payload_end].to_vec())
}

fn write_atomic_synced_with<F>(path: &Path, write_fn: F) -> std::io::Result<()>
where
    F: FnOnce(&mut std::fs::File) -> std::io::Result<()>,
{
    let parent = path.parent().ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "missing parent directory")
    })?;
    std::fs::create_dir_all(parent)?;
    let file_name = path.file_name().and_then(|s| s.to_str()).unwrap_or("v3");
    let seq = V3_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = parent.join(format!("{file_name}.{}.{seq}.tmp", std::process::id()));
    let write_res = (|| -> std::io::Result<()> {
        let mut f = std::fs::File::create(&tmp)?;
        write_fn(&mut f)?;
        f.sync_all()?;
        caldera_hal::advise_file_dontneed(&f);
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    if let Ok(dir_fd) = std::fs::File::open(parent) {
        let _ = dir_fd.sync_all();
    }
    Ok(())
}

pub fn write_file_atomic_synced(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    write_atomic_synced_with(path, |f| f.write_all(bytes))
}

fn write_v3_page_atomic_synced(
    path: &Path,
    schema_hash: &[u8; 32],
    page_hash: &BlockHash,
    payload: &[u8],
) -> std::io::Result<()> {
    use std::io::Write;
    let payload_len = u32::try_from(payload.len()).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "v3 page payload exceeds u32 length",
        )
    })?;
    let mut hdr = [0u8; V3_PAGE_HEADER_BYTES];
    hdr[0..8].copy_from_slice(V3_PAGE_MAGIC);
    hdr[8..40].copy_from_slice(schema_hash);
    hdr[40..72].copy_from_slice(&page_hash.0);
    hdr[72..76].copy_from_slice(&payload_len.to_le_bytes());
    let mut hasher = blake3::Hasher::new();
    hasher.update(&hdr);
    hasher.update(payload);
    let checksum = hasher.finalize();
    write_atomic_synced_with(path, |f| {
        f.write_all(&hdr)?;
        f.write_all(payload)?;
        f.write_all(checksum.as_bytes())
    })
}

fn write_v3_ckpt_atomic_synced(
    path: &Path,
    schema_hash: &[u8; 32],
    model_id_hash: &[u8; 32],
    page_tokens: u32,
    token_count: u32,
    page_hashes: &[BlockHash],
    running_state_payload: &[u8],
) -> std::io::Result<()> {
    use std::io::Write;
    let num_pages = u32::try_from(page_hashes.len()).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "v3 ckpt page count exceeds u32",
        )
    })?;
    let rs_len = u32::try_from(running_state_payload.len()).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "v3 ckpt running state exceeds u32",
        )
    })?;
    let mut hdr = Vec::with_capacity(V3_CKPT_HEADER_BYTES + page_hashes.len() * 32);
    hdr.extend_from_slice(V3_CKPT_MAGIC);
    hdr.extend_from_slice(schema_hash);
    hdr.extend_from_slice(model_id_hash);
    hdr.extend_from_slice(&page_tokens.to_le_bytes());
    hdr.extend_from_slice(&token_count.to_le_bytes());
    hdr.extend_from_slice(&num_pages.to_le_bytes());
    hdr.extend_from_slice(&rs_len.to_le_bytes());
    for h in page_hashes {
        hdr.extend_from_slice(&h.0);
    }
    let mut hasher = blake3::Hasher::new();
    hasher.update(&hdr);
    hasher.update(running_state_payload);
    let checksum = hasher.finalize();
    write_atomic_synced_with(path, |f| {
        f.write_all(&hdr)?;
        f.write_all(running_state_payload)?;
        f.write_all(checksum.as_bytes())
    })
}

fn stream_hash_exact(
    f: &mut std::fs::File,
    mut remaining: usize,
    hasher: &mut blake3::Hasher,
) -> std::io::Result<()> {
    use std::io::Read;
    let mut scratch = [0u8; 64 * 1024];
    while remaining > 0 {
        let want = remaining.min(scratch.len());
        f.read_exact(&mut scratch[..want])?;
        hasher.update(&scratch[..want]);
        remaining -= want;
    }
    Ok(())
}

fn read_v3_page_file(
    path: &Path,
    expected_schema_hash: &[u8; 32],
    expected_page_hash: &BlockHash,
    load_payload: bool,
) -> Option<Option<MmapBlob>> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).ok()?;
    let file_len = usize::try_from(f.metadata().ok()?.len()).ok()?;
    if file_len < V3_PAGE_HEADER_BYTES + V3_CHECKSUM_BYTES {
        caldera_hal::advise_file_dontneed(&f);
        return None;
    }
    let mut hdr = [0u8; V3_PAGE_HEADER_BYTES];
    if f.read_exact(&mut hdr).is_err() {
        caldera_hal::advise_file_dontneed(&f);
        return None;
    }
    if &hdr[0..8] != V3_PAGE_MAGIC
        || &hdr[8..40] != expected_schema_hash
        || &hdr[40..72] != expected_page_hash.0.as_slice()
    {
        caldera_hal::advise_file_dontneed(&f);
        return None;
    }
    let payload_len = u32::from_le_bytes(hdr[72..76].try_into().ok()?) as usize;
    let expected_total = V3_PAGE_HEADER_BYTES
        .checked_add(payload_len)?
        .checked_add(V3_CHECKSUM_BYTES)?;
    if file_len != expected_total {
        caldera_hal::advise_file_dontneed(&f);
        return None;
    }
    let mut hasher = blake3::Hasher::new();
    hasher.update(&hdr);
    let blob = if load_payload {
        let mut b = MmapBlob::alloc_zeroed(payload_len).ok()?;
        if f.read_exact(b.as_mut_slice()).is_err() {
            caldera_hal::advise_file_dontneed(&f);
            return None;
        }
        hasher.update(b.as_slice());
        Some(b)
    } else {
        if stream_hash_exact(&mut f, payload_len, &mut hasher).is_err() {
            caldera_hal::advise_file_dontneed(&f);
            return None;
        }
        None
    };
    let mut trailing = [0u8; V3_CHECKSUM_BYTES];
    if f.read_exact(&mut trailing).is_err() {
        caldera_hal::advise_file_dontneed(&f);
        return None;
    }
    let mut extra = [0u8; 1];
    let at_eof = matches!(f.read(&mut extra), Ok(0));
    caldera_hal::advise_file_dontneed(&f);
    if !at_eof || hasher.finalize().as_bytes() != &trailing {
        return None;
    }
    Some(blob)
}

fn verify_v3_page_file(
    path: &Path,
    expected_schema_hash: &[u8; 32],
    expected_page_hash: &BlockHash,
) -> bool {
    read_v3_page_file(path, expected_schema_hash, expected_page_hash, false).is_some()
}

fn read_v3_page_file_to_blob(
    path: &Path,
    expected_schema_hash: &[u8; 32],
    expected_page_hash: &BlockHash,
) -> Option<MmapBlob> {
    read_v3_page_file(path, expected_schema_hash, expected_page_hash, true).flatten()
}

fn read_v3_ckpt_file(
    path: &Path,
    expected_schema_hash: Option<&[u8; 32]>,
    expected_model_id_hash: Option<&[u8; 32]>,
    expected_page_tokens: Option<usize>,
    load_payload: bool,
) -> Option<(V3CheckpointHeader, Option<MmapBlob>)> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).ok()?;
    let file_len = usize::try_from(f.metadata().ok()?.len()).ok()?;
    if file_len < V3_CKPT_HEADER_BYTES + V3_CHECKSUM_BYTES {
        caldera_hal::advise_file_dontneed(&f);
        return None;
    }
    let mut hdr = [0u8; V3_CKPT_HEADER_BYTES];
    if f.read_exact(&mut hdr).is_err() {
        caldera_hal::advise_file_dontneed(&f);
        return None;
    }
    if &hdr[0..8] != V3_CKPT_MAGIC {
        caldera_hal::advise_file_dontneed(&f);
        return None;
    }
    let schema_hash: [u8; 32] = hdr[8..40].try_into().ok()?;
    let model_id_hash: [u8; 32] = hdr[40..72].try_into().ok()?;
    if let Some(exp_s) = expected_schema_hash
        && &schema_hash != exp_s
    {
        caldera_hal::advise_file_dontneed(&f);
        return None;
    }
    if let Some(exp_m) = expected_model_id_hash
        && &model_id_hash != exp_m
    {
        caldera_hal::advise_file_dontneed(&f);
        return None;
    }
    let page_tokens = u32::from_le_bytes(hdr[72..76].try_into().ok()?) as usize;
    let token_count = u32::from_le_bytes(hdr[76..80].try_into().ok()?) as usize;
    let num_pages = u32::from_le_bytes(hdr[80..84].try_into().ok()?) as usize;
    let running_state_bytes = u32::from_le_bytes(hdr[84..88].try_into().ok()?) as usize;
    if page_tokens == 0 || num_pages == 0 || token_count != num_pages.checked_mul(page_tokens)? {
        caldera_hal::advise_file_dontneed(&f);
        return None;
    }
    if let Some(exp_pt) = expected_page_tokens
        && page_tokens != exp_pt
    {
        caldera_hal::advise_file_dontneed(&f);
        return None;
    }
    let hashes_bytes = num_pages.checked_mul(32)?;
    let expected_total = V3_CKPT_HEADER_BYTES
        .checked_add(hashes_bytes)?
        .checked_add(running_state_bytes)?
        .checked_add(V3_CHECKSUM_BYTES)?;
    if file_len != expected_total {
        caldera_hal::advise_file_dontneed(&f);
        return None;
    }
    let mut hashes_raw = vec![0u8; hashes_bytes];
    if f.read_exact(&mut hashes_raw).is_err() {
        caldera_hal::advise_file_dontneed(&f);
        return None;
    }
    let mut hasher = blake3::Hasher::new();
    hasher.update(&hdr);
    hasher.update(&hashes_raw);
    let blob = if load_payload {
        let mut b = MmapBlob::alloc_zeroed(running_state_bytes).ok()?;
        if f.read_exact(b.as_mut_slice()).is_err() {
            caldera_hal::advise_file_dontneed(&f);
            return None;
        }
        hasher.update(b.as_slice());
        Some(b)
    } else {
        if stream_hash_exact(&mut f, running_state_bytes, &mut hasher).is_err() {
            caldera_hal::advise_file_dontneed(&f);
            return None;
        }
        None
    };
    let mut trailing = [0u8; V3_CHECKSUM_BYTES];
    if f.read_exact(&mut trailing).is_err() {
        caldera_hal::advise_file_dontneed(&f);
        return None;
    }
    let mut extra = [0u8; 1];
    let at_eof = matches!(f.read(&mut extra), Ok(0));
    caldera_hal::advise_file_dontneed(&f);
    if !at_eof || hasher.finalize().as_bytes() != &trailing {
        return None;
    }
    let mut page_hashes = Vec::with_capacity(num_pages);
    for &arr in hashes_raw.as_chunks::<32>().0 {
        page_hashes.push(BlockHash(arr));
    }
    Some((
        V3CheckpointHeader {
            schema_hash,
            model_id_hash,
            page_tokens,
            token_count,
            page_hashes,
            running_state_bytes,
        },
        blob,
    ))
}

pub enum V3ParkWriteOp {
    WritePage {
        path: PathBuf,
        schema_hash: [u8; 32],
        hash: BlockHash,
        bytes: Arc<MmapBlob>,
    },
    WriteCkpt {
        path: PathBuf,
        schema_hash: [u8; 32],
        model_id_hash: [u8; 32],
        page_tokens: u32,
        token_count: u32,
        page_hashes: Vec<BlockHash>,
        running_state: Arc<MmapBlob>,
    },
    RemoveFile(PathBuf),
    Flush(mpsc::SyncSender<()>),
}

pub struct V3ParkWriter {
    tx: Option<mpsc::Sender<V3ParkWriteOp>>,
    thread: Option<JoinHandle<()>>,
}

impl V3ParkWriter {
    pub fn start() -> Self {
        let (tx, rx) = mpsc::channel::<V3ParkWriteOp>();
        let thread = thread::Builder::new()
            .name("caldera-v3-park".to_string())
            .spawn(move || {
                while let Ok(op) = rx.recv() {
                    match op {
                        V3ParkWriteOp::WritePage {
                            path,
                            schema_hash,
                            hash,
                            bytes,
                        } => {
                            if path.is_file() && verify_v3_page_file(&path, &schema_hash, &hash) {
                                continue;
                            }
                            if let Err(e) = write_v3_page_atomic_synced(
                                &path,
                                &schema_hash,
                                &hash,
                                bytes.as_slice(),
                            ) {
                                log_warn(
                                    "park",
                                    &format!("v3 page write failed {}: {e}", path.display()),
                                );
                            }
                        }
                        V3ParkWriteOp::WriteCkpt {
                            path,
                            schema_hash,
                            model_id_hash,
                            page_tokens,
                            token_count,
                            page_hashes,
                            running_state,
                        } => {
                            if let Err(e) = write_v3_ckpt_atomic_synced(
                                &path,
                                &schema_hash,
                                &model_id_hash,
                                page_tokens,
                                token_count,
                                &page_hashes,
                                running_state.as_slice(),
                            ) {
                                log_warn(
                                    "park",
                                    &format!("v3 ckpt write failed {}: {e}", path.display()),
                                );
                            }
                        }
                        V3ParkWriteOp::RemoveFile(path) => {
                            if let Err(e) = std::fs::remove_file(&path)
                                && e.kind() != std::io::ErrorKind::NotFound
                            {
                                log_warn(
                                    "park",
                                    &format!("v3 remove failed {}: {e}", path.display()),
                                );
                            }
                        }
                        V3ParkWriteOp::Flush(done) => {
                            let _ = done.send(());
                        }
                    }
                }
            })
            .ok();
        Self {
            tx: Some(tx),
            thread,
        }
    }

    pub fn enqueue(&self, op: V3ParkWriteOp) {
        if let Some(ref tx) = self.tx {
            let _ = tx.send(op);
        }
    }

    pub fn flush(&self) {
        if let Some(ref tx) = self.tx {
            let (done_tx, done_rx) = mpsc::sync_channel(1);
            if tx.send(V3ParkWriteOp::Flush(done_tx)).is_ok() {
                let _ = done_rx.recv();
            }
        }
    }
}

impl Drop for V3ParkWriter {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

struct V3RamPage {
    bytes: Arc<MmapBlob>,
    last_used: u64,
}

struct V3RamCkpt {
    token_count: usize,
    page_hashes: Vec<BlockHash>,
    running_state: Arc<MmapBlob>,
    last_used: u64,
}

#[derive(Clone)]
pub struct V3DiskCkpt {
    pub path: PathBuf,
    pub token_count: usize,
    pub page_hashes: Vec<BlockHash>,
    pub last_used: u64,
}

#[derive(Debug, Clone)]
pub struct ParkedV3Hit {
    pub tip_hash: BlockHash,
    pub token_count: usize,
    pub page_hashes: Vec<BlockHash>,
}

struct V3StoreInner {
    ram_pages: HashMap<BlockHash, V3RamPage>,
    ram_pages_bytes: usize,
    ram_ckpts: HashMap<BlockHash, V3RamCkpt>,
    ram_ckpts_bytes: usize,
    disk_ckpts: HashMap<BlockHash, V3DiskCkpt>,
    disk_page_refs: HashMap<BlockHash, usize>,
    protected_pages: HashMap<BlockHash, usize>,
    lru_clock: u64,
    max_ram_pages_bytes: usize,
    max_ram_ckpts: usize,
    max_disk_ckpts: usize,
    last_disk_park_len: Vec<usize>,
}

impl V3StoreInner {
    fn empty(max_ram_pages_bytes: usize, max_ram_ckpts: usize, max_disk_ckpts: usize) -> Self {
        Self {
            ram_pages: HashMap::new(),
            ram_pages_bytes: 0,
            ram_ckpts: HashMap::new(),
            ram_ckpts_bytes: 0,
            disk_ckpts: HashMap::new(),
            disk_page_refs: HashMap::new(),
            protected_pages: HashMap::new(),
            lru_clock: 0,
            max_ram_pages_bytes,
            max_ram_ckpts: max_ram_ckpts.max(1),
            max_disk_ckpts: max_disk_ckpts.max(1),
            last_disk_park_len: Vec::new(),
        }
    }

    fn last_disk_park_len(&self, seq_slot: usize) -> usize {
        self.last_disk_park_len.get(seq_slot).copied().unwrap_or(0)
    }

    fn set_last_disk_park_len(&mut self, seq_slot: usize, len: usize) {
        if seq_slot >= self.last_disk_park_len.len() {
            self.last_disk_park_len.resize(seq_slot + 1, 0);
        }
        self.last_disk_park_len[seq_slot] = len;
    }

    fn current_ram_bytes(&self) -> usize {
        self.ram_pages_bytes.saturating_add(self.ram_ckpts_bytes)
    }

    fn is_page_protected(&self, hash: &BlockHash, extra: Option<&HashSet<BlockHash>>) -> bool {
        self.protected_pages.get(hash).copied().unwrap_or(0) > 0
            || extra.is_some_and(|s| s.contains(hash))
    }

    fn pin_pages(&mut self, hashes: &[BlockHash]) {
        for &h in hashes {
            *self.protected_pages.entry(h).or_insert(0) += 1;
        }
    }

    fn unpin_pages(&mut self, hashes: &[BlockHash]) {
        for &h in hashes {
            let remove = if let Some(cnt) = self.protected_pages.get_mut(&h) {
                *cnt = cnt.saturating_sub(1);
                *cnt == 0
            } else {
                false
            };
            if remove {
                self.protected_pages.remove(&h);
            }
        }
    }

    fn prune_orphaned_ram_ckpts(&mut self, evicted_pages: &[BlockHash]) -> usize {
        let mut freed_ckpt_bytes = 0usize;
        let disk_refs = &self.disk_page_refs;
        let ram_pages = &self.ram_pages;
        self.ram_ckpts.retain(|_, ckpt| {
            let missing = ckpt.page_hashes.iter().any(|ph| {
                evicted_pages.contains(ph)
                    && !ram_pages.contains_key(ph)
                    && !disk_refs.contains_key(ph)
            });
            if missing {
                freed_ckpt_bytes = freed_ckpt_bytes.saturating_add(ckpt.running_state.len());
                false
            } else {
                true
            }
        });
        self.ram_ckpts_bytes = self.ram_ckpts_bytes.saturating_sub(freed_ckpt_bytes);
        freed_ckpt_bytes
    }

    fn insert_ram_page_protected(
        &mut self,
        hash: BlockHash,
        bytes: Arc<MmapBlob>,
        clock: u64,
        protected: Option<&HashSet<BlockHash>>,
    ) {
        if let Some(existing) = self.ram_pages.get_mut(&hash) {
            existing.last_used = clock;
            return;
        }
        let sz = bytes.len();
        let mut evicted_keys: Vec<BlockHash> = Vec::new();
        while self.ram_pages_bytes.saturating_add(sz) > self.max_ram_pages_bytes
            && !self.ram_pages.is_empty()
        {
            let candidate = self
                .ram_pages
                .iter()
                .filter(|(k, _)| !self.is_page_protected(k, protected))
                .min_by_key(|(_, e)| e.last_used)
                .map(|(k, _)| *k);
            if let Some(evict_key) = candidate
                && let Some(old) = self.ram_pages.remove(&evict_key)
            {
                self.ram_pages_bytes = self.ram_pages_bytes.saturating_sub(old.bytes.len());
                evicted_keys.push(evict_key);
            } else {
                break;
            }
        }
        if !evicted_keys.is_empty() {
            let _ = self.prune_orphaned_ram_ckpts(&evicted_keys);
        }
        if self.ram_pages_bytes.saturating_add(sz) <= self.max_ram_pages_bytes {
            self.ram_pages_bytes += sz;
            self.ram_pages.insert(
                hash,
                V3RamPage {
                    bytes,
                    last_used: clock,
                },
            );
        }
    }

    fn insert_ram_ckpt(
        &mut self,
        tip_hash: BlockHash,
        token_count: usize,
        page_hashes: Vec<BlockHash>,
        running_state: Arc<MmapBlob>,
        clock: u64,
    ) {
        if let Some(existing) = self.ram_ckpts.get_mut(&tip_hash) {
            existing.last_used = clock;
            return;
        }
        while self.ram_ckpts.len() >= self.max_ram_ckpts {
            let candidate = self
                .ram_ckpts
                .iter()
                .filter(|(_, c)| {
                    !c.page_hashes
                        .iter()
                        .any(|ph| self.is_page_protected(ph, None))
                })
                .min_by_key(|(_, e)| e.last_used)
                .map(|(k, _)| *k)
                .or_else(|| {
                    self.ram_ckpts
                        .iter()
                        .min_by_key(|(_, e)| e.last_used)
                        .map(|(k, _)| *k)
                });
            if let Some(evict_key) = candidate
                && let Some(old) = self.ram_ckpts.remove(&evict_key)
            {
                self.ram_ckpts_bytes = self.ram_ckpts_bytes.saturating_sub(old.running_state.len());
            } else {
                break;
            }
        }
        self.ram_ckpts_bytes = self.ram_ckpts_bytes.saturating_add(running_state.len());
        self.ram_ckpts.insert(
            tip_hash,
            V3RamCkpt {
                token_count,
                page_hashes,
                running_state,
                last_used: clock,
            },
        );
    }

    fn evict_ram_bytes(&mut self, target_bytes: usize) -> usize {
        if target_bytes == 0 || (self.ram_pages.is_empty() && self.ram_ckpts.is_empty()) {
            return 0;
        }
        let mut freed = 0usize;
        let mut evicted_keys = Vec::new();
        while freed < target_bytes && !self.ram_pages.is_empty() {
            let candidate = self
                .ram_pages
                .iter()
                .filter(|(k, _)| !self.is_page_protected(k, None))
                .min_by_key(|(_, e)| e.last_used)
                .map(|(k, _)| *k);
            if let Some(evict_key) = candidate
                && let Some(old) = self.ram_pages.remove(&evict_key)
            {
                let sz = old.bytes.len();
                self.ram_pages_bytes = self.ram_pages_bytes.saturating_sub(sz);
                freed = freed.saturating_add(sz);
                evicted_keys.push(evict_key);
            } else {
                break;
            }
        }
        if !evicted_keys.is_empty() {
            freed = freed.saturating_add(self.prune_orphaned_ram_ckpts(&evicted_keys));
        }
        while freed < target_bytes && !self.ram_ckpts.is_empty() {
            let candidate = self
                .ram_ckpts
                .iter()
                .filter(|(_, c)| {
                    !c.page_hashes
                        .iter()
                        .any(|ph| self.is_page_protected(ph, None))
                })
                .min_by_key(|(_, e)| e.last_used)
                .map(|(k, _)| *k);
            if let Some(evict_key) = candidate
                && let Some(old) = self.ram_ckpts.remove(&evict_key)
            {
                let sz = old.running_state.len();
                self.ram_ckpts_bytes = self.ram_ckpts_bytes.saturating_sub(sz);
                freed = freed.saturating_add(sz);
            } else {
                break;
            }
        }
        freed
    }
}

struct V3PrefixRamEvictor {
    inner: Weak<Mutex<V3StoreInner>>,
}

impl HostEvictionCallback for V3PrefixRamEvictor {
    fn current_bytes(&self) -> usize {
        self.inner.upgrade().map_or(0, |m| {
            m.lock()
                .unwrap_or_else(|e| e.into_inner())
                .current_ram_bytes()
        })
    }

    fn evict_bytes(&self, target_bytes: usize) -> usize {
        self.inner.upgrade().map_or(0, |m| {
            m.lock()
                .unwrap_or_else(|e| e.into_inner())
                .evict_ram_bytes(target_bytes)
        })
    }
}

struct PagesPinGuard<'a> {
    store: &'a V3PagedPrefixStore,
    hashes: Vec<BlockHash>,
}

impl Drop for PagesPinGuard<'_> {
    fn drop(&mut self) {
        let mut guard = self.store.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.unpin_pages(&self.hashes);
    }
}

pub struct V3PagedPrefixStore {
    model_id: String,
    model_id_hash: [u8; 32],
    schema_hash: [u8; 32],
    page_tokens: usize,
    park_dir: Option<PathBuf>,
    writer: Option<V3ParkWriter>,
    inner: Arc<Mutex<V3StoreInner>>,
    broker_reg: Option<(Arc<HostMemoryBroker>, BrokerClientId)>,
}

impl V3PagedPrefixStore {
    pub fn new(
        model_id: &str,
        schema_hash: [u8; 32],
        page_tokens: usize,
        park_dir: Option<PathBuf>,
        host_broker: Option<Arc<HostMemoryBroker>>,
    ) -> Self {
        Self::with_limits(
            model_id,
            schema_hash,
            page_tokens,
            park_dir,
            host_broker,
            V3_RAM_PAGES_DEFAULT_MAX_BYTES,
            V3_RAM_CKPTS_DEFAULT_MAX,
            MAX_PARKED_PREFIX_BUNDLES,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_limits(
        model_id: &str,
        schema_hash: [u8; 32],
        page_tokens: usize,
        park_dir: Option<PathBuf>,
        host_broker: Option<Arc<HostMemoryBroker>>,
        max_ram_pages_bytes: usize,
        max_ram_ckpts: usize,
        max_disk_ckpts: usize,
    ) -> Self {
        let model_id_hash = BlockHash::hash_bytes(model_id.as_bytes());
        let state = if let Some(ref dir) = park_dir {
            Self::scan_dir_state(
                dir,
                model_id,
                &model_id_hash,
                &schema_hash,
                page_tokens,
                max_ram_pages_bytes,
                max_ram_ckpts,
                max_disk_ckpts,
            )
        } else {
            V3StoreInner::empty(max_ram_pages_bytes, max_ram_ckpts, max_disk_ckpts)
        };
        let inner = Arc::new(Mutex::new(state));
        let broker_reg = host_broker.map(|broker| {
            let cb = Arc::new(V3PrefixRamEvictor {
                inner: Arc::downgrade(&inner),
            });
            let id = broker.register_client(
                EvictionTier::PrefixRam,
                &format!("v3-prefix:{}", sanitize_model_id(model_id)),
                cb,
            );
            (broker, id)
        });
        let writer = park_dir.as_ref().map(|_| V3ParkWriter::start());
        Self {
            model_id: model_id.to_string(),
            model_id_hash,
            schema_hash,
            page_tokens: page_tokens.max(1),
            park_dir,
            writer,
            inner,
            broker_reg,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn scan_dir_state(
        park_dir: &Path,
        model_id: &str,
        model_id_hash: &[u8; 32],
        schema_hash: &[u8; 32],
        page_tokens: usize,
        max_ram_pages_bytes: usize,
        max_ram_ckpts: usize,
        max_disk_ckpts: usize,
    ) -> V3StoreInner {
        let mut store = V3StoreInner::empty(max_ram_pages_bytes, max_ram_ckpts, max_disk_ckpts);
        let hex8 = schema_hex8(schema_hash);
        let model_root = v3_model_root(park_dir, model_id);
        let ckpts_dir = model_root.join("v3").join("ckpts").join(&hex8);
        let pages_dir = model_root.join("v3").join("pages").join(&hex8);

        if let Ok(rd) = std::fs::read_dir(&ckpts_dir) {
            let mut candidates: Vec<(SystemTime, PathBuf)> = Vec::new();
            for entry in rd.flatten() {
                let path = entry.path();
                let ext = path.extension().and_then(|e| e.to_str());
                if ext == Some("tmp") {
                    let _ = std::fs::remove_file(&path);
                    continue;
                }
                if ext != Some("ckpt") {
                    continue;
                }
                let Ok(meta) = entry.metadata() else {
                    continue;
                };
                if !meta.is_file() {
                    continue;
                }
                let mtime = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
                candidates.push((mtime, path));
            }
            candidates.sort_by_key(|a| std::cmp::Reverse(a.0));

            let mut verified_pages: HashSet<BlockHash> = HashSet::new();
            let mut corrupt_pages: HashSet<BlockHash> = HashSet::new();
            let mut valid: Vec<(BlockHash, PathBuf, usize, Vec<BlockHash>)> = Vec::new();

            for (_, path) in candidates {
                if valid.len() >= store.max_disk_ckpts {
                    let _ = std::fs::remove_file(&path);
                    continue;
                }
                let Some((hdr, _)) = read_v3_ckpt_file(
                    &path,
                    Some(schema_hash),
                    Some(model_id_hash),
                    Some(page_tokens),
                    false,
                ) else {
                    let _ = std::fs::remove_file(&path);
                    continue;
                };
                let Some(&tip_hash) = hdr.page_hashes.last() else {
                    let _ = std::fs::remove_file(&path);
                    continue;
                };
                if v3_ckpt_path(park_dir, model_id, schema_hash, &tip_hash) != path {
                    let _ = std::fs::remove_file(&path);
                    continue;
                }
                let mut all_pages_ok = true;
                for &ph in &hdr.page_hashes {
                    if verified_pages.contains(&ph) {
                        continue;
                    }
                    if corrupt_pages.contains(&ph) {
                        all_pages_ok = false;
                        break;
                    }
                    let ppath = v3_page_path(park_dir, model_id, schema_hash, &ph);
                    let page_ok = verify_v3_page_file(&ppath, schema_hash, &ph);
                    if page_ok {
                        verified_pages.insert(ph);
                    } else {
                        let _ = std::fs::remove_file(&ppath);
                        corrupt_pages.insert(ph);
                        all_pages_ok = false;
                        break;
                    }
                }
                if !all_pages_ok {
                    let _ = std::fs::remove_file(&path);
                    continue;
                }
                valid.push((tip_hash, path, hdr.token_count, hdr.page_hashes));
            }

            for (tip_hash, path, token_count, page_hashes) in valid.into_iter().rev() {
                if store.disk_ckpts.contains_key(&tip_hash) {
                    continue;
                }
                store.lru_clock += 1;
                for &ph in &page_hashes {
                    *store.disk_page_refs.entry(ph).or_insert(0) += 1;
                }
                store.disk_ckpts.insert(
                    tip_hash,
                    V3DiskCkpt {
                        path,
                        token_count,
                        page_hashes,
                        last_used: store.lru_clock,
                    },
                );
            }
        }

        if let Ok(files) = std::fs::read_dir(&pages_dir) {
            for f in files.flatten() {
                let fpath = f.path();
                let ext = fpath.extension().and_then(|e| e.to_str());
                if ext == Some("tmp") {
                    let _ = std::fs::remove_file(&fpath);
                    continue;
                }
                if ext != Some("kvp") {
                    continue;
                }
                let keep = fpath
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .and_then(parse_hex_hash)
                    .is_some_and(|h| store.disk_page_refs.contains_key(&h));
                if !keep {
                    let _ = std::fs::remove_file(&fpath);
                }
            }
        }

        store
    }

    pub fn rescan_disk(&self) {
        self.flush();
        let Some(ref dir) = self.park_dir else {
            return;
        };
        let (max_ram_bytes, max_ram_ckpts, max_disk_ckpts) = {
            let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            (
                guard.max_ram_pages_bytes,
                guard.max_ram_ckpts,
                guard.max_disk_ckpts,
            )
        };
        let mut rescanned = Self::scan_dir_state(
            dir,
            &self.model_id,
            &self.model_id_hash,
            &self.schema_hash,
            self.page_tokens,
            max_ram_bytes,
            max_ram_ckpts,
            max_disk_ckpts,
        );
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        rescanned.protected_pages = std::mem::take(&mut guard.protected_pages);
        *guard = rescanned;
    }

    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    pub fn schema_hash(&self) -> &[u8; 32] {
        &self.schema_hash
    }

    pub fn page_tokens(&self) -> usize {
        self.page_tokens
    }

    pub fn park_dir(&self) -> Option<&Path> {
        self.park_dir.as_deref()
    }

    pub fn flush(&self) {
        if let Some(ref w) = self.writer {
            w.flush();
        }
    }

    pub fn current_ram_bytes(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .current_ram_bytes()
    }

    pub fn evict_ram_bytes(&self, target_bytes: usize) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .evict_ram_bytes(target_bytes)
    }

    pub fn disk_ckpt_count(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .disk_ckpts
            .len()
    }

    pub fn ram_ckpt_count(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .ram_ckpts
            .len()
    }

    pub fn unique_ckpt_count(&self) -> usize {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut tips: HashSet<BlockHash> =
            HashSet::with_capacity(guard.ram_ckpts.len() + guard.disk_ckpts.len());
        tips.extend(guard.ram_ckpts.keys().copied());
        tips.extend(guard.disk_ckpts.keys().copied());
        tips.len()
    }

    pub fn disk_page_refs_snapshot(&self) -> HashMap<BlockHash, usize> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .disk_page_refs
            .clone()
    }

    pub fn disk_ckpts_snapshot(&self) -> HashMap<BlockHash, V3DiskCkpt> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .disk_ckpts
            .clone()
    }

    pub fn lookup_hit_by_tip(&self, tip_hash: &BlockHash) -> Option<ParkedV3Hit> {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(rc) = guard.ram_ckpts.get(tip_hash) {
            return Some(ParkedV3Hit {
                tip_hash: *tip_hash,
                token_count: rc.token_count,
                page_hashes: rc.page_hashes.clone(),
            });
        }
        guard.disk_ckpts.get(tip_hash).map(|dc| ParkedV3Hit {
            tip_hash: *tip_hash,
            token_count: dc.token_count,
            page_hashes: dc.page_hashes.clone(),
        })
    }

    pub fn ckpt_path_for_tip(&self, tip_hash: &BlockHash) -> Option<PathBuf> {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(dc) = guard.disk_ckpts.get(tip_hash) {
            return Some(dc.path.clone());
        }
        self.park_dir
            .as_ref()
            .map(|dir| v3_ckpt_path(dir, &self.model_id, &self.schema_hash, tip_hash))
    }

    pub fn remove_corrupt_ckpt(&self, tip_hash: &BlockHash) {
        let mut files_to_remove: Vec<PathBuf> = Vec::new();
        {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(rc) = guard.ram_ckpts.remove(tip_hash) {
                guard.ram_ckpts_bytes =
                    guard.ram_ckpts_bytes.saturating_sub(rc.running_state.len());
            }
            if let Some(old) = guard.disk_ckpts.remove(tip_hash) {
                files_to_remove.push(old.path);
                let mut dropped_disk_pages: Vec<BlockHash> = Vec::new();
                for ph in old.page_hashes {
                    let drop_page = if let Some(rc) = guard.disk_page_refs.get_mut(&ph) {
                        *rc = rc.saturating_sub(1);
                        *rc == 0
                    } else {
                        false
                    };
                    if drop_page {
                        guard.disk_page_refs.remove(&ph);
                        dropped_disk_pages.push(ph);
                        if let Some(ref dir) = self.park_dir {
                            files_to_remove.push(v3_page_path(
                                dir,
                                &self.model_id,
                                &self.schema_hash,
                                &ph,
                            ));
                        }
                    }
                }
                if !dropped_disk_pages.is_empty() {
                    let _ = guard.prune_orphaned_ram_ckpts(&dropped_disk_pages);
                }
            }
        }
        for p in files_to_remove {
            if let Some(ref w) = self.writer {
                w.enqueue(V3ParkWriteOp::RemoveFile(p));
            } else {
                let _ = std::fs::remove_file(p);
            }
        }
    }

    fn has_page_available_locked(&self, guard: &V3StoreInner, hash: &BlockHash) -> bool {
        if guard.ram_pages.contains_key(hash) {
            return true;
        }
        guard.disk_page_refs.contains_key(hash)
            && self.park_dir.as_ref().is_some_and(|dir| {
                v3_page_path(dir, &self.model_id, &self.schema_hash, hash).is_file()
            })
    }

    pub fn has_ckpt_available(&self, tip_hash: &BlockHash) -> bool {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(rc) = guard.ram_ckpts.get(tip_hash) {
            return rc
                .page_hashes
                .iter()
                .all(|ph| self.has_page_available_locked(&guard, ph));
        }
        if let Some(dc) = guard.disk_ckpts.get(tip_hash) {
            return dc.path.is_file()
                && dc
                    .page_hashes
                    .iter()
                    .all(|ph| self.has_page_available_locked(&guard, ph));
        }
        false
    }

    pub fn persist_latest_ram_ckpt_for_tracker(
        &self,
        seq_slot: usize,
        tracker: &SeqSlotTracker,
    ) -> Option<(BlockHash, usize)> {
        let park_dir = self.park_dir.as_ref()?;
        let writer = self.writer.as_ref()?;
        if tracker.tokens.len() < self.page_tokens {
            return None;
        }
        let max_aligned = (tracker.tokens.len() / self.page_tokens) * self.page_tokens;
        let page_hashes = BlockHash::compute_page_chain(
            &tracker.tokens[..max_aligned],
            self.page_tokens,
            &tracker.image_hashes,
            &self.model_id,
            &tracker.adapter_hash,
            &tracker.abl4_hash,
        );
        let mut ops: Vec<V3ParkWriteOp> = Vec::new();
        let mut result: Option<(BlockHash, usize)> = None;
        {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            for p in (1..=page_hashes.len()).rev() {
                let tok_len = p * self.page_tokens;
                if tracker
                    .image_hashes
                    .iter()
                    .any(|&(s, e, _)| s < tok_len && tok_len < e)
                {
                    continue;
                }
                let tip = page_hashes[p - 1];
                if guard.disk_ckpts.contains_key(&tip) {
                    result = Some((tip, tok_len));
                    break;
                }
                let Some(rc_rs) = guard
                    .ram_ckpts
                    .get(&tip)
                    .map(|c| Arc::clone(&c.running_state))
                else {
                    continue;
                };
                let slice_hashes = page_hashes[..p].to_vec();
                let mut missing_pages: Vec<(BlockHash, Arc<MmapBlob>)> = Vec::new();
                let mut all_ready = true;
                for &ph in &slice_hashes {
                    if !guard.disk_page_refs.contains_key(&ph) {
                        if let Some(rp) = guard.ram_pages.get(&ph) {
                            missing_pages.push((ph, Arc::clone(&rp.bytes)));
                        } else {
                            all_ready = false;
                            break;
                        }
                    }
                }
                if !all_ready {
                    continue;
                }
                guard.lru_clock += 1;
                let clock = guard.lru_clock;
                for (ph, bytes) in missing_pages {
                    ops.push(V3ParkWriteOp::WritePage {
                        path: v3_page_path(park_dir, &self.model_id, &self.schema_hash, &ph),
                        schema_hash: self.schema_hash,
                        hash: ph,
                        bytes,
                    });
                }
                for &ph in &slice_hashes {
                    *guard.disk_page_refs.entry(ph).or_insert(0) += 1;
                }
                let ckpt_path = v3_ckpt_path(park_dir, &self.model_id, &self.schema_hash, &tip);
                ops.push(V3ParkWriteOp::WriteCkpt {
                    path: ckpt_path.clone(),
                    schema_hash: self.schema_hash,
                    model_id_hash: self.model_id_hash,
                    page_tokens: self.page_tokens as u32,
                    token_count: tok_len as u32,
                    page_hashes: slice_hashes.clone(),
                    running_state: rc_rs,
                });
                guard.disk_ckpts.insert(
                    tip,
                    V3DiskCkpt {
                        path: ckpt_path,
                        token_count: tok_len,
                        page_hashes: slice_hashes,
                        last_used: clock,
                    },
                );
                self.collect_disk_evictions_locked(&mut guard, tip, park_dir, &mut ops);
                guard.set_last_disk_park_len(seq_slot, tok_len);
                result = Some((tip, tok_len));
                break;
            }
        }
        for op in ops {
            writer.enqueue(op);
        }
        result
    }

    fn collect_disk_evictions_locked(
        &self,
        guard: &mut V3StoreInner,
        keep_tip: BlockHash,
        park_dir: &Path,
        ops: &mut Vec<V3ParkWriteOp>,
    ) {
        let mut dropped_disk_pages: Vec<BlockHash> = Vec::new();
        while guard.disk_ckpts.len() > guard.max_disk_ckpts {
            let Some(evict_tip) = guard
                .disk_ckpts
                .iter()
                .filter(|(k, _)| **k != keep_tip)
                .min_by_key(|(_, e)| e.last_used)
                .map(|(k, _)| *k)
            else {
                break;
            };
            if let Some(old) = guard.disk_ckpts.remove(&evict_tip) {
                ops.push(V3ParkWriteOp::RemoveFile(old.path));
                for ph in old.page_hashes {
                    let drop_page = if let Some(rc) = guard.disk_page_refs.get_mut(&ph) {
                        *rc = rc.saturating_sub(1);
                        *rc == 0
                    } else {
                        false
                    };
                    if drop_page {
                        guard.disk_page_refs.remove(&ph);
                        dropped_disk_pages.push(ph);
                        ops.push(V3ParkWriteOp::RemoveFile(v3_page_path(
                            park_dir,
                            &self.model_id,
                            &self.schema_hash,
                            &ph,
                        )));
                    }
                }
            }
        }
        if !dropped_disk_pages.is_empty() {
            let _ = guard.prune_orphaned_ram_ckpts(&dropped_disk_pages);
        }
    }

    #[cfg(test)]
    fn verify_invariants(&self) {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let sum_pages: usize = guard.ram_pages.values().map(|p| p.bytes.len()).sum();
        assert_eq!(guard.ram_pages_bytes, sum_pages);
        let sum_ckpts: usize = guard
            .ram_ckpts
            .values()
            .map(|c| c.running_state.len())
            .sum();
        assert_eq!(guard.ram_ckpts_bytes, sum_ckpts);
        let mut expected_refs: HashMap<BlockHash, usize> = HashMap::new();
        for dc in guard.disk_ckpts.values() {
            for &ph in &dc.page_hashes {
                *expected_refs.entry(ph).or_insert(0) += 1;
            }
        }
        assert_eq!(guard.disk_page_refs, expected_refs);
        for rc in guard.ram_ckpts.values() {
            for ph in &rc.page_hashes {
                assert!(
                    guard.ram_pages.contains_key(ph) || guard.disk_page_refs.contains_key(ph),
                    "dangling ram_ckpt page reference"
                );
            }
        }
    }
}

impl Drop for V3PagedPrefixStore {
    fn drop(&mut self) {
        if let Some((ref broker, id)) = self.broker_reg.take() {
            broker.unregister_client(id);
        }
    }
}

pub fn park_prefix_v3(
    parkable: &mut dyn PrefixParkable,
    store: &V3PagedPrefixStore,
    seq_slot: usize,
    tracker: &SeqSlotTracker,
    force_disk: bool,
) -> Result<Option<(BlockHash, usize)>, EngineError> {
    let page_tokens = parkable.park_page_tokens();
    if page_tokens == 0
        || page_tokens != store.page_tokens()
        || parkable.park_schema_hash() != *store.schema_hash()
        || tracker.tokens.len() < page_tokens
    {
        return Ok(None);
    }

    let running = parkable.export_running_state(seq_slot)?;
    let aligned_len = running.token_count;
    if aligned_len < page_tokens
        || aligned_len > tracker.tokens.len()
        || !aligned_len.is_multiple_of(page_tokens)
        || tracker
            .image_hashes
            .iter()
            .any(|&(s, e, _)| s < aligned_len && aligned_len < e)
    {
        if force_disk {
            return Ok(store.persist_latest_ram_ckpt_for_tracker(seq_slot, tracker));
        }
        return Ok(None);
    }

    let page_hashes = BlockHash::compute_page_chain(
        &tracker.tokens[..aligned_len],
        page_tokens,
        &tracker.image_hashes,
        store.model_id(),
        &tracker.adapter_hash,
        &tracker.abl4_hash,
    );
    let Some(&tip_hash) = page_hashes.last() else {
        return Ok(None);
    };

    let (need_disk, missing_indices, already_satisfied) = {
        let mut guard = store.inner.lock().unwrap_or_else(|e| e.into_inner());
        let last_park = guard.last_disk_park_len(seq_slot);
        let need_disk = store.park_dir.is_some()
            && (force_disk || aligned_len.abs_diff(last_park) >= V3_DISK_CKPT_GAP_TOKENS);
        let has_ram_ckpt = guard.ram_ckpts.contains_key(&tip_hash);
        let has_disk_ckpt = guard.disk_ckpts.contains_key(&tip_hash);
        let all_avail = page_hashes
            .iter()
            .all(|ph| store.has_page_available_locked(&guard, ph));
        if has_ram_ckpt && (!need_disk || has_disk_ckpt) && all_avail {
            guard.lru_clock += 1;
            let clock = guard.lru_clock;
            for &ph in &page_hashes {
                if let Some(p) = guard.ram_pages.get_mut(&ph) {
                    p.last_used = clock;
                }
            }
            if let Some(rc) = guard.ram_ckpts.get_mut(&tip_hash) {
                rc.last_used = clock;
            }
            if let Some(dc) = guard.disk_ckpts.get_mut(&tip_hash) {
                dc.last_used = clock;
            }
            (need_disk, Vec::new(), true)
        } else {
            guard.pin_pages(&page_hashes);
            let missing: Vec<usize> = page_hashes
                .iter()
                .enumerate()
                .filter_map(|(idx, ph)| {
                    let in_ram = guard.ram_pages.contains_key(ph);
                    let on_disk = guard.disk_page_refs.contains_key(ph);
                    if !in_ram && (!on_disk || need_disk && !on_disk) {
                        Some(idx)
                    } else {
                        None
                    }
                })
                .collect();
            (need_disk, missing, false)
        }
    };

    if already_satisfied {
        return Ok(Some((tip_hash, aligned_len)));
    }

    let _pin_guard = PagesPinGuard {
        store,
        hashes: page_hashes.clone(),
    };

    let mut captured_pages: Vec<(usize, Arc<MmapBlob>)> = Vec::with_capacity(missing_indices.len());
    for idx in missing_indices {
        let bytes = parkable.export_kv_page(seq_slot, idx)?;
        let blob = MmapBlob::from_slice(&bytes)?;
        captured_pages.push((idx, Arc::new(blob)));
    }
    let rs_arc = Arc::new(MmapBlob::from_slice(&running.running_state_bytes)?);
    drop(running);

    let mut write_ops: Vec<V3ParkWriteOp> = Vec::new();
    {
        let mut guard = store.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.lru_clock += 1;
        let clock = guard.lru_clock;
        let protected_set: HashSet<BlockHash> = page_hashes.iter().copied().collect();
        for &ph in &page_hashes {
            if let Some(p) = guard.ram_pages.get_mut(&ph) {
                p.last_used = clock;
            }
        }
        let mut newly_captured: HashMap<BlockHash, Arc<MmapBlob>> =
            HashMap::with_capacity(captured_pages.len());
        for (idx, arc) in captured_pages {
            let ph = page_hashes[idx];
            newly_captured.insert(ph, Arc::clone(&arc));
            guard.insert_ram_page_protected(ph, arc, clock, Some(&protected_set));
        }
        let all_in_ram_or_disk = page_hashes
            .iter()
            .all(|ph| guard.ram_pages.contains_key(ph) || guard.disk_page_refs.contains_key(ph));
        if all_in_ram_or_disk {
            guard.insert_ram_ckpt(
                tip_hash,
                aligned_len,
                page_hashes.clone(),
                Arc::clone(&rs_arc),
                clock,
            );
        }

        if need_disk
            && !guard.disk_ckpts.contains_key(&tip_hash)
            && let Some(ref park_dir) = store.park_dir
            && store.writer.is_some()
        {
            let mut pages_to_write: Vec<(BlockHash, Arc<MmapBlob>)> = Vec::new();
            let mut all_pages_ready = true;
            for &ph in &page_hashes {
                if !guard.disk_page_refs.contains_key(&ph) {
                    if let Some(page_arc) = newly_captured
                        .get(&ph)
                        .or_else(|| guard.ram_pages.get(&ph).map(|p| &p.bytes))
                    {
                        pages_to_write.push((ph, Arc::clone(page_arc)));
                    } else {
                        all_pages_ready = false;
                        break;
                    }
                }
            }
            if all_pages_ready {
                for (ph, page_arc) in pages_to_write {
                    write_ops.push(V3ParkWriteOp::WritePage {
                        path: v3_page_path(park_dir, &store.model_id, &store.schema_hash, &ph),
                        schema_hash: store.schema_hash,
                        hash: ph,
                        bytes: page_arc,
                    });
                }
                for &ph in &page_hashes {
                    *guard.disk_page_refs.entry(ph).or_insert(0) += 1;
                }
                let ckpt_path =
                    v3_ckpt_path(park_dir, &store.model_id, &store.schema_hash, &tip_hash);
                write_ops.push(V3ParkWriteOp::WriteCkpt {
                    path: ckpt_path.clone(),
                    schema_hash: store.schema_hash,
                    model_id_hash: store.model_id_hash,
                    page_tokens: page_tokens as u32,
                    token_count: aligned_len as u32,
                    page_hashes: page_hashes.clone(),
                    running_state: rs_arc,
                });
                guard.disk_ckpts.insert(
                    tip_hash,
                    V3DiskCkpt {
                        path: ckpt_path,
                        token_count: aligned_len,
                        page_hashes,
                        last_used: clock,
                    },
                );
                store.collect_disk_evictions_locked(&mut guard, tip_hash, park_dir, &mut write_ops);
                guard.set_last_disk_park_len(seq_slot, aligned_len);
            }
        }
    }

    if let Some(ref writer) = store.writer {
        for op in write_ops {
            writer.enqueue(op);
        }
    }

    Ok(Some((tip_hash, aligned_len)))
}

pub fn park_extra_ckpt_v3(
    store: &V3PagedPrefixStore,
    tracker: &SeqSlotTracker,
    aligned_len: usize,
    running_state: Arc<Vec<u8>>,
    force_disk: bool,
) -> Option<(BlockHash, usize)> {
    let page_tokens = store.page_tokens();
    if page_tokens == 0
        || aligned_len < page_tokens
        || aligned_len > tracker.tokens.len()
        || !aligned_len.is_multiple_of(page_tokens)
        || tracker
            .image_hashes
            .iter()
            .any(|&(s, e, _)| s < aligned_len && aligned_len < e)
    {
        return None;
    }
    let page_hashes = BlockHash::compute_page_chain(
        &tracker.tokens[..aligned_len],
        page_tokens,
        &tracker.image_hashes,
        store.model_id(),
        &tracker.adapter_hash,
        &tracker.abl4_hash,
    );
    let tip_hash = *page_hashes.last()?;
    let rs_arc = Arc::new(MmapBlob::from_slice(running_state.as_slice()).ok()?);
    let mut write_ops: Vec<V3ParkWriteOp> = Vec::new();
    {
        let mut guard = store.inner.lock().unwrap_or_else(|e| e.into_inner());
        let all_avail = page_hashes
            .iter()
            .all(|ph| store.has_page_available_locked(&guard, ph));
        if !all_avail {
            return None;
        }
        guard.lru_clock += 1;
        let clock = guard.lru_clock;
        if !guard.ram_ckpts.contains_key(&tip_hash) {
            guard.insert_ram_ckpt(
                tip_hash,
                aligned_len,
                page_hashes.clone(),
                Arc::clone(&rs_arc),
                clock,
            );
        }
        if force_disk
            && !guard.disk_ckpts.contains_key(&tip_hash)
            && let Some(ref park_dir) = store.park_dir
            && store.writer.is_some()
        {
            let mut pages_to_write: Vec<(BlockHash, Arc<MmapBlob>)> = Vec::new();
            let mut all_ready = true;
            for &ph in &page_hashes {
                if !guard.disk_page_refs.contains_key(&ph) {
                    if let Some(rp) = guard.ram_pages.get(&ph) {
                        pages_to_write.push((ph, Arc::clone(&rp.bytes)));
                    } else {
                        all_ready = false;
                        break;
                    }
                }
            }
            if all_ready {
                for (ph, page_arc) in pages_to_write {
                    write_ops.push(V3ParkWriteOp::WritePage {
                        path: v3_page_path(park_dir, &store.model_id, &store.schema_hash, &ph),
                        schema_hash: store.schema_hash,
                        hash: ph,
                        bytes: page_arc,
                    });
                }
                for &ph in &page_hashes {
                    *guard.disk_page_refs.entry(ph).or_insert(0) += 1;
                }
                let ckpt_path =
                    v3_ckpt_path(park_dir, &store.model_id, &store.schema_hash, &tip_hash);
                write_ops.push(V3ParkWriteOp::WriteCkpt {
                    path: ckpt_path.clone(),
                    schema_hash: store.schema_hash,
                    model_id_hash: store.model_id_hash,
                    page_tokens: page_tokens as u32,
                    token_count: aligned_len as u32,
                    page_hashes: page_hashes.clone(),
                    running_state: rs_arc,
                });
                guard.disk_ckpts.insert(
                    tip_hash,
                    V3DiskCkpt {
                        path: ckpt_path,
                        token_count: aligned_len,
                        page_hashes,
                        last_used: clock,
                    },
                );
                store.collect_disk_evictions_locked(&mut guard, tip_hash, park_dir, &mut write_ops);
            }
        }
    }
    if let Some(ref writer) = store.writer {
        for op in write_ops {
            writer.enqueue(op);
        }
    }
    Some((tip_hash, aligned_len))
}

pub fn find_best_parked_v3(
    store: &V3PagedPrefixStore,
    tokens: &[u32],
    req_imgs: &[(usize, usize, [u8; 32])],
    adapter_hash: &[u8; 32],
    abl4_hash: &[u8; 32],
    min_len_exclusive: usize,
) -> Option<ParkedV3Hit> {
    let page_tokens = store.page_tokens();
    if page_tokens == 0 || tokens.len() <= page_tokens {
        return None;
    }
    let max_aligned = ((tokens.len() - 1) / page_tokens) * page_tokens;
    if max_aligned <= min_len_exclusive {
        return None;
    }
    let has_any = {
        let guard = store.inner.lock().unwrap_or_else(|e| e.into_inner());
        !guard.ram_ckpts.is_empty() || !guard.disk_ckpts.is_empty()
    };
    if !has_any {
        return None;
    }

    let page_hashes = BlockHash::compute_page_chain(
        &tokens[..max_aligned],
        page_tokens,
        req_imgs,
        store.model_id(),
        adapter_hash,
        abl4_hash,
    );
    for p in (1..=page_hashes.len()).rev() {
        let tok_len = p * page_tokens;
        if tok_len <= min_len_exclusive {
            break;
        }
        if req_imgs.iter().any(|&(s, e, _)| s < tok_len && tok_len < e) {
            continue;
        }
        let tip = page_hashes[p - 1];
        if store.has_ckpt_available(&tip) {
            return Some(ParkedV3Hit {
                tip_hash: tip,
                token_count: tok_len,
                page_hashes: page_hashes[..p].to_vec(),
            });
        }
    }
    None
}

pub fn restore_prefix_v3(
    parkable: &mut dyn PrefixParkable,
    store: &V3PagedPrefixStore,
    seq_slot: usize,
    tracker: &SeqSlotTracker,
    hit: &ParkedV3Hit,
) -> Option<usize> {
    let page_tokens = parkable.park_page_tokens();
    if page_tokens == 0
        || page_tokens != store.page_tokens()
        || parkable.park_schema_hash() != *store.schema_hash()
    {
        return None;
    }

    let live_full_pages = (tracker.tokens.len() / page_tokens).min(hit.page_hashes.len());
    let keep_pages = if live_full_pages > 0 {
        let live_hashes = BlockHash::compute_page_chain(
            &tracker.tokens[..live_full_pages * page_tokens],
            page_tokens,
            &tracker.image_hashes,
            store.model_id(),
            &tracker.adapter_hash,
            &tracker.abl4_hash,
        );
        live_hashes
            .iter()
            .zip(hit.page_hashes.iter())
            .take_while(|(a, b)| a == b)
            .count()
    } else {
        0
    };

    let (ram_rs, disk_ckpt_path, cached_ram_pages) = {
        let mut guard = store.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.pin_pages(&hit.page_hashes);
        let rs = guard
            .ram_ckpts
            .get(&hit.tip_hash)
            .map(|c| Arc::clone(&c.running_state));
        let dc_path = guard.disk_ckpts.get(&hit.tip_hash).map(|c| c.path.clone());
        let mut pages = HashMap::new();
        for &ph in &hit.page_hashes[keep_pages..] {
            if let Some(rp) = guard.ram_pages.get(&ph) {
                pages.insert(ph, Arc::clone(&rp.bytes));
            }
        }
        (rs, dc_path, pages)
    };

    let _pin_guard = PagesPinGuard {
        store,
        hashes: hit.page_hashes.clone(),
    };

    let mut disk_flushed = false;
    let rs_arc = if let Some(rs) = ram_rs {
        rs
    } else if let Some(path) = disk_ckpt_path {
        store.flush();
        disk_flushed = true;
        let Some((hdr, Some(rs_blob))) = read_v3_ckpt_file(
            &path,
            Some(&store.schema_hash),
            Some(&store.model_id_hash),
            Some(page_tokens),
            true,
        ) else {
            store.remove_corrupt_ckpt(&hit.tip_hash);
            return None;
        };
        if hdr.token_count != hit.token_count || hdr.page_hashes != hit.page_hashes {
            store.remove_corrupt_ckpt(&hit.tip_hash);
            return None;
        }
        Arc::new(rs_blob)
    } else {
        store.remove_corrupt_ckpt(&hit.tip_hash);
        return None;
    };

    let mut loaded_pages: Vec<Arc<MmapBlob>> =
        Vec::with_capacity(hit.page_hashes.len() - keep_pages);
    let mut newly_read_disk_pages: Vec<(BlockHash, Arc<MmapBlob>)> = Vec::new();

    for &ph in &hit.page_hashes[keep_pages..] {
        if let Some(arc) = cached_ram_pages.get(&ph) {
            loaded_pages.push(Arc::clone(arc));
            continue;
        }
        let Some(ref dir) = store.park_dir else {
            store.remove_corrupt_ckpt(&hit.tip_hash);
            return None;
        };
        if !disk_flushed {
            store.flush();
            disk_flushed = true;
        }
        let ppath = v3_page_path(dir, &store.model_id, &store.schema_hash, &ph);
        let Some(decoded) = read_v3_page_file_to_blob(&ppath, &store.schema_hash, &ph) else {
            store.remove_corrupt_ckpt(&hit.tip_hash);
            return None;
        };
        let arc = Arc::new(decoded);
        newly_read_disk_pages.push((ph, Arc::clone(&arc)));
        loaded_pages.push(arc);
    }

    let slice_refs: Vec<&[u8]> = loaded_pages.iter().map(|b| b.as_slice()).collect();
    let state_blob = ParkedRunningStateBlob {
        token_count: hit.token_count,
        running_state_bytes: rs_arc.as_slice().to_vec(),
    };
    let Ok(restored) =
        parkable.restore_kv_pages_and_state(seq_slot, keep_pages, &slice_refs, &state_blob)
    else {
        store.remove_corrupt_ckpt(&hit.tip_hash);
        return None;
    };
    if restored != hit.token_count {
        store.remove_corrupt_ckpt(&hit.tip_hash);
        return None;
    }

    {
        let mut guard = store.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.lru_clock += 1;
        let clock = guard.lru_clock;
        let protected_set: HashSet<BlockHash> = hit.page_hashes.iter().copied().collect();
        for &ph in &hit.page_hashes {
            if let Some(rp) = guard.ram_pages.get_mut(&ph) {
                rp.last_used = clock;
            }
        }
        for (ph, arc) in newly_read_disk_pages {
            guard.insert_ram_page_protected(ph, arc, clock, Some(&protected_set));
        }
        let all_in_ram_or_disk = hit
            .page_hashes
            .iter()
            .all(|ph| guard.ram_pages.contains_key(ph) || guard.disk_page_refs.contains_key(ph));
        if all_in_ram_or_disk {
            guard.insert_ram_ckpt(
                hit.tip_hash,
                hit.token_count,
                hit.page_hashes.clone(),
                rs_arc,
                clock,
            );
        }
        if let Some(dc) = guard.disk_ckpts.get_mut(&hit.tip_hash) {
            dc.last_used = clock;
        }
    }

    Some(restored)
}

#[derive(Clone)]
pub struct ParkedLegacyEntry {
    pub bundle_path: PathBuf,
    pub hash: BlockHash,
    pub token_count: usize,
    pub last_used: u64,
}

pub fn scan_park_dir(park_dir: &Path) -> (HashMap<BlockHash, ParkedLegacyEntry>, u64) {
    let Ok(rd) = std::fs::read_dir(park_dir) else {
        return (HashMap::new(), 0);
    };
    let mut candidates: Vec<(SystemTime, PathBuf)> = Vec::new();
    for entry in rd.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("fc") {
            continue;
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        let mtime = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
        candidates.push((mtime, path));
    }
    if candidates.is_empty() {
        return (HashMap::new(), 0);
    }
    candidates.sort_by_key(|a| std::cmp::Reverse(a.0));

    let Ok(mut ring) = DirectUringReader::new(8, 1 << 20) else {
        return (HashMap::new(), 0);
    };

    let mut valid: Vec<(BlockHash, PathBuf, usize)> = Vec::new();
    for (_, path) in candidates {
        if valid.len() >= MAX_PARKED_PREFIX_BUNDLES {
            break;
        }
        let Ok(reader) = PrefixParkReader::open(&path, &mut ring) else {
            continue;
        };
        let recs = reader.records();
        if recs.len() != 1 {
            continue;
        }
        let rec = recs[0];
        let token_count = rec.token_count as usize;
        if token_count == 0
            || !token_count.is_multiple_of(MISTRAL5_SDSA_TOKENS_PER_PAGE)
            || rec.kv_bytes == 0
            || rec.gdp_bytes as usize != MISTRAL5_GDP_CHECKPOINT_BYTES
        {
            continue;
        }
        if park_bundle_path(park_dir, &rec.block_hash) != path {
            continue;
        }
        valid.push((BlockHash(rec.block_hash), path, token_count));
    }

    let mut out = HashMap::with_capacity(valid.len());
    let mut clock = 0u64;
    for (hash, bundle_path, token_count) in valid.into_iter().rev() {
        clock += 1;
        out.insert(
            hash,
            ParkedLegacyEntry {
                bundle_path,
                hash,
                token_count,
                last_used: clock,
            },
        );
    }
    (out, clock)
}

#[allow(dead_code)]
#[derive(Default)]
pub(crate) struct PrefixKvCache {
    dag: PrefixDag,
    layer_pages: HashMap<BlockHash, Vec<KvPageHandle>>,
    cache_tips: Vec<BlockHash>,
    cache_eligible: HashSet<BlockHash>,
}

#[allow(dead_code)]
impl PrefixKvCache {
    pub(crate) fn eligible_len(&self) -> usize {
        self.cache_eligible.len()
    }

    pub(crate) fn dag_len(&self) -> usize {
        self.dag.len()
    }

    pub(crate) fn is_eligible(&self, hash: BlockHash) -> bool {
        self.cache_eligible.contains(&hash)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn match_and_pin(
        &mut self,
        prompt_tokens: &[u32],
        page_tokens: usize,
        nl: usize,
        model_id: &str,
        adapter_hash: &[u8; 32],
        abl4_hash: &[u8; 32],
    ) -> (BlockHash, usize, Vec<Vec<KvPageHandle>>) {
        let mut cached_layer_handles: Vec<Vec<KvPageHandle>> = vec![Vec::new(); nl];
        let mut forked_tip = BlockHash::ROOT;
        let mut matched_prefix_pages = 0usize;
        if prompt_tokens.len() > page_tokens {
            let max_matchable = (prompt_tokens.len() - 1) / page_tokens;
            let mut parent = BlockHash::ROOT;
            for p in 0..max_matchable {
                let chunk = &prompt_tokens[p * page_tokens..(p + 1) * page_tokens];
                let hash = BlockHash::compute(parent, chunk, model_id, adapter_hash, abl4_hash);
                if self.cache_eligible.contains(&hash)
                    && let Some(per_layer) = self.layer_pages.get(&hash)
                    && self.dag.get(hash).is_some()
                    && per_layer.len() == nl
                {
                    for l in 0..nl {
                        cached_layer_handles[l].push(per_layer[l]);
                    }
                    forked_tip = hash;
                    matched_prefix_pages += 1;
                    parent = hash;
                } else {
                    break;
                }
            }
            if forked_tip != BlockHash::ROOT {
                let _ = self.dag.fork_chain(forked_tip);
            }
        }
        (forked_tip, matched_prefix_pages, cached_layer_handles)
    }

    pub(crate) fn release_pin(
        &mut self,
        forked_tip: BlockHash,
        kv_allocator: &mut PagedKvAllocator,
        kv_arena: &mut TwoSidedSuperblockArena,
    ) {
        if forked_tip != BlockHash::ROOT {
            let freed = self.dag.release_chain(forked_tip);
            for node in freed {
                self.cache_eligible.remove(&node.hash);
                if let Some(pages) = self.layer_pages.remove(&node.hash) {
                    for h in pages {
                        let _ = kv_allocator.free_page(h);
                    }
                }
            }
        }
        kv_allocator.reclaim_empty_superblocks(kv_arena);
    }

    pub(crate) fn evict_lru_leaf(
        &mut self,
        kv_allocator: &mut PagedKvAllocator,
        kv_arena: &mut TwoSidedSuperblockArena,
    ) -> bool {
        if self.cache_tips.is_empty() {
            return false;
        }
        let tip = self.cache_tips.remove(0);
        self.cache_eligible.remove(&tip);
        let freed = self.dag.release_chain(tip);
        let freed_any = !freed.is_empty();
        for node in freed {
            self.cache_eligible.remove(&node.hash);
            if let Some(pages) = self.layer_pages.remove(&node.hash) {
                for h in pages {
                    let _ = kv_allocator.free_page(h);
                }
            }
        }
        kv_allocator.reclaim_empty_superblocks(kv_arena);
        freed_any
    }

    pub(crate) fn evict_all(
        &mut self,
        kv_allocator: &mut PagedKvAllocator,
        kv_arena: &mut TwoSidedSuperblockArena,
    ) {
        self.cache_eligible.clear();
        let tips = std::mem::take(&mut self.cache_tips);
        for tip in tips {
            let freed = self.dag.release_chain(tip);
            for node in freed {
                if let Some(pages) = self.layer_pages.remove(&node.hash) {
                    for h in pages {
                        let _ = kv_allocator.free_page(h);
                    }
                }
            }
        }
        kv_allocator.reclaim_empty_superblocks(kv_arena);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn retain_suffix(
        &mut self,
        forked_tip: BlockHash,
        matched_prefix_pages: usize,
        new_full_pages: usize,
        prompt_tokens: &[u32],
        page_tokens: usize,
        model_id: &str,
        adapter_hash: &[u8; 32],
        abl4_hash: &[u8; 32],
        owned_suffix_pages: &[Vec<KvPageHandle>],
        kv_allocator: &mut PagedKvAllocator,
    ) {
        let mut entries = Vec::with_capacity(new_full_pages);
        let mut parent = forked_tip;
        for rel_p in 0..new_full_pages {
            let abs_p = matched_prefix_pages + rel_p;
            let chunk = &prompt_tokens[abs_p * page_tokens..(abs_p + 1) * page_tokens];
            let hash = BlockHash::compute(parent, chunk, model_id, adapter_hash, abl4_hash);
            entries.push((rel_p, parent, hash));
            parent = hash;
        }

        let mut first_uncached = 0usize;
        while first_uncached < entries.len()
            && self.cache_eligible.contains(&entries[first_uncached].2)
        {
            let rel_p = entries[first_uncached].0;
            for layer_vec in owned_suffix_pages {
                let _ = kv_allocator.free_page(layer_vec[rel_p]);
            }
            first_uncached += 1;
        }

        if first_uncached < entries.len() {
            let attach_parent = entries[first_uncached].1;
            let existing_tip_pos = if attach_parent != BlockHash::ROOT {
                self.cache_tips.iter().position(|&t| t == attach_parent)
            } else {
                None
            };
            if existing_tip_pos.is_none() && attach_parent != BlockHash::ROOT {
                let _ = self.dag.fork_chain(attach_parent);
            }
            for &(rel_p, p_hash, hash) in &entries[first_uncached..] {
                if let Some(existing) = self.dag.get_mut(hash) {
                    existing.refcount += 1;
                    for layer_vec in owned_suffix_pages {
                        let _ = kv_allocator.free_page(layer_vec[rel_p]);
                    }
                } else {
                    let mut per_layer = Vec::with_capacity(owned_suffix_pages.len());
                    for layer_vec in owned_suffix_pages {
                        per_layer.push(layer_vec[rel_p]);
                    }
                    let root_page = per_layer[0];
                    self.dag.insert(PrefixNode {
                        hash,
                        parent: p_hash,
                        token_count: page_tokens,
                        kv_page: Some(root_page),
                        gdp_checkpoint: None,
                        refcount: 1,
                    });
                    self.layer_pages.insert(hash, per_layer);
                }
                self.cache_eligible.insert(hash);
            }
            let new_tip = entries[entries.len() - 1].2;
            if let Some(pos) = existing_tip_pos {
                self.cache_tips[pos] = new_tip;
            } else {
                self.cache_tips.push(new_tip);
            }
        }

        for layer_vec in owned_suffix_pages {
            for &h in &layer_vec[new_full_pages..] {
                let _ = kv_allocator.free_page(h);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use caldera_hal::HostMemoryBrokerConfig;
    use caldera_kv::MIN_KV_PAGE_BYTES;
    use caldera_models::ModelError;
    use proptest::prelude::*;

    const TEST_SUPERBLOCK_BYTES: usize = 4 << 20;

    struct MockParkableModel {
        schema_hash: [u8; 32],
        page_tokens: usize,
        page_bytes: usize,
        state_bytes: usize,
        pages: Vec<Vec<u8>>,
        running_state: Vec<u8>,
        token_count: usize,
    }

    impl MockParkableModel {
        fn new(
            schema_hash: [u8; 32],
            page_tokens: usize,
            page_bytes: usize,
            state_bytes: usize,
        ) -> Self {
            Self {
                schema_hash,
                page_tokens,
                page_bytes,
                state_bytes,
                pages: Vec::new(),
                running_state: vec![0u8; state_bytes],
                token_count: 0,
            }
        }

        fn load_synthetic_sequence(&mut self, tokens: &[u32]) {
            assert_eq!(tokens.len() % self.page_tokens, 0);
            let n_pages = tokens.len() / self.page_tokens;
            self.pages.clear();
            for p in 0..n_pages {
                let chunk = &tokens[p * self.page_tokens..(p + 1) * self.page_tokens];
                let digest = BlockHash::compute(BlockHash::ROOT, chunk, "mock", &[0; 32], &[0; 32]);
                let mut buf = vec![0u8; self.page_bytes];
                for (i, b) in buf.iter_mut().enumerate() {
                    *b = digest.0[i % 32].wrapping_add(i as u8);
                }
                self.pages.push(buf);
            }
            let rs_digest = BlockHash::compute(BlockHash::ROOT, tokens, "rs", &[0; 32], &[0; 32]);
            self.running_state = (0..self.state_bytes)
                .map(|i| rs_digest.0[i % 32] ^ (i as u8))
                .collect();
            self.token_count = tokens.len();
        }
    }

    impl PrefixParkable for MockParkableModel {
        fn park_schema_hash(&self) -> [u8; 32] {
            self.schema_hash
        }

        fn park_page_tokens(&self) -> usize {
            self.page_tokens
        }

        fn export_kv_page(
            &mut self,
            _seq_slot: usize,
            page_idx: usize,
        ) -> Result<Vec<u8>, ModelError> {
            self.pages
                .get(page_idx)
                .cloned()
                .ok_or_else(|| ModelError::InvalidConfig("page_idx out of bounds".into()))
        }

        fn export_running_state(
            &mut self,
            _seq_slot: usize,
        ) -> Result<ParkedRunningStateBlob, ModelError> {
            Ok(ParkedRunningStateBlob {
                token_count: self.token_count,
                running_state_bytes: self.running_state.clone(),
            })
        }

        fn restore_kv_pages_and_state(
            &mut self,
            _seq_slot: usize,
            keep_pages: usize,
            pages: &[&[u8]],
            state: &ParkedRunningStateBlob,
        ) -> Result<usize, ModelError> {
            if keep_pages > self.pages.len() {
                return Err(ModelError::InvalidConfig(
                    "keep_pages exceeds live pages".into(),
                ));
            }
            if state.running_state_bytes.len() != self.state_bytes {
                return Err(ModelError::ShapeMismatch(
                    "running_state size mismatch".into(),
                ));
            }
            for p in pages {
                if p.len() != self.page_bytes {
                    return Err(ModelError::ShapeMismatch("page size mismatch".into()));
                }
            }
            let expected_pages = state.token_count / self.page_tokens;
            if keep_pages + pages.len() != expected_pages {
                return Err(ModelError::ShapeMismatch("total pages mismatch".into()));
            }
            self.pages.truncate(keep_pages);
            for p in pages {
                self.pages.push((*p).to_vec());
            }
            self.running_state = state.running_state_bytes.clone();
            self.token_count = state.token_count;
            Ok(self.token_count)
        }
    }

    fn alloc_pages(
        alloc: &mut PagedKvAllocator,
        arena: &mut TwoSidedSuperblockArena,
        nl: usize,
        pages: usize,
    ) -> Vec<Vec<KvPageHandle>> {
        let mut out = vec![Vec::with_capacity(pages); nl];
        for _ in 0..pages {
            for layer_vec in &mut out {
                layer_vec.push(alloc.alloc_page(arena).unwrap());
            }
        }
        out
    }

    #[test]
    fn prefix_cache_eviction_preserves_pinned_pages_and_frees_on_release() {
        let mut arena = TwoSidedSuperblockArena::new(0x1000_0000, 16 << 20, TEST_SUPERBLOCK_BYTES);
        let mut alloc = PagedKvAllocator::for_arena(&arena, MIN_KV_PAGE_BYTES).unwrap();
        let mut cache = PrefixKvCache::default();
        let nl = 2usize;
        let page_tokens = 4usize;
        let model = "test-model";
        let adapter = [0u8; 32];
        let abl = [1u8; 32];

        let p1_tokens: Vec<u32> = (0..10).collect();
        let p1_pages = alloc_pages(&mut alloc, &mut arena, nl, 3);
        cache.retain_suffix(
            BlockHash::ROOT,
            0,
            2,
            &p1_tokens,
            page_tokens,
            model,
            &adapter,
            &abl,
            &p1_pages,
            &mut alloc,
        );
        assert_eq!(cache.eligible_len(), 2);
        assert_eq!(cache.dag_len(), 2);
        assert_eq!(alloc.allocated_pages(), 4);

        let probe_short: Vec<u32> = vec![0, 1, 2, 3, 99];
        let (tip_a, matched_a, handles_a) =
            cache.match_and_pin(&probe_short, page_tokens, nl, model, &adapter, &abl);
        assert_ne!(tip_a, BlockHash::ROOT);
        assert_eq!(matched_a, 1);

        cache.evict_all(&mut alloc, &mut arena);
        assert_eq!(cache.eligible_len(), 0);
        assert_eq!(cache.dag_len(), 1);
        assert_eq!(alloc.allocated_pages(), 2);
        assert!(alloc.block_table_from_handles(&handles_a[0]).is_ok());
        assert!(alloc.block_table_from_handles(&handles_a[1]).is_ok());

        cache.release_pin(tip_a, &mut alloc, &mut arena);
        assert_eq!(cache.dag_len(), 0);
        assert_eq!(alloc.allocated_pages(), 0);
    }

    #[test]
    fn prefix_cache_branching_and_duplicate_retention_refcounts() {
        let mut arena = TwoSidedSuperblockArena::new(0x2000_0000, 16 << 20, TEST_SUPERBLOCK_BYTES);
        let mut alloc = PagedKvAllocator::for_arena(&arena, MIN_KV_PAGE_BYTES).unwrap();
        let mut cache = PrefixKvCache::default();
        let nl = 2usize;
        let page_tokens = 4usize;
        let model = "branch-model";
        let adapter = [0u8; 32];
        let abl = [2u8; 32];

        let branch1: Vec<u32> = vec![1, 2, 3, 4, 10, 11, 12, 13, 99];
        let pages1 = alloc_pages(&mut alloc, &mut arena, nl, 3);
        cache.retain_suffix(
            BlockHash::ROOT,
            0,
            2,
            &branch1,
            page_tokens,
            model,
            &adapter,
            &abl,
            &pages1,
            &mut alloc,
        );

        let branch2: Vec<u32> = vec![1, 2, 3, 4, 20, 21, 22, 23, 99];
        let pages2 = alloc_pages(&mut alloc, &mut arena, nl, 3);
        cache.retain_suffix(
            BlockHash::ROOT,
            0,
            2,
            &branch2,
            page_tokens,
            model,
            &adapter,
            &abl,
            &pages2,
            &mut alloc,
        );

        let dup_pages = alloc_pages(&mut alloc, &mut arena, nl, 3);
        cache.retain_suffix(
            BlockHash::ROOT,
            0,
            2,
            &branch1,
            page_tokens,
            model,
            &adapter,
            &abl,
            &dup_pages,
            &mut alloc,
        );

        assert_eq!(cache.eligible_len(), 3);
        assert_eq!(cache.dag_len(), 3);
        assert_eq!(alloc.allocated_pages(), 6);

        let (tip2, matched2, handles2) =
            cache.match_and_pin(&branch2, page_tokens, nl, model, &adapter, &abl);
        assert_eq!(matched2, 2);
        cache.evict_all(&mut alloc, &mut arena);
        assert!(alloc.block_table_from_handles(&handles2[0]).is_ok());
        cache.release_pin(tip2, &mut alloc, &mut arena);
        assert_eq!(cache.dag_len(), 0);
        assert_eq!(alloc.allocated_pages(), 0);
    }

    #[test]
    fn scan_park_dir_recovers_valid_bundles_and_skips_corrupt_files() {
        use caldera_io::{MISTRAL5_SDSA_KV_EXTENT_BYTES, PrefixParkPolicy, PrefixParkWriter};

        let dir = std::env::temp_dir().join(format!(
            "caldera-park-scan-test-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let mut ring = DirectUringReader::new(16, 4 << 20).unwrap();
        let policy = PrefixParkPolicy::mistral5(false);
        let kv_buf = vec![0x5Au8; MISTRAL5_SDSA_KV_EXTENT_BYTES];
        let gdp_buf = vec![0xA5u8; MISTRAL5_GDP_CHECKPOINT_BYTES];

        let hash_a = BlockHash([0x11u8; 32]);
        let path_a = park_bundle_path(&dir, &hash_a.0);
        let mut w_a = PrefixParkWriter::create(&path_a, policy).unwrap();
        w_a.park_block(
            &mut ring,
            hash_a.0,
            BlockHash::ROOT.0,
            MISTRAL5_SDSA_TOKENS_PER_PAGE as u32,
            Some(&kv_buf),
            Some(&gdp_buf),
        )
        .unwrap();
        w_a.finish(&mut ring).unwrap();

        std::fs::write(dir.join("corrupt.fc"), b"not a valid flatcake bundle").unwrap();
        let (recovered, clock) = scan_park_dir(&dir);
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(recovered.len(), 1);
        assert_eq!(clock, 1);
        assert_eq!(
            recovered.get(&hash_a).unwrap().token_count,
            MISTRAL5_SDSA_TOKENS_PER_PAGE
        );
    }

    #[test]
    fn v3_prefix_store_proptest_chaos_and_v2_coexistence() {
        let base_dir = std::env::temp_dir().join(format!(
            "caldera-v3-chaos-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let schema_a = [0xA1u8; 32];
        let schema_b = [0xB2u8; 32];
        let page_tokens = 16usize;
        let page_bytes = 96usize;
        let state_bytes = 64usize;

        let build_branch_tokens = |branch: u8, n_pages: u8| -> Vec<u32> {
            let mut out = Vec::with_capacity(n_pages as usize * page_tokens);
            for p in 0..(n_pages as usize) {
                let tag = if p == 0 { branch & 1 } else { branch };
                for i in 0..page_tokens {
                    out.push((tag as u32) * 10_000 + (p as u32) * 100 + (i as u32));
                }
            }
            out
        };

        let mut runner =
            proptest::test_runner::TestRunner::new(proptest::test_runner::Config::with_cases(28));
        let strat =
            proptest::collection::vec((0u8..8u8, 0u8..6u8, 1u8..=4u8, any::<bool>()), 24..56);

        runner
            .run(&strat, |ops| {
                let case_id = V3_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
                let dir = base_dir.join(format!("case-{case_id}"));
                let _ = std::fs::remove_dir_all(&dir);

                let v2_ckpt_dir = dir.join("v2").join("ckpts");
                let v2_page_dir = dir.join("v2").join("pages").join("ab");
                std::fs::create_dir_all(&v2_ckpt_dir).unwrap();
                std::fs::create_dir_all(&v2_page_dir).unwrap();
                let v2_ckpt_file = v2_ckpt_dir.join("legacy_v2.gdp");
                let v2_page_file = v2_page_dir.join("legacy_v2.kvp");
                let v2_ckpt_payload = b"LEGACY_V2_CKPT_DO_NOT_TOUCH".to_vec();
                let v2_page_payload = b"LEGACY_V2_PAGE_DO_NOT_TOUCH".to_vec();
                std::fs::write(&v2_ckpt_file, &v2_ckpt_payload).unwrap();
                std::fs::write(&v2_page_file, &v2_page_payload).unwrap();

                let broker = HostMemoryBroker::new(HostMemoryBrokerConfig::manual());
                let mut store_a = V3PagedPrefixStore::with_limits(
                    "mistral-5/nano",
                    schema_a,
                    page_tokens,
                    Some(dir.clone()),
                    Some(Arc::clone(&broker)),
                    page_bytes * 6,
                    4,
                    5,
                );
                let store_b = V3PagedPrefixStore::with_limits(
                    "qwen4-exp",
                    schema_b,
                    page_tokens,
                    Some(dir.clone()),
                    Some(Arc::clone(&broker)),
                    page_bytes * 6,
                    4,
                    5,
                );

                let b_tokens = build_branch_tokens(3, 2);
                let mut mock_b =
                    MockParkableModel::new(schema_b, page_tokens, page_bytes, state_bytes);
                mock_b.load_synthetic_sequence(&b_tokens);
                let tracker_b = SeqSlotTracker {
                    tokens: b_tokens.clone(),
                    ..Default::default()
                };
                let (b_tip, b_len) = park_prefix_v3(&mut mock_b, &store_b, 0, &tracker_b, true)
                    .unwrap()
                    .unwrap();
                assert_eq!(b_len, b_tokens.len());
                store_b.flush();

                for (op, branch, n_pages, force_disk) in ops {
                    let tokens = build_branch_tokens(branch, n_pages);
                    let mut probe_tokens = tokens.clone();
                    probe_tokens.push(999_999);

                    match op {
                        0 | 1 => {
                            let mut mock = MockParkableModel::new(
                                schema_a,
                                page_tokens,
                                page_bytes,
                                state_bytes,
                            );
                            mock.load_synthetic_sequence(&tokens);
                            let tracker = SeqSlotTracker {
                                tokens: tokens.clone(),
                                ..Default::default()
                            };
                            let parked =
                                park_prefix_v3(&mut mock, &store_a, 0, &tracker, force_disk)
                                    .unwrap();
                            assert!(parked.is_some());
                            store_a.flush();
                        }
                        2 => {
                            let _ = broker.evict_for_pressure(page_bytes * 3 + state_bytes);
                        }
                        3 => {
                            if let Some(hit) = find_best_parked_v3(
                                &store_a,
                                &probe_tokens,
                                &[],
                                &[0; 32],
                                &[0; 32],
                                0,
                            ) {
                                let mut dst = MockParkableModel::new(
                                    schema_a,
                                    page_tokens,
                                    page_bytes,
                                    state_bytes,
                                );
                                let live_tracker =
                                    if (branch & 1) == 0 && hit.token_count >= page_tokens * 2 {
                                        let prefix_toks = &tokens[..page_tokens];
                                        dst.load_synthetic_sequence(prefix_toks);
                                        SeqSlotTracker {
                                            tokens: prefix_toks.to_vec(),
                                            ..Default::default()
                                        }
                                    } else {
                                        SeqSlotTracker::default()
                                    };
                                if let Some(restored_len) =
                                    restore_prefix_v3(&mut dst, &store_a, 0, &live_tracker, &hit)
                                {
                                    let mut expected = MockParkableModel::new(
                                        schema_a,
                                        page_tokens,
                                        page_bytes,
                                        state_bytes,
                                    );
                                    expected.load_synthetic_sequence(&tokens[..restored_len]);
                                    assert_eq!(dst.pages, expected.pages);
                                    assert_eq!(dst.running_state, expected.running_state);
                                }
                            }
                        }
                        4 => {
                            store_a.flush();
                            let ckpts = store_a.disk_ckpts_snapshot();
                            if let Some((_, dc)) = ckpts.iter().next()
                                && dc.path.is_file()
                            {
                                let _ = std::fs::write(&dc.path, b"CLDV3CKP-corrupted");
                            }
                        }
                        5 => {
                            store_a.flush();
                            let refs = store_a.disk_page_refs_snapshot();
                            if let Some(&ph) = refs.keys().next() {
                                let ppath = v3_page_path(&dir, store_a.model_id(), &schema_a, &ph);
                                if ppath.is_file()
                                    && let Ok(mut raw) = std::fs::read(&ppath)
                                {
                                    raw.truncate(raw.len() / 2);
                                    let _ = std::fs::write(&ppath, &raw);
                                }
                            }
                        }
                        6 => {
                            let hex8 = schema_hex8(&schema_a);
                            let cdir = v3_model_root(&dir, store_a.model_id())
                                .join("v3")
                                .join("ckpts")
                                .join(&hex8);
                            let _ = std::fs::create_dir_all(&cdir);
                            let _ = std::fs::write(cdir.join("orphan.ckpt.1.0.tmp"), b"partial");
                        }
                        _ => {
                            store_a.rescan_disk();
                        }
                    }

                    store_a.verify_invariants();
                    store_b.verify_invariants();
                    assert_eq!(
                        broker.snapshot().tier_bytes[EvictionTier::PrefixRam.as_index()],
                        store_a.current_ram_bytes() + store_b.current_ram_bytes()
                    );
                }

                store_a.flush();
                drop(store_a);
                assert_eq!(
                    broker.snapshot().tier_bytes[EvictionTier::PrefixRam.as_index()],
                    store_b.current_ram_bytes()
                );

                store_a = V3PagedPrefixStore::with_limits(
                    "mistral-5/nano",
                    schema_a,
                    page_tokens,
                    Some(dir.clone()),
                    Some(Arc::clone(&broker)),
                    page_bytes * 6,
                    4,
                    5,
                );
                store_a.verify_invariants();

                assert!(store_b.has_ckpt_available(&b_tip));
                let mut b_probe = b_tokens.clone();
                b_probe.push(42);
                let b_hit =
                    find_best_parked_v3(&store_b, &b_probe, &[], &[0; 32], &[0; 32], 0).unwrap();
                let mut b_restored =
                    MockParkableModel::new(schema_b, page_tokens, page_bytes, state_bytes);
                assert_eq!(
                    restore_prefix_v3(
                        &mut b_restored,
                        &store_b,
                        0,
                        &SeqSlotTracker::default(),
                        &b_hit
                    ),
                    Some(b_tokens.len())
                );
                assert_eq!(b_restored.pages, mock_b.pages);
                assert_eq!(b_restored.running_state, mock_b.running_state);

                assert_eq!(std::fs::read(&v2_ckpt_file).unwrap(), v2_ckpt_payload);
                assert_eq!(std::fs::read(&v2_page_file).unwrap(), v2_page_payload);

                drop(store_a);
                drop(store_b);
                assert_eq!(broker.snapshot().active_clients, 0);
                let _ = std::fs::remove_dir_all(&dir);
                Ok(())
            })
            .unwrap();

        let _ = std::fs::remove_dir_all(&base_dir);
    }

    #[test]
    fn v3_disk_park_gap_tracks_slots_beyond_two() {
        let dir = std::env::temp_dir().join(format!(
            "caldera-v3-multislot-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let schema = [0x42u8; 32];
        let page_tokens = 256usize;
        let page_bytes = 64usize;
        let state_bytes = 32usize;
        let store = V3PagedPrefixStore::with_limits(
            "test-multislot",
            schema,
            page_tokens,
            Some(dir.clone()),
            None,
            page_bytes * 64,
            16,
            16,
        );
        let mut mock = MockParkableModel::new(schema, page_tokens, page_bytes, state_bytes);
        let slot = 5usize;

        let toks1: Vec<u32> = (1..=(V3_DISK_CKPT_GAP_TOKENS as u32)).collect();
        mock.load_synthetic_sequence(&toks1);
        let tr1 = SeqSlotTracker {
            tokens: toks1.clone(),
            ..Default::default()
        };
        let _ = park_prefix_v3(&mut mock, &store, slot, &tr1, false).unwrap();
        store.flush();
        assert_eq!(store.disk_ckpts_snapshot().len(), 1);

        let mut toks2 = toks1;
        toks2.extend((0..page_tokens as u32).map(|i| 100_000 + i));
        mock.load_synthetic_sequence(&toks2);
        let tr2 = SeqSlotTracker {
            tokens: toks2,
            ..Default::default()
        };
        let _ = park_prefix_v3(&mut mock, &store, slot, &tr2, false).unwrap();
        store.flush();
        assert_eq!(store.disk_ckpts_snapshot().len(), 1);

        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn v3_streaming_disk_format_matches_encoded_bytes_and_verifies() {
        let dir = std::env::temp_dir().join(format!(
            "caldera-v3-stream-fmt-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let schema = [0x33u8; 32];
        let model_id_hash = BlockHash::hash_bytes(b"stream-test");
        let page_hash = BlockHash([0x77u8; 32]);
        let page_payload: Vec<u8> = (0..131_072usize)
            .map(|i| ((i.wrapping_mul(17) ^ (i >> 3)) & 0xff) as u8)
            .collect();
        let ckpt_payload: Vec<u8> = (0..262_144usize)
            .map(|i| ((i.wrapping_mul(29) + 11) & 0xff) as u8)
            .collect();

        let page_path = dir.join("p.kvp");
        write_v3_page_atomic_synced(&page_path, &schema, &page_hash, &page_payload).unwrap();
        let disk_page = std::fs::read(&page_path).unwrap();
        assert_eq!(
            disk_page,
            encode_v3_page_bytes(&schema, &page_hash, &page_payload)
        );
        assert!(verify_v3_page_file(&page_path, &schema, &page_hash));
        let blob_page = read_v3_page_file_to_blob(&page_path, &schema, &page_hash).unwrap();
        assert_eq!(blob_page.as_slice(), page_payload.as_slice());

        let ckpt_path = dir.join("c.ckpt");
        let page_hashes = vec![page_hash, BlockHash([0x88u8; 32])];
        write_v3_ckpt_atomic_synced(
            &ckpt_path,
            &schema,
            &model_id_hash,
            384,
            768,
            &page_hashes,
            &ckpt_payload,
        )
        .unwrap();
        let disk_ckpt = std::fs::read(&ckpt_path).unwrap();
        assert_eq!(
            disk_ckpt,
            encode_v3_ckpt_bytes(
                &schema,
                &model_id_hash,
                384,
                768,
                &page_hashes,
                &ckpt_payload,
            )
        );
        let (hdr_only, none_blob) = read_v3_ckpt_file(
            &ckpt_path,
            Some(&schema),
            Some(&model_id_hash),
            Some(384),
            false,
        )
        .unwrap();
        assert!(none_blob.is_none());
        assert_eq!(hdr_only.token_count, 768);
        assert_eq!(hdr_only.page_hashes, page_hashes);

        let (hdr_full, some_blob) = read_v3_ckpt_file(
            &ckpt_path,
            Some(&schema),
            Some(&model_id_hash),
            Some(384),
            true,
        )
        .unwrap();
        assert_eq!(hdr_full, hdr_only);
        assert_eq!(some_blob.unwrap().as_slice(), ckpt_payload.as_slice());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn v3_prefix_ram_eviction_releases_process_rss_immediately() {
        let broker = HostMemoryBroker::new(HostMemoryBrokerConfig::manual());
        let schema = [0x91u8; 32];
        let page_tokens = 16usize;
        let page_bytes = 2 << 20;
        let state_bytes = 4 << 20;
        let store = V3PagedPrefixStore::with_limits(
            "rss-evict-test",
            schema,
            page_tokens,
            None,
            Some(Arc::clone(&broker)),
            128 << 20,
            8,
            8,
        );

        let rss_base = caldera_hal::read_process_rss_bytes();
        let n_pages = 32usize;
        let tokens: Vec<u32> = (0..(n_pages * page_tokens) as u32).collect();
        let mut mock = MockParkableModel::new(schema, page_tokens, page_bytes, state_bytes);
        mock.load_synthetic_sequence(&tokens);
        let tracker = SeqSlotTracker {
            tokens,
            ..Default::default()
        };
        let parked = park_prefix_v3(&mut mock, &store, 0, &tracker, false).unwrap();
        assert!(parked.is_some());
        drop(mock);

        assert_eq!(
            store.current_ram_bytes(),
            n_pages * page_bytes + state_bytes
        );
        let rss_peak = caldera_hal::read_process_rss_bytes();
        assert!(
            rss_peak >= rss_base + (48 << 20),
            "expected PrefixRam rss growth >= 48 MiB, base={rss_base} peak={rss_peak}"
        );

        let freed = broker.evict_for_pressure(n_pages * page_bytes + state_bytes);
        assert_eq!(freed, n_pages * page_bytes + state_bytes);
        assert_eq!(store.current_ram_bytes(), 0);
        let rss_after = caldera_hal::read_process_rss_bytes();
        assert!(
            rss_peak.saturating_sub(rss_after) >= (48 << 20),
            "expected PrefixRam eviction to drop process RSS >= 48 MiB, peak={rss_peak} after={rss_after}"
        );
    }
}
