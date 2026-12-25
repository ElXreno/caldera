use crate::{
    DirectUringReader, FLATCAKE_DEFAULT_EXTENT_ALIGN, FlatCakeManifest, FlatCakeReader,
    FlatCakeWriter, IoError,
};
use caldera_hal::{FsKind, detect_fs_kind};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub const MISTRAL5_SDSA_LAYERS: usize = 8;
pub const MISTRAL5_SDSA_PAGE_BYTES: usize = 256 * 1024;
pub const MISTRAL5_SDSA_KV_EXTENT_BYTES: usize = MISTRAL5_SDSA_LAYERS * MISTRAL5_SDSA_PAGE_BYTES;
pub const MISTRAL5_GDP_LAYERS: usize = 32;
pub const MISTRAL5_GDP_LAYER_STATE_BYTES: usize = 24 * 64 * 128 * 4;
pub const MISTRAL5_GDP_LAYER_CONV_BYTES: usize = 3 * 16896 * 4;
pub const MISTRAL5_GDP_CHECKPOINT_BYTES: usize =
    MISTRAL5_GDP_LAYERS * (MISTRAL5_GDP_LAYER_STATE_BYTES + MISTRAL5_GDP_LAYER_CONV_BYTES);
pub const DEFAULT_PARKING_DIR: &str = "prefix-park";

const PARK_BUNDLE_MAGIC: [u8; 8] = *b"CPARK001";
const PARK_BUNDLE_VERSION: u32 = 1;
const PARK_HEADER_BYTES: usize = 32;
const PARK_RECORD_BYTES: usize = 80;

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

fn sha256_bytes(parts: &[&[u8]]) -> [u8; 32] {
    let mut state: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    let mut buf = [0u8; 64];
    let mut buf_len = 0usize;
    let mut total_bits = 0u64;

    let compress = |st: &mut [u32; 8], block: &[u8; 64]| {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *st;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        st[0] = st[0].wrapping_add(a);
        st[1] = st[1].wrapping_add(b);
        st[2] = st[2].wrapping_add(c);
        st[3] = st[3].wrapping_add(d);
        st[4] = st[4].wrapping_add(e);
        st[5] = st[5].wrapping_add(f);
        st[6] = st[6].wrapping_add(g);
        st[7] = st[7].wrapping_add(h);
    };

    for &part in parts {
        total_bits = total_bits.wrapping_add((part.len() as u64) * 8);
        let mut off = 0usize;
        while off < part.len() {
            let take = (64 - buf_len).min(part.len() - off);
            buf[buf_len..buf_len + take].copy_from_slice(&part[off..off + take]);
            buf_len += take;
            off += take;
            if buf_len == 64 {
                compress(&mut state, &buf);
                buf_len = 0;
            }
        }
    }

    buf[buf_len] = 0x80;
    buf_len += 1;
    if buf_len > 56 {
        buf[buf_len..64].fill(0);
        compress(&mut state, &buf);
        buf_len = 0;
    }
    buf[buf_len..56].fill(0);
    buf[56..64].copy_from_slice(&total_bits.to_be_bytes());
    compress(&mut state, &buf);

    let mut out = [0u8; 32];
    for (i, word) in state.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

pub fn park_kv_extent_key(block_hash: [u8; 32]) -> [u8; 32] {
    sha256_bytes(&[b"CALDERA_PARK_KV_V1", &block_hash])
}

pub fn park_gdp_extent_key(block_hash: [u8; 32]) -> [u8; 32] {
    sha256_bytes(&[b"CALDERA_PARK_GDP_V1", &block_hash])
}

pub fn park_manifest_extent_key() -> [u8; 32] {
    sha256_bytes(&[b"CALDERA_PARK_MANIFEST_V1"])
}

pub fn park_bundle_path(dir: impl AsRef<Path>, tip_hash: &[u8; 32]) -> PathBuf {
    let mut hex = String::with_capacity(64 + 3);
    for b in tip_hash {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex.push_str(".fc");
    dir.as_ref().join(hex)
}

fn check_xfs_target(path: &Path) -> Result<(), IoError> {
    let probe = if path.exists() {
        path.to_path_buf()
    } else if let Some(parent) = path.parent() {
        if parent.as_os_str().is_empty() {
            PathBuf::from(".")
        } else {
            parent.to_path_buf()
        }
    } else {
        PathBuf::from(".")
    };
    let kind = detect_fs_kind(&probe);
    if kind != FsKind::Xfs {
        return Err(IoError::InvalidParkingBundle(format!(
            "prefix parking requires XFS at {}, found {:?}",
            probe.display(),
            kind
        )));
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefixParkPolicy {
    pub require_xfs: bool,
    pub extent_align: u64,
    pub expected_kv_extent_bytes: Option<usize>,
    pub expected_gdp_checkpoint_bytes: usize,
}

impl PrefixParkPolicy {
    pub const fn mistral5(require_xfs: bool) -> Self {
        Self {
            require_xfs,
            extent_align: FLATCAKE_DEFAULT_EXTENT_ALIGN,
            expected_kv_extent_bytes: Some(MISTRAL5_SDSA_KV_EXTENT_BYTES),
            expected_gdp_checkpoint_bytes: MISTRAL5_GDP_CHECKPOINT_BYTES,
        }
    }

    pub const fn xfs_strict() -> Self {
        Self::mistral5(true)
    }

    pub const fn flexible(extent_align: u64) -> Self {
        Self {
            require_xfs: false,
            extent_align,
            expected_kv_extent_bytes: None,
            expected_gdp_checkpoint_bytes: MISTRAL5_GDP_CHECKPOINT_BYTES,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParkedBlockRecord {
    pub block_hash: [u8; 32],
    pub parent_hash: [u8; 32],
    pub token_count: u32,
    pub kv_bytes: u32,
    pub gdp_bytes: u32,
    pub flags: u32,
}

impl ParkedBlockRecord {
    fn encode(&self, dst: &mut [u8; PARK_RECORD_BYTES]) {
        dst[0..32].copy_from_slice(&self.block_hash);
        dst[32..64].copy_from_slice(&self.parent_hash);
        dst[64..68].copy_from_slice(&self.token_count.to_le_bytes());
        dst[68..72].copy_from_slice(&self.kv_bytes.to_le_bytes());
        dst[72..76].copy_from_slice(&self.gdp_bytes.to_le_bytes());
        dst[76..80].copy_from_slice(&self.flags.to_le_bytes());
    }

    fn decode(src: &[u8; PARK_RECORD_BYTES]) -> Self {
        let mut block_hash = [0u8; 32];
        let mut parent_hash = [0u8; 32];
        block_hash.copy_from_slice(&src[0..32]);
        parent_hash.copy_from_slice(&src[32..64]);
        let token_count = u32::from_le_bytes(src[64..68].try_into().unwrap());
        let kv_bytes = u32::from_le_bytes(src[68..72].try_into().unwrap());
        let gdp_bytes = u32::from_le_bytes(src[72..76].try_into().unwrap());
        let flags = u32::from_le_bytes(src[76..80].try_into().unwrap());
        Self {
            block_hash,
            parent_hash,
            token_count,
            kv_bytes,
            gdp_bytes,
            flags,
        }
    }
}

pub struct PrefixParkWriter {
    writer: FlatCakeWriter,
    policy: PrefixParkPolicy,
    records: Vec<ParkedBlockRecord>,
    seen: HashMap<[u8; 32], usize>,
}

impl PrefixParkWriter {
    pub fn create(path: impl AsRef<Path>, policy: PrefixParkPolicy) -> Result<Self, IoError> {
        let p = path.as_ref();
        if policy.require_xfs {
            check_xfs_target(p)?;
        }
        let writer = FlatCakeWriter::create(p, policy.extent_align)?;
        Ok(Self {
            writer,
            policy,
            records: Vec::new(),
            seen: HashMap::new(),
        })
    }

    pub fn record_count(&self) -> usize {
        self.records.len()
    }

    pub fn park_block(
        &mut self,
        ring: &mut DirectUringReader,
        block_hash: [u8; 32],
        parent_hash: [u8; 32],
        token_count: u32,
        kv_and_indexer: Option<&[u8]>,
        gdp_checkpoint: Option<&[u8]>,
    ) -> Result<ParkedBlockRecord, IoError> {
        if self.seen.contains_key(&block_hash) {
            return Err(IoError::DuplicateKey);
        }
        if kv_and_indexer.is_none() && gdp_checkpoint.is_none() {
            return Err(IoError::InvalidParkingBundle(
                "park_block requires kv_and_indexer or gdp_checkpoint".into(),
            ));
        }

        let kv_bytes = if let Some(kv) = kv_and_indexer {
            if let Some(exp) = self.policy.expected_kv_extent_bytes
                && kv.len() != exp
            {
                return Err(IoError::InvalidParkingBundle(format!(
                    "kv+indexer extent length {} != expected {}",
                    kv.len(),
                    exp
                )));
            }
            u32::try_from(kv.len())
                .map_err(|_| IoError::InvalidParkingBundle("kv extent too large".into()))?
        } else {
            0
        };

        let gdp_bytes = if let Some(gdp) = gdp_checkpoint {
            if gdp.len() != self.policy.expected_gdp_checkpoint_bytes {
                return Err(IoError::InvalidParkingBundle(format!(
                    "gdp checkpoint length {} != expected {}",
                    gdp.len(),
                    self.policy.expected_gdp_checkpoint_bytes
                )));
            }
            u32::try_from(gdp.len())
                .map_err(|_| IoError::InvalidParkingBundle("gdp extent too large".into()))?
        } else {
            0
        };

        if let Some(kv) = kv_and_indexer {
            self.writer
                .append_extent(ring, park_kv_extent_key(block_hash), kv)?;
        }
        if let Some(gdp) = gdp_checkpoint {
            self.writer
                .append_extent(ring, park_gdp_extent_key(block_hash), gdp)?;
        }

        let mut flags = 0u32;
        if kv_and_indexer.is_some() {
            flags |= 1 << 0;
        }
        if gdp_checkpoint.is_some() {
            flags |= 1 << 1;
        }
        let rec = ParkedBlockRecord {
            block_hash,
            parent_hash,
            token_count,
            kv_bytes,
            gdp_bytes,
            flags,
        };
        let idx = self.records.len();
        self.records.push(rec);
        self.seen.insert(block_hash, idx);
        Ok(rec)
    }

    pub fn finish(self, ring: &mut DirectUringReader) -> Result<FlatCakeManifest, IoError> {
        self.finish_inner(ring, true)
    }

    pub fn finish_nosync(self, ring: &mut DirectUringReader) -> Result<FlatCakeManifest, IoError> {
        self.finish_inner(ring, false)
    }

    fn finish_inner(
        mut self,
        ring: &mut DirectUringReader,
        do_sync: bool,
    ) -> Result<FlatCakeManifest, IoError> {
        let mut manifest_bytes =
            vec![0u8; PARK_HEADER_BYTES + self.records.len() * PARK_RECORD_BYTES];
        manifest_bytes[0..8].copy_from_slice(&PARK_BUNDLE_MAGIC);
        manifest_bytes[8..12].copy_from_slice(&PARK_BUNDLE_VERSION.to_le_bytes());
        manifest_bytes[12..16].copy_from_slice(&(self.records.len() as u32).to_le_bytes());
        manifest_bytes[16..20].copy_from_slice(
            &(self.policy.expected_kv_extent_bytes.unwrap_or(0) as u32).to_le_bytes(),
        );
        manifest_bytes[20..24]
            .copy_from_slice(&(self.policy.expected_gdp_checkpoint_bytes as u32).to_le_bytes());

        for (i, rec) in self.records.iter().enumerate() {
            let off = PARK_HEADER_BYTES + i * PARK_RECORD_BYTES;
            let slot: &mut [u8; PARK_RECORD_BYTES] = (&mut manifest_bytes
                [off..off + PARK_RECORD_BYTES])
                .try_into()
                .unwrap();
            rec.encode(slot);
        }

        self.writer
            .append_extent(ring, park_manifest_extent_key(), &manifest_bytes)?;
        if do_sync {
            self.writer.finish(ring)
        } else {
            self.writer.finish_nosync(ring)
        }
    }
}

pub struct PrefixParkReader {
    reader: FlatCakeReader,
    expected_kv_bytes: u32,
    expected_gdp_bytes: u32,
    records: Vec<ParkedBlockRecord>,
    index: HashMap<[u8; 32], usize>,
}

impl PrefixParkReader {
    pub fn open(path: impl AsRef<Path>, ring: &mut DirectUringReader) -> Result<Self, IoError> {
        let reader = FlatCakeReader::open(path, ring)?;
        let raw = reader.read_extent(ring, &park_manifest_extent_key())?;
        if raw.len() < PARK_HEADER_BYTES {
            return Err(IoError::InvalidParkingBundle(
                "parking manifest shorter than header".into(),
            ));
        }
        if raw[0..8] != PARK_BUNDLE_MAGIC {
            return Err(IoError::InvalidParkingBundle(
                "invalid parking manifest magic".into(),
            ));
        }
        let version = u32::from_le_bytes(raw[8..12].try_into().unwrap());
        if version != PARK_BUNDLE_VERSION {
            return Err(IoError::InvalidParkingBundle(format!(
                "unsupported parking bundle version {version}"
            )));
        }
        let count = u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
        let expected_kv_bytes = u32::from_le_bytes(raw[16..20].try_into().unwrap());
        let expected_gdp_bytes = u32::from_le_bytes(raw[20..24].try_into().unwrap());
        let need_len = count
            .checked_mul(PARK_RECORD_BYTES)
            .and_then(|b| b.checked_add(PARK_HEADER_BYTES))
            .ok_or_else(|| {
                IoError::InvalidParkingBundle("parking manifest size overflow".into())
            })?;
        if raw.len() != need_len {
            return Err(IoError::InvalidParkingBundle(format!(
                "parking manifest size {} != expected {}",
                raw.len(),
                need_len
            )));
        }

        let mut records = Vec::with_capacity(count);
        let mut index = HashMap::with_capacity(count);
        for (i, chunk) in raw[PARK_HEADER_BYTES..]
            .as_chunks::<PARK_RECORD_BYTES>()
            .0
            .iter()
            .enumerate()
        {
            let rec = ParkedBlockRecord::decode(chunk);
            if rec.kv_bytes > 0 {
                let entry = reader
                    .find(&park_kv_extent_key(rec.block_hash))
                    .ok_or(IoError::KeyNotFound)?;
                if entry.payload_len != rec.kv_bytes as u64 {
                    return Err(IoError::InvalidParkingBundle(
                        "kv extent payload length mismatch".into(),
                    ));
                }
            }
            if rec.gdp_bytes > 0 {
                let entry = reader
                    .find(&park_gdp_extent_key(rec.block_hash))
                    .ok_or(IoError::KeyNotFound)?;
                if entry.payload_len != rec.gdp_bytes as u64 {
                    return Err(IoError::InvalidParkingBundle(
                        "gdp extent payload length mismatch".into(),
                    ));
                }
            }
            if index.insert(rec.block_hash, i).is_some() {
                return Err(IoError::DuplicateKey);
            }
            records.push(rec);
        }

        Ok(Self {
            reader,
            expected_kv_bytes,
            expected_gdp_bytes,
            records,
            index,
        })
    }

    pub fn expected_kv_bytes(&self) -> u32 {
        self.expected_kv_bytes
    }

    pub fn expected_gdp_bytes(&self) -> u32 {
        self.expected_gdp_bytes
    }

    pub fn records(&self) -> &[ParkedBlockRecord] {
        &self.records
    }

    pub fn find_record(&self, block_hash: &[u8; 32]) -> Option<&ParkedBlockRecord> {
        self.index.get(block_hash).map(|&i| &self.records[i])
    }

    pub fn flatcake(&self) -> &FlatCakeReader {
        &self.reader
    }

    pub fn restore_kv(
        &self,
        ring: &mut DirectUringReader,
        block_hash: &[u8; 32],
    ) -> Result<Vec<u8>, IoError> {
        let rec = self.find_record(block_hash).ok_or(IoError::KeyNotFound)?;
        if rec.kv_bytes == 0 {
            return Err(IoError::KeyNotFound);
        }
        self.reader
            .read_extent(ring, &park_kv_extent_key(*block_hash))
    }

    pub fn restore_kv_into(
        &self,
        ring: &mut DirectUringReader,
        block_hash: &[u8; 32],
        dst: &mut [u8],
    ) -> Result<usize, IoError> {
        let rec = self.find_record(block_hash).ok_or(IoError::KeyNotFound)?;
        if rec.kv_bytes == 0 {
            return Err(IoError::KeyNotFound);
        }
        self.reader
            .read_extent_into(ring, &park_kv_extent_key(*block_hash), dst)
    }

    pub fn restore_kv_into_registered(
        &self,
        ring: &mut DirectUringReader,
        block_hash: &[u8; 32],
        buf_index: u16,
        dst_offset: usize,
    ) -> Result<usize, IoError> {
        let rec = self.find_record(block_hash).ok_or(IoError::KeyNotFound)?;
        if rec.kv_bytes == 0 {
            return Err(IoError::KeyNotFound);
        }
        self.reader.read_extent_into_registered(
            ring,
            &park_kv_extent_key(*block_hash),
            buf_index,
            dst_offset,
        )
    }

    pub fn restore_gdp_checkpoint(
        &self,
        ring: &mut DirectUringReader,
        block_hash: &[u8; 32],
    ) -> Result<Vec<u8>, IoError> {
        let rec = self.find_record(block_hash).ok_or(IoError::KeyNotFound)?;
        if rec.gdp_bytes == 0 {
            return Err(IoError::KeyNotFound);
        }
        self.reader
            .read_extent(ring, &park_gdp_extent_key(*block_hash))
    }

    pub fn restore_gdp_checkpoint_into(
        &self,
        ring: &mut DirectUringReader,
        block_hash: &[u8; 32],
        dst: &mut [u8],
    ) -> Result<usize, IoError> {
        let rec = self.find_record(block_hash).ok_or(IoError::KeyNotFound)?;
        if rec.gdp_bytes == 0 {
            return Err(IoError::KeyNotFound);
        }
        self.reader
            .read_extent_into(ring, &park_gdp_extent_key(*block_hash), dst)
    }

    pub fn restore_gdp_checkpoint_into_registered(
        &self,
        ring: &mut DirectUringReader,
        block_hash: &[u8; 32],
        buf_index: u16,
        dst_offset: usize,
    ) -> Result<usize, IoError> {
        let rec = self.find_record(block_hash).ok_or(IoError::KeyNotFound)?;
        if rec.gdp_bytes == 0 {
            return Err(IoError::KeyNotFound);
        }
        self.reader.read_extent_into_registered(
            ring,
            &park_gdp_extent_key(*block_hash),
            buf_index,
            dst_offset,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    struct RemoveOnDrop(PathBuf);

    impl Drop for RemoveOnDrop {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    fn make_block_hash(tag: u8) -> [u8; 32] {
        sha256_bytes(&[&[tag]])
    }

    fn run_roundtrip_at(path: &Path, require_xfs: bool) {
        let _cleanup = RemoveOnDrop(path.to_path_buf());
        let _ = fs::remove_file(path);

        let mut ring = DirectUringReader::new(32, 4 << 20).unwrap();
        let policy = PrefixParkPolicy::mistral5(require_xfs);

        let h0 = make_block_hash(1);
        let h1 = make_block_hash(2);

        let kv0: Vec<u8> = (0..MISTRAL5_SDSA_KV_EXTENT_BYTES)
            .map(|i| ((i.wrapping_mul(13) ^ (i >> 9)) & 0xff) as u8)
            .collect();
        let kv1: Vec<u8> = (0..MISTRAL5_SDSA_KV_EXTENT_BYTES)
            .map(|i| ((i.wrapping_mul(37) ^ (i >> 7)) & 0xff) as u8)
            .collect();
        let gdp1: Vec<u8> = (0..MISTRAL5_GDP_CHECKPOINT_BYTES)
            .map(|i| ((i.wrapping_mul(53) ^ (i >> 11)) & 0xff) as u8)
            .collect();

        let mut writer = PrefixParkWriter::create(path, policy).unwrap();
        let bad_gdp = vec![0u8; 1024];
        assert!(matches!(
            writer.park_block(&mut ring, h0, [0u8; 32], 384, Some(&kv0), Some(&bad_gdp)),
            Err(IoError::InvalidParkingBundle(_))
        ));
        writer
            .park_block(&mut ring, h0, [0u8; 32], 384, Some(&kv0), None)
            .unwrap();
        writer
            .park_block(&mut ring, h1, h0, 768, Some(&kv1), Some(&gdp1))
            .unwrap();
        assert!(matches!(
            writer.park_block(&mut ring, h1, h0, 768, Some(&kv1), None),
            Err(IoError::DuplicateKey)
        ));
        let manifest = writer.finish(&mut ring).unwrap();
        assert_eq!(manifest.entries.len(), 4);

        let reader = PrefixParkReader::open(path, &mut ring).unwrap();
        assert_eq!(reader.records().len(), 2);
        assert_eq!(
            reader.expected_kv_bytes(),
            MISTRAL5_SDSA_KV_EXTENT_BYTES as u32
        );
        assert_eq!(
            reader.expected_gdp_bytes(),
            MISTRAL5_GDP_CHECKPOINT_BYTES as u32
        );
        assert!(matches!(
            reader.restore_gdp_checkpoint(&mut ring, &h0),
            Err(IoError::KeyNotFound)
        ));

        let restored_kv0 = reader.restore_kv(&mut ring, &h0).unwrap();
        assert_eq!(restored_kv0, kv0);

        let restored_kv1 = reader.restore_kv(&mut ring, &h1).unwrap();
        assert_eq!(restored_kv1, kv1);

        let mut restored_gdp1 = vec![0u8; MISTRAL5_GDP_CHECKPOINT_BYTES];
        let got_gdp_len = reader
            .restore_gdp_checkpoint_into(&mut ring, &h1, &mut restored_gdp1)
            .unwrap();
        assert_eq!(got_gdp_len, MISTRAL5_GDP_CHECKPOINT_BYTES);
        assert_eq!(restored_gdp1, gdp1);

        let reg_len = 32 << 20;
        let mut rl = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        let can_memlock = unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut rl) } == 0
            && (rl.rlim_cur == libc::RLIM_INFINITY || rl.rlim_cur as usize >= reg_len);
        if can_memlock {
            let reg_ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    reg_len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                    -1,
                    0,
                ) as *mut u8
            };
            assert_ne!(reg_ptr as *mut libc::c_void, libc::MAP_FAILED);
            let buf_idx = unsafe { ring.register_external_buffer(reg_ptr, reg_len) }.unwrap();
            let reg_got = reader
                .restore_gdp_checkpoint_into_registered(&mut ring, &h1, buf_idx, 0)
                .unwrap();
            assert_eq!(reg_got, MISTRAL5_GDP_CHECKPOINT_BYTES);
            let reg_slice = unsafe { std::slice::from_raw_parts(reg_ptr, reg_got) };
            assert_eq!(reg_slice, &gdp1[..]);
            ring.unregister_external_buffers().unwrap();
            unsafe { libc::munmap(reg_ptr as *mut libc::c_void, reg_len) };
        }
    }

    #[test]
    fn prefix_parking_flatcake_kv_and_gdp_31m_roundtrip_and_xfs_check() {
        assert_eq!(MISTRAL5_GDP_CHECKPOINT_BYTES, 31_653_888);
        assert_eq!(MISTRAL5_SDSA_KV_EXTENT_BYTES, 2_097_152);

        let tmp_path =
            std::env::temp_dir().join(format!("caldera_prefix_park_tmp_{}.fc", std::process::id()));
        assert!(matches!(
            PrefixParkWriter::create(&tmp_path, PrefixParkPolicy::xfs_strict()),
            Err(IoError::InvalidParkingBundle(_))
        ));
        run_roundtrip_at(&tmp_path, false);

        if let Some(park_dir_os) = std::env::var_os("CALDERA_TEST_PARK_DIR") {
            let xfs_dir = Path::new(&park_dir_os);
            if xfs_dir.is_dir() && detect_fs_kind(xfs_dir) == FsKind::Xfs {
                let tip = make_block_hash(99);
                let xfs_path = park_bundle_path(xfs_dir, &tip);
                let xfs_tmp_path = xfs_dir.join(format!(
                    ".caldera_park_test_{}_{}",
                    std::process::id(),
                    xfs_path.file_name().unwrap().to_string_lossy()
                ));
                run_roundtrip_at(&xfs_tmp_path, true);
            }
        }
    }
}
