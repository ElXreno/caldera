use crate::{DIRECT_IO_ALIGN, DirectFile, DirectUringReader, IoError, ReadSpan};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub const FLATCAKE_MAGIC: [u8; 8] = *b"FLTCAKE1";
pub const FLATCAKE_VERSION: u32 = 1;
pub const FLATCAKE_MIN_EXTENT_ALIGN: u64 = 1 << 20;
pub const FLATCAKE_DEFAULT_EXTENT_ALIGN: u64 = 2 << 20;
pub const FLATCAKE_MAX_INDEX_BYTES: u64 = 64 << 20;

const HEADER_BYTES: usize = 64;
const INDEX_START_OFFSET: u64 = 4096;
const ENTRY_BYTES: usize = 64;

fn fnv1a64_update(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    fnv1a64_update(0xcbf2_9ce4_8422_2325, bytes)
}

fn align_up_u64(v: u64, align: u64) -> Result<u64, IoError> {
    let mask = align - 1;
    v.checked_add(mask)
        .map(|x| x & !mask)
        .ok_or_else(|| IoError::InvalidFlatCake("extent alignment overflow".into()))
}

fn validate_extent_align(extent_align: u64) -> Result<(), IoError> {
    if extent_align < FLATCAKE_MIN_EXTENT_ALIGN || !extent_align.is_power_of_two() {
        return Err(IoError::AlignmentError(format!(
            "FlatCake extent_align must be a power of two >= {FLATCAKE_MIN_EXTENT_ALIGN}, got {extent_align}"
        )));
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlatCakeEntry {
    pub key: [u8; 32],
    pub extent_offset: u64,
    pub payload_len: u64,
    pub allocated_len: u64,
    pub payload_checksum: u64,
}

impl FlatCakeEntry {
    fn encode(&self, out: &mut [u8; ENTRY_BYTES]) {
        out[0..32].copy_from_slice(&self.key);
        out[32..40].copy_from_slice(&self.extent_offset.to_le_bytes());
        out[40..48].copy_from_slice(&self.payload_len.to_le_bytes());
        out[48..56].copy_from_slice(&self.allocated_len.to_le_bytes());
        out[56..64].copy_from_slice(&self.payload_checksum.to_le_bytes());
    }

    fn decode(src: &[u8; ENTRY_BYTES]) -> Self {
        let mut key = [0u8; 32];
        key.copy_from_slice(&src[0..32]);
        let extent_offset = u64::from_le_bytes(src[32..40].try_into().unwrap());
        let payload_len = u64::from_le_bytes(src[40..48].try_into().unwrap());
        let allocated_len = u64::from_le_bytes(src[48..56].try_into().unwrap());
        let payload_checksum = u64::from_le_bytes(src[56..64].try_into().unwrap());
        Self {
            key,
            extent_offset,
            payload_len,
            allocated_len,
            payload_checksum,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FlatCakeManifest {
    pub path: PathBuf,
    pub extent_align: u64,
    pub total_file_bytes: u64,
    pub entries: Vec<FlatCakeEntry>,
}

pub struct FlatCakeWriter {
    file: DirectFile,
    extent_align: u64,
    max_entries: usize,
    next_extent_offset: u64,
    entries: Vec<FlatCakeEntry>,
    keys: HashMap<[u8; 32], usize>,
}

impl FlatCakeWriter {
    pub fn create(path: impl AsRef<Path>, extent_align: u64) -> Result<Self, IoError> {
        validate_extent_align(extent_align)?;
        let file = DirectFile::create_write_once(path)?;
        let max_entries = ((extent_align - INDEX_START_OFFSET) as usize) / ENTRY_BYTES;
        let _ = file.fallocate(0, extent_align);
        Ok(Self {
            file,
            extent_align,
            max_entries,
            next_extent_offset: extent_align,
            entries: Vec::new(),
            keys: HashMap::new(),
        })
    }

    pub fn extent_align(&self) -> u64 {
        self.extent_align
    }

    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }

    pub fn append_extent(
        &mut self,
        ring: &mut DirectUringReader,
        key: [u8; 32],
        data: &[u8],
    ) -> Result<FlatCakeEntry, IoError> {
        if self.keys.contains_key(&key) {
            return Err(IoError::DuplicateKey);
        }
        if self.entries.len() >= self.max_entries {
            return Err(IoError::InvalidFlatCake(
                "FlatCake header index capacity exceeded".into(),
            ));
        }

        let payload_len = data.len() as u64;
        let allocated_len = align_up_u64(payload_len.max(1), self.extent_align)?;
        let extent_offset = self.next_extent_offset;
        let next_offset = extent_offset
            .checked_add(allocated_len)
            .ok_or_else(|| IoError::InvalidFlatCake("FlatCake file offset overflow".into()))?;

        let _ = self.file.fallocate(extent_offset, allocated_len);
        if !data.is_empty() {
            ring.write_aligned_fd(&self.file, extent_offset, data)?;
        }

        let payload_checksum = fnv1a64(data);
        let entry = FlatCakeEntry {
            key,
            extent_offset,
            payload_len,
            allocated_len,
            payload_checksum,
        };
        let idx = self.entries.len();
        self.entries.push(entry);
        self.keys.insert(key, idx);
        self.next_extent_offset = next_offset;
        Ok(entry)
    }

    pub fn finish(self, ring: &mut DirectUringReader) -> Result<FlatCakeManifest, IoError> {
        self.finish_inner(ring, true)
    }

    pub fn finish_nosync(self, ring: &mut DirectUringReader) -> Result<FlatCakeManifest, IoError> {
        self.finish_inner(ring, false)
    }

    fn finish_inner(
        self,
        ring: &mut DirectUringReader,
        do_sync: bool,
    ) -> Result<FlatCakeManifest, IoError> {
        let index_bytes = (self.entries.len() * ENTRY_BYTES) as u64;
        let total_meta_len = (INDEX_START_OFFSET as usize) + (index_bytes as usize);
        let aligned_meta_len = total_meta_len.div_ceil(DIRECT_IO_ALIGN) * DIRECT_IO_ALIGN;
        if aligned_meta_len as u64 > self.extent_align {
            return Err(IoError::InvalidFlatCake(
                "FlatCake index overflows extent 0".into(),
            ));
        }

        let mut meta_buf = vec![0u8; aligned_meta_len];
        for (i, entry) in self.entries.iter().enumerate() {
            let off = (INDEX_START_OFFSET as usize) + i * ENTRY_BYTES;
            let slot: &mut [u8; ENTRY_BYTES] =
                (&mut meta_buf[off..off + ENTRY_BYTES]).try_into().unwrap();
            entry.encode(slot);
        }

        meta_buf[0..8].copy_from_slice(&FLATCAKE_MAGIC);
        meta_buf[8..12].copy_from_slice(&FLATCAKE_VERSION.to_le_bytes());
        meta_buf[12..16].copy_from_slice(&0u32.to_le_bytes());
        meta_buf[16..24].copy_from_slice(&self.extent_align.to_le_bytes());
        meta_buf[24..28].copy_from_slice(&(self.entries.len() as u32).to_le_bytes());
        meta_buf[28..32].copy_from_slice(&0u32.to_le_bytes());
        meta_buf[32..40].copy_from_slice(&INDEX_START_OFFSET.to_le_bytes());
        meta_buf[40..48].copy_from_slice(&index_bytes.to_le_bytes());
        meta_buf[48..56].copy_from_slice(&self.next_extent_offset.to_le_bytes());

        let mut h = fnv1a64(&meta_buf[0..56]);
        h = fnv1a64_update(
            h,
            &meta_buf[INDEX_START_OFFSET as usize..(INDEX_START_OFFSET + index_bytes) as usize],
        );
        meta_buf[56..64].copy_from_slice(&h.to_le_bytes());

        ring.write_aligned_fd(&self.file, 0, &meta_buf)?;
        self.file.ftruncate(self.next_extent_offset)?;
        if do_sync {
            self.file.fdatasync()?;
        }

        Ok(FlatCakeManifest {
            path: self.file.path().to_path_buf(),
            extent_align: self.extent_align,
            total_file_bytes: self.next_extent_offset,
            entries: self.entries,
        })
    }
}

pub struct FlatCakeReader {
    file: DirectFile,
    extent_align: u64,
    total_file_bytes: u64,
    entries: Vec<FlatCakeEntry>,
    index: HashMap<[u8; 32], usize>,
}

impl FlatCakeReader {
    pub fn open(path: impl AsRef<Path>, ring: &mut DirectUringReader) -> Result<Self, IoError> {
        let file = DirectFile::open_readonly(path)?;
        let actual_file_len = file.file_len()?;
        if actual_file_len < DIRECT_IO_ALIGN as u64 {
            return Err(IoError::InvalidFlatCake(
                "FlatCake file smaller than single page".into(),
            ));
        }

        let mut hdr_page = vec![0u8; DIRECT_IO_ALIGN];
        ring.read_fd_spans_into_buffer(
            &file,
            &[ReadSpan {
                file_offset: 0,
                len: DIRECT_IO_ALIGN,
                dst_offset: 0,
            }],
            &mut hdr_page,
        )?;

        if hdr_page[0..8] != FLATCAKE_MAGIC {
            return Err(IoError::InvalidFlatCake("missing FlatCake magic".into()));
        }
        let version = u32::from_le_bytes(hdr_page[8..12].try_into().unwrap());
        if version != FLATCAKE_VERSION {
            return Err(IoError::InvalidFlatCake(format!(
                "unsupported FlatCake version {version}"
            )));
        }
        let extent_align = u64::from_le_bytes(hdr_page[16..24].try_into().unwrap());
        validate_extent_align(extent_align)?;
        let entry_count = u32::from_le_bytes(hdr_page[24..28].try_into().unwrap()) as usize;
        let index_offset = u64::from_le_bytes(hdr_page[32..40].try_into().unwrap());
        let index_bytes = u64::from_le_bytes(hdr_page[40..48].try_into().unwrap());
        let total_file_bytes = u64::from_le_bytes(hdr_page[48..56].try_into().unwrap());
        let expected_checksum = u64::from_le_bytes(hdr_page[56..HEADER_BYTES].try_into().unwrap());

        let expected_index_bytes = (entry_count as u64)
            .checked_mul(ENTRY_BYTES as u64)
            .ok_or_else(|| IoError::InvalidFlatCake("FlatCake index byte overflow".into()))?;
        let index_end = index_offset
            .checked_add(index_bytes)
            .ok_or_else(|| IoError::InvalidFlatCake("FlatCake index end overflow".into()))?;
        if index_offset != INDEX_START_OFFSET
            || index_bytes != expected_index_bytes
            || index_bytes > FLATCAKE_MAX_INDEX_BYTES
            || index_end > extent_align
            || index_end > actual_file_len
        {
            return Err(IoError::InvalidFlatCake(
                "corrupt FlatCake index bounds".into(),
            ));
        }
        if total_file_bytes < extent_align
            || !total_file_bytes.is_multiple_of(extent_align)
            || actual_file_len < total_file_bytes
        {
            return Err(IoError::InvalidFlatCake(format!(
                "FlatCake file size {actual_file_len} invalid for header total {total_file_bytes}"
            )));
        }

        let index_bytes_usize = usize::try_from(index_bytes)
            .map_err(|_| IoError::InvalidFlatCake("FlatCake index_bytes overflows usize".into()))?;
        let mut index_raw = vec![0u8; index_bytes_usize];
        if index_bytes_usize > 0 {
            ring.read_fd_spans_into_buffer(
                &file,
                &[ReadSpan {
                    file_offset: index_offset,
                    len: index_bytes_usize,
                    dst_offset: 0,
                }],
                &mut index_raw,
            )?;
        }

        let mut actual_checksum = fnv1a64(&hdr_page[0..56]);
        actual_checksum = fnv1a64_update(actual_checksum, &index_raw);
        if actual_checksum != expected_checksum {
            return Err(IoError::ChecksumMismatch {
                expected: expected_checksum,
                actual: actual_checksum,
            });
        }

        let mut entries = Vec::with_capacity(entry_count);
        let mut index = HashMap::with_capacity(entry_count);
        let mut min_next_offset = extent_align;
        for (i, chunk) in index_raw.as_chunks::<ENTRY_BYTES>().0.iter().enumerate() {
            let entry = FlatCakeEntry::decode(chunk);
            if entry.extent_offset < min_next_offset
                || !entry.extent_offset.is_multiple_of(extent_align)
                || entry.allocated_len < extent_align
                || !entry.allocated_len.is_multiple_of(extent_align)
                || entry.payload_len > entry.allocated_len
            {
                return Err(IoError::InvalidFlatCake(format!(
                    "entry {i} violates FlatCake >=1 MiB extent alignment invariant"
                )));
            }
            let end = entry
                .extent_offset
                .checked_add(entry.allocated_len)
                .ok_or_else(|| IoError::InvalidFlatCake("entry extent overflow".into()))?;
            if end > total_file_bytes {
                return Err(IoError::InvalidFlatCake(format!(
                    "entry {i} extends past FlatCake total_file_bytes"
                )));
            }
            if index.insert(entry.key, i).is_some() {
                return Err(IoError::DuplicateKey);
            }
            min_next_offset = end;
            entries.push(entry);
        }

        Ok(Self {
            file,
            extent_align,
            total_file_bytes,
            entries,
            index,
        })
    }

    pub fn extent_align(&self) -> u64 {
        self.extent_align
    }

    pub fn total_file_bytes(&self) -> u64 {
        self.total_file_bytes
    }

    pub fn entries(&self) -> &[FlatCakeEntry] {
        &self.entries
    }

    pub fn find(&self, key: &[u8; 32]) -> Option<&FlatCakeEntry> {
        self.index.get(key).map(|&i| &self.entries[i])
    }

    pub fn read_extent(
        &self,
        ring: &mut DirectUringReader,
        key: &[u8; 32],
    ) -> Result<Vec<u8>, IoError> {
        let entry = self.find(key).ok_or(IoError::KeyNotFound)?;
        let len = usize::try_from(entry.payload_len)
            .map_err(|_| IoError::InvalidFlatCake("payload_len overflows usize".into()))?;
        let mut out = vec![0u8; len];
        self.read_extent_into(ring, key, &mut out)?;
        Ok(out)
    }

    pub fn read_extent_into(
        &self,
        ring: &mut DirectUringReader,
        key: &[u8; 32],
        dst: &mut [u8],
    ) -> Result<usize, IoError> {
        let entry = *self.find(key).ok_or(IoError::KeyNotFound)?;
        let len = usize::try_from(entry.payload_len)
            .map_err(|_| IoError::InvalidFlatCake("payload_len overflows usize".into()))?;
        if dst.len() < len {
            return Err(IoError::BufferTooSmall {
                required: len,
                available: dst.len(),
            });
        }
        if len > 0 {
            ring.read_fd_spans_into_buffer(
                &self.file,
                &[ReadSpan {
                    file_offset: entry.extent_offset,
                    len,
                    dst_offset: 0,
                }],
                dst,
            )?;
        }
        let actual = fnv1a64(&dst[..len]);
        if actual != entry.payload_checksum {
            return Err(IoError::ChecksumMismatch {
                expected: entry.payload_checksum,
                actual,
            });
        }
        Ok(len)
    }

    pub fn read_extents_batch(
        &self,
        ring: &mut DirectUringReader,
        keys: &[[u8; 32]],
        dst: &mut [u8],
        dst_offsets: &[usize],
    ) -> Result<usize, IoError> {
        if keys.len() != dst_offsets.len() {
            return Err(IoError::InvalidArg(
                "keys and dst_offsets length mismatch".into(),
            ));
        }
        let mut spans = Vec::with_capacity(keys.len());
        let mut entries = Vec::with_capacity(keys.len());
        for (&key, &dst_offset) in keys.iter().zip(dst_offsets.iter()) {
            let entry = *self.find(&key).ok_or(IoError::KeyNotFound)?;
            let len = entry.payload_len as usize;
            let end = dst_offset
                .checked_add(len)
                .ok_or_else(|| IoError::InvalidArg("dst_offset overflow".into()))?;
            if end > dst.len() {
                return Err(IoError::BufferTooSmall {
                    required: end,
                    available: dst.len(),
                });
            }
            if len > 0 {
                spans.push(ReadSpan {
                    file_offset: entry.extent_offset,
                    len,
                    dst_offset,
                });
            }
            entries.push((entry, dst_offset));
        }

        let total = ring.read_fd_spans_into_buffer(&self.file, &spans, dst)?;
        for (entry, dst_offset) in entries {
            let len = entry.payload_len as usize;
            let actual = fnv1a64(&dst[dst_offset..dst_offset + len]);
            if actual != entry.payload_checksum {
                return Err(IoError::ChecksumMismatch {
                    expected: entry.payload_checksum,
                    actual,
                });
            }
        }
        Ok(total)
    }

    pub fn read_extent_into_registered(
        &self,
        ring: &mut DirectUringReader,
        key: &[u8; 32],
        buf_index: u16,
        dst_offset: usize,
    ) -> Result<usize, IoError> {
        let entry = *self.find(key).ok_or(IoError::KeyNotFound)?;
        let len = usize::try_from(entry.payload_len)
            .map_err(|_| IoError::InvalidFlatCake("payload_len overflows usize".into()))?;
        let Some((base_ptr, base_len)) = ring.registered_buffer(buf_index) else {
            return Err(IoError::BufferNotRegistered(buf_index));
        };
        let aligned_len = len
            .div_ceil(DIRECT_IO_ALIGN)
            .checked_mul(DIRECT_IO_ALIGN)
            .ok_or_else(|| IoError::InvalidArg("aligned_len overflow".into()))?;
        let _logical_end = dst_offset
            .checked_add(len)
            .ok_or_else(|| IoError::InvalidArg("dst_offset + len overflow".into()))?;
        let dma_end = dst_offset
            .checked_add(aligned_len)
            .ok_or_else(|| IoError::InvalidArg("dst_offset + aligned_len overflow".into()))?;
        if dma_end > base_len {
            return Err(IoError::BufferTooSmall {
                required: dma_end,
                available: base_len,
            });
        }
        if aligned_len > 0 {
            ring.read_fd_spans_into_registered(
                &self.file,
                buf_index,
                &[ReadSpan {
                    file_offset: entry.extent_offset,
                    len: aligned_len,
                    dst_offset,
                }],
            )?;
        }
        let actual = unsafe {
            let slice = std::slice::from_raw_parts(base_ptr.add(dst_offset), len);
            fnv1a64(slice)
        };
        if actual != entry.payload_checksum {
            return Err(IoError::ChecksumMismatch {
                expected: entry.payload_checksum,
                actual,
            });
        }
        Ok(len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn make_key(tag: u8) -> [u8; 32] {
        let mut k = [0u8; 32];
        for (i, b) in k.iter_mut().enumerate() {
            *b = tag.wrapping_mul(31).wrapping_add(i as u8);
        }
        k
    }

    #[test]
    fn flatcake_write_once_and_batched_direct_read_roundtrip() {
        let path = std::env::temp_dir().join("caldera_flatcake_roundtrip.fc");
        let _ = fs::remove_file(&path);

        let mut ring = DirectUringReader::new(32, 2 << 20).unwrap();
        assert!(FlatCakeWriter::create(&path, 512 * 1024).is_err());

        let mut writer = FlatCakeWriter::create(&path, FLATCAKE_MIN_EXTENT_ALIGN).unwrap();
        let k0 = make_key(1);
        let k1 = make_key(2);
        let k2 = make_key(3);
        let p0: Vec<u8> = (0..131_072u32)
            .map(|i| (i.wrapping_mul(7) & 0xff) as u8)
            .collect();
        let p1: Vec<u8> = (0..1_200_000u32)
            .map(|i| (i.wrapping_mul(13) & 0xff) as u8)
            .collect();
        let p2: Vec<u8> = (0..12_345u32)
            .map(|i| (i.wrapping_mul(29) & 0xff) as u8)
            .collect();

        let e0 = writer.append_extent(&mut ring, k0, &p0).unwrap();
        assert!(matches!(
            writer.append_extent(&mut ring, k0, &p0),
            Err(IoError::DuplicateKey)
        ));
        let e1 = writer.append_extent(&mut ring, k1, &p1).unwrap();
        let e2 = writer.append_extent(&mut ring, k2, &p2).unwrap();

        assert_eq!(e0.extent_offset, 1 << 20);
        assert_eq!(e0.allocated_len, 1 << 20);
        assert_eq!(e1.extent_offset, 2 << 20);
        assert_eq!(e1.allocated_len, 2 << 20);
        assert_eq!(e2.extent_offset, 4 << 20);
        assert_eq!(e2.allocated_len, 1 << 20);

        let manifest = writer.finish(&mut ring).unwrap();
        assert_eq!(manifest.total_file_bytes, 5 << 20);
        assert_eq!(fs::metadata(&path).unwrap().len(), 5 << 20);

        assert!(FlatCakeWriter::create(&path, FLATCAKE_MIN_EXTENT_ALIGN).is_err());

        let reader = FlatCakeReader::open(&path, &mut ring).unwrap();
        assert_eq!(reader.extent_align(), FLATCAKE_MIN_EXTENT_ALIGN);
        assert_eq!(reader.entries().len(), 3);
        assert_eq!(reader.read_extent(&mut ring, &k0).unwrap(), p0);
        assert_eq!(reader.read_extent(&mut ring, &k1).unwrap(), p1);
        assert_eq!(reader.read_extent(&mut ring, &k2).unwrap(), p2);

        let mut batch_dst = vec![0u8; p0.len() + p2.len()];
        let total = reader
            .read_extents_batch(&mut ring, &[k2, k0], &mut batch_dst, &[0, p2.len()])
            .unwrap();
        assert_eq!(total, p0.len() + p2.len());
        assert_eq!(&batch_dst[..p2.len()], &p2[..]);
        assert_eq!(&batch_dst[p2.len()..], &p0[..]);

        let ext_len = 2 << 20;
        let ext_ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                ext_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            ) as *mut u8
        };
        let buf_idx = unsafe { ring.register_external_buffer(ext_ptr, ext_len) }.unwrap();
        let got_len = reader
            .read_extent_into_registered(&mut ring, &k1, buf_idx, 0)
            .unwrap();
        assert_eq!(got_len, p1.len());
        let reg_slice = unsafe { std::slice::from_raw_parts(ext_ptr, p1.len()) };
        assert_eq!(reg_slice, &p1[..]);
        ring.unregister_external_buffers().unwrap();
        unsafe { libc::munmap(ext_ptr as *mut libc::c_void, ext_len) };

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn flatcake_detects_payload_corruption() {
        let path = std::env::temp_dir().join("caldera_flatcake_corrupt.fc");
        let _ = fs::remove_file(&path);

        let mut ring = DirectUringReader::new(32, 2 << 20).unwrap();
        let mut writer = FlatCakeWriter::create(&path, FLATCAKE_MIN_EXTENT_ALIGN).unwrap();
        let k0 = make_key(9);
        let payload = vec![0x55u8; 8192];
        let entry = writer.append_extent(&mut ring, k0, &payload).unwrap();
        writer.finish(&mut ring).unwrap();

        let mut raw = fs::read(&path).unwrap();
        raw[entry.extent_offset as usize + 123] ^= 0xff;
        fs::write(&path, &raw).unwrap();

        let reader = FlatCakeReader::open(&path, &mut ring).unwrap();
        let err = reader.read_extent(&mut ring, &k0).unwrap_err();
        assert!(matches!(err, IoError::ChecksumMismatch { .. }));

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn flatcake_direct_io_on_real_zfs_scratch() {
        let dir = std::env::temp_dir();
        if caldera_hal::detect_fs_kind(&dir) != caldera_hal::FsKind::Zfs {
            return;
        }
        let path = dir.join(format!(
            "caldera_flatcake_zfs_direct_{}.fc",
            std::process::id()
        ));
        let _ = fs::remove_file(&path);

        let mut ring = DirectUringReader::new(32, 2 << 20).unwrap();
        let mut writer = FlatCakeWriter::create(&path, FLATCAKE_MIN_EXTENT_ALIGN).unwrap();
        let k = make_key(42);
        let data: Vec<u8> = (0..65_536u32)
            .map(|i| (i.wrapping_mul(53) & 0xff) as u8)
            .collect();
        writer.append_extent(&mut ring, k, &data).unwrap();
        writer.finish(&mut ring).unwrap();

        let reader = FlatCakeReader::open(&path, &mut ring).unwrap();
        assert_eq!(reader.read_extent(&mut ring, &k).unwrap(), data);
        drop(reader);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn flatcake_multi_chunk_staging_header_corrupt_and_empty_container() {
        let path = std::env::temp_dir().join("caldera_flatcake_small_staging.fc");
        let _ = fs::remove_file(&path);
        let mut small_ring = DirectUringReader::new(32, 64 * 1024).unwrap();
        let mut writer = FlatCakeWriter::create(&path, FLATCAKE_MIN_EXTENT_ALIGN).unwrap();
        let k = make_key(77);
        let big: Vec<u8> = (0..300_003u32)
            .map(|i| ((i.wrapping_mul(41) ^ (i >> 3)) & 0xff) as u8)
            .collect();
        writer.append_extent(&mut small_ring, k, &big).unwrap();
        writer.finish(&mut small_ring).unwrap();

        let reader = FlatCakeReader::open(&path, &mut small_ring).unwrap();
        assert_eq!(reader.read_extent(&mut small_ring, &k).unwrap(), big);
        drop(reader);

        let mut raw = fs::read(&path).unwrap();
        raw[4096 + 40] ^= 0x01;
        fs::write(&path, &raw).unwrap();
        assert!(matches!(
            FlatCakeReader::open(&path, &mut small_ring),
            Err(IoError::ChecksumMismatch { .. })
        ));
        let _ = fs::remove_file(&path);

        let empty_path = std::env::temp_dir().join("caldera_flatcake_empty.fc");
        let _ = fs::remove_file(&empty_path);
        let empty_writer = FlatCakeWriter::create(&empty_path, FLATCAKE_MIN_EXTENT_ALIGN).unwrap();
        let manifest = empty_writer.finish(&mut small_ring).unwrap();
        assert_eq!(manifest.entries.len(), 0);
        assert_eq!(manifest.total_file_bytes, FLATCAKE_MIN_EXTENT_ALIGN);
        let empty_reader = FlatCakeReader::open(&empty_path, &mut small_ring).unwrap();
        assert!(empty_reader.entries().is_empty());
        assert!(matches!(
            empty_reader.read_extent(&mut small_ring, &k),
            Err(IoError::KeyNotFound)
        ));
        drop(empty_reader);
        let _ = fs::remove_file(&empty_path);
    }

    #[test]
    fn flatcake_rejects_huge_sparse_index_and_registered_rounding_overrun() {
        let sparse_path = std::env::temp_dir().join(format!(
            "caldera_flatcake_sparse_oom_{}.fc",
            std::process::id()
        ));
        let _ = fs::remove_file(&sparse_path);
        {
            let f = fs::File::create(&sparse_path).unwrap();
            let mut hdr = vec![0u8; 4096];
            let huge_align: u64 = 1u64 << 38;
            let huge_entries: u32 = 1u32 << 28;
            let huge_index_bytes: u64 = (huge_entries as u64) * (ENTRY_BYTES as u64);
            hdr[0..8].copy_from_slice(&FLATCAKE_MAGIC);
            hdr[8..12].copy_from_slice(&FLATCAKE_VERSION.to_le_bytes());
            hdr[16..24].copy_from_slice(&huge_align.to_le_bytes());
            hdr[24..28].copy_from_slice(&huge_entries.to_le_bytes());
            hdr[32..40].copy_from_slice(&INDEX_START_OFFSET.to_le_bytes());
            hdr[40..48].copy_from_slice(&huge_index_bytes.to_le_bytes());
            hdr[48..56].copy_from_slice(&huge_align.to_le_bytes());
            use std::io::Write;
            let mut fw = &f;
            fw.write_all(&hdr).unwrap();
            let _ = f.set_len(huge_align);
        }
        let mut ring = DirectUringReader::new(16, 64 * 1024).unwrap();
        assert!(matches!(
            FlatCakeReader::open(&sparse_path, &mut ring),
            Err(IoError::InvalidFlatCake(_))
        ));
        let _ = fs::remove_file(&sparse_path);

        let reg_test_path = std::env::temp_dir().join(format!(
            "caldera_flatcake_reg_overrun_{}.fc",
            std::process::id()
        ));
        let _ = fs::remove_file(&reg_test_path);
        let mut writer = FlatCakeWriter::create(&reg_test_path, FLATCAKE_MIN_EXTENT_ALIGN).unwrap();
        let k = make_key(55);
        writer.append_extent(&mut ring, k, &[0xAB; 5000]).unwrap();
        writer.finish_nosync(&mut ring).unwrap();
        let reader = FlatCakeReader::open(&reg_test_path, &mut ring).unwrap();

        let one_page = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                4096,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            ) as *mut u8
        };
        assert_ne!(one_page as *mut libc::c_void, libc::MAP_FAILED);
        match unsafe { ring.register_external_buffer(one_page, 4096) } {
            Ok(idx) => {
                assert!(matches!(
                    reader.read_extent_into_registered(&mut ring, &k, idx, 0),
                    Err(IoError::BufferTooSmall {
                        required: 8192,
                        available: 4096
                    })
                ));
                assert!(matches!(
                    reader.read_extent_into_registered(&mut ring, &k, idx, usize::MAX - 16),
                    Err(IoError::InvalidArg(_))
                ));
                ring.unregister_external_buffers().unwrap();
            }
            Err(IoError::Os(ref e)) if e.raw_os_error() == Some(libc::ENOMEM) => {}
            Err(e) => panic!("unexpected register_external_buffer error: {e:?}"),
        }
        unsafe { libc::munmap(one_page as *mut libc::c_void, 4096) };
        drop(reader);
        let _ = fs::remove_file(&reg_test_path);
    }
}
