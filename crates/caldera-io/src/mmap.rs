use crate::IoError;
use std::ffi::c_void;

pub const HOST_MMAP_ALIGN_BYTES: usize = 2 << 20;

pub struct HostMmapBuffer {
    ptr: *mut u8,
    len: usize,
    hugepage_advised: bool,
}

unsafe impl Send for HostMmapBuffer {}
unsafe impl Sync for HostMmapBuffer {}

impl HostMmapBuffer {
    pub fn alloc(len: usize, remaining_needed_bytes: usize) -> Result<Self, IoError> {
        if len == 0 {
            return Err(IoError::InvalidArg(
                "HostMmapBuffer len must be non-zero".to_string(),
            ));
        }
        let page = caldera_hal::system_page_size().max(4096) as usize;
        let map_len = len
            .div_ceil(page)
            .checked_mul(page)
            .ok_or_else(|| IoError::InvalidArg("HostMmapBuffer len overflow".to_string()))?;
        let align = HOST_MMAP_ALIGN_BYTES.max(page);
        let reserve_len = map_len.checked_add(align).ok_or_else(|| {
            IoError::InvalidArg("HostMmapBuffer reserve_len overflow".to_string())
        })?;
        let raw_ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                reserve_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if raw_ptr == libc::MAP_FAILED {
            return Err(IoError::Os(std::io::Error::last_os_error()));
        }
        let raw = raw_ptr as usize;
        let aligned = (raw + align - 1) & !(align - 1);
        let prefix = aligned - raw;
        let suffix = (raw + reserve_len) - (aligned + map_len);
        unsafe {
            if prefix > 0 {
                libc::munmap(raw_ptr, prefix);
            }
            if suffix > 0 {
                libc::munmap((aligned + map_len) as *mut c_void, suffix);
            }
        }
        let ptr = aligned as *mut u8;
        let hugepage_advised = caldera_hal::should_enable_thp_now(remaining_needed_bytes);
        unsafe {
            libc::madvise(ptr as *mut c_void, map_len, libc::MADV_DONTDUMP);
            libc::madvise(ptr as *mut c_void, map_len, libc::MADV_DONTFORK);
            if hugepage_advised {
                libc::madvise(ptr as *mut c_void, map_len, libc::MADV_HUGEPAGE);
            } else {
                libc::madvise(ptr as *mut c_void, map_len, libc::MADV_NOHUGEPAGE);
            }
        }
        Ok(Self {
            ptr,
            len: map_len,
            hugepage_advised,
        })
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn hugepage_advised(&self) -> bool {
        self.hugepage_advised
    }

    pub fn as_slice(&self) -> &[u8] {
        if self.ptr.is_null() || self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.ptr.is_null() || self.len == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }

    pub fn as_slice_range(&self, off: usize, len: usize) -> Option<&[u8]> {
        let end = off.checked_add(len)?;
        self.as_slice().get(off..end)
    }

    pub fn as_mut_slice_range(&mut self, off: usize, len: usize) -> Option<&mut [u8]> {
        let end = off.checked_add(len)?;
        self.as_mut_slice().get_mut(off..end)
    }

    pub fn copy_from_slice_at(&mut self, off: usize, src: &[u8]) -> Result<(), IoError> {
        let available = self.len();
        let required = off
            .checked_add(src.len())
            .ok_or_else(|| IoError::InvalidArg("copy_from_slice_at offset overflow".into()))?;
        let Some(dst) = self.as_mut_slice_range(off, src.len()) else {
            return Err(IoError::BufferTooSmall {
                required,
                available,
            });
        };
        dst.copy_from_slice(src);
        Ok(())
    }

    pub fn prefault_write(&mut self) {
        if self.ptr.is_null() || self.len == 0 {
            return;
        }
        let page = caldera_hal::system_page_size().max(4096) as usize;
        let mut off = 0usize;
        while off < self.len {
            unsafe {
                std::ptr::write_volatile(self.ptr.add(off), 0);
            }
            off += page;
        }
    }

    pub fn prefault_write_parallel(&mut self, max_threads: usize) {
        if self.ptr.is_null() || self.len == 0 {
            return;
        }
        let page = caldera_hal::system_page_size().max(4096) as usize;
        let n_threads = max_threads.clamp(1, 8);
        if n_threads <= 1 || self.len < (4 << 20) {
            self.prefault_write();
            return;
        }
        let pages_total = self.len / page;
        let pages_per_worker = pages_total.div_ceil(n_threads);
        let base_addr = self.ptr as usize;
        let total_len = self.len;
        std::thread::scope(|scope| {
            for t in 0..n_threads {
                let start = t * pages_per_worker * page;
                if start >= total_len {
                    break;
                }
                let end = ((t + 1) * pages_per_worker * page).min(total_len);
                scope.spawn(move || {
                    let mut off = start;
                    while off < end {
                        unsafe {
                            std::ptr::write_volatile((base_addr + off) as *mut u8, 0);
                        }
                        off += page;
                    }
                });
            }
        });
    }

    pub fn leak_mapping(&mut self) {
        self.ptr = std::ptr::null_mut();
        self.len = 0;
    }

    pub fn into_raw(mut self) -> (*mut u8, usize, bool) {
        let ptr = self.ptr;
        let len = self.len;
        let thp = self.hugepage_advised;
        self.ptr = std::ptr::null_mut();
        self.len = 0;
        (ptr, len, thp)
    }
}

impl Drop for HostMmapBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                libc::munmap(self.ptr as *mut c_void, self.len);
            }
        }
    }
}

pub struct MmapBlob {
    ptr: *mut u8,
    logical_len: usize,
    map_len: usize,
}

unsafe impl Send for MmapBlob {}
unsafe impl Sync for MmapBlob {}

impl MmapBlob {
    pub fn alloc_zeroed(len: usize) -> Result<Self, IoError> {
        if len == 0 {
            return Ok(Self {
                ptr: std::ptr::null_mut(),
                logical_len: 0,
                map_len: 0,
            });
        }
        let page = caldera_hal::system_page_size().max(4096) as usize;
        let map_len = len
            .div_ceil(page)
            .checked_mul(page)
            .ok_or_else(|| IoError::InvalidArg("MmapBlob len overflow".to_string()))?;
        let raw_ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                map_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if raw_ptr == libc::MAP_FAILED {
            return Err(IoError::Os(std::io::Error::last_os_error()));
        }
        unsafe {
            libc::madvise(raw_ptr, map_len, libc::MADV_DONTDUMP);
            libc::madvise(raw_ptr, map_len, libc::MADV_DONTFORK);
            libc::madvise(raw_ptr, map_len, libc::MADV_NOHUGEPAGE);
        }
        Ok(Self {
            ptr: raw_ptr.cast::<u8>(),
            logical_len: len,
            map_len,
        })
    }

    pub fn from_slice(src: &[u8]) -> Result<Self, IoError> {
        let mut blob = Self::alloc_zeroed(src.len())?;
        if !src.is_empty() {
            blob.as_mut_slice().copy_from_slice(src);
        }
        Ok(blob)
    }

    pub fn len(&self) -> usize {
        self.logical_len
    }

    pub fn is_empty(&self) -> bool {
        self.logical_len == 0
    }

    pub fn mapped_len(&self) -> usize {
        self.map_len
    }

    pub fn as_slice(&self) -> &[u8] {
        if self.ptr.is_null() || self.logical_len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.logical_len) }
        }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.ptr.is_null() || self.logical_len == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.logical_len) }
        }
    }
}

impl std::ops::Deref for MmapBlob {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl AsRef<[u8]> for MmapBlob {
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl PartialEq for MmapBlob {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for MmapBlob {}

impl std::fmt::Debug for MmapBlob {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MmapBlob")
            .field("logical_len", &self.logical_len)
            .field("map_len", &self.map_len)
            .finish()
    }
}

impl Drop for MmapBlob {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.map_len > 0 {
            unsafe {
                libc::munmap(self.ptr as *mut c_void, self.map_len);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BASALT_EXPERT_BLOB_BYTES, DIRECT_IO_ALIGN, DirectFile, DirectUringReader};
    use std::fs;

    #[test]
    fn host_mmap_safe_slices_and_direct_file_and_uring_reads() {
        let mut buf = HostMmapBuffer::alloc(32768, 32768).unwrap();
        assert_eq!((buf.as_ptr() as usize) % HOST_MMAP_ALIGN_BYTES, 0);
        assert_eq!(buf.len(), 32768);
        assert!(!buf.is_empty());

        buf.as_mut_slice().fill(0xAA);
        assert_eq!(
            buf.as_slice_range(0, 4),
            Some(&[0xAA, 0xAA, 0xAA, 0xAA][..])
        );
        assert!(buf.as_slice_range(32760, 16).is_none());
        assert!(buf.as_mut_slice_range(usize::MAX - 3, 8).is_none());
        buf.as_mut_slice_range(100, 4)
            .unwrap()
            .copy_from_slice(&[1, 2, 3, 4]);
        assert_eq!(buf.as_slice_range(100, 4), Some(&[1, 2, 3, 4][..]));

        let path = std::env::temp_dir().join(format!(
            "caldera_mmap_direct_test_{}.bin",
            std::process::id()
        ));
        let src: Vec<u8> = (0..25000u32)
            .map(|i| ((i.wrapping_mul(59) ^ (i >> 4)) & 0xff) as u8)
            .collect();
        fs::write(&path, &src).unwrap();

        let df = DirectFile::open_readonly(&path).unwrap();
        buf.as_mut_slice().fill(0xEE);
        df.read_exact_into_mmap(0, &mut buf, 0, 9000).unwrap();
        assert_eq!(buf.as_slice_range(0, 9000), Some(&src[0..9000]));
        assert_eq!(buf.as_slice()[9000], 0xEE);

        buf.as_mut_slice().fill(0xDD);
        df.read_exact_into_mmap(333, &mut buf, 777, 11_111).unwrap();
        assert_eq!(buf.as_slice()[776], 0xDD);
        assert_eq!(buf.as_slice_range(777, 11_111), Some(&src[333..11_444]));
        assert_eq!(buf.as_slice()[777 + 11_111], 0xDD);

        let mut ring = DirectUringReader::new(16, 128 * 1024).unwrap();
        buf.as_mut_slice().fill(0xCC);
        let got_aligned = ring
            .read_into_mmap(&df, 4096, &mut buf, 4096, 9500)
            .unwrap();
        assert_eq!(got_aligned, 9500);
        assert_eq!(buf.as_slice()[4095], 0xCC);
        assert_eq!(buf.as_slice_range(4096, 9500), Some(&src[4096..13_596]));
        assert_eq!(buf.as_slice()[4096 + 9500], 0xCC);

        buf.as_mut_slice().fill(0xBB);
        let got_unaligned = ring.read_into_mmap(&df, 515, &mut buf, 1023, 7777).unwrap();
        assert_eq!(got_unaligned, 7777);
        assert_eq!(buf.as_slice()[1022], 0xBB);
        assert_eq!(buf.as_slice_range(1023, 7777), Some(&src[515..8292]));
        assert_eq!(buf.as_slice()[1023 + 7777], 0xBB);

        drop(df);
        let _ = fs::remove_file(&path);

        let exp_path = std::env::temp_dir().join(format!(
            "caldera_basalt_exp_buf_test_{}.bin",
            std::process::id()
        ));
        let section_off = DIRECT_IO_ALIGN as u64;
        let total_exp_file = section_off as usize + BASALT_EXPERT_BLOB_BYTES * 2;
        let mut exp_file_bytes = vec![0u8; total_exp_file];
        for (i, b) in exp_file_bytes[section_off as usize..]
            .iter_mut()
            .enumerate()
        {
            *b = ((i.wrapping_mul(29) + 17) & 0xff) as u8;
        }
        fs::write(&exp_path, &exp_file_bytes).unwrap();
        let exp_df = DirectFile::open_readonly(&exp_path).unwrap();
        let mut dst_exp = vec![0u8; BASALT_EXPERT_BLOB_BYTES];
        let got_exp = ring
            .read_basalt_expert_into_buf(&exp_df, section_off, 0, 1, &mut dst_exp)
            .unwrap();
        assert_eq!(got_exp, BASALT_EXPERT_BLOB_BYTES);
        let exp1_start = section_off as usize + BASALT_EXPERT_BLOB_BYTES;
        assert_eq!(
            &dst_exp[..],
            &exp_file_bytes[exp1_start..exp1_start + BASALT_EXPERT_BLOB_BYTES]
        );
        drop(exp_df);
        let _ = fs::remove_file(&exp_path);
    }

    #[test]
    fn mmap_blob_roundtrip_and_releases_rss_on_drop() {
        let empty = MmapBlob::from_slice(&[]).unwrap();
        assert!(empty.is_empty());
        assert_eq!(empty.mapped_len(), 0);
        assert_eq!(empty.as_slice(), &[]);

        let sample: Vec<u8> = (0..5003usize)
            .map(|i| ((i * 31 + 7) & 0xff) as u8)
            .collect();
        let blob = MmapBlob::from_slice(&sample).unwrap();
        assert_eq!(blob.len(), sample.len());
        assert!(blob.mapped_len() >= sample.len());
        assert_eq!(blob.as_slice(), sample.as_slice());
        drop(blob);

        let rss_base = caldera_hal::read_process_rss_bytes();
        let mut blobs = Vec::with_capacity(32);
        for i in 0..32u8 {
            let mut b = MmapBlob::alloc_zeroed(2 << 20).unwrap();
            for chunk in b.as_mut_slice().chunks_mut(4096) {
                chunk[0] = i.wrapping_add(1);
            }
            blobs.push(b);
        }
        let rss_peak = caldera_hal::read_process_rss_bytes();
        assert!(
            rss_peak >= rss_base + (48 << 20),
            "expected rss growth >= 48 MiB, base={rss_base} peak={rss_peak}"
        );
        drop(blobs);
        let rss_after = caldera_hal::read_process_rss_bytes();
        assert!(
            rss_peak.saturating_sub(rss_after) >= (48 << 20),
            "expected immediate munmap rss release >= 48 MiB, peak={rss_peak} after={rss_after}"
        );
    }
}
