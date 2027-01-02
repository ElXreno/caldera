use crate::{DIRECT_IO_ALIGN, HostMmapBuffer, IoError};
use caldera_hal::{FsKind, detect_fs_kind};
use std::collections::HashMap;
use std::ffi::CString;
use std::fs;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FileIdentity {
    pub dev: u64,
    pub ino: u64,
}

fn active_zfs_direct() -> &'static Mutex<HashMap<FileIdentity, usize>> {
    static MAP: OnceLock<Mutex<HashMap<FileIdentity, usize>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(HashMap::new()))
}

pub const fn dev_major(dev: u64) -> u64 {
    ((dev >> 8) & 0x0000_0fff) | ((dev >> 32) & 0xffff_f000)
}

pub const fn dev_minor(dev: u64) -> u64 {
    (dev & 0x0000_00ff) | ((dev >> 12) & 0xffff_ff00)
}

pub fn stat_fd(fd: i32) -> Result<FileIdentity, IoError> {
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::fstat(fd, &mut st) };
    if rc != 0 {
        return Err(IoError::Os(std::io::Error::last_os_error()));
    }
    Ok(FileIdentity {
        dev: st.st_dev,
        ino: st.st_ino,
    })
}

pub fn stat_path(path: &Path) -> Result<FileIdentity, IoError> {
    let cstr = CString::new(path.as_os_str().as_bytes())
        .map_err(|_| IoError::InvalidArg("path contains interior NUL byte".into()))?;
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::stat(cstr.as_ptr(), &mut st) };
    if rc != 0 {
        return Err(IoError::Os(std::io::Error::last_os_error()));
    }
    Ok(FileIdentity {
        dev: st.st_dev,
        ino: st.st_ino,
    })
}

pub fn is_file_mapped_in_proc_maps(id: FileIdentity, proc_maps: &str) -> bool {
    if id.ino == 0 {
        return false;
    }
    let want_maj = dev_major(id.dev);
    let want_min = dev_minor(id.dev);
    for line in proc_maps.lines() {
        let mut fields = line.split_whitespace();
        let Some(_addr) = fields.next() else { continue };
        let Some(_perms) = fields.next() else {
            continue;
        };
        let Some(_offset) = fields.next() else {
            continue;
        };
        let Some(dev_str) = fields.next() else {
            continue;
        };
        let Some(ino_str) = fields.next() else {
            continue;
        };
        let Ok(ino) = ino_str.parse::<u64>() else {
            continue;
        };
        if ino != id.ino {
            continue;
        }
        let Some((maj_hex, min_hex)) = dev_str.split_once(':') else {
            continue;
        };
        let (Ok(maj), Ok(min)) = (
            u64::from_str_radix(maj_hex, 16),
            u64::from_str_radix(min_hex, 16),
        ) else {
            continue;
        };
        if maj == want_maj && min == want_min {
            return true;
        }
        if maj == 0
            && want_maj == 0
            && let Some(path_str) = proc_maps_pathname(line)
            && let Ok(path_id) = stat_path(Path::new(path_str))
            && path_id == id
        {
            return true;
        }
    }
    false
}

fn proc_maps_pathname(line: &str) -> Option<&str> {
    let mut rest = line.trim_start();
    for _ in 0..5 {
        let split_at = rest.find(char::is_whitespace)?;
        rest = rest[split_at..].trim_start();
    }
    if rest.is_empty() { None } else { Some(rest) }
}

pub fn is_file_mapped_in_self(id: FileIdentity) -> Result<bool, IoError> {
    let raw = fs::read_to_string("/proc/self/maps")?;
    Ok(is_file_mapped_in_proc_maps(id, &raw))
}

pub fn enforce_no_zfs_mmap_with_direct(
    fs_kind: FsKind,
    id: FileIdentity,
    path: &Path,
    proc_maps: &str,
) -> Result<(), IoError> {
    if fs_kind == FsKind::Zfs && is_file_mapped_in_proc_maps(id, proc_maps) {
        return Err(IoError::ZfsMmapConflict(path.to_path_buf()));
    }
    Ok(())
}

pub fn check_zfs_mmap_allowed(path: impl AsRef<Path>) -> Result<(), IoError> {
    let p = path.as_ref();
    if detect_fs_kind(p) != FsKind::Zfs {
        return Ok(());
    }
    let id = stat_path(p)?;
    let guard = active_zfs_direct()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if guard.get(&id).copied().unwrap_or(0) > 0 {
        return Err(IoError::ZfsMmapConflict(p.to_path_buf()));
    }
    Ok(())
}

fn detect_fs_for_create(path: &Path) -> FsKind {
    if path.exists() {
        return detect_fs_kind(path);
    }
    if let Some(parent) = path.parent() {
        let dir = if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        };
        return detect_fs_kind(dir);
    }
    FsKind::Other
}

pub struct DirectFile {
    fd: i32,
    path: PathBuf,
    fs_kind: FsKind,
    direct_io: bool,
    identity: FileIdentity,
}

impl DirectFile {
    pub fn open_readonly(path: impl AsRef<Path>) -> Result<Self, IoError> {
        let p = path.as_ref();
        let fs_kind = detect_fs_kind(p);
        let direct_io = fs_kind != FsKind::Tmpfs;
        let cstr = CString::new(p.as_os_str().as_bytes())
            .map_err(|_| IoError::InvalidArg("path contains interior NUL byte".into()))?;
        let flags = if direct_io {
            libc::O_RDONLY | libc::O_DIRECT | libc::O_CLOEXEC
        } else {
            libc::O_RDONLY | libc::O_CLOEXEC
        };
        let fd = unsafe { libc::open(cstr.as_ptr(), flags) };
        if fd < 0 {
            return Err(IoError::Os(std::io::Error::last_os_error()));
        }
        Self::finish_open(fd, p.to_path_buf(), fs_kind, direct_io, false)
    }

    pub fn create_write_once(path: impl AsRef<Path>) -> Result<Self, IoError> {
        let p = path.as_ref();
        let fs_kind = detect_fs_for_create(p);
        let direct_io = fs_kind != FsKind::Tmpfs;
        let cstr = CString::new(p.as_os_str().as_bytes())
            .map_err(|_| IoError::InvalidArg("path contains interior NUL byte".into()))?;
        let mut flags = libc::O_RDWR | libc::O_CREAT | libc::O_EXCL | libc::O_CLOEXEC;
        if direct_io {
            flags |= libc::O_DIRECT;
        }
        let fd = unsafe { libc::open(cstr.as_ptr(), flags, 0o644) };
        if fd < 0 {
            return Err(IoError::Os(std::io::Error::last_os_error()));
        }
        Self::finish_open(fd, p.to_path_buf(), fs_kind, direct_io, true)
    }

    fn finish_open(
        fd: i32,
        path: PathBuf,
        fs_kind: FsKind,
        direct_io: bool,
        unlink_on_err: bool,
    ) -> Result<Self, IoError> {
        let fail_cleanup = |path_ref: &Path| {
            unsafe { libc::close(fd) };
            if unlink_on_err {
                let _ = fs::remove_file(path_ref);
            }
        };
        let identity = match stat_fd(fd) {
            Ok(id) => id,
            Err(e) => {
                fail_cleanup(&path);
                return Err(e);
            }
        };
        if fs_kind == FsKind::Zfs && direct_io {
            let proc_maps = match fs::read_to_string("/proc/self/maps") {
                Ok(s) => s,
                Err(e) => {
                    fail_cleanup(&path);
                    return Err(IoError::Os(e));
                }
            };
            if let Err(e) = enforce_no_zfs_mmap_with_direct(fs_kind, identity, &path, &proc_maps) {
                fail_cleanup(&path);
                return Err(e);
            }
            let mut guard = active_zfs_direct()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            *guard.entry(identity).or_insert(0) += 1;
        }
        Ok(Self {
            fd,
            path,
            fs_kind,
            direct_io,
            identity,
        })
    }

    pub fn fd(&self) -> i32 {
        self.fd
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn fs_kind(&self) -> FsKind {
        self.fs_kind
    }

    pub fn is_direct(&self) -> bool {
        self.direct_io
    }

    pub fn identity(&self) -> FileIdentity {
        self.identity
    }

    pub fn file_len(&self) -> Result<u64, IoError> {
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        let rc = unsafe { libc::fstat(self.fd, &mut st) };
        if rc != 0 {
            return Err(IoError::Os(std::io::Error::last_os_error()));
        }
        Ok(st.st_size.max(0) as u64)
    }

    pub fn fdatasync(&self) -> Result<(), IoError> {
        let rc = unsafe { libc::fdatasync(self.fd) };
        if rc != 0 {
            return Err(IoError::Os(std::io::Error::last_os_error()));
        }
        Ok(())
    }

    pub fn ftruncate(&self, len: u64) -> Result<(), IoError> {
        let rc = unsafe { libc::ftruncate(self.fd, len as libc::off_t) };
        if rc != 0 {
            return Err(IoError::Os(std::io::Error::last_os_error()));
        }
        Ok(())
    }

    pub fn fallocate(&self, offset: u64, len: u64) -> Result<bool, IoError> {
        let rc = unsafe { libc::fallocate(self.fd, 0, offset as libc::off_t, len as libc::off_t) };
        if rc == 0 {
            return Ok(true);
        }
        let err = std::io::Error::last_os_error();
        if matches!(
            err.raw_os_error(),
            Some(libc::EOPNOTSUPP) | Some(libc::ENOSYS) | Some(libc::EINVAL)
        ) {
            return Ok(false);
        }
        Err(IoError::Os(err))
    }

    fn pread_raw_once(
        &self,
        dst_ptr: *mut u8,
        read_len: usize,
        file_offset: u64,
    ) -> Result<usize, IoError> {
        let off = i64::try_from(file_offset)
            .map_err(|_| IoError::InvalidArg("file_offset overflows off_t".into()))?;
        loop {
            let rc = unsafe {
                libc::pread(
                    self.fd,
                    dst_ptr as *mut libc::c_void,
                    read_len,
                    off as libc::off_t,
                )
            };
            if rc < 0 {
                let err = std::io::Error::last_os_error();
                if err.raw_os_error() == Some(libc::EINTR) {
                    continue;
                }
                return Err(IoError::Os(err));
            }
            return Ok(rc as usize);
        }
    }

    pub fn read_exact_into_mmap(
        &self,
        file_offset: u64,
        dst: &mut HostMmapBuffer,
        dst_offset: usize,
        len: usize,
    ) -> Result<(), IoError> {
        let dst_end = dst_offset
            .checked_add(len)
            .ok_or_else(|| IoError::InvalidArg("dst_offset + len overflow".into()))?;
        if dst_end > dst.len() {
            return Err(IoError::BufferTooSmall {
                required: dst_end,
                available: dst.len(),
            });
        }
        if len == 0 {
            return Ok(());
        }

        let max_direct_chunk: usize = 64 << 20;
        let dst_addr = (dst.as_ptr() as usize).saturating_add(dst_offset);
        let aligned_start = file_offset.is_multiple_of(DIRECT_IO_ALIGN as u64)
            && dst_addr.is_multiple_of(DIRECT_IO_ALIGN);

        if !self.direct_io {
            let mut done = 0usize;
            while done < len {
                let take = (len - done).min(max_direct_chunk);
                let ptr = unsafe { dst.as_mut_ptr().add(dst_offset + done) };
                let got = self.pread_raw_once(ptr, take, file_offset + done as u64)?;
                if got == 0 {
                    return Err(IoError::UnexpectedEof);
                }
                done += got;
            }
            return Ok(());
        }

        let mut cur_file = file_offset;
        let mut cur_dst = dst_offset;
        let mut rem = len;

        if aligned_start {
            let aligned_body = (rem / DIRECT_IO_ALIGN) * DIRECT_IO_ALIGN;
            let mut body_done = 0usize;
            while body_done < aligned_body {
                let take = (aligned_body - body_done).min(max_direct_chunk);
                let ptr = unsafe { dst.as_mut_ptr().add(cur_dst + body_done) };
                let got = self.pread_raw_once(ptr, take, cur_file + body_done as u64)?;
                if got == 0 {
                    return Err(IoError::UnexpectedEof);
                }
                if !got.is_multiple_of(DIRECT_IO_ALIGN) && body_done + got < aligned_body {
                    return Err(IoError::UnexpectedEof);
                }
                body_done += got;
            }
            cur_file += aligned_body as u64;
            cur_dst += aligned_body;
            rem -= aligned_body;
        }

        if rem == 0 {
            return Ok(());
        }

        let stage_cap = ((rem + DIRECT_IO_ALIGN * 2).div_ceil(DIRECT_IO_ALIGN) * DIRECT_IO_ALIGN)
            .clamp(DIRECT_IO_ALIGN * 2, 4 << 20);
        let mut stage = HostMmapBuffer::alloc(stage_cap, 0)?;

        while rem > 0 {
            let aligned_off = cur_file & !(DIRECT_IO_ALIGN as u64 - 1);
            let lead = (cur_file - aligned_off) as usize;
            let max_payload = stage.len() - lead;
            let copy_len = rem.min(max_payload);
            let aligned_len = (lead + copy_len).div_ceil(DIRECT_IO_ALIGN) * DIRECT_IO_ALIGN;

            let mut win_got = 0usize;
            while win_got < lead + copy_len {
                let got = self.pread_raw_once(
                    unsafe { stage.as_mut_ptr().add(win_got) },
                    aligned_len - win_got,
                    aligned_off + win_got as u64,
                )?;
                if got == 0 {
                    break;
                }
                win_got += got;
                if !got.is_multiple_of(DIRECT_IO_ALIGN) {
                    break;
                }
            }
            if win_got < lead + copy_len {
                return Err(IoError::UnexpectedEof);
            }
            let src_slice = stage
                .as_slice_range(lead, copy_len)
                .ok_or_else(|| IoError::InvalidArg("stage slice out of bounds".into()))?;
            dst.copy_from_slice_at(cur_dst, src_slice)?;
            cur_file += copy_len as u64;
            cur_dst += copy_len;
            rem -= copy_len;
        }

        Ok(())
    }
}

impl Drop for DirectFile {
    fn drop(&mut self) {
        unsafe { libc::close(self.fd) };
        if self.fs_kind == FsKind::Zfs && self.direct_io {
            let mut guard = active_zfs_direct()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(count) = guard.get_mut(&self.identity) {
                if *count <= 1 {
                    guard.remove(&self.identity);
                } else {
                    *count -= 1;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enforces_no_mmap_with_direct_on_zfs() {
        let path = std::env::temp_dir().join("caldera_zfs_mmap_guard_test.bin");
        fs::write(&path, vec![0x42u8; 8192]).unwrap();
        let cstr = CString::new(path.as_os_str().as_bytes()).unwrap();
        let fd = unsafe { libc::open(cstr.as_ptr(), libc::O_RDONLY) };
        assert!(fd >= 0);
        let id = stat_fd(fd).unwrap();

        let mapped = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                4096,
                libc::PROT_READ,
                libc::MAP_SHARED,
                fd,
                0,
            )
        };
        assert_ne!(mapped, libc::MAP_FAILED);

        let maps_while_mapped = fs::read_to_string("/proc/self/maps").unwrap();
        assert!(is_file_mapped_in_proc_maps(id, &maps_while_mapped));
        let conflict = enforce_no_zfs_mmap_with_direct(FsKind::Zfs, id, &path, &maps_while_mapped);
        assert!(matches!(conflict, Err(IoError::ZfsMmapConflict(_))));
        assert!(
            enforce_no_zfs_mmap_with_direct(FsKind::Xfs, id, &path, &maps_while_mapped).is_ok()
        );

        unsafe {
            libc::munmap(mapped, 4096);
            libc::close(fd);
        }
        let maps_after_unmap = fs::read_to_string("/proc/self/maps").unwrap();
        assert!(!is_file_mapped_in_proc_maps(id, &maps_after_unmap));
        assert!(enforce_no_zfs_mmap_with_direct(FsKind::Zfs, id, &path, &maps_after_unmap).is_ok());

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn live_zfs_direct_file_blocks_mmap_and_vice_versa() {
        let scratch = std::env::temp_dir();
        if detect_fs_kind(&scratch) != FsKind::Zfs {
            return;
        }
        let path = scratch.join(format!("caldera_zfs_live_guard_{}.bin", std::process::id()));
        fs::write(&path, vec![0x77u8; 8192]).unwrap();

        {
            let df = DirectFile::open_readonly(&path).unwrap();
            assert_eq!(df.fs_kind(), FsKind::Zfs);
            assert!(df.is_direct());
            assert!(matches!(
                check_zfs_mmap_allowed(&path),
                Err(IoError::ZfsMmapConflict(_))
            ));
        }
        assert!(check_zfs_mmap_allowed(&path).is_ok());

        let cstr = CString::new(path.as_os_str().as_bytes()).unwrap();
        let fd = unsafe { libc::open(cstr.as_ptr(), libc::O_RDONLY) };
        let mapped = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                4096,
                libc::PROT_READ,
                libc::MAP_SHARED,
                fd,
                0,
            )
        };
        assert_ne!(mapped, libc::MAP_FAILED);
        assert!(matches!(
            DirectFile::open_readonly(&path),
            Err(IoError::ZfsMmapConflict(_))
        ));
        unsafe {
            libc::munmap(mapped, 4096);
            libc::close(fd);
        }
        assert!(DirectFile::open_readonly(&path).is_ok());
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn proc_maps_matches_btrfs_subvolume_anon_dev_mismatch() {
        let path = std::env::temp_dir().join(format!(
            "caldera_btrfs_dev_mismatch_{}.bin",
            std::process::id()
        ));
        fs::write(&path, vec![0x11u8; 4096]).unwrap();
        let id = stat_path(&path).unwrap();
        if dev_major(id.dev) == 0 {
            let fake_sb_minor = dev_minor(id.dev).wrapping_add(1) & 0xff;
            let maps = format!(
                "7f0000000000-7f0000001000 r--s 00000000 00:{fake_sb_minor:02x} {} {}\n",
                id.ino,
                path.display()
            );
            assert!(is_file_mapped_in_proc_maps(id, &maps));
            let wrong_id = FileIdentity {
                dev: libc::makedev(0, (dev_minor(id.dev) as u32).wrapping_add(2)),
                ino: id.ino,
            };
            assert!(!is_file_mapped_in_proc_maps(wrong_id, &maps));
        }
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn high_major_dev_major_minor_and_proc_maps_match() {
        for &(maj, min) in &[
            (0x1000u32, 0x2au32),
            (0x12345u32, 0x6789au32),
            (0xffff_ffffu32, 0xffff_ffffu32),
        ] {
            let dev = libc::makedev(maj, min);
            assert_eq!(dev_major(dev), u64::from(maj));
            assert_eq!(dev_minor(dev), u64::from(min));
            assert_eq!(dev_major(dev), u64::from(libc::major(dev)));
            assert_eq!(dev_minor(dev), u64::from(libc::minor(dev)));

            let id = FileIdentity { dev, ino: 987_654 };
            let maps = format!(
                "7f0000000000-7f0000001000 r--p 00000000 {maj:02x}:{min:02x} 987654 /tmp/caldera-mirror/model.bin\n"
            );
            assert!(is_file_mapped_in_proc_maps(id, &maps));
            let res = enforce_no_zfs_mmap_with_direct(
                FsKind::Zfs,
                id,
                Path::new("/tmp/caldera-mirror/model.bin"),
                &maps,
            );
            assert!(matches!(res, Err(IoError::ZfsMmapConflict(_))));
        }
    }

    #[test]
    fn direct_file_sets_cloexec_and_unlinks_on_failed_create_finish() {
        let path =
            std::env::temp_dir().join(format!("caldera_cloexec_test_{}.bin", std::process::id()));
        let _ = fs::remove_file(&path);
        {
            let created = DirectFile::create_write_once(&path).unwrap();
            let fd_flags = unsafe { libc::fcntl(created.fd(), libc::F_GETFD) };
            assert!(fd_flags >= 0);
            assert_ne!(fd_flags & libc::FD_CLOEXEC, 0);
        }
        {
            let ro = DirectFile::open_readonly(&path).unwrap();
            let fd_flags = unsafe { libc::fcntl(ro.fd(), libc::F_GETFD) };
            assert!(fd_flags >= 0);
            assert_ne!(fd_flags & libc::FD_CLOEXEC, 0);
        }
        let _ = fs::remove_file(&path);

        let fail_path =
            std::env::temp_dir().join(format!("caldera_unlink_on_err_{}.bin", std::process::id()));
        fs::write(&fail_path, b"temp").unwrap();
        assert!(fail_path.exists());
        let res = DirectFile::finish_open(-1, fail_path.clone(), FsKind::Other, false, true);
        assert!(res.is_err());
        assert!(!fail_path.exists());
    }
}
