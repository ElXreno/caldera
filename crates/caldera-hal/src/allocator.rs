use serde::{Deserialize, Serialize};

pub const HOST_ALLOCATOR_CONF: &str = "narenas:8,dirty_decay_ms:1000,muzzy_decay_ms:0";

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostAllocatorStats {
    pub allocated: usize,
    pub active: usize,
    pub resident: usize,
    pub retained: usize,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HostAllocatorOptions {
    pub narenas: u32,
    pub dirty_decay_ms: isize,
    pub muzzy_decay_ms: isize,
}

pub struct HostAllocator;

#[cfg(all(target_os = "linux", not(target_env = "msvc")))]
mod imp {
    use super::{HostAllocator, HostAllocatorOptions, HostAllocatorStats};
    use std::alloc::{GlobalAlloc, Layout};
    use std::ffi::{CStr, c_void};
    use std::fs;
    use std::mem::size_of;
    use std::ptr;

    const JEMALLOC_CONF_BYTES: &[u8] = b"narenas:8,dirty_decay_ms:1000,muzzy_decay_ms:0\0";
    const JEMALLOC_CONF_PTR: &libc::c_char =
        unsafe { &*JEMALLOC_CONF_BYTES.as_ptr().cast::<libc::c_char>() };

    #[used]
    #[unsafe(export_name = "_rjem_malloc_conf")]
    pub static PREFIXED_MALLOC_CONF: Option<&'static libc::c_char> = Some(JEMALLOC_CONF_PTR);

    unsafe impl GlobalAlloc for HostAllocator {
        #[inline]
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            unsafe { tikv_jemallocator::Jemalloc.alloc(layout) }
        }

        #[inline]
        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            unsafe { tikv_jemallocator::Jemalloc.dealloc(ptr, layout) }
        }

        #[inline]
        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            unsafe { tikv_jemallocator::Jemalloc.alloc_zeroed(layout) }
        }

        #[inline]
        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            unsafe { tikv_jemallocator::Jemalloc.realloc(ptr, layout, new_size) }
        }
    }

    pub fn read_process_rss_bytes() -> usize {
        let Ok(raw) = fs::read_to_string("/proc/self/statm") else {
            return 0;
        };
        let mut it = raw.split_whitespace();
        let _size_pages = it.next();
        let Some(rss_pages_str) = it.next() else {
            return 0;
        };
        let Ok(rss_pages) = rss_pages_str.parse::<u64>() else {
            return 0;
        };
        let page = crate::system_page_size().max(4096);
        usize::try_from(rss_pages.saturating_mul(page)).unwrap_or(usize::MAX)
    }

    fn mallctl_read<T: Copy + Default>(name: &CStr) -> Option<T> {
        let mut val = T::default();
        let mut len = size_of::<T>();
        let rc = unsafe {
            tikv_jemalloc_sys::mallctl(
                name.as_ptr(),
                (&mut val as *mut T).cast::<c_void>(),
                &mut len,
                ptr::null_mut(),
                0,
            )
        };
        if rc == 0 && len == size_of::<T>() {
            Some(val)
        } else {
            None
        }
    }

    pub fn purge_host_allocator() -> usize {
        let before = read_process_rss_bytes();
        unsafe {
            let _ = tikv_jemalloc_sys::mallctl(
                c"thread.tcache.flush".as_ptr(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                0,
            );
            let _ = tikv_jemalloc_sys::mallctl(
                c"arena.4096.purge".as_ptr(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                0,
            );
        }
        let after = read_process_rss_bytes();
        before.saturating_sub(after)
    }

    pub fn host_allocator_stats() -> Option<HostAllocatorStats> {
        let mut epoch: u64 = 1;
        let mut len = size_of::<u64>();
        let rc = unsafe {
            tikv_jemalloc_sys::mallctl(
                c"epoch".as_ptr(),
                (&mut epoch as *mut u64).cast::<c_void>(),
                &mut len,
                (&mut epoch as *mut u64).cast::<c_void>(),
                size_of::<u64>(),
            )
        };
        if rc != 0 {
            return None;
        }
        Some(HostAllocatorStats {
            allocated: mallctl_read::<usize>(c"stats.allocated")?,
            active: mallctl_read::<usize>(c"stats.active")?,
            resident: mallctl_read::<usize>(c"stats.resident")?,
            retained: mallctl_read::<usize>(c"stats.retained")?,
        })
    }

    pub fn host_allocator_options() -> Option<HostAllocatorOptions> {
        Some(HostAllocatorOptions {
            narenas: mallctl_read::<u32>(c"opt.narenas")?,
            dirty_decay_ms: mallctl_read::<isize>(c"opt.dirty_decay_ms")?,
            muzzy_decay_ms: mallctl_read::<isize>(c"opt.muzzy_decay_ms")?,
        })
    }
}

#[cfg(not(all(target_os = "linux", not(target_env = "msvc"))))]
mod imp {
    use super::{HostAllocator, HostAllocatorOptions, HostAllocatorStats};
    use std::alloc::{GlobalAlloc, Layout, System};

    unsafe impl GlobalAlloc for HostAllocator {
        #[inline]
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            unsafe { System.alloc(layout) }
        }

        #[inline]
        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            unsafe { System.dealloc(ptr, layout) }
        }

        #[inline]
        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            unsafe { System.alloc_zeroed(layout) }
        }

        #[inline]
        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            unsafe { System.realloc(ptr, layout, new_size) }
        }
    }

    pub fn read_process_rss_bytes() -> usize {
        0
    }

    pub fn purge_host_allocator() -> usize {
        0
    }

    pub fn host_allocator_stats() -> Option<HostAllocatorStats> {
        None
    }

    pub fn host_allocator_options() -> Option<HostAllocatorOptions> {
        None
    }
}

pub fn read_process_rss_bytes() -> usize {
    imp::read_process_rss_bytes()
}

pub fn purge_host_allocator() -> usize {
    imp::purge_host_allocator()
}

pub fn host_allocator_stats() -> Option<HostAllocatorStats> {
    imp::host_allocator_stats()
}

pub fn host_allocator_options() -> Option<HostAllocatorOptions> {
    imp::host_allocator_options()
}
