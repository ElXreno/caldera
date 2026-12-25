use crate::{DirectFile, HostMmapBuffer, IoError};
use caldera_hal::pin_current_thread;
use std::collections::VecDeque;
use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering};

const SYS_IO_URING_SETUP: libc::c_long = 425;
const SYS_IO_URING_ENTER: libc::c_long = 426;
const SYS_IO_URING_REGISTER: libc::c_long = 427;

pub const IORING_SETUP_COOP_TASKRUN: u32 = 1 << 8;
pub const IORING_SETUP_SINGLE_ISSUER: u32 = 1 << 12;
pub const IORING_SETUP_DEFER_TASKRUN: u32 = 1 << 13;
const IORING_FEAT_SINGLE_MMAP: u32 = 1 << 0;
const IORING_ENTER_GETEVENTS: u32 = 1 << 0;
const IORING_REGISTER_BUFFERS: u32 = 0;
const IORING_UNREGISTER_BUFFERS: u32 = 1;
const IORING_OP_READ_FIXED: u8 = 4;
const IORING_OP_WRITE_FIXED: u8 = 5;
const IORING_OP_ASYNC_CANCEL: u8 = 14;
const IORING_OP_READ: u8 = 22;
const IORING_OP_WRITE: u8 = 23;
const IORING_ASYNC_CANCEL_ALL: u32 = 1 << 0;
const IORING_ASYNC_CANCEL_ANY: u32 = 1 << 1;
const IORING_OFF_SQ_RING: libc::off_t = 0;
const IORING_OFF_CQ_RING: libc::off_t = 0x8000000;
const IORING_OFF_SQES: libc::off_t = 0x10000000;

pub const DIRECT_IO_ALIGN: usize = 4096;
pub const DIRECT_STREAM_SQE_BYTES: usize = 2 << 20;
pub const DUAL_STAGING_RING_BYTES: usize = 256 << 20;
pub const BASALT_EXPERT_BLOB_BYTES: usize = 3_342_336;
pub const BASALT_EXPERT_BLOCKS_4K: usize = 816;
pub const BASALT_EXPERTS_PER_LAYER: usize = 512;
pub const BASALT_EXPERT_LAYER_BYTES: u64 =
    (BASALT_EXPERTS_PER_LAYER as u64) * (BASALT_EXPERT_BLOB_BYTES as u64);
pub const MIN_BATCH_QD: usize = 16;
pub const MAX_BATCH_QD: usize = 32;
pub const DEFAULT_QUEUE_DEPTH: usize = 32;

pub fn basalt_expert_disk_offset(
    experts_section_offset: u64,
    layer: usize,
    expert_id: usize,
) -> Result<u64, IoError> {
    if !experts_section_offset.is_multiple_of(DIRECT_IO_ALIGN as u64) {
        return Err(IoError::AlignmentError(format!(
            "experts_section_offset {experts_section_offset} must be {DIRECT_IO_ALIGN}-byte aligned"
        )));
    }
    if expert_id >= BASALT_EXPERTS_PER_LAYER {
        return Err(IoError::InvalidArg(format!(
            "expert_id {expert_id} exceeds {BASALT_EXPERTS_PER_LAYER}"
        )));
    }
    let layer_off = (layer as u64)
        .checked_mul(BASALT_EXPERT_LAYER_BYTES)
        .ok_or_else(|| IoError::InvalidArg("basalt layer offset overflow".into()))?;
    let exp_off = (expert_id as u64)
        .checked_mul(BASALT_EXPERT_BLOB_BYTES as u64)
        .ok_or_else(|| IoError::InvalidArg("basalt expert offset overflow".into()))?;
    experts_section_offset
        .checked_add(layer_off)
        .and_then(|v| v.checked_add(exp_off))
        .ok_or_else(|| IoError::InvalidArg("basalt expert disk offset overflow".into()))
}

#[repr(C)]
#[derive(Default)]
struct IoSqringOffsets {
    head: u32,
    tail: u32,
    ring_mask: u32,
    ring_entries: u32,
    flags: u32,
    dropped: u32,
    array: u32,
    resv1: u32,
    user_addr: u64,
}

#[repr(C)]
#[derive(Default)]
struct IoCqringOffsets {
    head: u32,
    tail: u32,
    ring_mask: u32,
    ring_entries: u32,
    overflow: u32,
    cqes: u32,
    flags: u32,
    resv: u32,
    user_addr: u64,
}

#[repr(C)]
#[derive(Default)]
struct IoUringParams {
    sq_entries: u32,
    cq_entries: u32,
    flags: u32,
    sq_thread_cpu: u32,
    sq_thread_idle: u32,
    features: u32,
    wq_fd: u32,
    resv: [u32; 3],
    sq_off: IoSqringOffsets,
    cq_off: IoCqringOffsets,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IoUringSqe {
    opcode: u8,
    flags: u8,
    ioprio: u16,
    fd: i32,
    off: u64,
    addr: u64,
    len: u32,
    op_flags: u32,
    user_data: u64,
    buf_index: u16,
    personality: u16,
    splice_fd_in: i32,
    pad: [u64; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IoUringCqe {
    user_data: u64,
    res: i32,
    flags: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReadSpan {
    pub file_offset: u64,
    pub len: usize,
    pub dst_offset: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DirectChunkRead {
    pub file_offset: u64,
    pub dst_ptr: *mut u8,
    pub dst_capacity: usize,
    pub len: usize,
    pub tag: usize,
}

#[derive(Debug, Clone, Copy)]
struct ActiveDirectChunk {
    tag: usize,
    remaining_sqes: usize,
    bytes_read: usize,
    failed: bool,
}

#[derive(Debug, Clone, Copy)]
struct DirectSqeWork {
    chunk_slot: usize,
    file_offset: u64,
    dst_ptr: *mut u8,
    req_len: usize,
    valid_len: usize,
}

#[derive(Debug, Clone, Copy)]
struct PendingSubRead {
    aligned_off: u64,
    aligned_len: usize,
    lead: usize,
    copy_len: usize,
    dst_offset: usize,
    staging_offset: usize,
}

pub struct DirectUringReader {
    ring_fd: i32,
    setup_flags: u32,
    sq_entries: u32,
    batch_qd: usize,
    sq_ptr: *mut u8,
    sq_sz: usize,
    cq_ptr: *mut u8,
    cq_sz: usize,
    sqes: *mut IoUringSqe,
    sqes_sz: usize,
    sq_head: *const AtomicU32,
    sq_tail: *const AtomicU32,
    sq_mask: u32,
    sq_array: *mut u32,
    cq_head: *const AtomicU32,
    cq_tail: *const AtomicU32,
    cq_mask: u32,
    cqes: *const IoUringCqe,
    staging: *mut u8,
    staging_bytes: usize,
    fixed_registered: bool,
    host_registered: bool,
    poisoned: bool,
    staging_cursor: usize,
    registered_iovs: Vec<libc::iovec>,
    staging_unregister_hook: Option<Box<dyn FnOnce(*mut u8, usize)>>,
}

impl DirectUringReader {
    pub fn new(entries: u32, staging_bytes: usize) -> Result<Self, IoError> {
        if entries == 0 {
            return Err(IoError::InvalidArg("io_uring entries must be >= 1".into()));
        }
        if staging_bytes == 0 {
            return Err(IoError::InvalidArg("staging_bytes must be > 0".into()));
        }
        let aligned_staging = staging_bytes
            .div_ceil(DIRECT_IO_ALIGN)
            .checked_mul(DIRECT_IO_ALIGN)
            .ok_or_else(|| IoError::InvalidArg("staging_bytes overflow".into()))?;
        let staging = unsafe {
            let p = libc::mmap(
                std::ptr::null_mut(),
                aligned_staging,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            );
            if p == libc::MAP_FAILED {
                return Err(IoError::Os(std::io::Error::last_os_error()));
            }
            libc::madvise(p, aligned_staging, libc::MADV_DONTDUMP);
            libc::madvise(p, aligned_staging, libc::MADV_DONTFORK);
            std::ptr::write_bytes(p, 0, aligned_staging);
            p as *mut u8
        };

        let setup_flags =
            IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN | IORING_SETUP_COOP_TASKRUN;
        let mut params = IoUringParams {
            flags: setup_flags,
            ..Default::default()
        };
        let ring_fd = unsafe {
            libc::syscall(
                SYS_IO_URING_SETUP,
                entries,
                &mut params as *mut IoUringParams,
            ) as i32
        };
        if ring_fd < 0 {
            unsafe { libc::munmap(staging as *mut libc::c_void, aligned_staging) };
            return Err(IoError::Os(std::io::Error::last_os_error()));
        }

        let mut sq_sz = params.sq_off.array as usize + params.sq_entries as usize * 4;
        let mut cq_sz = params.cq_off.cqes as usize
            + params.cq_entries as usize * std::mem::size_of::<IoUringCqe>();
        let single_mmap = (params.features & IORING_FEAT_SINGLE_MMAP) != 0;
        if single_mmap {
            let m = sq_sz.max(cq_sz);
            sq_sz = m;
            cq_sz = m;
        }
        let sqes_sz = params.sq_entries as usize * std::mem::size_of::<IoUringSqe>();

        let (sq_ptr, cq_ptr, sqes) = unsafe {
            let sq = libc::mmap(
                std::ptr::null_mut(),
                sq_sz,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED | libc::MAP_POPULATE,
                ring_fd,
                IORING_OFF_SQ_RING,
            );
            if sq == libc::MAP_FAILED {
                let err = std::io::Error::last_os_error();
                libc::close(ring_fd);
                libc::munmap(staging as *mut libc::c_void, aligned_staging);
                return Err(IoError::Os(err));
            }
            let cq = if single_mmap {
                sq
            } else {
                let c = libc::mmap(
                    std::ptr::null_mut(),
                    cq_sz,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED | libc::MAP_POPULATE,
                    ring_fd,
                    IORING_OFF_CQ_RING,
                );
                if c == libc::MAP_FAILED {
                    let err = std::io::Error::last_os_error();
                    libc::munmap(sq, sq_sz);
                    libc::close(ring_fd);
                    libc::munmap(staging as *mut libc::c_void, aligned_staging);
                    return Err(IoError::Os(err));
                }
                c
            };
            let se = libc::mmap(
                std::ptr::null_mut(),
                sqes_sz,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED | libc::MAP_POPULATE,
                ring_fd,
                IORING_OFF_SQES,
            );
            if se == libc::MAP_FAILED {
                let err = std::io::Error::last_os_error();
                if cq != sq {
                    libc::munmap(cq, cq_sz);
                }
                libc::munmap(sq, sq_sz);
                libc::close(ring_fd);
                libc::munmap(staging as *mut libc::c_void, aligned_staging);
                return Err(IoError::Os(err));
            }
            (sq as *mut u8, cq as *mut u8, se as *mut IoUringSqe)
        };

        let staging_iov = libc::iovec {
            iov_base: staging as *mut libc::c_void,
            iov_len: aligned_staging,
        };
        let registered_iovs = vec![staging_iov];
        let fixed_registered = unsafe {
            libc::syscall(
                SYS_IO_URING_REGISTER,
                ring_fd,
                IORING_REGISTER_BUFFERS,
                registered_iovs.as_ptr(),
                registered_iovs.len() as u32,
            ) == 0
        };

        let batch_qd = (params.sq_entries as usize).clamp(1, MAX_BATCH_QD);

        unsafe {
            let sq_head = sq_ptr.add(params.sq_off.head as usize) as *const AtomicU32;
            let sq_tail = sq_ptr.add(params.sq_off.tail as usize) as *const AtomicU32;
            let sq_mask = *(sq_ptr.add(params.sq_off.ring_mask as usize) as *const u32);
            let sq_array = sq_ptr.add(params.sq_off.array as usize) as *mut u32;
            let cq_head = cq_ptr.add(params.cq_off.head as usize) as *const AtomicU32;
            let cq_tail = cq_ptr.add(params.cq_off.tail as usize) as *const AtomicU32;
            let cq_mask = *(cq_ptr.add(params.cq_off.ring_mask as usize) as *const u32);
            let cqes = cq_ptr.add(params.cq_off.cqes as usize) as *const IoUringCqe;

            Ok(Self {
                ring_fd,
                setup_flags,
                sq_entries: params.sq_entries,
                batch_qd,
                sq_ptr,
                sq_sz,
                cq_ptr,
                cq_sz,
                sqes,
                sqes_sz,
                sq_head,
                sq_tail,
                sq_mask,
                sq_array,
                cq_head,
                cq_tail,
                cq_mask,
                cqes,
                staging,
                staging_bytes: aligned_staging,
                fixed_registered,
                host_registered: false,
                poisoned: false,
                staging_cursor: 0,
                registered_iovs,
                staging_unregister_hook: None,
            })
        }
    }

    pub fn new_dual_registered<F, U, E>(
        entries: u32,
        staging_bytes: usize,
        cu_host_register: F,
        cu_host_unregister: U,
    ) -> Result<Self, IoError>
    where
        F: FnOnce(*mut u8, usize) -> Result<(), E>,
        U: FnOnce(*mut u8, usize) + 'static,
        E: std::fmt::Display,
    {
        let mut reader = Self::new(entries, staging_bytes)?;
        if !reader.fixed_registered {
            return Err(IoError::ExternalHook(
                "IORING_REGISTER_BUFFERS failed for staging ring".into(),
            ));
        }
        reader
            .attach_staging_hook(cu_host_register, cu_host_unregister)
            .map_err(|e| IoError::ExternalHook(e.to_string()))?;
        Ok(reader)
    }

    pub fn new_dual_registered_256m<F, U, E>(
        entries: u32,
        cu_host_register: F,
        cu_host_unregister: U,
    ) -> Result<Self, IoError>
    where
        F: FnOnce(*mut u8, usize) -> Result<(), E>,
        U: FnOnce(*mut u8, usize) + 'static,
        E: std::fmt::Display,
    {
        Self::new_dual_registered(
            entries,
            DUAL_STAGING_RING_BYTES,
            cu_host_register,
            cu_host_unregister,
        )
    }

    pub fn pin_to_cpu(&self, cpu: usize) -> Result<(), IoError> {
        pin_current_thread(&[cpu])?;
        Ok(())
    }

    pub fn staging_ptr(&self) -> *mut u8 {
        self.staging
    }

    pub fn staging_bytes(&self) -> usize {
        self.staging_bytes
    }

    pub fn sq_entries(&self) -> u32 {
        self.sq_entries
    }

    pub fn queue_depth(&self) -> usize {
        self.batch_qd
    }

    pub fn set_queue_depth(&mut self, qd: usize) -> Result<(), IoError> {
        if qd == 0 || qd > self.sq_entries as usize {
            return Err(IoError::InvalidArg(format!(
                "queue depth {qd} out of range 1..={}",
                self.sq_entries
            )));
        }
        self.batch_qd = qd;
        Ok(())
    }

    pub fn setup_flags(&self) -> u32 {
        self.setup_flags
    }

    pub fn fixed_buffers_registered(&self) -> bool {
        self.fixed_registered
    }

    pub fn is_dual_registered(&self) -> bool {
        self.fixed_registered && self.host_registered
    }

    pub fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    fn ensure_alive(&self) -> Result<(), IoError> {
        if self.poisoned || self.ring_fd < 0 {
            return Err(IoError::InvalidArg("io_uring ring is poisoned".into()));
        }
        Ok(())
    }

    fn teardown_ring_only(&mut self) {
        unsafe {
            if self.ring_fd >= 0 && self.fixed_registered {
                let _ = libc::syscall(
                    SYS_IO_URING_REGISTER,
                    self.ring_fd,
                    IORING_UNREGISTER_BUFFERS,
                    std::ptr::null::<libc::c_void>(),
                    0u32,
                );
                self.fixed_registered = false;
            }
            if !self.sqes.is_null() && self.sqes_sz > 0 {
                libc::munmap(self.sqes as *mut libc::c_void, self.sqes_sz);
                self.sqes = std::ptr::null_mut();
                self.sqes_sz = 0;
            }
            if !self.cq_ptr.is_null() && self.cq_ptr != self.sq_ptr && self.cq_sz > 0 {
                libc::munmap(self.cq_ptr as *mut libc::c_void, self.cq_sz);
                self.cq_ptr = std::ptr::null_mut();
                self.cq_sz = 0;
            }
            if !self.sq_ptr.is_null() && self.sq_sz > 0 {
                libc::munmap(self.sq_ptr as *mut libc::c_void, self.sq_sz);
                self.sq_ptr = std::ptr::null_mut();
                self.cq_ptr = std::ptr::null_mut();
                self.sq_sz = 0;
                self.cq_sz = 0;
            }
            if self.ring_fd >= 0 {
                libc::close(self.ring_fd);
                self.ring_fd = -1;
            }
        }
    }

    fn poison_and_quiesce(&mut self, expected_inflight: usize) {
        self.poisoned = true;
        if self.ring_fd >= 0 && !self.sq_ptr.is_null() && !self.cq_ptr.is_null() {
            unsafe {
                let mut drained = 0usize;
                let mut cq_head = (*self.cq_head).load(Ordering::Relaxed);
                let cq_tail = (*self.cq_tail).load(Ordering::Acquire);
                while cq_head != cq_tail {
                    cq_head = cq_head.wrapping_add(1);
                    drained += 1;
                }
                (*self.cq_head).store(cq_head, Ordering::Release);

                if expected_inflight > drained {
                    let sq_head = (*self.sq_head).load(Ordering::Acquire);
                    let mut sq_tail = (*self.sq_tail).load(Ordering::Relaxed);
                    let used = sq_tail.wrapping_sub(sq_head);
                    let mut cancel_pushed = 0u32;
                    if used < self.sq_entries && !self.sqes.is_null() {
                        let idx = (sq_tail & self.sq_mask) as usize;
                        *self.sqes.add(idx) = IoUringSqe {
                            opcode: IORING_OP_ASYNC_CANCEL,
                            fd: -1,
                            op_flags: IORING_ASYNC_CANCEL_ALL | IORING_ASYNC_CANCEL_ANY,
                            user_data: u64::MAX,
                            ..Default::default()
                        };
                        *self.sq_array.add(idx) = idx as u32;
                        sq_tail = sq_tail.wrapping_add(1);
                        (*self.sq_tail).store(sq_tail, Ordering::Release);
                        cancel_pushed = 1;
                    }
                    let mut to_submit =
                        sq_tail.wrapping_sub((*self.sq_head).load(Ordering::Acquire));
                    let wait_for =
                        ((expected_inflight - drained) as u32).saturating_add(cancel_pushed);
                    loop {
                        let rc = libc::syscall(
                            SYS_IO_URING_ENTER,
                            self.ring_fd,
                            to_submit,
                            wait_for,
                            IORING_ENTER_GETEVENTS,
                            std::ptr::null::<libc::c_void>(),
                            0usize,
                        );
                        if rc < 0 {
                            let err = std::io::Error::last_os_error();
                            if err.raw_os_error() == Some(libc::EINTR) {
                                to_submit =
                                    sq_tail.wrapping_sub((*self.sq_head).load(Ordering::Acquire));
                                continue;
                            }
                        }
                        break;
                    }
                    let final_tail = (*self.cq_tail).load(Ordering::Acquire);
                    (*self.cq_head).store(final_tail, Ordering::Release);
                }
            }
        }
        self.teardown_ring_only();
    }

    pub fn reset_staging_cursor(&mut self) {
        self.staging_cursor = 0;
    }

    pub fn alloc_staging_slot(&mut self, bytes: usize) -> Result<usize, IoError> {
        if bytes == 0 {
            return Ok(self.staging_cursor);
        }
        let aligned = bytes
            .div_ceil(DIRECT_IO_ALIGN)
            .checked_mul(DIRECT_IO_ALIGN)
            .ok_or_else(|| IoError::InvalidArg("staging slot size overflow".into()))?;
        if aligned > self.staging_bytes {
            return Err(IoError::BufferTooSmall {
                required: aligned,
                available: self.staging_bytes,
            });
        }
        if self.staging_cursor + aligned > self.staging_bytes {
            self.staging_cursor = 0;
        }
        let offset = self.staging_cursor;
        self.staging_cursor += aligned;
        Ok(offset)
    }

    pub fn external_buffer_count(&self) -> usize {
        self.registered_iovs.len().saturating_sub(1)
    }

    pub fn registered_buffer(&self, index: u16) -> Option<(*mut u8, usize)> {
        self.registered_iovs
            .get(index as usize)
            .map(|iov| (iov.iov_base as *mut u8, iov.iov_len))
    }

    pub fn attach_staging_hook<F, U, E>(&mut self, register: F, unregister: U) -> Result<(), E>
    where
        F: FnOnce(*mut u8, usize) -> Result<(), E>,
        U: FnOnce(*mut u8, usize) + 'static,
    {
        if let Some(prev) = self.staging_unregister_hook.take() {
            prev(self.staging, self.staging_bytes);
            self.host_registered = false;
        }
        register(self.staging, self.staging_bytes)?;
        self.host_registered = true;
        self.staging_unregister_hook = Some(Box::new(unregister));
        Ok(())
    }

    #[allow(clippy::missing_safety_doc)]
    pub unsafe fn register_external_buffer(
        &mut self,
        ptr: *mut u8,
        len: usize,
    ) -> Result<u16, IoError> {
        self.ensure_alive()?;
        if ptr.is_null() || len == 0 {
            return Err(IoError::InvalidArg(
                "external buffer pointer must be non-null and len > 0".into(),
            ));
        }
        if !(ptr as usize).is_multiple_of(DIRECT_IO_ALIGN) || !len.is_multiple_of(DIRECT_IO_ALIGN) {
            return Err(IoError::AlignmentError(format!(
                "external buffer ptr={ptr:p} len={len} must be {DIRECT_IO_ALIGN}-byte aligned"
            )));
        }
        if self.registered_iovs.len() >= u16::MAX as usize {
            return Err(IoError::InvalidArg(
                "maximum fixed buffer table capacity reached".into(),
            ));
        }

        let new_iov = libc::iovec {
            iov_base: ptr as *mut libc::c_void,
            iov_len: len,
        };
        self.registered_iovs.push(new_iov);
        if let Err(e) = self.reregister_fixed_buffers() {
            self.registered_iovs.pop();
            let _ = self.reregister_fixed_buffers();
            return Err(e);
        }
        Ok((self.registered_iovs.len() - 1) as u16)
    }

    pub fn unregister_external_buffers(&mut self) -> Result<(), IoError> {
        self.ensure_alive()?;
        if self.registered_iovs.len() <= 1 {
            return Ok(());
        }
        self.registered_iovs.truncate(1);
        self.reregister_fixed_buffers()
    }

    fn reregister_fixed_buffers(&mut self) -> Result<(), IoError> {
        self.ensure_alive()?;
        unsafe {
            if self.fixed_registered {
                let rc = libc::syscall(
                    SYS_IO_URING_REGISTER,
                    self.ring_fd,
                    IORING_UNREGISTER_BUFFERS,
                    std::ptr::null::<libc::c_void>(),
                    0u32,
                );
                if rc < 0 {
                    return Err(IoError::Os(std::io::Error::last_os_error()));
                }
                self.fixed_registered = false;
            }
            let rc = libc::syscall(
                SYS_IO_URING_REGISTER,
                self.ring_fd,
                IORING_REGISTER_BUFFERS,
                self.registered_iovs.as_ptr(),
                self.registered_iovs.len() as u32,
            );
            if rc < 0 {
                return Err(IoError::Os(std::io::Error::last_os_error()));
            }
            self.fixed_registered = true;
            Ok(())
        }
    }

    fn submit_and_collect(&mut self, sqes_in: &[IoUringSqe]) -> Result<Vec<IoUringCqe>, IoError> {
        self.ensure_alive()?;
        let count = sqes_in.len();
        if count == 0 {
            return Ok(Vec::new());
        }
        if count > self.sq_entries as usize {
            return Err(IoError::InvalidArg(format!(
                "batch size {count} exceeds sq_entries {}",
                self.sq_entries
            )));
        }

        unsafe {
            let sq_head = (*self.sq_head).load(Ordering::Acquire);
            let mut tail = (*self.sq_tail).load(Ordering::Relaxed);
            let sq_used = tail.wrapping_sub(sq_head) as usize;
            let sq_headroom = (self.sq_entries as usize).saturating_sub(sq_used);
            if count > sq_headroom {
                return Err(IoError::InvalidArg(format!(
                    "batch size {count} exceeds available sq headroom {sq_headroom}"
                )));
            }
            for sqe_src in sqes_in {
                let idx = (tail & self.sq_mask) as usize;
                *self.sqes.add(idx) = *sqe_src;
                *self.sq_array.add(idx) = idx as u32;
                tail = tail.wrapping_add(1);
            }
            (*self.sq_tail).store(tail, Ordering::Release);

            let mut to_submit = count as u32;
            let mut completed = Vec::with_capacity(count);
            while completed.len() < count {
                let remaining = (count - completed.len()) as u32;
                let rc = libc::syscall(
                    SYS_IO_URING_ENTER,
                    self.ring_fd,
                    to_submit,
                    remaining,
                    IORING_ENTER_GETEVENTS,
                    std::ptr::null::<libc::c_void>(),
                    0usize,
                );
                if rc < 0 {
                    let err = std::io::Error::last_os_error();
                    if err.raw_os_error() == Some(libc::EINTR) {
                        to_submit = tail.wrapping_sub((*self.sq_head).load(Ordering::Acquire));
                        continue;
                    }
                    let inflight = count.saturating_sub(completed.len());
                    self.poison_and_quiesce(inflight);
                    return Err(IoError::Os(err));
                }
                to_submit = to_submit.saturating_sub(rc as u32);

                let mut head = (*self.cq_head).load(Ordering::Relaxed);
                let cq_tail = (*self.cq_tail).load(Ordering::Acquire);
                while head != cq_tail && completed.len() < count {
                    let cqe = *self.cqes.add((head & self.cq_mask) as usize);
                    completed.push(cqe);
                    head = head.wrapping_add(1);
                }
                (*self.cq_head).store(head, Ordering::Release);
            }
            Ok(completed)
        }
    }

    pub fn read_span_aligned(
        &mut self,
        path: impl AsRef<Path>,
        offset: u64,
        len: usize,
    ) -> Result<Vec<u8>, IoError> {
        let mut out = vec![0u8; len];
        let span = ReadSpan {
            file_offset: offset,
            len,
            dst_offset: 0,
        };
        let got = self.read_spans_into_buffer(path, &[span], &mut out)?;
        if got != len {
            return Err(IoError::UnexpectedEof);
        }
        Ok(out)
    }

    pub fn read_spans_into_buffer(
        &mut self,
        path: impl AsRef<Path>,
        spans: &[ReadSpan],
        dst: &mut [u8],
    ) -> Result<usize, IoError> {
        let file = DirectFile::open_readonly(path)?;
        self.read_fd_spans_into_buffer(&file, spans, dst)
    }

    pub fn read_fd_spans_into_buffer(
        &mut self,
        file: &DirectFile,
        spans: &[ReadSpan],
        dst: &mut [u8],
    ) -> Result<usize, IoError> {
        for span in spans {
            let end = span
                .dst_offset
                .checked_add(span.len)
                .ok_or_else(|| IoError::InvalidArg("span dst_offset + len overflow".into()))?;
            if end > dst.len() {
                return Err(IoError::BufferTooSmall {
                    required: end,
                    available: dst.len(),
                });
            }
        }

        let mut pending: VecDeque<PendingSubRead> = VecDeque::with_capacity(spans.len());
        let max_io_bytes = self.staging_bytes.min(1 << 30);
        for span in spans {
            if span.len == 0 {
                continue;
            }
            let mut cur_file = span.file_offset;
            let mut cur_dst = span.dst_offset;
            let mut rem = span.len;
            while rem > 0 {
                let aligned_off = cur_file & !(DIRECT_IO_ALIGN as u64 - 1);
                let lead = (cur_file - aligned_off) as usize;
                let max_payload = max_io_bytes.saturating_sub(lead);
                if max_payload == 0 {
                    return Err(IoError::InvalidArg(
                        "staging buffer smaller than single page".into(),
                    ));
                }
                let copy_len = rem.min(max_payload);
                let aligned_len = (lead + copy_len).div_ceil(DIRECT_IO_ALIGN) * DIRECT_IO_ALIGN;
                pending.push_back(PendingSubRead {
                    aligned_off,
                    aligned_len,
                    lead,
                    copy_len,
                    dst_offset: cur_dst,
                    staging_offset: 0,
                });
                cur_file += copy_len as u64;
                cur_dst += copy_len;
                rem -= copy_len;
            }
        }

        let max_qd = self.batch_qd.min(self.sq_entries as usize).max(1);
        let opcode = if self.fixed_registered {
            IORING_OP_READ_FIXED
        } else {
            IORING_OP_READ
        };
        let mut total_copied = 0usize;
        let mut batch: Vec<PendingSubRead> = Vec::with_capacity(max_qd);
        let mut sqes: Vec<IoUringSqe> = Vec::with_capacity(max_qd);

        while !pending.is_empty() {
            batch.clear();
            sqes.clear();
            let mut staging_cursor = 0usize;

            while batch.len() < max_qd {
                let Some(front) = pending.front() else {
                    break;
                };
                if staging_cursor + front.aligned_len > self.staging_bytes {
                    if batch.is_empty() {
                        return Err(IoError::InvalidArg(
                            "sub-read exceeds staging buffer size".into(),
                        ));
                    }
                    break;
                }
                let mut item = pending.pop_front().unwrap();
                item.staging_offset = staging_cursor;
                staging_cursor += item.aligned_len;
                let user_data = batch.len() as u64;
                sqes.push(IoUringSqe {
                    opcode,
                    fd: file.fd(),
                    off: item.aligned_off,
                    addr: unsafe { self.staging.add(item.staging_offset) as u64 },
                    len: item.aligned_len as u32,
                    buf_index: 0,
                    user_data,
                    ..Default::default()
                });
                batch.push(item);
            }

            let cqes = self.submit_and_collect(&sqes)?;
            let mut first_err: Option<IoError> = None;

            for cqe in cqes {
                let idx = cqe.user_data as usize;
                if idx >= batch.len() {
                    if first_err.is_none() {
                        first_err = Some(IoError::InvalidArg("corrupt cqe user_data".into()));
                    }
                    continue;
                }
                if cqe.res < 0 {
                    if first_err.is_none() {
                        first_err = Some(IoError::Cqe(cqe.res));
                    }
                    continue;
                }
                if cqe.res == 0 {
                    if first_err.is_none() {
                        first_err = Some(IoError::UnexpectedEof);
                    }
                    continue;
                }
                let item = batch[idx];
                let got = cqe.res as usize;
                if got <= item.lead {
                    if first_err.is_none() {
                        first_err = Some(IoError::UnexpectedEof);
                    }
                    continue;
                }
                let avail = got - item.lead;
                let copied = avail.min(item.copy_len);
                unsafe {
                    let src = std::slice::from_raw_parts(
                        self.staging.add(item.staging_offset + item.lead),
                        copied,
                    );
                    dst[item.dst_offset..item.dst_offset + copied].copy_from_slice(src);
                }
                total_copied += copied;
                if copied < item.copy_len {
                    let next_file = item.aligned_off + item.lead as u64 + copied as u64;
                    let next_rem = item.copy_len - copied;
                    let next_aligned_off = next_file & !(DIRECT_IO_ALIGN as u64 - 1);
                    let next_lead = (next_file - next_aligned_off) as usize;
                    let next_aligned_len =
                        (next_lead + next_rem).div_ceil(DIRECT_IO_ALIGN) * DIRECT_IO_ALIGN;
                    pending.push_front(PendingSubRead {
                        aligned_off: next_aligned_off,
                        aligned_len: next_aligned_len,
                        lead: next_lead,
                        copy_len: next_rem,
                        dst_offset: item.dst_offset + copied,
                        staging_offset: 0,
                    });
                }
            }

            if let Some(err) = first_err {
                return Err(err);
            }
        }

        Ok(total_copied)
    }

    pub fn read_fd_into_staging(
        &mut self,
        file: &DirectFile,
        file_offset: u64,
        len: usize,
        staging_offset: usize,
    ) -> Result<(*const u8, usize), IoError> {
        let span = ReadSpan {
            file_offset,
            len,
            dst_offset: staging_offset,
        };
        let got = self.read_spans_into_staging(file, &[span])?;
        if got != len {
            return Err(IoError::UnexpectedEof);
        }
        Ok((
            unsafe { self.staging.add(staging_offset) as *const u8 },
            got,
        ))
    }

    pub fn read_spans_into_staging(
        &mut self,
        file: &DirectFile,
        spans: &[ReadSpan],
    ) -> Result<usize, IoError> {
        if !self.fixed_registered {
            return Err(IoError::BufferNotRegistered(0));
        }
        self.read_fd_spans_into_buf_index(file, 0, spans)
    }

    pub fn read_basalt_expert_extent(
        &mut self,
        file: &DirectFile,
        experts_section_offset: u64,
        layer: usize,
        expert_id: usize,
        dst: &mut [u8],
    ) -> Result<usize, IoError> {
        if dst.len() < BASALT_EXPERT_BLOB_BYTES {
            return Err(IoError::BufferTooSmall {
                required: BASALT_EXPERT_BLOB_BYTES,
                available: dst.len(),
            });
        }
        let disk_offset = basalt_expert_disk_offset(experts_section_offset, layer, expert_id)?;
        let got = self.read_fd_spans_into_buffer(
            file,
            &[ReadSpan {
                file_offset: disk_offset,
                len: BASALT_EXPERT_BLOB_BYTES,
                dst_offset: 0,
            }],
            dst,
        )?;
        if got != BASALT_EXPERT_BLOB_BYTES {
            return Err(IoError::UnexpectedEof);
        }
        Ok(got)
    }

    pub fn read_basalt_expert_into_buf(
        &mut self,
        df: &DirectFile,
        section_off: u64,
        layer: usize,
        expert: usize,
        dst: &mut [u8],
    ) -> Result<usize, IoError> {
        self.read_basalt_expert_extent(df, section_off, layer, expert, dst)
    }

    pub fn read_into_mmap(
        &mut self,
        df: &DirectFile,
        file_offset: u64,
        dst: &mut HostMmapBuffer,
        dst_offset: usize,
        len: usize,
    ) -> Result<usize, IoError> {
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
            return Ok(0);
        }

        let dst_addr = (dst.as_ptr() as usize).saturating_add(dst_offset);
        if file_offset.is_multiple_of(DIRECT_IO_ALIGN as u64)
            && dst_addr.is_multiple_of(DIRECT_IO_ALIGN)
        {
            let aligned_body = (len / DIRECT_IO_ALIGN) * DIRECT_IO_ALIGN;
            if aligned_body > 0 {
                let ptr = unsafe { dst.as_mut_ptr().add(dst_offset) };
                let got = unsafe {
                    self.read_fd_direct_into_raw(df, file_offset, ptr, aligned_body, aligned_body)
                }?;
                if got != aligned_body {
                    return Err(IoError::UnexpectedEof);
                }
            }
            let tail = len - aligned_body;
            if tail > 0 {
                let tail_off = dst_offset + aligned_body;
                let dst_slice = dst
                    .as_mut_slice_range(tail_off, tail)
                    .ok_or_else(|| IoError::InvalidArg("mmap tail slice out of bounds".into()))?;
                let got_tail = self.read_fd_spans_into_buffer(
                    df,
                    &[ReadSpan {
                        file_offset: file_offset + aligned_body as u64,
                        len: tail,
                        dst_offset: 0,
                    }],
                    dst_slice,
                )?;
                if got_tail != tail {
                    return Err(IoError::UnexpectedEof);
                }
            }
            return Ok(len);
        }

        let dst_slice = dst
            .as_mut_slice_range(dst_offset, len)
            .ok_or_else(|| IoError::InvalidArg("mmap slice out of bounds".into()))?;
        let got = self.read_fd_spans_into_buffer(
            df,
            &[ReadSpan {
                file_offset,
                len,
                dst_offset: 0,
            }],
            dst_slice,
        )?;
        if got != len {
            return Err(IoError::UnexpectedEof);
        }
        Ok(got)
    }

    pub fn read_basalt_expert_into_staging(
        &mut self,
        file: &DirectFile,
        experts_section_offset: u64,
        layer: usize,
        expert_id: usize,
    ) -> Result<(*const u8, usize), IoError> {
        let disk_offset = basalt_expert_disk_offset(experts_section_offset, layer, expert_id)?;
        let slot = self.alloc_staging_slot(BASALT_EXPERT_BLOB_BYTES)?;
        self.read_fd_into_staging(file, disk_offset, BASALT_EXPERT_BLOB_BYTES, slot)
    }

    pub fn read_basalt_expert_into_registered(
        &mut self,
        file: &DirectFile,
        experts_section_offset: u64,
        layer: usize,
        expert_id: usize,
        buf_index: u16,
        dst_offset: usize,
    ) -> Result<usize, IoError> {
        let disk_offset = basalt_expert_disk_offset(experts_section_offset, layer, expert_id)?;
        let got = self.read_fd_spans_into_registered(
            file,
            buf_index,
            &[ReadSpan {
                file_offset: disk_offset,
                len: BASALT_EXPERT_BLOB_BYTES,
                dst_offset,
            }],
        )?;
        if got != BASALT_EXPERT_BLOB_BYTES {
            return Err(IoError::UnexpectedEof);
        }
        Ok(got)
    }

    pub fn read_basalt_experts_batch(
        &mut self,
        file: &DirectFile,
        experts_section_offset: u64,
        items: &[(usize, usize)],
        dst: &mut [u8],
        dst_offsets: &[usize],
    ) -> Result<usize, IoError> {
        if items.len() != dst_offsets.len() {
            return Err(IoError::InvalidArg(
                "items and dst_offsets length mismatch".into(),
            ));
        }
        let mut spans = Vec::with_capacity(items.len());
        for (&(layer, expert_id), &dst_offset) in items.iter().zip(dst_offsets.iter()) {
            let disk_offset = basalt_expert_disk_offset(experts_section_offset, layer, expert_id)?;
            let end = dst_offset
                .checked_add(BASALT_EXPERT_BLOB_BYTES)
                .ok_or_else(|| IoError::InvalidArg("dst_offset overflow".into()))?;
            if end > dst.len() {
                return Err(IoError::BufferTooSmall {
                    required: end,
                    available: dst.len(),
                });
            }
            spans.push(ReadSpan {
                file_offset: disk_offset,
                len: BASALT_EXPERT_BLOB_BYTES,
                dst_offset,
            });
        }
        let got = self.read_fd_spans_into_buffer(file, &spans, dst)?;
        if got != items.len() * BASALT_EXPERT_BLOB_BYTES {
            return Err(IoError::UnexpectedEof);
        }
        Ok(got)
    }

    pub fn read_spans_into_registered(
        &mut self,
        path: impl AsRef<Path>,
        buf_index: u16,
        spans: &[ReadSpan],
    ) -> Result<usize, IoError> {
        let file = DirectFile::open_readonly(path)?;
        self.read_fd_spans_into_registered(&file, buf_index, spans)
    }

    pub fn read_fd_spans_into_registered(
        &mut self,
        file: &DirectFile,
        buf_index: u16,
        spans: &[ReadSpan],
    ) -> Result<usize, IoError> {
        if !self.fixed_registered || buf_index == 0 {
            return Err(IoError::BufferNotRegistered(buf_index));
        }
        self.read_fd_spans_into_buf_index(file, buf_index, spans)
    }

    fn read_fd_spans_into_buf_index(
        &mut self,
        file: &DirectFile,
        buf_index: u16,
        spans: &[ReadSpan],
    ) -> Result<usize, IoError> {
        let Some((base_ptr, base_len)) = self.registered_buffer(buf_index) else {
            return Err(IoError::BufferNotRegistered(buf_index));
        };

        let mut work: VecDeque<ReadSpan> = VecDeque::with_capacity(spans.len());
        for &span in spans {
            if span.len == 0 {
                continue;
            }
            if !span.file_offset.is_multiple_of(DIRECT_IO_ALIGN as u64)
                || !span.dst_offset.is_multiple_of(DIRECT_IO_ALIGN)
                || !span.len.is_multiple_of(DIRECT_IO_ALIGN)
            {
                return Err(IoError::AlignmentError(format!(
                    "registered direct read span must be {DIRECT_IO_ALIGN}-byte aligned"
                )));
            }
            let end = span
                .dst_offset
                .checked_add(span.len)
                .ok_or_else(|| IoError::InvalidArg("span overflow".into()))?;
            if end > base_len {
                return Err(IoError::BufferTooSmall {
                    required: end,
                    available: base_len,
                });
            }
            let mut rem = span.len;
            let mut foff = span.file_offset;
            let mut doff = span.dst_offset;
            let max_chunk = 1usize << 30;
            while rem > 0 {
                let take = rem.min(max_chunk);
                work.push_back(ReadSpan {
                    file_offset: foff,
                    len: take,
                    dst_offset: doff,
                });
                foff += take as u64;
                doff += take;
                rem -= take;
            }
        }

        let max_qd = self.batch_qd.min(self.sq_entries as usize).max(1);
        let mut total_read = 0usize;
        let mut batch: Vec<ReadSpan> = Vec::with_capacity(max_qd);
        let mut sqes: Vec<IoUringSqe> = Vec::with_capacity(max_qd);

        while !work.is_empty() {
            batch.clear();
            sqes.clear();
            while batch.len() < max_qd {
                let Some(span) = work.pop_front() else {
                    break;
                };
                let user_data = batch.len() as u64;
                sqes.push(IoUringSqe {
                    opcode: IORING_OP_READ_FIXED,
                    fd: file.fd(),
                    off: span.file_offset,
                    addr: unsafe { base_ptr.add(span.dst_offset) as u64 },
                    len: span.len as u32,
                    buf_index,
                    user_data,
                    ..Default::default()
                });
                batch.push(span);
            }

            let cqes = self.submit_and_collect(&sqes)?;
            let mut first_err: Option<IoError> = None;
            for cqe in cqes {
                let idx = cqe.user_data as usize;
                if idx >= batch.len() {
                    if first_err.is_none() {
                        first_err = Some(IoError::InvalidArg("corrupt cqe user_data".into()));
                    }
                    continue;
                }
                if cqe.res < 0 {
                    if first_err.is_none() {
                        first_err = Some(IoError::Cqe(cqe.res));
                    }
                    continue;
                }
                let got = cqe.res as usize;
                let span = batch[idx];
                if got == 0 {
                    if first_err.is_none() {
                        first_err = Some(IoError::UnexpectedEof);
                    }
                    continue;
                }
                total_read += got;
                if got < span.len {
                    if !got.is_multiple_of(DIRECT_IO_ALIGN) {
                        let end_off = span.file_offset.saturating_add(got as u64);
                        let valid_eof_tail = file
                            .file_len()
                            .ok()
                            .is_some_and(|flen| flen > span.file_offset && end_off == flen);
                        if !valid_eof_tail && first_err.is_none() {
                            first_err = Some(IoError::UnexpectedEof);
                        }
                        continue;
                    }
                    work.push_front(ReadSpan {
                        file_offset: span.file_offset + got as u64,
                        len: span.len - got,
                        dst_offset: span.dst_offset + got,
                    });
                }
            }
            if let Some(err) = first_err {
                return Err(err);
            }
        }

        Ok(total_read)
    }

    #[allow(clippy::missing_safety_doc)]
    pub unsafe fn read_fd_direct_into_raw(
        &mut self,
        file: &DirectFile,
        file_offset: u64,
        dst_ptr: *mut u8,
        dst_capacity: usize,
        len: usize,
    ) -> Result<usize, IoError> {
        if len == 0 {
            return Ok(0);
        }
        let mut emitted = false;
        unsafe {
            self.stream_fd_direct_chunks(
                file,
                DIRECT_STREAM_SQE_BYTES,
                1,
                || {
                    if emitted {
                        Ok(None)
                    } else {
                        emitted = true;
                        Ok(Some(DirectChunkRead {
                            file_offset,
                            dst_ptr,
                            dst_capacity,
                            len,
                            tag: 0,
                        }))
                    }
                },
                |_, _| Ok(()),
            )
        }
    }

    #[allow(clippy::missing_safety_doc)]
    pub unsafe fn stream_fd_direct_chunks<P, C>(
        &mut self,
        file: &DirectFile,
        sqe_bytes: usize,
        max_active_chunks: usize,
        mut produce: P,
        mut on_chunk_complete: C,
    ) -> Result<usize, IoError>
    where
        P: FnMut() -> Result<Option<DirectChunkRead>, IoError>,
        C: FnMut(usize, usize) -> Result<(), IoError>,
    {
        self.ensure_alive()?;
        if sqe_bytes < DIRECT_IO_ALIGN
            || !sqe_bytes.is_multiple_of(DIRECT_IO_ALIGN)
            || sqe_bytes > (1 << 30)
        {
            return Err(IoError::InvalidArg(format!(
                "invalid direct sqe_bytes {sqe_bytes}"
            )));
        }

        let max_active = max_active_chunks.max(1);
        let qd = self.batch_qd.min(self.sq_entries as usize).max(1);
        let mut active_chunks: Vec<Option<ActiveDirectChunk>> = vec![None; max_active];
        let mut active_count = 0usize;
        let mut producer_done = false;
        let mut work: VecDeque<DirectSqeWork> = VecDeque::with_capacity(qd * 2);
        let mut inflight: Vec<Option<DirectSqeWork>> = vec![None; qd];
        let mut free_slots: Vec<usize> = (0..qd).rev().collect();
        let mut in_flight_count = 0usize;
        let mut first_err: Option<IoError> = None;
        let mut total_bytes = 0usize;

        loop {
            while first_err.is_none()
                && !producer_done
                && active_count < max_active
                && work.len() < qd
            {
                match produce() {
                    Ok(None) => {
                        producer_done = true;
                        break;
                    }
                    Err(e) => {
                        first_err = Some(e);
                        producer_done = true;
                        break;
                    }
                    Ok(Some(chunk)) => {
                        if chunk.len == 0 {
                            if let Err(e) = on_chunk_complete(chunk.tag, 0) {
                                first_err = Some(e);
                                producer_done = true;
                                break;
                            }
                            continue;
                        }
                        if chunk.dst_ptr.is_null() {
                            first_err = Some(IoError::InvalidArg(
                                "direct read destination pointer is null".into(),
                            ));
                            producer_done = true;
                            break;
                        }
                        if !chunk.file_offset.is_multiple_of(DIRECT_IO_ALIGN as u64)
                            || !(chunk.dst_ptr as usize).is_multiple_of(DIRECT_IO_ALIGN)
                        {
                            first_err = Some(IoError::AlignmentError(format!(
                                "direct read file_offset={} dst={:p} must be {DIRECT_IO_ALIGN}-byte aligned",
                                chunk.file_offset, chunk.dst_ptr
                            )));
                            producer_done = true;
                            break;
                        }
                        let Some(aligned_len) = chunk
                            .len
                            .div_ceil(DIRECT_IO_ALIGN)
                            .checked_mul(DIRECT_IO_ALIGN)
                        else {
                            first_err =
                                Some(IoError::InvalidArg("direct read length overflow".into()));
                            producer_done = true;
                            break;
                        };
                        if aligned_len > chunk.dst_capacity {
                            first_err = Some(IoError::BufferTooSmall {
                                required: aligned_len,
                                available: chunk.dst_capacity,
                            });
                            producer_done = true;
                            break;
                        }
                        let Some(chunk_slot) = active_chunks.iter().position(Option::is_none)
                        else {
                            break;
                        };
                        let mut n_sqes = 0usize;
                        let mut off = 0usize;
                        while off < aligned_len {
                            let req_len = (aligned_len - off).min(sqe_bytes);
                            let valid_len = chunk.len.saturating_sub(off).min(req_len);
                            work.push_back(DirectSqeWork {
                                chunk_slot,
                                file_offset: chunk.file_offset + off as u64,
                                dst_ptr: unsafe { chunk.dst_ptr.add(off) },
                                req_len,
                                valid_len,
                            });
                            off += req_len;
                            n_sqes += 1;
                        }
                        active_chunks[chunk_slot] = Some(ActiveDirectChunk {
                            tag: chunk.tag,
                            remaining_sqes: n_sqes,
                            bytes_read: 0,
                            failed: false,
                        });
                        active_count += 1;
                    }
                }
            }

            if first_err.is_some() {
                work.clear();
            }

            unsafe {
                let sq_head = (*self.sq_head).load(Ordering::Acquire);
                let mut sq_tail = (*self.sq_tail).load(Ordering::Relaxed);
                let mut sq_avail = self
                    .sq_entries
                    .saturating_sub(sq_tail.wrapping_sub(sq_head));
                let mut pushed = 0u32;

                while first_err.is_none() && sq_avail > 0 && !free_slots.is_empty() {
                    let Some(item) = work.pop_front() else {
                        break;
                    };
                    let slot = free_slots.pop().unwrap();
                    let idx = (sq_tail & self.sq_mask) as usize;
                    *self.sqes.add(idx) = IoUringSqe {
                        opcode: IORING_OP_READ,
                        fd: file.fd(),
                        off: item.file_offset,
                        addr: item.dst_ptr as u64,
                        len: item.req_len as u32,
                        user_data: slot as u64,
                        ..Default::default()
                    };
                    *self.sq_array.add(idx) = idx as u32;
                    sq_tail = sq_tail.wrapping_add(1);
                    sq_avail -= 1;
                    pushed += 1;
                    inflight[slot] = Some(item);
                    in_flight_count += 1;
                }
                if pushed > 0 {
                    (*self.sq_tail).store(sq_tail, Ordering::Release);
                }

                if in_flight_count == 0 {
                    if first_err.is_some() || (producer_done && work.is_empty()) {
                        break;
                    }
                    continue;
                }

                let mut to_submit = sq_tail.wrapping_sub((*self.sq_head).load(Ordering::Acquire));
                loop {
                    let rc = libc::syscall(
                        SYS_IO_URING_ENTER,
                        self.ring_fd,
                        to_submit,
                        1u32,
                        IORING_ENTER_GETEVENTS,
                        std::ptr::null::<libc::c_void>(),
                        0usize,
                    );
                    if rc < 0 {
                        let err = std::io::Error::last_os_error();
                        if err.raw_os_error() == Some(libc::EINTR) {
                            to_submit =
                                sq_tail.wrapping_sub((*self.sq_head).load(Ordering::Acquire));
                            continue;
                        }
                        self.poison_and_quiesce(in_flight_count.saturating_add(to_submit as usize));
                        return Err(IoError::Os(err));
                    }
                    break;
                }

                let mut cq_head = (*self.cq_head).load(Ordering::Relaxed);
                let cq_tail = (*self.cq_tail).load(Ordering::Acquire);
                while cq_head != cq_tail {
                    let cqe = *self.cqes.add((cq_head & self.cq_mask) as usize);
                    cq_head = cq_head.wrapping_add(1);
                    let slot = cqe.user_data as usize;
                    if slot >= inflight.len() {
                        if first_err.is_none() {
                            first_err = Some(IoError::InvalidArg("corrupt cqe user_data".into()));
                        }
                        continue;
                    }
                    let Some(item) = inflight[slot].take() else {
                        if first_err.is_none() {
                            first_err = Some(IoError::InvalidArg("duplicate cqe slot".into()));
                        }
                        continue;
                    };
                    free_slots.push(slot);
                    in_flight_count -= 1;

                    let Some(ac) = active_chunks[item.chunk_slot].as_mut() else {
                        if first_err.is_none() {
                            first_err = Some(IoError::InvalidArg("missing active chunk".into()));
                        }
                        continue;
                    };

                    if cqe.res < 0 {
                        ac.failed = true;
                        ac.remaining_sqes = ac.remaining_sqes.saturating_sub(1);
                        if first_err.is_none() {
                            first_err = Some(IoError::Cqe(cqe.res));
                        }
                    } else if cqe.res == 0 {
                        ac.failed = true;
                        ac.remaining_sqes = ac.remaining_sqes.saturating_sub(1);
                        if first_err.is_none() {
                            first_err = Some(IoError::UnexpectedEof);
                        }
                    } else {
                        let got = cqe.res as usize;
                        if got >= item.valid_len {
                            ac.bytes_read += item.valid_len;
                            total_bytes += item.valid_len;
                            ac.remaining_sqes = ac.remaining_sqes.saturating_sub(1);
                        } else if got < item.req_len && got.is_multiple_of(DIRECT_IO_ALIGN) {
                            ac.bytes_read += got;
                            total_bytes += got;
                            if first_err.is_none() {
                                work.push_front(DirectSqeWork {
                                    chunk_slot: item.chunk_slot,
                                    file_offset: item.file_offset + got as u64,
                                    dst_ptr: item.dst_ptr.add(got),
                                    req_len: item.req_len - got,
                                    valid_len: item.valid_len - got,
                                });
                            } else {
                                ac.failed = true;
                                ac.remaining_sqes = ac.remaining_sqes.saturating_sub(1);
                            }
                        } else {
                            ac.failed = true;
                            ac.remaining_sqes = ac.remaining_sqes.saturating_sub(1);
                            if first_err.is_none() {
                                first_err = Some(IoError::UnexpectedEof);
                            }
                        }
                    }

                    if active_chunks[item.chunk_slot]
                        .as_ref()
                        .is_some_and(|c| c.remaining_sqes == 0)
                    {
                        let done = active_chunks[item.chunk_slot].take().unwrap();
                        active_count -= 1;
                        if !done.failed
                            && first_err.is_none()
                            && let Err(e) = on_chunk_complete(done.tag, done.bytes_read)
                        {
                            first_err = Some(e);
                        }
                    }
                }
                (*self.cq_head).store(cq_head, Ordering::Release);
            }
        }

        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(total_bytes)
    }

    pub fn write_aligned_fd(
        &mut self,
        file: &DirectFile,
        file_offset: u64,
        data: &[u8],
    ) -> Result<usize, IoError> {
        self.ensure_alive()?;
        if !file_offset.is_multiple_of(DIRECT_IO_ALIGN as u64) {
            return Err(IoError::AlignmentError(format!(
                "write offset {file_offset} is not {DIRECT_IO_ALIGN}-byte aligned"
            )));
        }
        if data.is_empty() {
            return Ok(0);
        }

        let opcode = if self.fixed_registered {
            IORING_OP_WRITE_FIXED
        } else {
            IORING_OP_WRITE
        };
        let max_chunk = self.staging_bytes.min(1 << 30);
        let mut src_off = 0usize;
        let mut cur_file_off = file_offset;
        let mut total_written = 0usize;

        while src_off < data.len() {
            let take = (data.len() - src_off).min(max_chunk);
            let aligned_len = take.div_ceil(DIRECT_IO_ALIGN) * DIRECT_IO_ALIGN;
            unsafe {
                let dst_slice = std::slice::from_raw_parts_mut(self.staging, aligned_len);
                dst_slice[..take].copy_from_slice(&data[src_off..src_off + take]);
                if aligned_len > take {
                    dst_slice[take..aligned_len].fill(0);
                }
            }

            let mut chunk_done = 0usize;
            while chunk_done < aligned_len {
                let sqe = IoUringSqe {
                    opcode,
                    fd: file.fd(),
                    off: cur_file_off + chunk_done as u64,
                    addr: unsafe { self.staging.add(chunk_done) as u64 },
                    len: (aligned_len - chunk_done) as u32,
                    buf_index: 0,
                    user_data: 0,
                    ..Default::default()
                };
                let cqes = self.submit_and_collect(&[sqe])?;
                let res = cqes[0].res;
                if res <= 0 {
                    return Err(IoError::Cqe(res));
                }
                let got = (res as usize).min(aligned_len - chunk_done);
                if file.is_direct()
                    && chunk_done + got < aligned_len
                    && !got.is_multiple_of(DIRECT_IO_ALIGN)
                {
                    let aligned_got = (got / DIRECT_IO_ALIGN) * DIRECT_IO_ALIGN;
                    if aligned_got == 0 {
                        return Err(IoError::AlignmentError(format!(
                            "unaligned O_DIRECT short write of {got} bytes"
                        )));
                    }
                    chunk_done += aligned_got;
                } else {
                    chunk_done += got;
                }
            }

            src_off += take;
            cur_file_off += aligned_len as u64;
            total_written += take;
        }

        Ok(total_written)
    }
}

impl Drop for DirectUringReader {
    fn drop(&mut self) {
        self.teardown_ring_only();
        if let Some(hook) = self.staging_unregister_hook.take() {
            hook(self.staging, self.staging_bytes);
        }
        unsafe {
            if !self.staging.is_null() && self.staging_bytes > 0 {
                libc::munmap(self.staging as *mut libc::c_void, self.staging_bytes);
                self.staging = std::ptr::null_mut();
                self.staging_bytes = 0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

    #[test]
    fn uring_read_matches_std_read() {
        let path = std::env::temp_dir().join("caldera_uring_test.bin");
        let data: Vec<u8> = (0..16384u32)
            .map(|i| (i.wrapping_mul(31) & 0xff) as u8)
            .collect();
        std::fs::write(&path, &data).unwrap();
        let mut r = DirectUringReader::new(32, 65536).unwrap();
        assert_eq!(
            r.setup_flags(),
            IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN | IORING_SETUP_COOP_TASKRUN
        );
        assert!(r.queue_depth() >= MIN_BATCH_QD && r.queue_depth() <= MAX_BATCH_QD);
        let got = r.read_span_aligned(&path, 123, 5000).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(got, &data[123..5123]);
    }

    #[test]
    fn batched_multi_span_read_with_qd_32_and_large_spans() {
        let path = std::env::temp_dir().join("caldera_uring_batch_test.bin");
        let data: Vec<u8> = (0..(512 * 1024u32))
            .map(|i| ((i.wrapping_mul(131) ^ (i >> 7)) & 0xff) as u8)
            .collect();
        std::fs::write(&path, &data).unwrap();

        let mut reader = DirectUringReader::new(32, 128 * 1024).unwrap();
        let mut spans = Vec::new();
        let mut dst_off = 0usize;
        for i in 0..40usize {
            let file_offset = ((i * 9973) % (data.len() - 6000)) as u64;
            let len = 300 + (i * 137) % 5000;
            spans.push(ReadSpan {
                file_offset,
                len,
                dst_offset: dst_off,
            });
            dst_off += len;
        }
        let mut dst = vec![0u8; dst_off];
        let total = reader
            .read_spans_into_buffer(&path, &spans, &mut dst)
            .unwrap();
        assert_eq!(total, dst_off);
        for span in &spans {
            let fo = span.file_offset as usize;
            assert_eq!(
                &dst[span.dst_offset..span.dst_offset + span.len],
                &data[fo..fo + span.len]
            );
        }

        let big_span = ReadSpan {
            file_offset: 777,
            len: 300_000,
            dst_offset: 0,
        };
        let mut big_dst = vec![0u8; 300_000];
        let big_got = reader
            .read_spans_into_buffer(&path, &[big_span], &mut big_dst)
            .unwrap();
        assert_eq!(big_got, 300_000);
        assert_eq!(&big_dst[..], &data[777..300_777]);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn dual_register_external_buffer_and_staging_hook() {
        let path = std::env::temp_dir().join("caldera_uring_extbuf_test.bin");
        let data: Vec<u8> = (0..(64 * 1024u32))
            .map(|i| ((i.wrapping_mul(17) + 5) & 0xff) as u8)
            .collect();
        std::fs::write(&path, &data).unwrap();

        let ext_len = 64 * 1024usize;
        let ext_ptr = unsafe {
            let p = libc::mmap(
                std::ptr::null_mut(),
                ext_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            );
            assert_ne!(p, libc::MAP_FAILED);
            p as *mut u8
        };

        let hooked_reg = Arc::new(AtomicBool::new(false));
        let hooked_unreg = Arc::new(AtomicBool::new(false));
        {
            let mut reader = DirectUringReader::new(32, 64 * 1024).unwrap();
            let reg_flag = Arc::clone(&hooked_reg);
            let unreg_flag = Arc::clone(&hooked_unreg);
            reader
                .attach_staging_hook(
                    move |ptr, len| -> Result<(), IoError> {
                        assert!(!ptr.is_null());
                        assert_eq!(len, 64 * 1024);
                        reg_flag.store(true, AtomicOrdering::SeqCst);
                        Ok(())
                    },
                    move |ptr, len| {
                        assert!(!ptr.is_null());
                        assert_eq!(len, 64 * 1024);
                        unreg_flag.store(true, AtomicOrdering::SeqCst);
                    },
                )
                .unwrap();
            assert!(hooked_reg.load(AtomicOrdering::SeqCst));

            let idx = unsafe { reader.register_external_buffer(ext_ptr, ext_len) }.unwrap();
            assert_eq!(idx, 1);
            assert_eq!(reader.external_buffer_count(), 1);
            assert_eq!(reader.registered_buffer(idx), Some((ext_ptr, ext_len)));

            let spans = vec![
                ReadSpan {
                    file_offset: 8192,
                    len: 8192,
                    dst_offset: 0,
                },
                ReadSpan {
                    file_offset: 32768,
                    len: 16384,
                    dst_offset: 8192,
                },
            ];
            let got = reader
                .read_spans_into_registered(&path, idx, &spans)
                .unwrap();
            assert_eq!(got, 24576);
            let ext_slice = unsafe { std::slice::from_raw_parts(ext_ptr, ext_len) };
            assert_eq!(&ext_slice[0..8192], &data[8192..16384]);
            assert_eq!(&ext_slice[8192..24576], &data[32768..49152]);

            reader.unregister_external_buffers().unwrap();
            assert_eq!(reader.external_buffer_count(), 0);
        }
        assert!(hooked_unreg.load(AtomicOrdering::SeqCst));

        unsafe { libc::munmap(ext_ptr as *mut libc::c_void, ext_len) };
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn rejects_eof_and_unaligned_external_buffers_and_supports_multiple_ext_bufs() {
        let path = std::env::temp_dir().join("caldera_uring_edge_test.bin");
        let data: Vec<u8> = (0..10_000u32)
            .map(|i| (i.wrapping_mul(19) & 0xff) as u8)
            .collect();
        std::fs::write(&path, &data).unwrap();

        let mut reader = DirectUringReader::new(32, 64 * 1024).unwrap();
        let mut dst = vec![0u8; 2000];
        let eof_err = reader.read_spans_into_buffer(
            &path,
            &[ReadSpan {
                file_offset: 9000,
                len: 2000,
                dst_offset: 0,
            }],
            &mut dst,
        );
        assert!(matches!(eof_err, Err(IoError::UnexpectedEof)));

        let mut unaligned = [0u8; 4096];
        let align_err =
            unsafe { reader.register_external_buffer(unaligned.as_mut_ptr().add(1), 4096) };
        assert!(matches!(align_err, Err(IoError::AlignmentError(_))));

        let map_page = || unsafe {
            let p = libc::mmap(
                std::ptr::null_mut(),
                8192,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            );
            assert_ne!(p, libc::MAP_FAILED);
            p as *mut u8
        };
        let b1 = map_page();
        let b2 = map_page();
        let i1 = unsafe { reader.register_external_buffer(b1, 8192) }.unwrap();
        let i2 = unsafe { reader.register_external_buffer(b2, 8192) }.unwrap();
        assert_eq!((i1, i2), (1, 2));
        assert_eq!(reader.external_buffer_count(), 2);

        reader
            .read_spans_into_registered(
                &path,
                i1,
                &[ReadSpan {
                    file_offset: 0,
                    len: 4096,
                    dst_offset: 0,
                }],
            )
            .unwrap();
        reader
            .read_spans_into_registered(
                &path,
                i2,
                &[ReadSpan {
                    file_offset: 4096,
                    len: 4096,
                    dst_offset: 4096,
                }],
            )
            .unwrap();
        unsafe {
            assert_eq!(std::slice::from_raw_parts(b1, 4096), &data[0..4096]);
            assert_eq!(
                std::slice::from_raw_parts(b2.add(4096), 4096),
                &data[4096..8192]
            );
        }
        reader.unregister_external_buffers().unwrap();
        unsafe {
            libc::munmap(b1 as *mut libc::c_void, 8192);
            libc::munmap(b2 as *mut libc::c_void, 8192);
        }
        let _ = std::fs::remove_file(&path);
    }

    fn has_memlock_budget(bytes: usize) -> bool {
        let mut rl = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        if unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut rl) } != 0 {
            return false;
        }
        rl.rlim_cur == libc::RLIM_INFINITY || rl.rlim_cur as usize >= bytes
    }

    #[test]
    fn dual_registered_256m_staging_ring_and_basalt_expert_extent_read() {
        if !has_memlock_budget(DUAL_STAGING_RING_BYTES) {
            return;
        }
        let reg_called = Arc::new(AtomicBool::new(false));
        let unreg_called = Arc::new(AtomicBool::new(false));
        let reg_flag = Arc::clone(&reg_called);
        let unreg_flag = Arc::clone(&unreg_called);

        let path = std::env::temp_dir().join("caldera_uring_basalt_expert_test.bin");
        let section_off = 4096u64;
        let total_len = section_off as usize + 2 * BASALT_EXPERT_BLOB_BYTES;
        let mut fake_basalt = vec![0u8; total_len];
        for (i, b) in fake_basalt[section_off as usize..].iter_mut().enumerate() {
            *b = ((i.wrapping_mul(29) ^ (i >> 11)) & 0xff) as u8;
        }
        std::fs::write(&path, &fake_basalt).unwrap();

        {
            let mut ring = DirectUringReader::new_dual_registered_256m(
                32,
                move |ptr, len| -> Result<(), IoError> {
                    assert!(!ptr.is_null());
                    assert_eq!(len, DUAL_STAGING_RING_BYTES);
                    reg_flag.store(true, AtomicOrdering::SeqCst);
                    Ok(())
                },
                move |ptr, len| {
                    assert!(!ptr.is_null());
                    assert_eq!(len, DUAL_STAGING_RING_BYTES);
                    unreg_flag.store(true, AtomicOrdering::SeqCst);
                },
            )
            .unwrap();

            assert!(reg_called.load(AtomicOrdering::SeqCst));
            assert!(ring.is_dual_registered());
            assert_eq!(ring.staging_bytes(), DUAL_STAGING_RING_BYTES);
            assert_eq!(
                ring.setup_flags(),
                IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN | IORING_SETUP_COOP_TASKRUN
            );

            let df = DirectFile::open_readonly(&path).unwrap();
            let (ptr, got_len) = ring
                .read_basalt_expert_into_staging(&df, section_off, 0, 1)
                .unwrap();
            assert_eq!(got_len, BASALT_EXPERT_BLOB_BYTES);
            assert_eq!(got_len, BASALT_EXPERT_BLOCKS_4K * DIRECT_IO_ALIGN);
            let exp_off = basalt_expert_disk_offset(section_off, 0, 1).unwrap() as usize;
            let got_slice = unsafe { std::slice::from_raw_parts(ptr, got_len) };
            assert_eq!(
                got_slice,
                &fake_basalt[exp_off..exp_off + BASALT_EXPERT_BLOB_BYTES]
            );

            let mut dst = vec![0u8; BASALT_EXPERT_BLOB_BYTES];
            let got2 = ring
                .read_basalt_expert_extent(&df, section_off, 0, 0, &mut dst)
                .unwrap();
            assert_eq!(got2, BASALT_EXPERT_BLOB_BYTES);
            assert_eq!(
                &dst[..],
                &fake_basalt[section_off as usize..section_off as usize + BASALT_EXPERT_BLOB_BYTES]
            );

            let mut batch_dst = vec![0u8; 2 * BASALT_EXPERT_BLOB_BYTES];
            let batch_got = ring
                .read_basalt_experts_batch(
                    &df,
                    section_off,
                    &[(0, 1), (0, 0)],
                    &mut batch_dst,
                    &[0, BASALT_EXPERT_BLOB_BYTES],
                )
                .unwrap();
            assert_eq!(batch_got, 2 * BASALT_EXPERT_BLOB_BYTES);
            assert_eq!(
                &batch_dst[..BASALT_EXPERT_BLOB_BYTES],
                &fake_basalt[exp_off..exp_off + BASALT_EXPERT_BLOB_BYTES]
            );
            assert_eq!(
                &batch_dst[BASALT_EXPERT_BLOB_BYTES..],
                &fake_basalt[section_off as usize..section_off as usize + BASALT_EXPERT_BLOB_BYTES]
            );
        }
        assert!(unreg_called.load(AtomicOrdering::SeqCst));
        let _ = std::fs::remove_file(&path);

        if let Some(live_basalt_os) = std::env::var_os("CALDERA_TEST_MISTRAL5_MODEL") {
            let live_basalt = Path::new(&live_basalt_os);
            if live_basalt.is_file() {
                use std::os::unix::fs::FileExt;
                let mut ring = DirectUringReader::new(32, 8 << 20).unwrap();
                let df = DirectFile::open_readonly(live_basalt).unwrap();
                let experts_section_offset = 18_874_368u64;
                let (ptr, got_len) = ring
                    .read_basalt_expert_into_staging(&df, experts_section_offset, 28, 511)
                    .unwrap();
                assert_eq!(got_len, BASALT_EXPERT_BLOB_BYTES);
                let disk_off = basalt_expert_disk_offset(experts_section_offset, 28, 511).unwrap();
                let std_file = std::fs::File::open(live_basalt).unwrap();
                let mut expected = vec![0u8; BASALT_EXPERT_BLOB_BYTES];
                std_file.read_exact_at(&mut expected, disk_off).unwrap();
                let got_slice = unsafe { std::slice::from_raw_parts(ptr, got_len) };
                assert_eq!(got_slice, &expected[..]);
            }
        }
    }

    #[test]
    fn live_xfs_and_zfs_o_direct_batched_multi_span_reads() {
        let mut reader = DirectUringReader::new(32, 2 << 20).unwrap();

        if let Some(xfs_file_os) = std::env::var_os("CALDERA_TEST_MISTRAL5_ABL") {
            let xfs_file = Path::new(&xfs_file_os);
            if xfs_file.is_file()
                && caldera_hal::detect_fs_kind(xfs_file) == caldera_hal::FsKind::Xfs
            {
                let expected = std::fs::read(xfs_file).unwrap();
                let mut spans = Vec::new();
                let mut dst_off = 0usize;
                for i in 0..24usize {
                    let off = if i == 23 {
                        expected.len() - 5000
                    } else {
                        (i * 47_111) % (expected.len() - 8192)
                    };
                    let len = 1000 + (i * 211) % 4000;
                    spans.push(ReadSpan {
                        file_offset: off as u64,
                        len,
                        dst_offset: dst_off,
                    });
                    dst_off += len;
                }
                let mut dst = vec![0u8; dst_off];
                let got = reader
                    .read_spans_into_buffer(xfs_file, &spans, &mut dst)
                    .unwrap();
                assert_eq!(got, dst_off);
                for s in &spans {
                    let fo = s.file_offset as usize;
                    assert_eq!(
                        &dst[s.dst_offset..s.dst_offset + s.len],
                        &expected[fo..fo + s.len]
                    );
                }
            }
        }

        let zfs_dir = std::env::temp_dir();
        if caldera_hal::detect_fs_kind(&zfs_dir) == caldera_hal::FsKind::Zfs {
            let path = zfs_dir.join(format!(
                "caldera_uring_zfs_odirect_{}.bin",
                std::process::id()
            ));
            let data: Vec<u8> = (0..200_123u32)
                .map(|i| ((i.wrapping_mul(97) ^ (i >> 5)) & 0xff) as u8)
                .collect();
            std::fs::write(&path, &data).unwrap();
            let mut spans = Vec::new();
            let mut dst_off = 0usize;
            for i in 0..32usize {
                let off = if i == 31 {
                    data.len() - 3333
                } else {
                    (i * 5779) % (data.len() - 4000)
                };
                let len = 512 + (i * 93) % 2500;
                spans.push(ReadSpan {
                    file_offset: off as u64,
                    len,
                    dst_offset: dst_off,
                });
                dst_off += len;
            }
            let mut dst = vec![0u8; dst_off];
            let got = reader
                .read_spans_into_buffer(&path, &spans, &mut dst)
                .unwrap();
            let _ = std::fs::remove_file(&path);
            assert_eq!(got, dst_off);
            for s in &spans {
                let fo = s.file_offset as usize;
                assert_eq!(
                    &dst[s.dst_offset..s.dst_offset + s.len],
                    &data[fo..fo + s.len]
                );
            }
        }
    }

    #[test]
    fn direct_stream_chunks_zero_copy_and_unaligned_tail() {
        let path = std::env::temp_dir().join(format!(
            "caldera_uring_direct_stream_{}.bin",
            std::process::id()
        ));
        let total_len: usize = (6 << 20) + 12345;
        let data: Vec<u8> = (0..total_len)
            .map(|i| ((i.wrapping_mul(37) ^ (i >> 9)) & 0xff) as u8)
            .collect();
        std::fs::write(&path, &data).unwrap();

        let chunk_cap = 3 << 20;
        let alloc_buf = |cap: usize| -> *mut u8 {
            unsafe {
                let p = libc::mmap(
                    std::ptr::null_mut(),
                    cap,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                    -1,
                    0,
                );
                assert_ne!(p, libc::MAP_FAILED);
                libc::madvise(p, cap, libc::MADV_DONTDUMP);
                libc::madvise(p, cap, libc::MADV_DONTFORK);
                p as *mut u8
            }
        };
        let b0 = alloc_buf(chunk_cap);
        let b1 = alloc_buf(chunk_cap);
        let b2 = alloc_buf(chunk_cap);

        let df = DirectFile::open_readonly(&path).unwrap();
        let mut reader = DirectUringReader::new(32, 64 * 1024).unwrap();

        let jobs = [
            DirectChunkRead {
                file_offset: 0,
                dst_ptr: b0,
                dst_capacity: chunk_cap,
                len: 2 << 20,
                tag: 10,
            },
            DirectChunkRead {
                file_offset: 2 << 20,
                dst_ptr: b1,
                dst_capacity: chunk_cap,
                len: 2 << 20,
                tag: 11,
            },
            DirectChunkRead {
                file_offset: 4 << 20,
                dst_ptr: b2,
                dst_capacity: chunk_cap,
                len: total_len - (4 << 20),
                tag: 12,
            },
        ];
        let mut next = 0usize;
        let mut completed = Vec::new();
        let total = unsafe {
            reader
                .stream_fd_direct_chunks(
                    &df,
                    512 << 10,
                    2,
                    || {
                        if next < jobs.len() {
                            let j = jobs[next];
                            next += 1;
                            Ok(Some(j))
                        } else {
                            Ok(None)
                        }
                    },
                    |tag, n| {
                        completed.push((tag, n));
                        Ok(())
                    },
                )
                .unwrap()
        };
        assert_eq!(total, total_len);
        assert_eq!(completed.len(), 3);
        unsafe {
            assert_eq!(std::slice::from_raw_parts(b0, 2 << 20), &data[..2 << 20]);
            assert_eq!(
                std::slice::from_raw_parts(b1, 2 << 20),
                &data[2 << 20..4 << 20]
            );
            assert_eq!(
                std::slice::from_raw_parts(b2, total_len - (4 << 20)),
                &data[4 << 20..]
            );
        }

        let single = alloc_buf(total_len.div_ceil(DIRECT_IO_ALIGN) * DIRECT_IO_ALIGN);
        let got_single = unsafe {
            reader
                .read_fd_direct_into_raw(
                    &df,
                    0,
                    single,
                    total_len.div_ceil(DIRECT_IO_ALIGN) * DIRECT_IO_ALIGN,
                    total_len,
                )
                .unwrap()
        };
        assert_eq!(got_single, total_len);
        unsafe {
            assert_eq!(std::slice::from_raw_parts(single, total_len), &data[..]);
            libc::munmap(
                single as *mut libc::c_void,
                total_len.div_ceil(DIRECT_IO_ALIGN) * DIRECT_IO_ALIGN,
            );
            libc::munmap(b0 as *mut libc::c_void, chunk_cap);
            libc::munmap(b1 as *mut libc::c_void, chunk_cap);
            libc::munmap(b2 as *mut libc::c_void, chunk_cap);
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn uring_drop_order_eof_tail_write_len_and_poison_on_enter_failure() {
        let path =
            std::env::temp_dir().join(format!("caldera_uring_safety_{}.bin", std::process::id()));
        let _ = std::fs::remove_file(&path);

        let payload: Vec<u8> = (0..5000u32)
            .map(|i| (i.wrapping_mul(17) & 0xff) as u8)
            .collect();
        let ring_closed_before_hook = Arc::new(AtomicBool::new(false));
        let closed_flag = Arc::clone(&ring_closed_before_hook);
        {
            let mut ring = DirectUringReader::new(16, 64 * 1024).unwrap();
            let saved_ring_fd = ring.ring_fd;
            ring.attach_staging_hook(
                |_p, _l| -> Result<(), IoError> { Ok(()) },
                move |_p, _l| {
                    let rc = unsafe { libc::fcntl(saved_ring_fd, libc::F_GETFD) };
                    let err = std::io::Error::last_os_error().raw_os_error();
                    if rc == -1 && err == Some(libc::EBADF) {
                        closed_flag.store(true, AtomicOrdering::SeqCst);
                    }
                },
            )
            .unwrap();

            let wf = DirectFile::create_write_once(&path).unwrap();
            let written = ring.write_aligned_fd(&wf, 0, &payload).unwrap();
            assert_eq!(written, payload.len());
            wf.ftruncate(payload.len() as u64).unwrap();
            drop(wf);

            let ext_ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    8192,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                    -1,
                    0,
                ) as *mut u8
            };
            assert_ne!(ext_ptr as *mut libc::c_void, libc::MAP_FAILED);
            let idx = unsafe { ring.register_external_buffer(ext_ptr, 8192) }.unwrap();
            let got_tail = ring
                .read_spans_into_registered(
                    &path,
                    idx,
                    &[ReadSpan {
                        file_offset: 0,
                        len: 8192,
                        dst_offset: 0,
                    }],
                )
                .unwrap();
            assert_eq!(got_tail, payload.len());
            let got_slice = unsafe { std::slice::from_raw_parts(ext_ptr, got_tail) };
            assert_eq!(got_slice, &payload[..]);
            ring.unregister_external_buffers().unwrap();
            unsafe { libc::munmap(ext_ptr as *mut libc::c_void, 8192) };
        }
        assert!(ring_closed_before_hook.load(AtomicOrdering::SeqCst));

        {
            let mut bad_ring = DirectUringReader::new(8, 16 * 1024).unwrap();
            let dev_null =
                unsafe { libc::open(c"/dev/null".as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC) };
            assert!(dev_null >= 0);
            unsafe {
                assert_eq!(libc::dup2(dev_null, bad_ring.ring_fd), bad_ring.ring_fd);
                libc::close(dev_null);
            }
            let rf = DirectFile::open_readonly(&path).unwrap();
            let mut dst = vec![0u8; 4096];
            let err = bad_ring.read_fd_spans_into_buffer(
                &rf,
                &[ReadSpan {
                    file_offset: 0,
                    len: 4096,
                    dst_offset: 0,
                }],
                &mut dst,
            );
            assert!(err.is_err());
            assert!(bad_ring.is_poisoned());
            assert_eq!(bad_ring.ring_fd, -1);
            assert!(
                bad_ring
                    .read_fd_spans_into_buffer(
                        &rf,
                        &[ReadSpan {
                            file_offset: 0,
                            len: 4096,
                            dst_offset: 0,
                        }],
                        &mut dst,
                    )
                    .is_err()
            );
        }

        let _ = std::fs::remove_file(&path);
    }
}
