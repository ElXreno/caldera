use crate::wait::wait_until_ne_umwait_futex;
#[cfg(target_arch = "x86_64")]
use crate::wait::{MAX_UMWAIT_US, has_mwaitx, has_waitpkg, rdtsc, tsc_ticks_per_us};
use caldera_hal::{allowed_cpu_set, futex_wait, futex_wake_all, pin_current_thread};
use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, JoinHandle};

struct ErasedTask {
    func: *const (dyn Fn(usize, usize) + Sync),
    num_items: usize,
}

unsafe impl Send for ErasedTask {}
unsafe impl Sync for ErasedTask {}

struct ComputePoolState {
    epoch: AtomicU32,
    done_epoch: AtomicU32,
    ready_workers: AtomicU32,
    pending_workers: AtomicU32,
    sleeping_workers: AtomicU32,
    caller_sleeping: AtomicU32,
    worker_panicked: AtomicBool,
    stop: AtomicBool,
    next_item: AtomicUsize,
    dispatches: AtomicU64,
    worker_tids: Vec<AtomicI32>,
    task: UnsafeCell<Option<ErasedTask>>,
}

unsafe impl Send for ComputePoolState {}
unsafe impl Sync for ComputePoolState {}

fn current_tid() -> i32 {
    unsafe { libc::syscall(libc::SYS_gettid) as i32 }
}

pub fn is_hypervisor() -> bool {
    static HYPERVISOR: OnceLock<bool> = OnceLock::new();
    *HYPERVISOR.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            (std::arch::x86_64::__cpuid(1).ecx & (1 << 31)) != 0
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}

pub fn parse_cpu_threads_cap(raw: Option<&str>) -> Option<usize> {
    raw.and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n >= 1)
}

fn effective_allowed_cpus() -> Vec<usize> {
    let mut allowed = allowed_cpu_set();
    if allowed.is_empty() {
        allowed.push(0);
    }
    if let Ok(raw) = std::env::var("CALDERA_CPU_THREADS")
        && let Some(cap) = parse_cpu_threads_cap(Some(raw.as_str()))
    {
        allowed.truncate(cap.min(allowed.len()).max(1));
    }
    allowed
}

#[inline]
fn wait_epoch_adaptive(atom: &AtomicU32, expected: u32, sleeping_counter: Option<&AtomicU32>) {
    if atom.load(Ordering::Acquire) != expected {
        return;
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = wait_until_ne_umwait_futex(atom, expected, sleeping_counter, 0, None);
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_hypervisor() {
            for _ in 0..2 {
                std::hint::spin_loop();
                if atom.load(Ordering::Acquire) != expected {
                    return;
                }
            }
            let _ = wait_until_ne_umwait_futex(atom, expected, sleeping_counter, 0, None);
            return;
        }
        if !has_waitpkg() && !has_mwaitx() {
            let budget_tsc = MAX_UMWAIT_US.saturating_mul(tsc_ticks_per_us());
            let deadline = rdtsc().wrapping_add(budget_tsc);
            while (deadline.wrapping_sub(rdtsc()) as i64) > 0 {
                std::hint::spin_loop();
                if atom.load(Ordering::Acquire) != expected {
                    return;
                }
            }
            let _ = wait_until_ne_umwait_futex(atom, expected, sleeping_counter, 0, None);
            return;
        }
        let _ = wait_until_ne_umwait_futex(atom, expected, sleeping_counter, MAX_UMWAIT_US, None);
    }
}

#[inline]
fn run_worker_items(st: &ComputePoolState, slot: usize) {
    let task_opt = unsafe { &*st.task.get() };
    let Some(task) = task_opt.as_ref() else {
        return;
    };
    let func = unsafe { &*task.func };
    let total = task.num_items;
    loop {
        let idx = st.next_item.fetch_add(1, Ordering::Relaxed);
        if idx >= total {
            break;
        }
        func(slot, idx);
    }
}

pub struct CpuComputePool {
    cores: Vec<usize>,
    state: Arc<ComputePoolState>,
    dispatch_lock: Mutex<()>,
    workers: Vec<JoinHandle<()>>,
}

impl CpuComputePool {
    pub fn global() -> &'static Arc<Self> {
        static GLOBAL: OnceLock<Arc<CpuComputePool>> = OnceLock::new();
        GLOBAL.get_or_init(|| Arc::new(Self::from_allowed_cpus()))
    }

    pub fn for_allowed_cpus() -> Arc<Self> {
        let allowed = effective_allowed_cpus();
        let global = Self::global();
        if global.cores() == allowed.as_slice() {
            Arc::clone(global)
        } else {
            Arc::new(Self::with_cores(allowed))
        }
    }

    pub fn from_allowed_cpus() -> Self {
        Self::with_cores(effective_allowed_cpus())
    }

    pub fn with_cores(mut cores: Vec<usize>) -> Self {
        if cores.is_empty() {
            cores.push(0);
        }
        let hypervisor = is_hypervisor();
        let bg_count = cores.len().saturating_sub(1);
        let mut worker_tids = Vec::with_capacity(bg_count);
        for _ in 0..bg_count {
            worker_tids.push(AtomicI32::new(0));
        }
        let state = Arc::new(ComputePoolState {
            epoch: AtomicU32::new(0),
            done_epoch: AtomicU32::new(0),
            ready_workers: AtomicU32::new(0),
            pending_workers: AtomicU32::new(0),
            sleeping_workers: AtomicU32::new(0),
            caller_sleeping: AtomicU32::new(0),
            worker_panicked: AtomicBool::new(false),
            stop: AtomicBool::new(false),
            next_item: AtomicUsize::new(0),
            dispatches: AtomicU64::new(0),
            worker_tids,
            task: UnsafeCell::new(None),
        });
        let mut workers = Vec::with_capacity(bg_count);
        for (bg_idx, &core_id) in cores.iter().skip(1).enumerate() {
            let st = Arc::clone(&state);
            let slot = bg_idx + 1;
            workers.push(thread::spawn(move || {
                struct WorkerPendingGuard<'a> {
                    st: &'a ComputePoolState,
                    seen: u32,
                }
                impl Drop for WorkerPendingGuard<'_> {
                    fn drop(&mut self) {
                        if self.st.pending_workers.fetch_sub(1, Ordering::AcqRel) == 1 {
                            self.st.done_epoch.store(self.seen, Ordering::SeqCst);
                            if self.st.caller_sleeping.load(Ordering::SeqCst) > 0 {
                                futex_wake_all(&self.st.done_epoch);
                            }
                        }
                    }
                }

                if !hypervisor {
                    let _ = pin_current_thread(&[core_id]);
                }
                st.worker_tids[bg_idx].store(current_tid(), Ordering::Release);
                if st.ready_workers.fetch_add(1, Ordering::AcqRel) + 1 == bg_count as u32 {
                    futex_wake_all(&st.ready_workers);
                }
                let mut seen = 0u32;
                loop {
                    wait_epoch_adaptive(&st.epoch, seen, Some(&st.sleeping_workers));
                    if st.stop.load(Ordering::Acquire) {
                        break;
                    }
                    seen = st.epoch.load(Ordering::Acquire);
                    let _pending = WorkerPendingGuard { st: &st, seen };
                    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        run_worker_items(&st, slot);
                    }));
                    if res.is_err() {
                        st.worker_panicked.store(true, Ordering::Release);
                    }
                }
            }));
        }
        loop {
            let ready = state.ready_workers.load(Ordering::Acquire);
            if ready >= bg_count as u32 {
                break;
            }
            futex_wait(&state.ready_workers, ready);
        }
        Self {
            cores,
            state,
            dispatch_lock: Mutex::new(()),
            workers,
        }
    }

    #[inline]
    pub fn num_threads(&self) -> usize {
        self.cores.len().max(1)
    }

    #[inline]
    pub fn worker_count(&self) -> usize {
        self.workers.len()
    }

    #[inline]
    pub fn cores(&self) -> &[usize] {
        &self.cores
    }

    pub fn worker_tids(&self) -> Vec<i32> {
        self.state
            .worker_tids
            .iter()
            .map(|t| t.load(Ordering::Acquire))
            .collect()
    }

    #[inline]
    pub fn sleeping_workers(&self) -> usize {
        self.state.sleeping_workers.load(Ordering::Acquire) as usize
    }

    #[inline]
    pub fn dispatches(&self) -> u64 {
        self.state.dispatches.load(Ordering::Relaxed)
    }

    pub fn parallel_for<F>(&self, num_items: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if num_items == 0 {
            return;
        }
        if num_items == 1 || self.workers.is_empty() {
            for idx in 0..num_items {
                f(0, idx);
            }
            return;
        }

        let _lock = self.dispatch_lock.lock().unwrap_or_else(|e| e.into_inner());
        let dyn_ref: &(dyn Fn(usize, usize) + Sync) = &f;
        let erased_ptr: *const (dyn Fn(usize, usize) + Sync) = unsafe {
            std::mem::transmute::<
                *const (dyn Fn(usize, usize) + Sync),
                *const (dyn Fn(usize, usize) + Sync + 'static),
            >(dyn_ref as *const (dyn Fn(usize, usize) + Sync))
        };

        self.state.worker_panicked.store(false, Ordering::Relaxed);
        self.state.next_item.store(0, Ordering::Relaxed);
        unsafe {
            *self.state.task.get() = Some(ErasedTask {
                func: erased_ptr,
                num_items,
            });
        }

        let n_bg = self.workers.len() as u32;
        self.state.pending_workers.store(n_bg, Ordering::Release);
        let prev_epoch = self.state.epoch.load(Ordering::Relaxed);
        let target_epoch = prev_epoch.wrapping_add(1);
        self.state.epoch.store(target_epoch, Ordering::SeqCst);
        if self.state.sleeping_workers.load(Ordering::SeqCst) > 0 {
            futex_wake_all(&self.state.epoch);
        }

        struct CallerJoinGuard<'a> {
            st: &'a ComputePoolState,
            prev_epoch: u32,
            target_epoch: u32,
        }
        impl Drop for CallerJoinGuard<'_> {
            fn drop(&mut self) {
                while self.st.done_epoch.load(Ordering::Acquire) != self.target_epoch {
                    wait_epoch_adaptive(
                        &self.st.done_epoch,
                        self.prev_epoch,
                        Some(&self.st.caller_sleeping),
                    );
                }
                unsafe {
                    *self.st.task.get() = None;
                }
                self.st.dispatches.fetch_add(1, Ordering::Relaxed);
            }
        }

        {
            let _join = CallerJoinGuard {
                st: &self.state,
                prev_epoch,
                target_epoch,
            };
            run_worker_items(&self.state, 0);
        }

        assert!(
            !self.state.worker_panicked.load(Ordering::Acquire),
            "CpuComputePool worker panicked during parallel_for"
        );
    }

    pub fn parallel_map<T, F>(&self, num_items: usize, f: F) -> Vec<T>
    where
        T: Send,
        F: Fn(usize) -> T + Sync,
    {
        if num_items == 0 {
            return Vec::new();
        }
        if num_items == 1 || self.workers.is_empty() {
            return (0..num_items).map(&f).collect();
        }
        struct SendUninitPtr<T>(*mut MaybeUninit<T>);
        impl<T> SendUninitPtr<T> {
            #[inline]
            fn ptr(&self) -> *mut MaybeUninit<T> {
                self.0
            }
        }
        unsafe impl<T: Send> Send for SendUninitPtr<T> {}
        unsafe impl<T: Send> Sync for SendUninitPtr<T> {}

        let mut out: Vec<MaybeUninit<T>> = Vec::with_capacity(num_items);
        unsafe {
            out.set_len(num_items);
        }
        let base = SendUninitPtr(out.as_mut_ptr());
        self.parallel_for(num_items, move |_, idx| {
            let val = f(idx);
            unsafe {
                (*base.ptr().add(idx)).write(val);
            }
        });
        unsafe {
            let ptr = out.as_mut_ptr() as *mut T;
            let len = out.len();
            let cap = out.capacity();
            std::mem::forget(out);
            Vec::from_raw_parts(ptr, len, cap)
        }
    }

    pub fn parallel_chunks_mut<T, F>(&self, slice: &mut [T], chunk_elems: usize, f: F)
    where
        T: Send,
        F: Fn(usize, usize, &mut [T]) + Sync,
    {
        let len = slice.len();
        if len == 0 {
            return;
        }
        let step = chunk_elems.max(1);
        let num_chunks = len.div_ceil(step);
        if num_chunks == 1 || self.workers.is_empty() {
            f(0, 0, slice);
            return;
        }
        struct SendMutPtr<T>(*mut T);
        impl<T> SendMutPtr<T> {
            #[inline]
            fn ptr(&self) -> *mut T {
                self.0
            }
        }
        unsafe impl<T: Send> Send for SendMutPtr<T> {}
        unsafe impl<T: Send> Sync for SendMutPtr<T> {}

        let base = SendMutPtr(slice.as_mut_ptr());
        self.parallel_for(num_chunks, move |_, chunk_idx| {
            let start = chunk_idx * step;
            let count = (len - start).min(step);
            let sub = unsafe { std::slice::from_raw_parts_mut(base.ptr().add(start), count) };
            f(chunk_idx, start, sub);
        });
    }
}

impl Drop for CpuComputePool {
    fn drop(&mut self) {
        self.state.stop.store(true, Ordering::SeqCst);
        self.state.epoch.fetch_add(1, Ordering::SeqCst);
        futex_wake_all(&self.state.epoch);
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}
