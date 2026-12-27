use crate::HalError;
use serde::{Deserialize, Serialize};
use std::ffi::CString;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VramSnapshot {
    pub total_bytes: u64,
    pub used_bytes: u64,
    pub free_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VramAction {
    Hold,
    Shrink { target_release_bytes: u64 },
    Regrow { target_add_bytes: u64 },
}

pub struct VramPressureController {
    pub headroom_bytes: u64,
    pub regrow_margin_bytes: u64,
    pub step_bytes: u64,
    pub regrow_hysteresis: Duration,
    pressure_active: bool,
    high_since: Option<Instant>,
}

impl VramPressureController {
    pub fn new(headroom_bytes: u64) -> Self {
        Self {
            headroom_bytes,
            regrow_margin_bytes: 512 * (1 << 20),
            step_bytes: 256 * (1 << 20),
            regrow_hysteresis: Duration::from_secs(10),
            pressure_active: false,
            high_since: None,
        }
    }

    pub fn pressure_active(&self) -> bool {
        self.pressure_active
    }

    pub fn reset_hysteresis(&mut self) {
        self.high_since = None;
    }

    pub fn evaluate_with_want_regrow(
        &mut self,
        snap: VramSnapshot,
        shrunk_bytes: u64,
        want_regrow: bool,
        now: Instant,
    ) -> VramAction {
        if snap.total_bytes == 0 {
            return VramAction::Hold;
        }
        let step = self.step_bytes.max(1 << 20);
        if snap.free_bytes < self.headroom_bytes {
            self.high_since = None;
            self.pressure_active = true;
            let deficit = self.headroom_bytes - snap.free_bytes;
            let aligned = deficit.div_ceil(step).max(1) * step;
            return VramAction::Shrink {
                target_release_bytes: aligned,
            };
        }

        let regrow_threshold = self.headroom_bytes.saturating_add(self.regrow_margin_bytes);
        if snap.free_bytes >= regrow_threshold
            && (shrunk_bytes > 0 || self.pressure_active || want_regrow)
        {
            let since = *self.high_since.get_or_insert(now);
            if now.duration_since(since) >= self.regrow_hysteresis {
                self.pressure_active = false;
                self.high_since = None;
                let excess = snap.free_bytes - regrow_threshold;
                let aligned = (excess / step).max(1) * step;
                let add = if want_regrow {
                    aligned
                } else if shrunk_bytes > 0 {
                    aligned.min(shrunk_bytes)
                } else {
                    step
                };
                return VramAction::Regrow {
                    target_add_bytes: add,
                };
            }
        } else {
            self.high_since = None;
        }
        VramAction::Hold
    }

    pub fn evaluate(&mut self, snap: VramSnapshot, shrunk_bytes: u64, now: Instant) -> VramAction {
        self.evaluate_with_want_regrow(snap, shrunk_bytes, false, now)
    }
}

#[repr(C)]
struct NvmlMemory {
    total: u64,
    free: u64,
    used: u64,
}

#[repr(C)]
struct NvmlMemoryV2 {
    version: u32,
    total: u64,
    reserved: u64,
    free: u64,
    used: u64,
}

pub struct NvmlMemoryReader {
    lib: *mut libc::c_void,
    device: *mut libc::c_void,
    nvml_shutdown: unsafe extern "C" fn() -> libc::c_int,
    nvml_get_memory_info: unsafe extern "C" fn(*mut libc::c_void, *mut NvmlMemory) -> libc::c_int,
    nvml_get_memory_info_v2:
        Option<unsafe extern "C" fn(*mut libc::c_void, *mut NvmlMemoryV2) -> libc::c_int>,
}

unsafe impl Send for NvmlMemoryReader {}
unsafe impl Sync for NvmlMemoryReader {}

impl NvmlMemoryReader {
    pub fn open(device_index: u32) -> Result<Self, HalError> {
        let candidates = [
            "/run/opengl-driver/lib/libnvidia-ml.so.1",
            "/run/opengl-driver/lib/libnvidia-ml.so",
            "libnvidia-ml.so.1",
            "libnvidia-ml.so",
        ];
        let mut lib: *mut libc::c_void = std::ptr::null_mut();
        for cand in candidates {
            let cstr = CString::new(cand).unwrap();
            let h = unsafe { libc::dlopen(cstr.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
            if !h.is_null() {
                lib = h;
                break;
            }
        }
        if lib.is_null() {
            return Err(HalError::Nvml("failed to dlopen libnvidia-ml.so".into()));
        }

        unsafe fn load_sym<T>(lib: *mut libc::c_void, name: &str) -> Result<T, HalError> {
            let cstr = CString::new(name).unwrap();
            let ptr = unsafe { libc::dlsym(lib, cstr.as_ptr()) };
            if ptr.is_null() {
                return Err(HalError::Nvml(format!("missing symbol {name}")));
            }
            Ok(unsafe { std::mem::transmute_copy(&ptr) })
        }

        let nvml_init: unsafe extern "C" fn() -> libc::c_int =
            match unsafe { load_sym(lib, "nvmlInit_v2") } {
                Ok(f) => f,
                Err(e) => {
                    unsafe { libc::dlclose(lib) };
                    return Err(e);
                }
            };
        let nvml_shutdown: unsafe extern "C" fn() -> libc::c_int =
            match unsafe { load_sym(lib, "nvmlShutdown") } {
                Ok(f) => f,
                Err(e) => {
                    unsafe { libc::dlclose(lib) };
                    return Err(e);
                }
            };
        let nvml_get_handle: unsafe extern "C" fn(
            libc::c_uint,
            *mut *mut libc::c_void,
        ) -> libc::c_int = match unsafe { load_sym(lib, "nvmlDeviceGetHandleByIndex_v2") } {
            Ok(f) => f,
            Err(e) => {
                unsafe { libc::dlclose(lib) };
                return Err(e);
            }
        };
        let nvml_get_memory_info: unsafe extern "C" fn(
            *mut libc::c_void,
            *mut NvmlMemory,
        ) -> libc::c_int = match unsafe { load_sym(lib, "nvmlDeviceGetMemoryInfo") } {
            Ok(f) => f,
            Err(e) => {
                unsafe { libc::dlclose(lib) };
                return Err(e);
            }
        };

        let nvml_get_memory_info_v2: Option<
            unsafe extern "C" fn(*mut libc::c_void, *mut NvmlMemoryV2) -> libc::c_int,
        > = unsafe { load_sym(lib, "nvmlDeviceGetMemoryInfo_v2") }.ok();

        let rc = unsafe { nvml_init() };
        if rc != 0 {
            unsafe { libc::dlclose(lib) };
            return Err(HalError::Nvml(format!("nvmlInit_v2 failed: {rc}")));
        }
        let mut device: *mut libc::c_void = std::ptr::null_mut();
        let rc = unsafe { nvml_get_handle(device_index, &mut device) };
        if rc != 0 || device.is_null() {
            unsafe {
                nvml_shutdown();
                libc::dlclose(lib);
            }
            return Err(HalError::Nvml(format!(
                "nvmlDeviceGetHandleByIndex_v2({device_index}) failed: {rc}"
            )));
        }

        Ok(Self {
            lib,
            device,
            nvml_shutdown,
            nvml_get_memory_info,
            nvml_get_memory_info_v2,
        })
    }

    pub fn memory_info(&self) -> Result<VramSnapshot, HalError> {
        if let Some(get_v2) = self.nvml_get_memory_info_v2 {
            let mut mem = NvmlMemoryV2 {
                version: (std::mem::size_of::<NvmlMemoryV2>() as u32) | (2u32 << 24),
                total: 0,
                reserved: 0,
                free: 0,
                used: 0,
            };
            let rc = unsafe { get_v2(self.device, &mut mem) };
            if rc == 0 && mem.total > 0 {
                let usable_total = mem
                    .total
                    .saturating_sub(mem.reserved)
                    .max(mem.used.saturating_add(mem.free));
                return Ok(VramSnapshot {
                    total_bytes: usable_total,
                    used_bytes: mem.used,
                    free_bytes: mem.free,
                });
            }
        }
        let mut mem = NvmlMemory {
            total: 0,
            free: 0,
            used: 0,
        };
        let rc = unsafe { (self.nvml_get_memory_info)(self.device, &mut mem) };
        if rc != 0 {
            return Err(HalError::Nvml(format!(
                "nvmlDeviceGetMemoryInfo failed: {rc}"
            )));
        }
        Ok(VramSnapshot {
            total_bytes: mem.total,
            used_bytes: mem.used,
            free_bytes: mem.free,
        })
    }
}

impl Drop for NvmlMemoryReader {
    fn drop(&mut self) {
        unsafe {
            (self.nvml_shutdown)();
            libc::dlclose(self.lib);
        }
    }
}

struct WatcherState {
    stop: bool,
    epoch: u64,
    acked_epoch: u64,
    watcher_tid: Option<thread::ThreadId>,
}

struct WatcherSignal {
    state: Mutex<WatcherState>,
    cv: Condvar,
    ack_cv: Condvar,
}

pub struct NvmlVramWatcher {
    signal: Arc<WatcherSignal>,
    latest: Arc<Mutex<VramSnapshot>>,
    shrunk_bytes: Arc<AtomicU64>,
    paused: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl NvmlVramWatcher {
    pub fn start<F>(
        device_index: u32,
        headroom_bytes: u64,
        poll_interval: Duration,
        on_event: F,
    ) -> Result<Self, HalError>
    where
        F: FnMut(VramAction, VramSnapshot) + Send + 'static,
    {
        Self::start_with_shared_shrunk(
            device_index,
            headroom_bytes,
            poll_interval,
            Arc::new(AtomicU64::new(0)),
            on_event,
        )
    }

    pub fn start_with_shared_shrunk<F>(
        device_index: u32,
        headroom_bytes: u64,
        poll_interval: Duration,
        shrunk_bytes: Arc<AtomicU64>,
        on_event: F,
    ) -> Result<Self, HalError>
    where
        F: FnMut(VramAction, VramSnapshot) + Send + 'static,
    {
        Self::start_with_shared_shrunk_pause_and_want_regrow(
            device_index,
            headroom_bytes,
            poll_interval,
            shrunk_bytes,
            Arc::new(AtomicBool::new(false)),
            || false,
            on_event,
        )
    }

    pub fn start_with_shared_shrunk_and_want_regrow<W, F>(
        device_index: u32,
        headroom_bytes: u64,
        poll_interval: Duration,
        shrunk_bytes: Arc<AtomicU64>,
        want_regrow: W,
        on_event: F,
    ) -> Result<Self, HalError>
    where
        W: FnMut() -> bool + Send + 'static,
        F: FnMut(VramAction, VramSnapshot) + Send + 'static,
    {
        Self::start_with_shared_shrunk_pause_and_want_regrow(
            device_index,
            headroom_bytes,
            poll_interval,
            shrunk_bytes,
            Arc::new(AtomicBool::new(false)),
            want_regrow,
            on_event,
        )
    }

    pub fn start_with_shared_shrunk_and_pause<F>(
        device_index: u32,
        headroom_bytes: u64,
        poll_interval: Duration,
        shrunk_bytes: Arc<AtomicU64>,
        paused: Arc<AtomicBool>,
        on_event: F,
    ) -> Result<Self, HalError>
    where
        F: FnMut(VramAction, VramSnapshot) + Send + 'static,
    {
        Self::start_with_shared_shrunk_pause_and_want_regrow(
            device_index,
            headroom_bytes,
            poll_interval,
            shrunk_bytes,
            paused,
            || false,
            on_event,
        )
    }

    pub fn start_with_shared_shrunk_pause_and_want_regrow<W, F>(
        device_index: u32,
        headroom_bytes: u64,
        poll_interval: Duration,
        shrunk_bytes: Arc<AtomicU64>,
        paused: Arc<AtomicBool>,
        want_regrow: W,
        on_event: F,
    ) -> Result<Self, HalError>
    where
        W: FnMut() -> bool + Send + 'static,
        F: FnMut(VramAction, VramSnapshot) + Send + 'static,
    {
        let initial_reader = if paused.load(Ordering::Acquire) {
            None
        } else {
            Some(NvmlMemoryReader::open(device_index)?)
        };
        let reader_slot = Arc::new(Mutex::new(initial_reader));
        let reader_sample = Arc::clone(&reader_slot);
        let reader_pause = Arc::clone(&reader_slot);
        let ctrl = VramPressureController::new(headroom_bytes);
        let interval = poll_interval.clamp(Duration::from_millis(250), Duration::from_millis(500));
        Ok(Self::start_with_sampler_shrunk_pause_and_want_regrow(
            move || {
                let mut guard = reader_sample.lock().unwrap_or_else(|e| e.into_inner());
                if guard.is_none() {
                    *guard = NvmlMemoryReader::open(device_index).ok();
                }
                guard.as_ref().and_then(|r| r.memory_info().ok())
            },
            move || {
                let mut guard = reader_pause.lock().unwrap_or_else(|e| e.into_inner());
                *guard = None;
            },
            ctrl,
            interval,
            shrunk_bytes,
            paused,
            want_regrow,
            on_event,
        ))
    }

    pub fn start_with_sampler<S, F>(
        sampler: S,
        controller: VramPressureController,
        poll_interval: Duration,
        on_event: F,
    ) -> Self
    where
        S: FnMut() -> Option<VramSnapshot> + Send + 'static,
        F: FnMut(VramAction, VramSnapshot) + Send + 'static,
    {
        Self::start_with_sampler_and_shrunk(
            sampler,
            controller,
            poll_interval,
            Arc::new(AtomicU64::new(0)),
            on_event,
        )
    }

    pub fn start_with_sampler_and_shrunk<S, F>(
        sampler: S,
        controller: VramPressureController,
        poll_interval: Duration,
        shrunk_bytes: Arc<AtomicU64>,
        on_event: F,
    ) -> Self
    where
        S: FnMut() -> Option<VramSnapshot> + Send + 'static,
        F: FnMut(VramAction, VramSnapshot) + Send + 'static,
    {
        Self::start_with_sampler_shrunk_and_pause(
            sampler,
            || {},
            controller,
            poll_interval,
            shrunk_bytes,
            Arc::new(AtomicBool::new(false)),
            on_event,
        )
    }

    pub fn start_with_sampler_shrunk_and_pause<S, P, F>(
        sampler: S,
        on_pause: P,
        controller: VramPressureController,
        poll_interval: Duration,
        shrunk_bytes: Arc<AtomicU64>,
        paused: Arc<AtomicBool>,
        on_event: F,
    ) -> Self
    where
        S: FnMut() -> Option<VramSnapshot> + Send + 'static,
        P: FnMut() + Send + 'static,
        F: FnMut(VramAction, VramSnapshot) + Send + 'static,
    {
        Self::start_with_sampler_shrunk_pause_and_want_regrow(
            sampler,
            on_pause,
            controller,
            poll_interval,
            shrunk_bytes,
            paused,
            || false,
            on_event,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn start_with_sampler_shrunk_pause_and_want_regrow<S, P, W, F>(
        mut sampler: S,
        mut on_pause: P,
        mut controller: VramPressureController,
        poll_interval: Duration,
        shrunk_bytes: Arc<AtomicU64>,
        paused: Arc<AtomicBool>,
        mut want_regrow: W,
        mut on_event: F,
    ) -> Self
    where
        S: FnMut() -> Option<VramSnapshot> + Send + 'static,
        P: FnMut() + Send + 'static,
        W: FnMut() -> bool + Send + 'static,
        F: FnMut(VramAction, VramSnapshot) + Send + 'static,
    {
        let signal = Arc::new(WatcherSignal {
            state: Mutex::new(WatcherState {
                stop: false,
                epoch: 0,
                acked_epoch: 0,
                watcher_tid: None,
            }),
            cv: Condvar::new(),
            ack_cv: Condvar::new(),
        });
        let latest = Arc::new(Mutex::new(VramSnapshot::default()));

        let sig_t = Arc::clone(&signal);
        let latest_t = Arc::clone(&latest);
        let shrunk_t = Arc::clone(&shrunk_bytes);
        let paused_t = Arc::clone(&paused);

        let handle = thread::Builder::new()
            .name("caldera-vram-watch".to_string())
            .spawn(move || {
                {
                    let mut st = sig_t.state.lock().unwrap_or_else(|e| e.into_inner());
                    st.watcher_tid = Some(thread::current().id());
                    sig_t.ack_cv.notify_all();
                }
                let mut was_paused = false;
                let mut has_polled = false;
                struct WatcherExitGuard<'a>(&'a WatcherSignal);
                impl Drop for WatcherExitGuard<'_> {
                    fn drop(&mut self) {
                        let mut st = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
                        st.stop = true;
                        st.acked_epoch = st.epoch;
                        self.0.ack_cv.notify_all();
                    }
                }
                let _exit_guard = WatcherExitGuard(&sig_t);
                loop {
                    let seen_epoch = {
                        let st = sig_t.state.lock().unwrap_or_else(|e| e.into_inner());
                        if st.stop {
                            break;
                        }
                        st.epoch
                    };

                    if paused_t.load(Ordering::Acquire) {
                        if !was_paused {
                            if has_polled {
                                if let Some(snap) = sampler() {
                                    *latest_t.lock().unwrap_or_else(|e| e.into_inner()) = snap;
                                }
                                has_polled = false;
                            }
                            on_pause();
                            controller.reset_hysteresis();
                            was_paused = true;
                        }
                    } else {
                        was_paused = false;
                        has_polled = true;
                        if let Some(snap) = sampler() {
                            *latest_t.lock().unwrap_or_else(|e| e.into_inner()) = snap;
                            let shrunk = shrunk_t.load(Ordering::Acquire);
                            let action = controller.evaluate_with_want_regrow(
                                snap,
                                shrunk,
                                want_regrow(),
                                Instant::now(),
                            );
                            if action != VramAction::Hold {
                                on_event(action, snap);
                            }
                        }
                    }

                    let mut st = sig_t.state.lock().unwrap_or_else(|e| e.into_inner());
                    if seen_epoch > st.acked_epoch {
                        st.acked_epoch = seen_epoch;
                        sig_t.ack_cv.notify_all();
                    }
                    if st.stop {
                        break;
                    }
                    if st.epoch > seen_epoch {
                        continue;
                    }
                    let (st_after, _) = sig_t
                        .cv
                        .wait_timeout(st, poll_interval)
                        .unwrap_or_else(|e| e.into_inner());
                    if st_after.stop {
                        break;
                    }
                }
                on_pause();
                let mut st = sig_t.state.lock().unwrap_or_else(|e| e.into_inner());
                st.stop = true;
                st.acked_epoch = st.epoch;
                sig_t.ack_cv.notify_all();
            })
            .ok();

        Self {
            signal,
            latest,
            shrunk_bytes,
            paused,
            handle,
        }
    }

    pub fn set_paused(&self, paused: bool) {
        let mut st = self.signal.state.lock().unwrap_or_else(|e| e.into_inner());
        self.paused.store(paused, Ordering::Release);
        st.epoch = st.epoch.wrapping_add(1);
        let target = st.epoch;
        self.signal.cv.notify_all();
        let is_self = st.watcher_tid == Some(thread::current().id());
        if self.handle.is_some() && !is_self {
            while !st.stop && st.acked_epoch < target {
                st = self
                    .signal
                    .ack_cv
                    .wait(st)
                    .unwrap_or_else(|e| e.into_inner());
            }
        }
    }

    pub fn is_paused(&self) -> bool {
        self.paused.load(Ordering::Acquire)
    }

    pub fn paused_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.paused)
    }

    pub fn set_shrunk_bytes(&self, bytes: u64) {
        self.shrunk_bytes.store(bytes, Ordering::Release);
    }

    pub fn latest_snapshot(&self) -> VramSnapshot {
        *self.latest.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl Drop for NvmlVramWatcher {
    fn drop(&mut self) {
        {
            let mut st = self.signal.state.lock().unwrap_or_else(|e| e.into_inner());
            st.stop = true;
            self.signal.cv.notify_all();
            self.signal.ack_cv.notify_all();
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    #[test]
    fn vram_pressure_controller_shrink_hysteresis_and_regrow() {
        let headroom = 1536 * (1 << 20);
        let mut ctrl = VramPressureController::new(headroom);
        let t0 = Instant::now();
        let total = 24 * (1 << 30);

        let ok_snap = VramSnapshot {
            total_bytes: total,
            used_bytes: 20 * (1 << 30),
            free_bytes: 4 * (1 << 30),
        };
        assert_eq!(ctrl.evaluate(ok_snap, 0, t0), VramAction::Hold);
        assert!(!ctrl.pressure_active());

        let low_snap = VramSnapshot {
            total_bytes: total,
            used_bytes: total - (900 * (1 << 20)),
            free_bytes: 900 * (1 << 20),
        };
        match ctrl.evaluate(low_snap, 0, t0 + Duration::from_secs(1)) {
            VramAction::Shrink {
                target_release_bytes,
            } => {
                assert_eq!(target_release_bytes, 768 * (1 << 20));
            }
            other => panic!("expected shrink, got {other:?}"),
        }
        assert!(ctrl.pressure_active());

        let mid_snap = VramSnapshot {
            total_bytes: total,
            used_bytes: total - (1800 * (1 << 20)),
            free_bytes: 1800 * (1 << 20),
        };
        assert_eq!(
            ctrl.evaluate(mid_snap, 768 * (1 << 20), t0 + Duration::from_secs(20)),
            VramAction::Hold
        );

        let high_snap = VramSnapshot {
            total_bytes: total,
            used_bytes: total - (3072 * (1 << 20)),
            free_bytes: 3072 * (1 << 20),
        };
        assert_eq!(
            ctrl.evaluate(high_snap, 768 * (1 << 20), t0 + Duration::from_secs(21)),
            VramAction::Hold
        );
        assert_eq!(
            ctrl.evaluate(high_snap, 768 * (1 << 20), t0 + Duration::from_secs(25)),
            VramAction::Hold
        );
        match ctrl.evaluate(high_snap, 768 * (1 << 20), t0 + Duration::from_secs(32)) {
            VramAction::Regrow { target_add_bytes } => {
                assert_eq!(target_add_bytes, 768 * (1 << 20));
            }
            other => panic!("expected regrow, got {other:?}"),
        }
        assert!(!ctrl.pressure_active());
    }

    #[test]
    fn vram_watcher_dispatches_shrink_and_regrow_and_stops_cleanly() {
        let total = 24 * (1 << 30);
        let free_atom = Arc::new(AtomicU64::new(512 * (1 << 20)));
        let free_c = Arc::clone(&free_atom);
        let mut ctrl = VramPressureController::new(1024 * (1 << 20));
        ctrl.regrow_hysteresis = Duration::from_millis(40);

        let (tx, rx) = mpsc::channel();
        let watcher = NvmlVramWatcher::start_with_sampler(
            move || {
                let free = free_c.load(Ordering::Acquire);
                Some(VramSnapshot {
                    total_bytes: total,
                    used_bytes: total - free,
                    free_bytes: free,
                })
            },
            ctrl,
            Duration::from_millis(15),
            move |act, snap| {
                let _ = tx.send((act, snap));
            },
        );

        let (act1, snap1) = rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(matches!(act1, VramAction::Shrink { .. }));
        assert_eq!(snap1.free_bytes, 512 * (1 << 20));
        watcher.set_shrunk_bytes(512 * (1 << 20));

        free_atom.store(4096 * (1 << 20), Ordering::Release);
        let mut saw_regrow = false;
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            if let Ok((act, _)) = rx.recv_timeout(Duration::from_millis(200))
                && matches!(act, VramAction::Regrow { .. })
            {
                saw_regrow = true;
                break;
            }
        }
        assert!(saw_regrow);
        assert_eq!(watcher.latest_snapshot().free_bytes, 4096 * (1 << 20));
        drop(watcher);
    }

    #[test]
    fn vram_watcher_shared_shrunk_atomic_tracks_idle_shrink_and_full_regrow() {
        let total = 24 * (1 << 30);
        let free_atom = Arc::new(AtomicU64::new(256 * (1 << 20)));
        let free_c = Arc::clone(&free_atom);
        let shared_shrunk = Arc::new(AtomicU64::new(0));
        let shrunk_cb = Arc::clone(&shared_shrunk);
        let mut ctrl = VramPressureController::new(1024 * (1 << 20));
        ctrl.regrow_hysteresis = Duration::from_millis(20);

        let (tx, rx) = mpsc::channel();
        let watcher = NvmlVramWatcher::start_with_sampler_and_shrunk(
            move || {
                let free = free_c.load(Ordering::Acquire);
                Some(VramSnapshot {
                    total_bytes: total,
                    used_bytes: total - free,
                    free_bytes: free,
                })
            },
            ctrl,
            Duration::from_millis(10),
            Arc::clone(&shared_shrunk),
            move |act, _| {
                match act {
                    VramAction::Shrink {
                        target_release_bytes,
                    } => {
                        let cur = shrunk_cb.load(Ordering::Acquire);
                        if cur == 0 {
                            shrunk_cb.store(target_release_bytes, Ordering::Release);
                        }
                    }
                    VramAction::Regrow { target_add_bytes } => {
                        let cur = shrunk_cb.load(Ordering::Acquire);
                        shrunk_cb.store(cur.saturating_sub(target_add_bytes), Ordering::Release);
                    }
                    VramAction::Hold => {}
                }
                let _ = tx.send(act);
            },
        );

        let act1 = rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(
            act1,
            VramAction::Shrink {
                target_release_bytes: 768 * (1 << 20)
            }
        );
        assert_eq!(shared_shrunk.load(Ordering::Acquire), 768 * (1 << 20));

        free_atom.store(1792 * (1 << 20), Ordering::Release);
        let mut total_regrown = 0u64;
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline && shared_shrunk.load(Ordering::Acquire) > 0 {
            if let Ok(VramAction::Regrow { target_add_bytes }) =
                rx.recv_timeout(Duration::from_millis(100))
            {
                total_regrown += target_add_bytes;
            }
        }
        assert_eq!(shared_shrunk.load(Ordering::Acquire), 0);
        assert_eq!(total_regrown, 768 * (1 << 20));
        drop(watcher);
    }

    #[test]
    fn nvml_memory_reader_reports_sane_bytes_when_gpu_present() {
        if let Ok(reader) = NvmlMemoryReader::open(0) {
            let snap = reader.memory_info().unwrap();
            assert!(snap.total_bytes > 0);
            assert!(snap.used_bytes <= snap.total_bytes);
            assert!(snap.free_bytes <= snap.total_bytes);
        }
    }

    #[test]
    fn vram_watcher_d3cold_pause_drops_handle_and_suppresses_polls_until_resume() {
        let total = 8 * (1 << 30);
        let sample_calls = Arc::new(AtomicU64::new(0));
        let pause_drops = Arc::new(AtomicU64::new(0));
        let handle_open = Arc::new(AtomicBool::new(false));

        let sample_calls_c = Arc::clone(&sample_calls);
        let pause_drops_c = Arc::clone(&pause_drops);
        let handle_open_s = Arc::clone(&handle_open);
        let handle_open_p = Arc::clone(&handle_open);

        let paused = Arc::new(AtomicBool::new(true));
        let ctrl = VramPressureController::new(512 * (1 << 20));
        let (tx, rx) = mpsc::channel();

        let watcher = NvmlVramWatcher::start_with_sampler_shrunk_and_pause(
            move || {
                handle_open_s.store(true, Ordering::Release);
                sample_calls_c.fetch_add(1, Ordering::AcqRel);
                Some(VramSnapshot {
                    total_bytes: total,
                    used_bytes: total - (256 * (1 << 20)),
                    free_bytes: 256 * (1 << 20),
                })
            },
            move || {
                handle_open_p.store(false, Ordering::Release);
                pause_drops_c.fetch_add(1, Ordering::AcqRel);
            },
            ctrl,
            Duration::from_millis(10),
            Arc::new(AtomicU64::new(0)),
            Arc::clone(&paused),
            move |act, _| {
                let _ = tx.send(act);
            },
        );

        assert!(watcher.is_paused());
        thread::sleep(Duration::from_millis(45));
        assert_eq!(sample_calls.load(Ordering::Acquire), 0);
        assert!(!handle_open.load(Ordering::Acquire));

        watcher.set_paused(false);
        assert!(!watcher.is_paused());
        let act = rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(matches!(act, VramAction::Shrink { .. }));
        assert!(sample_calls.load(Ordering::Acquire) >= 1);
        assert!(handle_open.load(Ordering::Acquire));

        let drops_before = pause_drops.load(Ordering::Acquire);
        watcher.set_paused(true);
        assert!(watcher.is_paused());
        assert!(!handle_open.load(Ordering::Acquire));
        assert!(pause_drops.load(Ordering::Acquire) > drops_before);

        let calls_at_pause = sample_calls.load(Ordering::Acquire);
        thread::sleep(Duration::from_millis(50));
        assert_eq!(sample_calls.load(Ordering::Acquire), calls_at_pause);
        assert!(!handle_open.load(Ordering::Acquire));

        watcher.set_paused(false);
        let _ = rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(sample_calls.load(Ordering::Acquire) > calls_at_pause);
        assert!(handle_open.load(Ordering::Acquire));

        drop(watcher);
        assert!(!handle_open.load(Ordering::Acquire));
    }

    #[test]
    fn vram_pressure_controller_regrows_under_allocated_arena_when_want_regrow() {
        let headroom = 1331 * (1 << 20);
        let mut ctrl = VramPressureController::new(headroom);
        let t0 = Instant::now();
        let total = 24 * (1 << 30);
        let free = 2414 * (1 << 20);
        let snap = VramSnapshot {
            total_bytes: total,
            used_bytes: total - free,
            free_bytes: free,
        };

        assert_eq!(ctrl.evaluate(snap, 0, t0), VramAction::Hold);
        assert_eq!(
            ctrl.evaluate_with_want_regrow(snap, 0, true, t0),
            VramAction::Hold
        );
        assert_eq!(
            ctrl.evaluate_with_want_regrow(snap, 0, true, t0 + Duration::from_secs(5)),
            VramAction::Hold
        );
        assert_eq!(
            ctrl.evaluate_with_want_regrow(snap, 0, true, t0 + Duration::from_secs(10)),
            VramAction::Regrow {
                target_add_bytes: 512 * (1 << 20)
            }
        );

        let want = Arc::new(AtomicBool::new(true));
        let want_c = Arc::clone(&want);
        let mut fast_ctrl = VramPressureController::new(headroom);
        fast_ctrl.regrow_hysteresis = Duration::from_millis(20);
        let (tx, rx) = mpsc::channel();
        let watcher = NvmlVramWatcher::start_with_sampler_shrunk_pause_and_want_regrow(
            move || Some(snap),
            || {},
            fast_ctrl,
            Duration::from_millis(10),
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicBool::new(false)),
            move || want_c.load(Ordering::Acquire),
            move |act, _| {
                let _ = tx.send(act);
            },
        );
        let act = rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(
            act,
            VramAction::Regrow {
                target_add_bytes: 512 * (1 << 20)
            }
        );
        want.store(false, Ordering::Release);
        drop(watcher);
    }
}
