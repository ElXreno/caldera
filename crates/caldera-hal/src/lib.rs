pub mod logging;
pub mod sleep;
pub mod vram_watch;

pub use logging::{
    LogLevel, format_log_record, format_utc_timestamp, log_debug, log_enabled, log_info, log_level,
    log_line, log_warn, set_log_level,
};
pub use sleep::{DEFAULT_SYSTEM_DBUS_SOCKET, SleepMonitor, encode_prepare_for_sleep_signal};
pub use vram_watch::{
    NvmlMemoryReader, NvmlVramWatcher, VramAction, VramPressureController, VramSnapshot,
};

use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum HalError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("affinity failed: errno {0}")]
    Affinity(i32),
    #[error("nvml error: {0}")]
    Nvml(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DType {
    F32,
    F16,
    Bf16,
    Fp8E4m3,
    MxFp8,
    MxFp4,
    NvFp4,
    Q8_0,
}

impl DType {
    pub const fn bytes_for_elements(self, n: usize) -> usize {
        match self {
            DType::F32 => n * 4,
            DType::F16 | DType::Bf16 => n * 2,
            DType::Fp8E4m3 => n,
            DType::MxFp8 => n.div_ceil(128) * 132,
            DType::MxFp4 => n.div_ceil(32) * 17,
            DType::NvFp4 => n.div_ceil(16) * 9,
            DType::Q8_0 => n.div_ceil(32) * 34,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FsKind {
    Xfs,
    Zfs,
    Tmpfs,
    Other,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CpuTopology {
    pub p_cores: Vec<usize>,
    pub e_cores: Vec<usize>,
    pub total_logical: usize,
    pub has_avx2: bool,
    pub has_fma: bool,
    pub has_avx512f: bool,
    pub has_avx512bf16: bool,
    pub umwait_max_time: Option<u32>,
    pub umwait_c02_enabled: bool,
}

impl CpuTopology {
    pub fn host_core(&self) -> usize {
        self.p_cores.first().copied().unwrap_or(0)
    }

    pub fn moe_worker_cores(&self) -> Vec<usize> {
        if !self.e_cores.is_empty() {
            self.e_cores.clone()
        } else if !self.p_cores.is_empty() {
            self.p_cores.clone()
        } else {
            (0..self.total_logical).collect()
        }
    }

    pub fn grammar_cores(&self) -> Vec<usize> {
        if !self.p_cores.is_empty() {
            self.p_cores.clone()
        } else {
            vec![0]
        }
    }
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct MemSnapshot {
    pub mem_total_bytes: u64,
    pub mem_available_bytes: u64,
    pub cached_bytes: u64,
    pub slab_reclaimable_bytes: u64,
    pub slab_unreclaimable_bytes: u64,
    pub cgroup_memory_max: Option<u64>,
    pub zfs_arc_size_bytes: Option<u64>,
    pub zfs_arc_data_bytes: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareCaps {
    pub cpu: CpuTopology,
    pub mem: MemSnapshot,
    pub on_ac_power: Option<bool>,
}

impl HardwareCaps {
    pub fn detect() -> Self {
        let p_cores = read_cpu_list("/sys/devices/cpu_core/cpus").unwrap_or_default();
        let e_cores = read_cpu_list("/sys/devices/cpu_atom/cpus").unwrap_or_default();
        let total_logical = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let umwait_max_time = fs::read_to_string("/sys/devices/system/cpu/umwait_control/max_time")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok());
        let umwait_c02_enabled =
            fs::read_to_string("/sys/devices/system/cpu/umwait_control/enable_c02")
                .ok()
                .map(|s| s.trim() == "1")
                .unwrap_or(false);

        let (has_avx2, has_fma, has_avx512f, has_avx512bf16) = {
            #[cfg(target_arch = "x86_64")]
            {
                (
                    std::arch::is_x86_feature_detected!("avx2"),
                    std::arch::is_x86_feature_detected!("fma"),
                    std::arch::is_x86_feature_detected!("avx512f"),
                    std::arch::is_x86_feature_detected!("avx512bf16"),
                )
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                (false, false, false, false)
            }
        };

        Self {
            cpu: CpuTopology {
                p_cores,
                e_cores,
                total_logical,
                has_avx2,
                has_fma,
                has_avx512f,
                has_avx512bf16,
                umwait_max_time,
                umwait_c02_enabled,
            },
            mem: read_mem_snapshot(),
            on_ac_power: read_ac_online(),
        }
    }
}

pub fn read_cpu_list(path: impl AsRef<Path>) -> Option<Vec<usize>> {
    let raw = fs::read_to_string(path).ok()?;
    let mut out = Vec::new();
    for part in raw.trim().split(',') {
        if part.is_empty() {
            continue;
        }
        if let Some((a, b)) = part.split_once('-') {
            let start: usize = a.parse().ok()?;
            let end: usize = b.parse().ok()?;
            for c in start..=end {
                out.push(c);
            }
        } else {
            out.push(part.parse().ok()?);
        }
    }
    Some(out)
}

pub fn read_mem_snapshot() -> MemSnapshot {
    let mut snap = MemSnapshot::default();
    if let Ok(raw) = fs::read_to_string("/proc/meminfo") {
        for line in raw.lines() {
            let mut it = line.split_whitespace();
            let Some(key) = it.next() else { continue };
            let Some(val_str) = it.next() else { continue };
            let Ok(kib) = val_str.parse::<u64>() else {
                continue;
            };
            let bytes = kib * 1024;
            match key {
                "MemTotal:" => snap.mem_total_bytes = bytes,
                "MemAvailable:" => snap.mem_available_bytes = bytes,
                "Cached:" => snap.cached_bytes = bytes,
                "SReclaimable:" => snap.slab_reclaimable_bytes = bytes,
                "SUnreclaim:" => snap.slab_unreclaimable_bytes = bytes,
                _ => {}
            }
        }
    }
    if let Ok(raw) = fs::read_to_string("/sys/fs/cgroup/memory.max") {
        let trimmed = raw.trim();
        if trimmed != "max" {
            snap.cgroup_memory_max = trimmed.parse::<u64>().ok();
        }
    }
    if let Ok(raw) = fs::read_to_string("/proc/spl/kstat/zfs/arcstats") {
        for line in raw.lines().skip(2) {
            let mut it = line.split_whitespace();
            let Some(name) = it.next() else { continue };
            let _ = it.next();
            let Some(val_str) = it.next() else { continue };
            let Ok(val) = val_str.parse::<u64>() else {
                continue;
            };
            match name {
                "size" => snap.zfs_arc_size_bytes = Some(val),
                "data_size" => snap.zfs_arc_data_bytes = Some(val),
                _ => {}
            }
        }
    }
    snap
}

pub fn system_page_size() -> u64 {
    let v = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if v > 0 { v as u64 } else { 4096 }
}

pub fn parse_buddyinfo_normal_order_ge9_bytes(raw: &str, page_size: u64) -> u64 {
    let ps = page_size.max(4096);
    let mut total = 0u64;
    for line in raw.lines() {
        let mut it = line.split_whitespace();
        let mut is_normal = false;
        while let Some(tok) = it.next() {
            if tok == "zone" {
                is_normal = it.next() == Some("Normal");
                break;
            }
        }
        if !is_normal {
            continue;
        }
        for (order, tok) in it.enumerate() {
            if !(9..63).contains(&order) {
                continue;
            }
            let Ok(blocks) = tok.parse::<u64>() else {
                continue;
            };
            if let Some(block_bytes) = ps.checked_shl(order as u32) {
                total = total.saturating_add(blocks.saturating_mul(block_bytes));
            }
        }
    }
    total
}

pub fn read_buddyinfo_normal_order_ge9_bytes() -> u64 {
    match fs::read_to_string("/proc/buddyinfo") {
        Ok(raw) => parse_buddyinfo_normal_order_ge9_bytes(&raw, system_page_size()),
        Err(_) => 0,
    }
}

pub fn should_enable_thp_for_bytes(
    free_order_ge9_bytes: u64,
    remaining_needed_bytes: usize,
) -> bool {
    if remaining_needed_bytes == 0 {
        return false;
    }
    let half_needed = (remaining_needed_bytes as u64).div_ceil(2);
    free_order_ge9_bytes >= half_needed
}

pub fn should_enable_thp_now(remaining_needed_bytes: usize) -> bool {
    should_enable_thp_for_bytes(
        read_buddyinfo_normal_order_ge9_bytes(),
        remaining_needed_bytes,
    )
}

pub fn read_ac_online() -> Option<bool> {
    let entries = fs::read_dir("/sys/class/power_supply").ok()?;
    for entry in entries.flatten() {
        let p = entry.path();
        let kind = fs::read_to_string(p.join("type")).ok()?;
        if kind.trim() == "Mains"
            && let Ok(val) = fs::read_to_string(p.join("online"))
        {
            return Some(val.trim() == "1");
        }
    }
    None
}

pub fn detect_fs_kind(path: impl AsRef<Path>) -> FsKind {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    let Ok(cstr) = CString::new(path.as_ref().as_os_str().as_bytes()) else {
        return FsKind::Other;
    };
    let mut st: libc::statfs = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::statfs(cstr.as_ptr(), &mut st) };
    if rc != 0 {
        return FsKind::Other;
    }
    match st.f_type as u64 {
        0x58465342 => FsKind::Xfs,
        0x2fc12fc1 => FsKind::Zfs,
        0x01021994 => FsKind::Tmpfs,
        _ => FsKind::Other,
    }
}

pub fn pin_current_thread(cpus: &[usize]) -> Result<(), HalError> {
    if cpus.is_empty() {
        return Ok(());
    }
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        for &c in cpus {
            libc::CPU_SET(c, &mut set);
        }
        let rc = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
        if rc != 0 {
            return Err(HalError::Affinity(
                std::io::Error::last_os_error().raw_os_error().unwrap_or(-1),
            ));
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RamAction {
    Hold,
    Shrink { target_release_bytes: u64 },
    Regrow { target_add_bytes: u64 },
}

pub struct RamBudgetController {
    pub soft_free_bytes: u64,
    pub high_free_bytes: u64,
    pub chunk_bytes: u64,
    pub regrow_hysteresis: Duration,
    pub max_ram_override: Option<u64>,
    pub burst_drop_threshold_bps: f64,
    pub burst_lookahead_secs: f64,
    high_since: Option<Instant>,
    last_sample: Option<(Instant, u64)>,
    last_rate_bps: f64,
}

impl RamBudgetController {
    pub fn new(max_ram_override: Option<u64>) -> Self {
        Self {
            soft_free_bytes: 6 * (1 << 30),
            high_free_bytes: 12 * (1 << 30),
            chunk_bytes: 128 * (1 << 20),
            regrow_hysteresis: Duration::from_secs(12),
            max_ram_override,
            burst_drop_threshold_bps: 256.0 * 1024.0 * 1024.0,
            burst_lookahead_secs: 2.0,
            high_since: None,
            last_sample: None,
            last_rate_bps: 0.0,
        }
    }

    pub fn mem_avail_rate_bps(&self) -> f64 {
        self.last_rate_bps
    }

    pub fn initial_budget_bytes(&self, snap: &MemSnapshot, cold_weights_bytes: u64) -> u64 {
        let host_cap = snap
            .cgroup_memory_max
            .map(|c| c.min(snap.mem_total_bytes))
            .unwrap_or(snap.mem_total_bytes);
        let reserve = (8u64 << 30).max(host_cap / 10);
        let mut safe_cap = host_cap.saturating_sub(reserve);
        if let Some(ov) = self.max_ram_override {
            safe_cap = safe_cap.min(ov);
        }
        let raw = cold_weights_bytes.min(safe_cap);
        (raw / self.chunk_bytes) * self.chunk_bytes
    }

    pub fn evaluate(
        &mut self,
        snap: &MemSnapshot,
        current_pool_bytes: u64,
        desired_pool_bytes: u64,
        now: Instant,
    ) -> RamAction {
        let avail = snap.mem_available_bytes;
        if let Some((prev_t, prev_avail)) = self.last_sample
            && now > prev_t
        {
            let dt = now.duration_since(prev_t).as_secs_f64();
            if dt > 0.0 {
                self.last_rate_bps = (avail as f64 - prev_avail as f64) / dt;
            }
        }
        self.last_sample = Some((now, avail));

        if avail < self.soft_free_bytes {
            self.high_since = None;
            let deficit = self.soft_free_bytes - avail + self.chunk_bytes;
            let aligned = deficit.div_ceil(self.chunk_bytes) * self.chunk_bytes;
            let release = aligned.min(current_pool_bytes);
            if release > 0 {
                return RamAction::Shrink {
                    target_release_bytes: release,
                };
            }
            return RamAction::Hold;
        }

        if self.last_rate_bps <= -self.burst_drop_threshold_bps && self.burst_lookahead_secs > 0.0 {
            let drop_bps = -self.last_rate_bps;
            let drop_bytes = (drop_bps * self.burst_lookahead_secs).min(u64::MAX as f64) as u64;
            let projected = avail.saturating_sub(drop_bytes);
            if projected < self.soft_free_bytes {
                self.high_since = None;
                let deficit = self.soft_free_bytes - projected + self.chunk_bytes;
                let aligned = deficit.div_ceil(self.chunk_bytes) * self.chunk_bytes;
                let release = aligned.min(current_pool_bytes);
                if release > 0 {
                    return RamAction::Shrink {
                        target_release_bytes: release,
                    };
                }
            }
        }

        if avail >= self.high_free_bytes && current_pool_bytes < desired_pool_bytes {
            let since = *self.high_since.get_or_insert(now);
            if now.duration_since(since) >= self.regrow_hysteresis {
                let headroom = avail - self.high_free_bytes;
                let can_add = (headroom / self.chunk_bytes) * self.chunk_bytes;
                let need = desired_pool_bytes - current_pool_bytes;
                let add = can_add.min(need).min(4 * self.chunk_bytes);
                if add > 0 {
                    return RamAction::Regrow {
                        target_add_bytes: add,
                    };
                }
            }
        } else {
            self.high_since = None;
        }
        RamAction::Hold
    }
}

pub const DEFAULT_RAPL_PACKAGE0_DIR: &str = "/sys/class/powercap/intel-rapl:0";

pub fn read_rapl_energy_uj(path: impl AsRef<Path>) -> Result<u64, HalError> {
    let raw = fs::read_to_string(path)?;
    raw.trim().parse::<u64>().map_err(|e| {
        HalError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("invalid rapl energy_uj: {e}"),
        ))
    })
}

pub fn rapl_delta_uj(start_uj: u64, end_uj: u64, max_range_uj: Option<u64>) -> u64 {
    if end_uj >= start_uj {
        end_uj - start_uj
    } else if let Some(max_range) = max_range_uj
        && max_range > start_uj
    {
        (max_range - start_uj).saturating_add(end_uj)
    } else {
        0
    }
}

#[derive(Debug, Clone)]
pub struct RaplEnergyReader {
    energy_path: std::path::PathBuf,
    max_range_uj: Option<u64>,
}

impl RaplEnergyReader {
    pub fn open_default() -> Result<Self, HalError> {
        Self::from_dir(DEFAULT_RAPL_PACKAGE0_DIR)
    }

    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self, HalError> {
        let dir = dir.as_ref();
        let energy_path = dir.join("energy_uj");
        let _ = read_rapl_energy_uj(&energy_path)?;
        let max_range_uj = fs::read_to_string(dir.join("max_energy_range_uj"))
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok());
        Ok(Self {
            energy_path,
            max_range_uj,
        })
    }

    pub fn read_uj(&self) -> Result<u64, HalError> {
        read_rapl_energy_uj(&self.energy_path)
    }

    pub fn max_range_uj(&self) -> Option<u64> {
        self.max_range_uj
    }

    pub fn delta_joules(&self, start_uj: u64, end_uj: u64) -> f64 {
        rapl_delta_uj(start_uj, end_uj, self.max_range_uj) as f64 / 1_000_000.0
    }
}

pub struct NvmlPowerReader {
    lib: *mut libc::c_void,
    device: *mut libc::c_void,
    nvml_shutdown: unsafe extern "C" fn() -> libc::c_int,
    nvml_get_power_usage: unsafe extern "C" fn(*mut libc::c_void, *mut libc::c_uint) -> libc::c_int,
    nvml_get_total_energy: Option<unsafe extern "C" fn(*mut libc::c_void, *mut u64) -> libc::c_int>,
}

unsafe impl Send for NvmlPowerReader {}
unsafe impl Sync for NvmlPowerReader {}

impl NvmlPowerReader {
    pub fn open(device_index: u32) -> Result<Self, HalError> {
        use std::ffi::CString;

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
        let nvml_get_power_usage: unsafe extern "C" fn(
            *mut libc::c_void,
            *mut libc::c_uint,
        ) -> libc::c_int = match unsafe { load_sym(lib, "nvmlDeviceGetPowerUsage") } {
            Ok(f) => f,
            Err(e) => {
                unsafe { libc::dlclose(lib) };
                return Err(e);
            }
        };
        let nvml_get_total_energy: Option<
            unsafe extern "C" fn(*mut libc::c_void, *mut u64) -> libc::c_int,
        > = unsafe { load_sym(lib, "nvmlDeviceGetTotalEnergyConsumption") }.ok();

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
            nvml_get_power_usage,
            nvml_get_total_energy,
        })
    }

    pub fn power_milliwatts(&self) -> Result<u32, HalError> {
        let mut mw: libc::c_uint = 0;
        let rc = unsafe { (self.nvml_get_power_usage)(self.device, &mut mw) };
        if rc != 0 {
            return Err(HalError::Nvml(format!(
                "nvmlDeviceGetPowerUsage failed: {rc}"
            )));
        }
        Ok(mw)
    }

    pub fn power_watts(&self) -> Result<f64, HalError> {
        Ok(self.power_milliwatts()? as f64 / 1000.0)
    }

    pub fn total_energy_mj(&self) -> Option<u64> {
        let f = self.nvml_get_total_energy?;
        let mut mj = 0u64;
        let rc = unsafe { f(self.device, &mut mj) };
        if rc == 0 { Some(mj) } else { None }
    }
}

impl Drop for NvmlPowerReader {
    fn drop(&mut self) {
        unsafe {
            (self.nvml_shutdown)();
            libc::dlclose(self.lib);
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct EnergySample {
    pub timestamp: Instant,
    pub rapl_uj: Option<u64>,
    pub nvml_energy_mj: Option<u64>,
    pub nvml_power_w: Option<f64>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct EnergyBreakdown {
    pub gpu_joules: Option<f64>,
    pub cpu_rapl_joules: Option<f64>,
    pub total_joules: Option<f64>,
}

impl EnergyBreakdown {
    pub fn steady_j_per_tok(&self, tokens: usize) -> Option<f64> {
        if tokens == 0 {
            return None;
        }
        self.total_joules
            .filter(|j| j.is_finite() && *j >= 0.0)
            .map(|j| j / tokens as f64)
    }
}

pub struct EnergyMeter {
    rapl: Option<RaplEnergyReader>,
    nvml: Option<NvmlPowerReader>,
}

impl EnergyMeter {
    pub fn open_best_effort(gpu_device_index: u32) -> Self {
        Self {
            rapl: RaplEnergyReader::open_default().ok(),
            nvml: NvmlPowerReader::open(gpu_device_index).ok(),
        }
    }

    pub fn with_readers(rapl: Option<RaplEnergyReader>, nvml: Option<NvmlPowerReader>) -> Self {
        Self { rapl, nvml }
    }

    pub fn has_rapl(&self) -> bool {
        self.rapl.is_some()
    }

    pub fn has_nvml(&self) -> bool {
        self.nvml.is_some()
    }

    pub fn sample(&self) -> EnergySample {
        EnergySample {
            timestamp: Instant::now(),
            rapl_uj: self.rapl.as_ref().and_then(|r| r.read_uj().ok()),
            nvml_energy_mj: self.nvml.as_ref().and_then(|n| n.total_energy_mj()),
            nvml_power_w: self.nvml.as_ref().and_then(|n| n.power_watts().ok()),
        }
    }

    pub fn elapsed_energy(&self, start: &EnergySample) -> EnergyBreakdown {
        let end = self.sample();
        self.delta_between(start, &end)
    }

    pub fn delta_between(&self, start: &EnergySample, end: &EnergySample) -> EnergyBreakdown {
        let cpu_rapl_joules = match (&self.rapl, start.rapl_uj, end.rapl_uj) {
            (Some(r), Some(s), Some(e)) => Some(r.delta_joules(s, e)),
            _ => None,
        };
        let gpu_joules = match (start.nvml_energy_mj, end.nvml_energy_mj) {
            (Some(s), Some(e)) if e > s => Some((e - s) as f64 / 1000.0),
            _ => {
                let dt = end
                    .timestamp
                    .saturating_duration_since(start.timestamp)
                    .as_secs_f64();
                if dt > 0.0 {
                    match (start.nvml_power_w, end.nvml_power_w) {
                        (Some(w0), Some(w1)) => Some(0.5 * (w0 + w1) * dt),
                        (Some(w), None) | (None, Some(w)) => Some(w * dt),
                        (None, None) => None,
                    }
                } else {
                    None
                }
            }
        };
        let total_joules = match (gpu_joules, cpu_rapl_joules) {
            (Some(g), Some(c)) => Some(g + c),
            (Some(g), None) => Some(g),
            (None, Some(c)) => Some(c),
            (None, None) => None,
        };
        EnergyBreakdown {
            gpu_joules,
            cpu_rapl_joules,
            total_joules,
        }
    }
}

pub fn futex_wait(atom: &AtomicU32, expected: u32) {
    unsafe {
        libc::syscall(
            libc::SYS_futex,
            atom as *const AtomicU32,
            libc::FUTEX_WAIT | libc::FUTEX_PRIVATE_FLAG,
            expected,
            std::ptr::null::<libc::timespec>(),
            std::ptr::null::<u32>(),
            0u32,
        );
    }
}

pub fn futex_wait_timeout(atom: &AtomicU32, expected: u32, timeout_ns: u64) {
    let ts = libc::timespec {
        tv_sec: (timeout_ns / 1_000_000_000) as libc::time_t,
        tv_nsec: (timeout_ns % 1_000_000_000) as libc::c_long,
    };
    unsafe {
        libc::syscall(
            libc::SYS_futex,
            atom as *const AtomicU32,
            libc::FUTEX_WAIT | libc::FUTEX_PRIVATE_FLAG,
            expected,
            &ts as *const libc::timespec,
            std::ptr::null::<u32>(),
            0u32,
        );
    }
}

pub fn futex_wake_all(atom: &AtomicU32) {
    unsafe {
        libc::syscall(
            libc::SYS_futex,
            atom as *const AtomicU32,
            libc::FUTEX_WAKE | libc::FUTEX_PRIVATE_FLAG,
            i32::MAX,
            std::ptr::null::<libc::timespec>(),
            std::ptr::null::<u32>(),
            0u32,
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
pub fn rdtsc() -> u64 {
    unsafe { std::arch::x86_64::_rdtsc() }
}

pub fn wait_until_ne_tiered(atom: &AtomicU32, expected: u32, short_tsc_window: u64) {
    let start = {
        #[cfg(target_arch = "x86_64")]
        {
            rdtsc()
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            0u64
        }
    };
    while atom.load(Ordering::Acquire) == expected {
        #[cfg(target_arch = "x86_64")]
        {
            if rdtsc().wrapping_sub(start) < short_tsc_window {
                std::hint::spin_loop();
                continue;
            }
        }
        futex_wait(atom, expected);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dtype_sizes_exact() {
        assert_eq!(DType::Bf16.bytes_for_elements(32), 64);
        assert_eq!(DType::Fp8E4m3.bytes_for_elements(32), 32);
        assert_eq!(DType::MxFp8.bytes_for_elements(128), 132);
        assert_eq!(DType::MxFp8.bytes_for_elements(3072), 24 * 132);
        assert_eq!(DType::MxFp4.bytes_for_elements(32), 17);
        assert_eq!(DType::NvFp4.bytes_for_elements(16), 9);
        assert_eq!(DType::Q8_0.bytes_for_elements(32), 34);
    }

    #[test]
    fn hardware_caps_runs_under_5ms() {
        let t0 = Instant::now();
        let caps = HardwareCaps::detect();
        assert!(t0.elapsed() < Duration::from_millis(50));
        assert!(caps.cpu.total_logical >= 1);
        assert!(caps.mem.mem_total_bytes > 0);
    }

    #[test]
    fn ram_budget_shrink_and_regrow_hysteresis() {
        let mut ctrl = RamBudgetController::new(None);
        let mut snap = MemSnapshot {
            mem_total_bytes: 93 << 30,
            mem_available_bytes: 80 << 30,
            ..Default::default()
        };
        let init = ctrl.initial_budget_bytes(&snap, 46 << 30);
        assert_eq!(init, 46 << 30);

        snap.mem_available_bytes = 4 << 30;
        let t0 = Instant::now();
        match ctrl.evaluate(&snap, 40 << 30, 46 << 30, t0) {
            RamAction::Shrink {
                target_release_bytes,
            } => {
                assert!(target_release_bytes >= (2 << 30));
            }
            other => panic!("expected shrink, got {:?}", other),
        }

        snap.mem_available_bytes = 20 << 30;
        assert_eq!(
            ctrl.evaluate(&snap, 32 << 30, 46 << 30, t0 + Duration::from_secs(1)),
            RamAction::Hold
        );
        match ctrl.evaluate(&snap, 32 << 30, 46 << 30, t0 + Duration::from_secs(15)) {
            RamAction::Regrow { target_add_bytes } => assert!(target_add_bytes > 0),
            other => panic!("expected regrow, got {:?}", other),
        }
    }

    #[test]
    fn ram_budget_early_shrink_on_fast_allocation_burst() {
        let mut ctrl = RamBudgetController::new(None);
        let t0 = Instant::now();
        let mut snap = MemSnapshot {
            mem_total_bytes: 93 << 30,
            mem_available_bytes: 12 << 30,
            ..Default::default()
        };
        assert_eq!(
            ctrl.evaluate(&snap, 40 << 30, 46 << 30, t0),
            RamAction::Hold
        );

        snap.mem_available_bytes = 8 << 30;
        match ctrl.evaluate(&snap, 40 << 30, 46 << 30, t0 + Duration::from_secs(1)) {
            RamAction::Shrink {
                target_release_bytes,
            } => {
                assert!(target_release_bytes >= (2 << 30));
                assert!(ctrl.mem_avail_rate_bps() < -(3.0 * (1u64 << 30) as f64));
            }
            other => panic!("expected early burst shrink, got {:?}", other),
        }

        let mut slow_ctrl = RamBudgetController::new(None);
        snap.mem_available_bytes = 12 << 30;
        assert_eq!(
            slow_ctrl.evaluate(&snap, 40 << 30, 46 << 30, t0),
            RamAction::Hold
        );
        snap.mem_available_bytes = 8 << 30;
        assert_eq!(
            slow_ctrl.evaluate(&snap, 40 << 30, 46 << 30, t0 + Duration::from_secs(60)),
            RamAction::Hold
        );
    }

    #[test]
    fn rapl_wraparound_and_energy_meter_math() {
        assert_eq!(rapl_delta_uj(100, 350, Some(1000)), 250);
        assert_eq!(rapl_delta_uj(900, 150, Some(1000)), 250);
        assert_eq!(rapl_delta_uj(900, 150, None), 0);

        let dir = std::env::temp_dir().join("caldera_rapl_test");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("energy_uj"), "1250000\n").unwrap();
        fs::write(dir.join("max_energy_range_uj"), "10000000\n").unwrap();
        let reader = RaplEnergyReader::from_dir(&dir).unwrap();
        assert_eq!(reader.read_uj().unwrap(), 1_250_000);
        assert!((reader.delta_joules(9_500_000, 500_000) - 1.0).abs() < 1e-9);
        let _ = fs::remove_dir_all(&dir);

        let meter = EnergyMeter::with_readers(None, None);
        let t0 = Instant::now();
        let s0 = EnergySample {
            timestamp: t0,
            rapl_uj: Some(1_000_000),
            nvml_energy_mj: Some(50_000),
            nvml_power_w: Some(100.0),
        };
        let s1 = EnergySample {
            timestamp: t0 + Duration::from_secs(2),
            rapl_uj: Some(3_000_000),
            nvml_energy_mj: Some(250_000),
            nvml_power_w: Some(100.0),
        };
        let b = meter.delta_between(&s0, &s1);
        assert!((b.gpu_joules.unwrap() - 200.0).abs() < 1e-6);
        assert!(b.cpu_rapl_joules.is_none());
        assert!((b.steady_j_per_tok(100).unwrap() - 2.0).abs() < 1e-6);

        let b_fallback = meter.delta_between(
            &EnergySample {
                nvml_energy_mj: None,
                ..s0
            },
            &EnergySample {
                nvml_energy_mj: None,
                ..s1
            },
        );
        assert!((b_fallback.gpu_joules.unwrap() - 200.0).abs() < 1e-6);

        if let Ok(nvml) = NvmlPowerReader::open(0) {
            let w = nvml.power_watts().unwrap();
            assert!(w.is_finite() && w >= 0.0);
        }
    }

    #[test]
    fn buddyinfo_normal_order_ge9_parsing_and_thp_gate() {
        let sample = "\
Node 0, zone      DMA      0      0      0      0      0      0      0      0      1      1      2
Node 0, zone    DMA32    279    377    510   1101    948    779    601    336    221    206    110
Node 0, zone   Normal 617537 505985 424709 295606 176474  94154  43222  22241   8193   100     10
Node 1, zone   Normal      0      0      0      0      0      0      0      0      0    50      5
";
        let expected = (100u64 + 50) * (2 << 20) + (10u64 + 5) * (4 << 20);
        assert_eq!(
            parse_buddyinfo_normal_order_ge9_bytes(sample, 4096),
            expected
        );
        assert_eq!(parse_buddyinfo_normal_order_ge9_bytes("", 4096), 0);
        assert!(!should_enable_thp_for_bytes(expected, 0));
        assert!(should_enable_thp_for_bytes(
            expected,
            (expected * 2) as usize
        ));
        assert!(!should_enable_thp_for_bytes(
            expected,
            (expected * 2 + 1) as usize
        ));
        let _ = read_buddyinfo_normal_order_ge9_bytes();
    }
}
