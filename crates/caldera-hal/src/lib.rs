pub mod allocator;
pub mod broker;
pub mod logging;
pub mod nvml_telemetry;
pub mod sleep;
pub mod vram_watch;

pub use allocator::{
    HOST_ALLOCATOR_CONF, HostAllocator, HostAllocatorOptions, HostAllocatorStats,
    host_allocator_options, host_allocator_stats, purge_host_allocator, read_process_rss_bytes,
};
pub use broker::{
    BrokerClientId, EvictionTier, HostEvictionCallback, HostMemoryBroker, HostMemoryBrokerConfig,
    HostMemoryBrokerSnapshot, HostMemoryEvent,
};
pub use logging::{
    LogLevel, format_log_record, format_utc_timestamp, log_debug, log_enabled, log_info, log_level,
    log_line, log_warn, set_log_level,
};
pub use nvml_telemetry::{
    NvmlTelemetryReader, NvmlTelemetrySnapshot, decode_nvml_throttle_reasons,
};
pub use sleep::{DEFAULT_SYSTEM_DBUS_SOCKET, SleepMonitor, encode_prepare_for_sleep_signal};
pub use vram_watch::{
    NvmlMemoryReader, NvmlVramWatcher, VramAction, VramPressureController, VramSnapshot,
};

use serde::{Deserialize, Serialize};
use std::ffi::CString;
use std::fs;
use std::os::unix::ffi::OsStrExt;
use std::path::{Component, Path, PathBuf};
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
    #[serde(default)]
    pub has_avx512bw: bool,
    #[serde(default)]
    pub has_avx512vl: bool,
    #[serde(default)]
    pub has_avx512vnni: bool,
    pub has_avx512bf16: bool,
    #[serde(default)]
    pub has_mwaitx: bool,
    pub umwait_max_time: Option<u32>,
    pub umwait_c02_enabled: bool,
}

pub fn select_worker_cores_from_allowed(allowed: &[usize]) -> Vec<usize> {
    if allowed.len() > 4 {
        let spare = (allowed.len() / 8).max(2);
        let keep = allowed.len().saturating_sub(spare).max(1);
        allowed[allowed.len() - keep..].to_vec()
    } else {
        allowed.to_vec()
    }
}

impl CpuTopology {
    pub fn host_core(&self) -> usize {
        self.p_cores
            .first()
            .or_else(|| self.e_cores.first())
            .copied()
            .unwrap_or_else(|| allowed_cpu_set().first().copied().unwrap_or(0))
    }

    pub fn moe_worker_cores(&self) -> Vec<usize> {
        let allowed = allowed_cpu_set();
        let pool = if !allowed.is_empty() {
            allowed
        } else {
            let mut all = Vec::with_capacity(self.p_cores.len() + self.e_cores.len());
            all.extend_from_slice(&self.p_cores);
            all.extend_from_slice(&self.e_cores);
            all.sort_unstable();
            all.dedup();
            if !all.is_empty() {
                all
            } else {
                (0..self.total_logical.max(1)).collect()
            }
        };
        select_worker_cores_from_allowed(&pool)
    }

    pub fn grammar_cores(&self) -> Vec<usize> {
        if !self.p_cores.is_empty() {
            self.p_cores.clone()
        } else if !self.e_cores.is_empty() {
            self.e_cores.clone()
        } else {
            let allowed = allowed_cpu_set();
            if let Some(&first) = allowed.first() {
                vec![first]
            } else {
                vec![0]
            }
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
    pub swap_total_bytes: u64,
    pub swap_free_bytes: u64,
    pub cgroup_memory_max: Option<u64>,
    pub cgroup_memory_current: Option<u64>,
    pub cgroup_inactive_file_bytes: Option<u64>,
    pub psi_some_avg10: Option<f64>,
    #[serde(default)]
    pub psi_some_total_us: Option<u64>,
    pub zfs_arc_size_bytes: Option<u64>,
    pub zfs_arc_data_bytes: Option<u64>,
}

const ZFS_ARC_METADATA_BASELINE_BYTES: u64 = 2 << 30;

impl MemSnapshot {
    pub fn effective_cgroup_used_bytes(&self) -> Option<u64> {
        let cg_cur = self.cgroup_memory_current?;
        let inactive_file = self.cgroup_inactive_file_bytes.unwrap_or(0);
        Some(cg_cur.saturating_sub(inactive_file))
    }

    pub fn zfs_arc_reclaimable_metadata_bytes(&self) -> u64 {
        let (Some(size), Some(data)) = (self.zfs_arc_size_bytes, self.zfs_arc_data_bytes) else {
            return 0;
        };
        let excess = size
            .saturating_sub(data)
            .saturating_sub(ZFS_ARC_METADATA_BASELINE_BYTES);
        if self.mem_total_bytes > 0 {
            excess.min(
                self.mem_total_bytes
                    .saturating_sub(self.mem_available_bytes),
            )
        } else {
            excess
        }
    }

    pub fn effective_available_bytes(&self) -> u64 {
        let host_avail = self
            .mem_available_bytes
            .saturating_add(self.zfs_arc_reclaimable_metadata_bytes());
        match self.cgroup_memory_max {
            Some(cg_max) => match self.effective_cgroup_used_bytes() {
                Some(cg_used) => host_avail.min(cg_max.saturating_sub(cg_used)),
                None => host_avail.min(cg_max),
            },
            None => host_avail,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct PsiMemoryStats {
    pub some_avg10: f64,
    pub some_avg60: f64,
    pub some_avg300: f64,
    pub some_total_us: u64,
    pub full_avg10: f64,
    pub full_avg60: f64,
    pub full_avg300: f64,
    pub full_total_us: u64,
}

pub const DEFAULT_PSI_MEMORY_PATH: &str = "/proc/pressure/memory";
pub const DEFAULT_PSI_TRIGGER_SPEC: &str = "some 30000 1000000";

pub fn parse_psi_memory(raw: &str) -> Option<PsiMemoryStats> {
    let mut stats = PsiMemoryStats::default();
    let mut saw_some = false;
    for line in raw.lines() {
        let mut it = line.split_whitespace();
        let Some(kind) = it.next() else {
            continue;
        };
        let is_some = match kind {
            "some" => {
                saw_some = true;
                true
            }
            "full" => false,
            _ => continue,
        };
        for tok in it {
            let Some((k, v)) = tok.split_once('=') else {
                continue;
            };
            match k {
                "avg10" => {
                    if let Ok(f) = v.parse::<f64>()
                        && f.is_finite()
                        && f >= 0.0
                    {
                        if is_some {
                            stats.some_avg10 = f;
                        } else {
                            stats.full_avg10 = f;
                        }
                    }
                }
                "avg60" => {
                    if let Ok(f) = v.parse::<f64>()
                        && f.is_finite()
                        && f >= 0.0
                    {
                        if is_some {
                            stats.some_avg60 = f;
                        } else {
                            stats.full_avg60 = f;
                        }
                    }
                }
                "avg300" => {
                    if let Ok(f) = v.parse::<f64>()
                        && f.is_finite()
                        && f >= 0.0
                    {
                        if is_some {
                            stats.some_avg300 = f;
                        } else {
                            stats.full_avg300 = f;
                        }
                    }
                }
                "total" => {
                    if let Ok(u) = v.parse::<u64>() {
                        if is_some {
                            stats.some_total_us = u;
                        } else {
                            stats.full_total_us = u;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    if saw_some { Some(stats) } else { None }
}

pub fn parse_psi_some_avg10(raw: &str) -> Option<f64> {
    parse_psi_memory(raw).map(|s| s.some_avg10)
}

pub fn read_psi_memory() -> Option<PsiMemoryStats> {
    let raw = fs::read_to_string(DEFAULT_PSI_MEMORY_PATH).ok()?;
    parse_psi_memory(&raw)
}

pub fn read_psi_memory_some_avg10() -> Option<f64> {
    read_psi_memory().map(|s| s.some_avg10)
}

pub struct PsiMemoryMonitor {
    trigger_fd: Option<libc::c_int>,
    wake_read_fd: libc::c_int,
    wake_write_fd: libc::c_int,
    pressure_path: PathBuf,
    fallback_avg10_threshold: f64,
}

impl PsiMemoryMonitor {
    pub fn open() -> Self {
        Self::open_with_path(DEFAULT_PSI_MEMORY_PATH, DEFAULT_PSI_TRIGGER_SPEC, 3.0)
    }

    pub fn open_with_path(
        path: impl AsRef<Path>,
        trigger_spec: &str,
        fallback_avg10_threshold: f64,
    ) -> Self {
        let pressure_path = path.as_ref().to_path_buf();
        let trigger_fd = Self::try_register_trigger(&pressure_path, trigger_spec);
        let mut pipe_fds = [-1 as libc::c_int; 2];
        let rc = unsafe { libc::pipe2(pipe_fds.as_mut_ptr(), libc::O_CLOEXEC | libc::O_NONBLOCK) };
        let (wake_read_fd, wake_write_fd) = if rc == 0 {
            (pipe_fds[0], pipe_fds[1])
        } else {
            (-1, -1)
        };
        Self {
            trigger_fd,
            wake_read_fd,
            wake_write_fd,
            pressure_path,
            fallback_avg10_threshold,
        }
    }

    fn try_register_trigger(path: &Path, trigger_spec: &str) -> Option<libc::c_int> {
        if trigger_spec.is_empty() {
            return None;
        }
        let cstr = CString::new(path.as_os_str().as_bytes()).ok()?;
        let fd = unsafe {
            libc::open(
                cstr.as_ptr(),
                libc::O_RDWR | libc::O_NONBLOCK | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            return None;
        }
        let spec_bytes = trigger_spec.as_bytes();
        let written = unsafe {
            libc::write(
                fd,
                spec_bytes.as_ptr() as *const libc::c_void,
                spec_bytes.len(),
            )
        };
        if written != spec_bytes.len() as isize {
            unsafe {
                libc::close(fd);
            }
            return None;
        }
        Some(fd)
    }

    pub fn has_kernel_trigger(&self) -> bool {
        self.trigger_fd.is_some()
    }

    pub fn read_stats(&self) -> Option<PsiMemoryStats> {
        let raw = fs::read_to_string(&self.pressure_path).ok()?;
        parse_psi_memory(&raw)
    }

    pub fn read_some_avg10(&self) -> Option<f64> {
        self.read_stats().map(|s| s.some_avg10)
    }

    pub fn wake(&self) {
        if self.wake_write_fd >= 0 {
            let b = [1u8; 1];
            unsafe {
                let _ = libc::write(self.wake_write_fd, b.as_ptr() as *const libc::c_void, 1);
            }
        }
    }

    fn drain_wake_pipe(&self) {
        if self.wake_read_fd >= 0 {
            let mut buf = [0u8; 64];
            loop {
                let n = unsafe {
                    libc::read(
                        self.wake_read_fd,
                        buf.as_mut_ptr() as *mut libc::c_void,
                        buf.len(),
                    )
                };
                if n <= 0 {
                    break;
                }
            }
        }
    }

    pub fn poll_triggered(&self, timeout: Duration) -> bool {
        let timeout_ms = timeout.as_millis().min(i32::MAX as u128) as libc::c_int;
        if let Some(tfd) = self.trigger_fd {
            let mut fds = [
                libc::pollfd {
                    fd: tfd,
                    events: libc::POLLPRI,
                    revents: 0,
                },
                libc::pollfd {
                    fd: self.wake_read_fd,
                    events: libc::POLLIN,
                    revents: 0,
                },
            ];
            let nfds: libc::nfds_t = if self.wake_read_fd >= 0 { 2 } else { 1 };
            let rc = unsafe { libc::poll(fds.as_mut_ptr(), nfds, timeout_ms) };
            if nfds == 2 && (fds[1].revents & libc::POLLIN) != 0 {
                self.drain_wake_pipe();
            }
            if rc > 0 {
                if (fds[0].revents & libc::POLLPRI) != 0 {
                    return true;
                }
                if (fds[0].revents & (libc::POLLERR | libc::POLLNVAL)) != 0 {
                    return self
                        .read_some_avg10()
                        .is_some_and(|v| v >= self.fallback_avg10_threshold);
                }
            }
            return false;
        }

        if timeout_ms > 0 && self.wake_read_fd >= 0 {
            let mut pfd = libc::pollfd {
                fd: self.wake_read_fd,
                events: libc::POLLIN,
                revents: 0,
            };
            let rc = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
            if rc > 0 && (pfd.revents & libc::POLLIN) != 0 {
                self.drain_wake_pipe();
            }
        }
        self.read_some_avg10()
            .is_some_and(|v| v >= self.fallback_avg10_threshold)
    }
}

impl Drop for PsiMemoryMonitor {
    fn drop(&mut self) {
        unsafe {
            if let Some(fd) = self.trigger_fd.take()
                && fd >= 0
            {
                libc::close(fd);
            }
            if self.wake_write_fd >= 0 {
                libc::close(self.wake_write_fd);
            }
            if self.wake_read_fd >= 0 {
                libc::close(self.wake_read_fd);
            }
        }
    }
}

pub fn allowed_cpu_set() -> Vec<usize> {
    let mut out = Vec::new();
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        let rc = libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set);
        if rc == 0 {
            for c in 0..(libc::CPU_SETSIZE as usize) {
                if libc::CPU_ISSET(c, &set) {
                    out.push(c);
                }
            }
        }
    }
    out
}

pub fn intersect_cpu_list(cores: &[usize], allowed: &[usize]) -> Vec<usize> {
    if allowed.is_empty() {
        return cores.to_vec();
    }
    cores
        .iter()
        .copied()
        .filter(|c| allowed.contains(c))
        .collect()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareCaps {
    pub cpu: CpuTopology,
    pub mem: MemSnapshot,
    pub on_ac_power: Option<bool>,
}

impl HardwareCaps {
    pub fn detect() -> Self {
        let allowed = allowed_cpu_set();
        let raw_p = read_cpu_list("/sys/devices/cpu_core/cpus").unwrap_or_default();
        let raw_e = read_cpu_list("/sys/devices/cpu_atom/cpus").unwrap_or_default();
        let p_cores = intersect_cpu_list(&raw_p, &allowed);
        let e_cores = intersect_cpu_list(&raw_e, &allowed);
        let total_logical = if !allowed.is_empty() {
            allowed.len()
        } else {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
        };
        let umwait_max_time = fs::read_to_string("/sys/devices/system/cpu/umwait_control/max_time")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok());
        let umwait_c02_enabled =
            fs::read_to_string("/sys/devices/system/cpu/umwait_control/enable_c02")
                .ok()
                .map(|s| s.trim() == "1")
                .unwrap_or(false);

        let (
            has_avx2,
            has_fma,
            has_avx512f,
            has_avx512bw,
            has_avx512vl,
            has_avx512vnni,
            has_avx512bf16,
            has_mwaitx,
        ) = {
            #[cfg(target_arch = "x86_64")]
            {
                let max_ext = std::arch::x86_64::__cpuid(0x8000_0000).eax;
                let mwaitx = if max_ext >= 0x8000_0001 {
                    (std::arch::x86_64::__cpuid(0x8000_0001).ecx & (1 << 29)) != 0
                } else {
                    false
                };
                (
                    std::arch::is_x86_feature_detected!("avx2"),
                    std::arch::is_x86_feature_detected!("fma"),
                    std::arch::is_x86_feature_detected!("avx512f"),
                    std::arch::is_x86_feature_detected!("avx512bw"),
                    std::arch::is_x86_feature_detected!("avx512vl"),
                    std::arch::is_x86_feature_detected!("avx512vnni"),
                    std::arch::is_x86_feature_detected!("avx512bf16"),
                    mwaitx,
                )
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                (false, false, false, false, false, false, false, false)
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
                has_avx512bw,
                has_avx512vl,
                has_avx512vnni,
                has_avx512bf16,
                has_mwaitx,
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

pub fn parse_cgroup_v2_rel_path(proc_self_cgroup: &str) -> Option<PathBuf> {
    for line in proc_self_cgroup.lines() {
        if let Some(rel) = line.trim().strip_prefix("0::") {
            let trimmed = rel.trim().trim_start_matches('/');
            let mut clean = PathBuf::new();
            for comp in Path::new(trimmed).components() {
                match comp {
                    Component::Normal(seg) => clean.push(seg),
                    Component::CurDir => {}
                    _ => return None,
                }
            }
            return Some(clean);
        }
    }
    None
}

pub fn parse_cgroup_v2_inactive_file(memory_stat: &str) -> Option<u64> {
    for line in memory_stat.lines() {
        let mut it = line.split_whitespace();
        if it.next() == Some("inactive_file") {
            return it.next().and_then(|v| v.parse::<u64>().ok());
        }
    }
    None
}

pub fn read_cgroup_v2_memory_stats_from(
    cgroup_root: &Path,
    proc_self_cgroup: &str,
) -> (Option<u64>, Option<u64>, Option<u64>) {
    let rel = parse_cgroup_v2_rel_path(proc_self_cgroup).unwrap_or_default();
    let mut dirs = Vec::new();
    let mut cur_dir = cgroup_root.to_path_buf();
    dirs.push(cur_dir.clone());
    for comp in rel.components() {
        if let Component::Normal(seg) = comp {
            cur_dir.push(seg);
            dirs.push(cur_dir.clone());
        }
    }

    let mut min_max: Option<u64> = None;
    let mut min_max_current: Option<u64> = None;
    let mut min_max_inactive_file: Option<u64> = None;
    let mut deepest_current: Option<u64> = None;
    let mut deepest_inactive_file: Option<u64> = None;

    for dir in &dirs {
        let cur_here = fs::read_to_string(dir.join("memory.current"))
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok());
        let inactive_here = fs::read_to_string(dir.join("memory.stat"))
            .ok()
            .and_then(|s| parse_cgroup_v2_inactive_file(&s));
        if cur_here.is_some() {
            deepest_current = cur_here;
            deepest_inactive_file = inactive_here;
        }
        if let Ok(raw_max) = fs::read_to_string(dir.join("memory.max")) {
            let trimmed = raw_max.trim();
            if trimmed != "max"
                && let Ok(val) = trimmed.parse::<u64>()
                && min_max.is_none_or(|prev| val <= prev)
            {
                min_max = Some(val);
                if cur_here.is_some() {
                    min_max_current = cur_here;
                    min_max_inactive_file = inactive_here;
                }
            }
        }
    }

    let (effective_current, effective_inactive_file) =
        if min_max.is_some() && min_max_current.is_some() {
            (min_max_current, min_max_inactive_file)
        } else {
            (deepest_current, deepest_inactive_file)
        };
    (min_max, effective_current, effective_inactive_file)
}

pub fn read_cgroup_v2_memory_stats() -> (Option<u64>, Option<u64>, Option<u64>) {
    let raw = fs::read_to_string("/proc/self/cgroup").unwrap_or_default();
    read_cgroup_v2_memory_stats_from(Path::new("/sys/fs/cgroup"), &raw)
}

pub fn read_cgroup_v2_memory_from(
    cgroup_root: &Path,
    proc_self_cgroup: &str,
) -> (Option<u64>, Option<u64>) {
    let (max, cur, _) = read_cgroup_v2_memory_stats_from(cgroup_root, proc_self_cgroup);
    (max, cur)
}

pub fn read_cgroup_v2_memory() -> (Option<u64>, Option<u64>) {
    let (max, cur, _) = read_cgroup_v2_memory_stats();
    (max, cur)
}

pub fn advise_file_dontneed(file: &std::fs::File) {
    use std::os::fd::AsRawFd;
    unsafe {
        let _ = libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
    }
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
            let bytes = kib.saturating_mul(1024);
            match key {
                "MemTotal:" => snap.mem_total_bytes = bytes,
                "MemAvailable:" => snap.mem_available_bytes = bytes,
                "Cached:" => snap.cached_bytes = bytes,
                "SReclaimable:" => snap.slab_reclaimable_bytes = bytes,
                "SUnreclaim:" => snap.slab_unreclaimable_bytes = bytes,
                "SwapTotal:" => snap.swap_total_bytes = bytes,
                "SwapFree:" => snap.swap_free_bytes = bytes,
                _ => {}
            }
        }
    }
    let (cg_max, cg_cur, cg_inactive_file) = read_cgroup_v2_memory_stats();
    snap.cgroup_memory_max = cg_max;
    snap.cgroup_memory_current = cg_cur;
    snap.cgroup_inactive_file_bytes = cg_inactive_file;
    if let Some(psi) = read_psi_memory() {
        snap.psi_some_avg10 = Some(psi.some_avg10);
        snap.psi_some_total_us = Some(psi.some_total_us);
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

pub fn read_ac_online_from_dir(dir: &Path) -> Option<bool> {
    let entries = fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let p = entry.path();
        let Ok(kind) = fs::read_to_string(p.join("type")) else {
            continue;
        };
        if kind.trim() == "Mains"
            && let Ok(val) = fs::read_to_string(p.join("online"))
        {
            return Some(val.trim() == "1");
        }
    }
    None
}

pub fn read_ac_online() -> Option<bool> {
    read_ac_online_from_dir(Path::new("/sys/class/power_supply"))
}

pub fn detect_fs_kind(path: impl AsRef<Path>) -> FsKind {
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
    for &c in cpus {
        if c >= libc::CPU_SETSIZE as usize {
            return Err(HalError::Affinity(libc::EINVAL));
        }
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

pub struct ThreadAffinityGuard {
    saved: Option<libc::cpu_set_t>,
    owner_thread: std::thread::ThreadId,
}

impl ThreadAffinityGuard {
    pub fn pin(cpus: &[usize]) -> Self {
        let owner_thread = std::thread::current().id();
        if cpus.is_empty() {
            return Self {
                saved: None,
                owner_thread,
            };
        }
        let mut orig: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        let got = unsafe {
            libc::CPU_ZERO(&mut orig);
            libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut orig)
        };
        if got != 0 {
            return Self {
                saved: None,
                owner_thread,
            };
        }
        if pin_current_thread(cpus).is_ok() {
            Self {
                saved: Some(orig),
                owner_thread,
            }
        } else {
            Self {
                saved: None,
                owner_thread,
            }
        }
    }
}

impl Drop for ThreadAffinityGuard {
    fn drop(&mut self) {
        if std::thread::current().id() != self.owner_thread {
            return;
        }
        if let Some(ref orig) = self.saved {
            unsafe {
                let _ = libc::sched_setaffinity(
                    0,
                    std::mem::size_of::<libc::cpu_set_t>(),
                    orig as *const libc::cpu_set_t,
                );
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RamAction {
    Hold,
    Shrink { target_release_bytes: u64 },
    Regrow { target_add_bytes: u64 },
}

const DEFAULT_REGROW_FREE_BYTES: u64 = 11 * (1 << 30);

pub struct RamBudgetController {
    pub soft_free_bytes: u64,
    pub regrow_free_bytes: u64,
    pub high_free_bytes: u64,
    pub emergency_free_bytes: u64,
    pub chunk_bytes: u64,
    pub shrink_step_bytes: u64,
    pub sustained_pressure_duration: Duration,
    pub psi_some_threshold_pct: f64,
    pub emergency_psi_some_threshold_pct: f64,
    pub swap_drop_threshold_bps: f64,
    pub cgroup_high_utilization_ratio: f64,
    pub emergency_cgroup_utilization_ratio: f64,
    pub regrow_hysteresis: Duration,
    pub max_ram_override: Option<u64>,
    pub burst_drop_threshold_bps: f64,
    pub burst_lookahead_secs: f64,
    pressure_since: Option<Instant>,
    high_since: Option<Instant>,
    suppress_burst_until: Option<Instant>,
    last_sample: Option<(Instant, u64, u64, u64)>,
    last_psi_sample: Option<(Instant, u64)>,
    last_psi_pct: Option<f64>,
    pending_self_regrow_bytes: u64,
    last_rate_bps: f64,
    last_swap_drop_bps: f64,
    last_pressure_reason: Option<&'static str>,
}

impl RamBudgetController {
    pub fn new(max_ram_override: Option<u64>) -> Self {
        Self {
            soft_free_bytes: 6 * (1 << 30),
            regrow_free_bytes: DEFAULT_REGROW_FREE_BYTES,
            high_free_bytes: DEFAULT_REGROW_FREE_BYTES,
            emergency_free_bytes: 3 * (1 << 30),
            chunk_bytes: 128 * (1 << 20),
            shrink_step_bytes: 512 * (1 << 20),
            sustained_pressure_duration: Duration::from_secs(2),
            psi_some_threshold_pct: 3.0,
            emergency_psi_some_threshold_pct: 15.0,
            swap_drop_threshold_bps: 64.0 * 1024.0 * 1024.0,
            cgroup_high_utilization_ratio: 0.85,
            emergency_cgroup_utilization_ratio: 0.92,
            regrow_hysteresis: Duration::from_secs(12),
            max_ram_override,
            burst_drop_threshold_bps: 256.0 * 1024.0 * 1024.0,
            burst_lookahead_secs: 2.0,
            pressure_since: None,
            high_since: None,
            suppress_burst_until: None,
            last_sample: None,
            last_psi_sample: None,
            last_psi_pct: None,
            pending_self_regrow_bytes: 0,
            last_rate_bps: 0.0,
            last_swap_drop_bps: 0.0,
            last_pressure_reason: None,
        }
    }

    pub fn mem_avail_rate_bps(&self) -> f64 {
        self.last_rate_bps
    }

    pub fn swap_drop_rate_bps(&self) -> f64 {
        self.last_swap_drop_bps
    }

    pub fn last_psi_pct(&self) -> Option<f64> {
        self.last_psi_pct
    }

    pub fn suppress_burst_for(&mut self, duration: Duration, now: Instant) {
        let target = now + duration;
        self.suppress_burst_until = Some(match self.suppress_burst_until {
            Some(prev) if prev > target => prev,
            _ => target,
        });
    }

    pub fn record_self_regrow(&mut self, added_bytes: u64) {
        self.pending_self_regrow_bytes = added_bytes;
    }

    pub fn last_pressure_reason(&self) -> Option<&'static str> {
        self.last_pressure_reason
    }

    pub fn load_reserve_bytes(&self, snap: &MemSnapshot) -> u64 {
        let host_cap = match snap.cgroup_memory_max {
            Some(c) if snap.mem_total_bytes > 0 => c.min(snap.mem_total_bytes),
            Some(c) => c,
            None => snap.mem_total_bytes,
        };
        (8u64 << 30).max(host_cap / 10)
    }

    pub fn max_pool_cap_bytes(&self, snap: &MemSnapshot, cold_weights_bytes: u64) -> u64 {
        let host_cap = match snap.cgroup_memory_max {
            Some(c) if snap.mem_total_bytes > 0 => c.min(snap.mem_total_bytes),
            Some(c) => c,
            None => snap.mem_total_bytes,
        };
        let reserve = self.load_reserve_bytes(snap);
        let mut safe_cap = host_cap.saturating_sub(reserve);
        if let Some(ov) = self.max_ram_override {
            safe_cap = safe_cap.min(ov);
        }
        if cold_weights_bytes <= safe_cap {
            cold_weights_bytes
        } else {
            let step_unit = self.chunk_bytes.max(1);
            (safe_cap / step_unit) * step_unit
        }
    }

    pub fn initial_budget_bytes(&self, snap: &MemSnapshot, cold_weights_bytes: u64) -> u64 {
        let mut safe_cap = self.max_pool_cap_bytes(snap, cold_weights_bytes);
        let reserve = self.load_reserve_bytes(snap);
        let eff_avail = snap.effective_available_bytes();
        if eff_avail > 0 || snap.mem_total_bytes > 0 {
            safe_cap = safe_cap.min(eff_avail.saturating_sub(reserve));
        }
        if safe_cap >= cold_weights_bytes {
            cold_weights_bytes
        } else {
            let step_unit = self.chunk_bytes.max(1);
            (safe_cap / step_unit) * step_unit
        }
    }

    pub fn load_pressure_stop(
        &self,
        snap: &MemSnapshot,
        baseline_swap_free: u64,
        reserve_bytes: u64,
    ) -> Option<&'static str> {
        if snap.mem_total_bytes > 0 && snap.effective_available_bytes() < reserve_bytes {
            return Some("low_avail_during_load");
        }
        if baseline_swap_free.saturating_sub(snap.swap_free_bytes) >= (128u64 << 20) {
            return Some("swap_growth_during_load");
        }
        if snap.psi_some_avg10.is_some_and(|p| p >= 10.0) {
            return Some("psi_pressure_during_load");
        }
        None
    }

    pub fn evaluate(
        &mut self,
        snap: &MemSnapshot,
        current_pool_bytes: u64,
        desired_pool_bytes: u64,
        now: Instant,
    ) -> RamAction {
        let avail = snap.effective_available_bytes();
        let mut swap_drop_bps = 0.0f64;
        let mut own_pool_grew = false;

        if let Some((prev_t, prev_avail, prev_swap_free, prev_pool)) = self.last_sample
            && now > prev_t
        {
            let dt = now.duration_since(prev_t).as_secs_f64();
            if dt > 0.0 {
                let pool_growth = current_pool_bytes.saturating_sub(prev_pool);
                if pool_growth > 0 {
                    own_pool_grew = true;
                }
                let self_regrow = pool_growth.max(self.pending_self_regrow_bytes);
                let raw_delta = avail as f64 - prev_avail as f64;
                let adjusted_delta = if raw_delta < 0.0 && self_regrow > 0 {
                    (raw_delta + self_regrow as f64).min(0.0)
                } else {
                    raw_delta
                };
                self.last_rate_bps = adjusted_delta / dt;

                if prev_swap_free > snap.swap_free_bytes {
                    swap_drop_bps = (prev_swap_free - snap.swap_free_bytes) as f64 / dt;
                }
            }
        }
        self.pending_self_regrow_bytes = 0;
        self.last_swap_drop_bps = swap_drop_bps;
        self.last_sample = Some((now, avail, snap.swap_free_bytes, current_pool_bytes));

        let effective_psi_pct = match snap.psi_some_total_us {
            Some(cur_total) => match self.last_psi_sample {
                Some((prev_t, prev_total)) if now > prev_t => {
                    let dt = now.duration_since(prev_t).as_secs_f64();
                    if dt >= 0.05 {
                        let pct = ((cur_total.saturating_sub(prev_total) as f64)
                            / (dt * 1_000_000.0))
                            * 100.0;
                        self.last_psi_sample = Some((now, cur_total));
                        Some(pct)
                    } else {
                        Some(self.last_psi_pct.unwrap_or(0.0))
                    }
                }
                Some(_) => Some(self.last_psi_pct.unwrap_or(0.0)),
                None => {
                    self.last_psi_sample = Some((now, cur_total));
                    Some(0.0)
                }
            },
            None => {
                self.last_psi_sample = None;
                snap.psi_some_avg10
            }
        };
        self.last_psi_pct = effective_psi_pct;

        let burst_suppressed =
            own_pool_grew || self.suppress_burst_until.is_some_and(|until| now < until);
        let regrow_thresh = if self.regrow_free_bytes != DEFAULT_REGROW_FREE_BYTES {
            self.regrow_free_bytes
        } else {
            self.high_free_bytes
        };
        let low_avail = avail < self.soft_free_bytes;
        let burst_low = !burst_suppressed
            && self.last_rate_bps <= -self.burst_drop_threshold_bps
            && self.burst_lookahead_secs > 0.0
            && {
                let drop_bps = -self.last_rate_bps;
                let drop_bytes = (drop_bps * self.burst_lookahead_secs).min(u64::MAX as f64) as u64;
                avail.saturating_sub(drop_bytes) < self.soft_free_bytes
            };
        let psi_eligible = !burst_suppressed && avail < regrow_thresh;
        let psi_high =
            psi_eligible && effective_psi_pct.is_some_and(|psi| psi >= self.psi_some_threshold_pct);
        let swap_dropping = swap_drop_bps > self.swap_drop_threshold_bps;
        let cgroup_ratio = match (snap.cgroup_memory_max, snap.effective_cgroup_used_bytes()) {
            (Some(cg_max), Some(cg_used)) if cg_max > 0 => Some((cg_used as f64) / (cg_max as f64)),
            _ => None,
        };
        let cgroup_high = cgroup_ratio.is_some_and(|r| r > self.cgroup_high_utilization_ratio);

        let emergency_avail = avail < self.emergency_free_bytes;
        let emergency_psi = psi_eligible
            && effective_psi_pct.is_some_and(|psi| psi >= self.emergency_psi_some_threshold_pct);
        let emergency_cgroup =
            cgroup_ratio.is_some_and(|r| r > self.emergency_cgroup_utilization_ratio);

        let immediate_pressure = emergency_avail || emergency_psi || emergency_cgroup;
        let under_pressure = low_avail
            || burst_low
            || psi_high
            || swap_dropping
            || cgroup_high
            || immediate_pressure;

        if under_pressure {
            self.high_since = None;
            let reason = if emergency_psi {
                "psi"
            } else if emergency_cgroup {
                "cgroup_high"
            } else if emergency_avail || low_avail {
                "low_avail"
            } else if cgroup_high {
                "cgroup_high"
            } else if psi_high {
                "psi"
            } else if swap_dropping {
                "swap"
            } else {
                "burst_low"
            };
            self.last_pressure_reason = Some(reason);
            let since = *self.pressure_since.get_or_insert(now);
            let sustained =
                now.saturating_duration_since(since) >= self.sustained_pressure_duration;
            if sustained || immediate_pressure {
                let unit = self.chunk_bytes.max(1);
                let step = self.shrink_step_bytes.max(unit).div_ceil(unit) * unit;
                let release = step.min(current_pool_bytes);
                if release > 0 {
                    return RamAction::Shrink {
                        target_release_bytes: release,
                    };
                }
            }
            return RamAction::Hold;
        }

        self.pressure_since = None;
        self.last_pressure_reason = None;

        if avail >= regrow_thresh && current_pool_bytes < desired_pool_bytes {
            let since = *self.high_since.get_or_insert(now);
            if now.saturating_duration_since(since) >= self.regrow_hysteresis {
                let unit = self.chunk_bytes.max(1);
                let max_step = self.shrink_step_bytes.max(4 * unit);
                let headroom = avail - regrow_thresh;
                let can_add = (headroom / unit) * unit;
                let need = desired_pool_bytes - current_pool_bytes;
                let add = can_add.min(need).min(max_step);
                if add > 0 {
                    self.high_since = None;
                    self.pending_self_regrow_bytes = add;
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
        #[cfg(target_arch = "x86_64")]
        {
            assert_eq!(
                caps.cpu.has_avx512bw,
                std::arch::is_x86_feature_detected!("avx512bw")
            );
            assert_eq!(
                caps.cpu.has_avx512vl,
                std::arch::is_x86_feature_detected!("avx512vl")
            );
            assert_eq!(
                caps.cpu.has_avx512vnni,
                std::arch::is_x86_feature_detected!("avx512vnni")
            );
            let max_ext = std::arch::x86_64::__cpuid(0x8000_0000).eax;
            let expected_mwaitx = max_ext >= 0x8000_0001
                && (std::arch::x86_64::__cpuid(0x8000_0001).ecx & (1 << 29)) != 0;
            assert_eq!(caps.cpu.has_mwaitx, expected_mwaitx);
        }
    }

    #[test]
    fn ram_budget_shrink_and_regrow_hysteresis() {
        let mut ctrl = RamBudgetController::new(None);
        assert_eq!(ctrl.soft_free_bytes, 6 << 30);
        assert_eq!(ctrl.regrow_free_bytes, 11 << 30);

        let mut snap = MemSnapshot {
            mem_total_bytes: 93 << 30,
            mem_available_bytes: 80 << 30,
            ..Default::default()
        };
        let init = ctrl.initial_budget_bytes(&snap, 46 << 30);
        assert_eq!(init, 46 << 30);
        let exact_non_chunk_multiple = 47_328u64 << 20;
        assert_eq!(
            ctrl.initial_budget_bytes(&snap, exact_non_chunk_multiple),
            exact_non_chunk_multiple
        );

        let tight_snap = MemSnapshot {
            mem_total_bytes: 93 << 30,
            mem_available_bytes: 40 << 30,
            swap_free_bytes: 31 << 30,
            ..Default::default()
        };
        let tight_init = ctrl.initial_budget_bytes(&tight_snap, 200 << 30);
        let reserve = ctrl.load_reserve_bytes(&tight_snap);
        assert!(tight_init <= (40u64 << 30).saturating_sub(reserve));
        assert!(tight_init >= (29u64 << 30));
        assert_eq!(
            ctrl.load_pressure_stop(&tight_snap, 31 << 30, reserve),
            None
        );
        let mut low_snap = tight_snap;
        low_snap.mem_available_bytes = reserve.saturating_sub(1 << 20);
        assert_eq!(
            ctrl.load_pressure_stop(&low_snap, 31 << 30, reserve),
            Some("low_avail_during_load")
        );
        let mut swap_snap = tight_snap;
        swap_snap.swap_free_bytes = (31 << 30) - (256 << 20);
        assert_eq!(
            ctrl.load_pressure_stop(&swap_snap, 31 << 30, reserve),
            Some("swap_growth_during_load")
        );
        let mut psi_snap = tight_snap;
        psi_snap.psi_some_avg10 = Some(12.0);
        assert_eq!(
            ctrl.load_pressure_stop(&psi_snap, 31 << 30, reserve),
            Some("psi_pressure_during_load")
        );

        snap.mem_available_bytes = 12 << 30;
        let t0 = Instant::now();
        assert_eq!(
            ctrl.evaluate(&snap, 40 << 30, 46 << 30, t0),
            RamAction::Hold
        );
        assert_eq!(
            ctrl.evaluate(&snap, 40 << 30, 46 << 30, t0 + Duration::from_secs(3)),
            RamAction::Hold
        );

        snap.mem_available_bytes = 5 << 30;
        assert_eq!(
            ctrl.evaluate(&snap, 40 << 30, 46 << 30, t0 + Duration::from_secs(4)),
            RamAction::Hold
        );
        assert_eq!(
            ctrl.evaluate(&snap, 40 << 30, 46 << 30, t0 + Duration::from_secs(5)),
            RamAction::Hold
        );
        assert_eq!(
            ctrl.evaluate(&snap, 40 << 30, 46 << 30, t0 + Duration::from_secs(6)),
            RamAction::Shrink {
                target_release_bytes: 512 << 20
            }
        );

        snap.mem_available_bytes = 15 << 30;
        assert_eq!(
            ctrl.evaluate(&snap, 32 << 30, 46 << 30, t0 + Duration::from_secs(7)),
            RamAction::Hold
        );
        assert_eq!(
            ctrl.evaluate(&snap, 32 << 30, 46 << 30, t0 + Duration::from_secs(19)),
            RamAction::Regrow {
                target_add_bytes: 512 << 20
            }
        );
        snap.mem_available_bytes -= 512 << 20;
        assert_eq!(
            ctrl.evaluate(
                &snap,
                (32 << 30) + (512 << 20),
                46 << 30,
                t0 + Duration::from_millis(19_100)
            ),
            RamAction::Hold
        );
        assert_eq!(ctrl.mem_avail_rate_bps(), 0.0);
    }

    #[test]
    fn ram_budget_early_shrink_on_fast_allocation_burst() {
        let mut ctrl = RamBudgetController::new(None);
        let t0 = Instant::now();
        let mut snap = MemSnapshot {
            mem_total_bytes: 93 << 30,
            mem_available_bytes: 13 << 30,
            ..Default::default()
        };
        assert_eq!(
            ctrl.evaluate(&snap, 40 << 30, 46 << 30, t0),
            RamAction::Hold
        );

        snap.mem_available_bytes = 10 << 30;
        assert_eq!(
            ctrl.evaluate(&snap, 40 << 30, 46 << 30, t0 + Duration::from_millis(500)),
            RamAction::Hold
        );
        assert!(ctrl.mem_avail_rate_bps() < -(3.0 * (1u64 << 30) as f64));

        snap.mem_available_bytes = 7 << 30;
        assert_eq!(
            ctrl.evaluate(&snap, 40 << 30, 46 << 30, t0 + Duration::from_millis(2500)),
            RamAction::Shrink {
                target_release_bytes: 512 << 20
            }
        );

        let mut own_growth_ctrl = RamBudgetController::new(None);
        snap.mem_available_bytes = 13 << 30;
        assert_eq!(
            own_growth_ctrl.evaluate(&snap, 40 << 30, 46 << 30, t0),
            RamAction::Hold
        );
        snap.mem_available_bytes = 10 << 30;
        assert_eq!(
            own_growth_ctrl.evaluate(&snap, 42 << 30, 46 << 30, t0 + Duration::from_millis(500)),
            RamAction::Hold
        );
        snap.mem_available_bytes = 7 << 30;
        assert_eq!(
            own_growth_ctrl.evaluate(&snap, 44 << 30, 46 << 30, t0 + Duration::from_millis(2500)),
            RamAction::Hold
        );

        let mut suppressed_ctrl = RamBudgetController::new(None);
        suppressed_ctrl.suppress_burst_for(Duration::from_secs(5), t0);
        snap.mem_available_bytes = 13 << 30;
        assert_eq!(
            suppressed_ctrl.evaluate(&snap, 40 << 30, 46 << 30, t0),
            RamAction::Hold
        );
        snap.mem_available_bytes = 7 << 30;
        assert_eq!(
            suppressed_ctrl.evaluate(&snap, 40 << 30, 46 << 30, t0 + Duration::from_secs(3)),
            RamAction::Hold
        );

        let mut transient_ctrl = RamBudgetController::new(None);
        snap.mem_available_bytes = 13 << 30;
        assert_eq!(
            transient_ctrl.evaluate(&snap, 40 << 30, 46 << 30, t0),
            RamAction::Hold
        );
        snap.mem_available_bytes = 7 << 30;
        assert_eq!(
            transient_ctrl.evaluate(&snap, 40 << 30, 46 << 30, t0 + Duration::from_millis(300)),
            RamAction::Hold
        );
        assert_eq!(
            transient_ctrl.evaluate(&snap, 40 << 30, 46 << 30, t0 + Duration::from_millis(2500)),
            RamAction::Hold
        );

        let mut slow_ctrl = RamBudgetController::new(None);
        snap.mem_available_bytes = 13 << 30;
        assert_eq!(
            slow_ctrl.evaluate(&snap, 40 << 30, 46 << 30, t0),
            RamAction::Hold
        );
        snap.mem_available_bytes = 7 << 30;
        assert_eq!(
            slow_ctrl.evaluate(&snap, 40 << 30, 46 << 30, t0 + Duration::from_secs(60)),
            RamAction::Hold
        );
    }

    #[test]
    fn ram_budget_psi_swap_cgroup_and_cpuset_ac_checks() {
        let allowed = allowed_cpu_set();
        assert!(!allowed.is_empty());
        let caps = HardwareCaps::detect();
        for c in &caps.cpu.p_cores {
            assert!(allowed.contains(c));
        }
        for c in &caps.cpu.e_cores {
            assert!(allowed.contains(c));
        }
        assert!(allowed.contains(&caps.cpu.host_core()));
        let worker_cores = caps.cpu.moe_worker_cores();
        assert!(!worker_cores.is_empty());
        for c in &worker_cores {
            assert!(allowed.contains(c));
        }
        assert_eq!(select_worker_cores_from_allowed(&[0]), vec![0]);
        assert_eq!(select_worker_cores_from_allowed(&[0, 1]), vec![0, 1]);
        assert_eq!(
            select_worker_cores_from_allowed(&[0, 1, 2, 3]),
            vec![0, 1, 2, 3]
        );
        assert_eq!(
            select_worker_cores_from_allowed(&[0, 1, 2, 3, 4]),
            vec![2, 3, 4]
        );
        let e16: Vec<usize> = (8..24).collect();
        assert_eq!(select_worker_cores_from_allowed(&e16).len(), 14);
        let all24: Vec<usize> = (0..24).collect();
        let w24 = select_worker_cores_from_allowed(&all24);
        assert_eq!(w24.len(), 21);
        assert!(w24.contains(&3) && w24.contains(&23) && !w24.contains(&0));
        assert!(matches!(
            pin_current_thread(&[libc::CPU_SETSIZE as usize]),
            Err(HalError::Affinity(libc::EINVAL))
        ));
        assert_eq!(
            intersect_cpu_list(&[0, 1, 2, 3, 16, 17], &[2, 3, 17]),
            vec![2, 3, 17]
        );

        let ps_dir = std::env::temp_dir().join(format!("caldera_ps_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&ps_dir);
        fs::create_dir_all(ps_dir.join("00_broken")).unwrap();
        fs::create_dir_all(ps_dir.join("99_mains")).unwrap();
        fs::write(ps_dir.join("99_mains").join("type"), "Mains\n").unwrap();
        fs::write(ps_dir.join("99_mains").join("online"), "1\n").unwrap();
        assert_eq!(read_ac_online_from_dir(&ps_dir), Some(true));
        let _ = fs::remove_dir_all(&ps_dir);

        let cg_root =
            std::env::temp_dir().join(format!("caldera_cgroup_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&cg_root);
        let slice_dir = cg_root.join("system.slice");
        let svc_dir = slice_dir.join("caldera.service");
        fs::create_dir_all(&svc_dir).unwrap();
        fs::write(slice_dir.join("memory.max"), format!("{}\n", 64u64 << 30)).unwrap();
        fs::write(
            slice_dir.join("memory.current"),
            format!("{}\n", 56u64 << 30),
        )
        .unwrap();
        fs::write(
            slice_dir.join("memory.stat"),
            format!("anon 1000\ninactive_file {}\n", 10u64 << 30),
        )
        .unwrap();
        fs::write(svc_dir.join("memory.max"), "max\n").unwrap();
        fs::write(svc_dir.join("memory.current"), format!("{}\n", 20u64 << 30)).unwrap();
        let (cg_max, cg_cur, cg_inactive) =
            read_cgroup_v2_memory_stats_from(&cg_root, "0::/system.slice/caldera.service\n");
        assert_eq!(cg_max, Some(64u64 << 30));
        assert_eq!(cg_cur, Some(56u64 << 30));
        assert_eq!(cg_inactive, Some(10u64 << 30));
        let _ = fs::remove_dir_all(&cg_root);

        let psi_sample = "some avg10=4.25 avg60=1.50 avg300=0.20 total=987654\nfull avg10=0.50 avg60=0.10 avg300=0.00 total=12345\n";
        let psi_parsed = parse_psi_memory(psi_sample).unwrap();
        assert!((psi_parsed.some_avg10 - 4.25).abs() < 1e-6);
        assert_eq!(psi_parsed.some_total_us, 987_654);

        let psi_file =
            std::env::temp_dir().join(format!("caldera_psi_mock_{}", std::process::id()));
        fs::write(&psi_file, psi_sample).unwrap();
        let mon = PsiMemoryMonitor::open_with_path(&psi_file, "", 3.0);
        assert!(!mon.has_kernel_trigger());
        assert!(mon.poll_triggered(Duration::from_millis(1)));
        let _ = fs::remove_file(&psi_file);

        let t0 = Instant::now();
        let mut psi_ctrl = RamBudgetController::new(None);
        let psi_snap = MemSnapshot {
            mem_total_bytes: 93 << 30,
            mem_available_bytes: 9 << 30,
            psi_some_avg10: Some(3.5),
            ..Default::default()
        };
        assert_eq!(
            psi_ctrl.evaluate(&psi_snap, 40 << 30, 46 << 30, t0),
            RamAction::Hold
        );
        assert_eq!(
            psi_ctrl.evaluate(&psi_snap, 40 << 30, 46 << 30, t0 + Duration::from_secs(2)),
            RamAction::Shrink {
                target_release_bytes: 512 << 20
            }
        );

        let mut emerg_psi_ctrl = RamBudgetController::new(None);
        let emerg_psi_snap = MemSnapshot {
            psi_some_avg10: Some(15.0),
            ..psi_snap
        };
        assert_eq!(
            emerg_psi_ctrl.evaluate(&emerg_psi_snap, 40 << 30, 46 << 30, t0),
            RamAction::Shrink {
                target_release_bytes: 512 << 20
            }
        );

        let mut swap_ctrl = RamBudgetController::new(None);
        let s0 = MemSnapshot {
            mem_total_bytes: 93 << 30,
            mem_available_bytes: 18 << 30,
            swap_total_bytes: 32 << 30,
            swap_free_bytes: 28 << 30,
            ..Default::default()
        };
        assert_eq!(
            swap_ctrl.evaluate(&s0, 40 << 30, 46 << 30, t0),
            RamAction::Hold
        );
        let s_blip = MemSnapshot {
            swap_free_bytes: (28 << 30) - (20 << 20),
            ..s0
        };
        assert_eq!(
            swap_ctrl.evaluate(&s_blip, 40 << 30, 46 << 30, t0 + Duration::from_millis(250)),
            RamAction::Hold
        );
        assert_eq!(
            swap_ctrl.evaluate(&s_blip, 40 << 30, 46 << 30, t0 + Duration::from_millis(500)),
            RamAction::Hold
        );
        let s_sust1 = MemSnapshot {
            swap_free_bytes: (28 << 30) - (128 << 20),
            ..s0
        };
        let s_sust2 = MemSnapshot {
            swap_free_bytes: (28 << 30) - (384 << 20),
            ..s0
        };
        assert_eq!(
            swap_ctrl.evaluate(&s_sust1, 40 << 30, 46 << 30, t0 + Duration::from_secs(1)),
            RamAction::Hold
        );
        assert_eq!(
            swap_ctrl.evaluate(&s_sust2, 40 << 30, 46 << 30, t0 + Duration::from_secs(3)),
            RamAction::Shrink {
                target_release_bytes: 512 << 20
            }
        );

        let mut cg_ctrl = RamBudgetController::new(None);
        let cg_snap = MemSnapshot {
            mem_total_bytes: 93 << 30,
            mem_available_bytes: 50 << 30,
            cgroup_memory_max: Some(60 << 30),
            cgroup_memory_current: Some(52 << 30),
            ..Default::default()
        };
        assert_eq!(cg_snap.effective_available_bytes(), 8 << 30);
        assert_eq!(
            cg_ctrl.evaluate(&cg_snap, 40 << 30, 46 << 30, t0),
            RamAction::Hold
        );
        assert_eq!(
            cg_ctrl.evaluate(&cg_snap, 40 << 30, 46 << 30, t0 + Duration::from_secs(2)),
            RamAction::Shrink {
                target_release_bytes: 512 << 20
            }
        );

        let mut cg_emerg_ctrl = RamBudgetController::new(None);
        let cg_emerg_snap = MemSnapshot {
            cgroup_memory_current: Some(56 << 30),
            ..cg_snap
        };
        assert_eq!(
            cg_emerg_ctrl.evaluate(&cg_emerg_snap, 40 << 30, 46 << 30, t0),
            RamAction::Shrink {
                target_release_bytes: 512 << 20
            }
        );
    }

    #[test]
    fn inactive_file_and_zfs_arc_metadata_prevent_false_eviction() {
        let t0 = Instant::now();
        let snap = MemSnapshot {
            mem_total_bytes: 93 << 30,
            mem_available_bytes: 8 << 30,
            cgroup_memory_max: Some(88 << 30),
            cgroup_memory_current: Some(78 << 30),
            cgroup_inactive_file_bytes: Some(10 << 30),
            zfs_arc_size_bytes: Some(14 << 30),
            zfs_arc_data_bytes: Some(2 << 30),
            psi_some_avg10: Some(0.0),
            ..Default::default()
        };
        assert_eq!(snap.effective_cgroup_used_bytes(), Some(68 << 30));
        assert_eq!(snap.zfs_arc_reclaimable_metadata_bytes(), 10 << 30);
        assert_eq!(snap.effective_available_bytes(), 18 << 30);

        let mut ctrl = RamBudgetController::new(None);
        for step in 0..10u64 {
            assert_eq!(
                ctrl.evaluate(&snap, 46 << 30, 46 << 30, t0 + Duration::from_secs(step)),
                RamAction::Hold
            );
        }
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

    #[test]
    fn ram_budget_psi_delta_ignores_decaying_avg10_and_gates_on_headroom_and_burst() {
        let t0 = Instant::now();

        let mut ghost_ctrl = RamBudgetController::new(None);
        for sec in 0..=10u64 {
            let snap = MemSnapshot {
                mem_total_bytes: 93 << 30,
                mem_available_bytes: 9 << 30,
                psi_some_avg10: Some(10.66),
                psi_some_total_us: Some(500_000),
                ..Default::default()
            };
            assert_eq!(
                ghost_ctrl.evaluate(&snap, 40 << 30, 46 << 30, t0 + Duration::from_secs(sec)),
                RamAction::Hold
            );
            assert_eq!(ghost_ctrl.last_psi_pct(), Some(0.0));
        }

        let mut high_avail_ctrl = RamBudgetController::new(None);
        let mut total_us = 100_000u64;
        for sec in 0..=5u64 {
            let snap = MemSnapshot {
                mem_total_bytes: 93 << 30,
                mem_available_bytes: 16 << 30,
                psi_some_avg10: Some(25.0),
                psi_some_total_us: Some(total_us),
                ..Default::default()
            };
            assert_eq!(
                high_avail_ctrl.evaluate(&snap, 40 << 30, 46 << 30, t0 + Duration::from_secs(sec)),
                RamAction::Hold
            );
            total_us += 250_000;
        }

        let mut burst_ctrl = RamBudgetController::new(None);
        burst_ctrl.suppress_burst_for(Duration::from_secs(10), t0);
        let b0 = MemSnapshot {
            mem_total_bytes: 93 << 30,
            mem_available_bytes: 9 << 30,
            psi_some_avg10: Some(25.0),
            psi_some_total_us: Some(100_000),
            ..Default::default()
        };
        assert_eq!(
            burst_ctrl.evaluate(&b0, 40 << 30, 46 << 30, t0),
            RamAction::Hold
        );
        let b1 = MemSnapshot {
            psi_some_total_us: Some(350_000),
            ..b0
        };
        assert_eq!(
            burst_ctrl.evaluate(&b1, 40 << 30, 46 << 30, t0 + Duration::from_secs(1)),
            RamAction::Hold
        );

        let mut real_ctrl = RamBudgetController::new(None);
        let r0 = MemSnapshot {
            mem_total_bytes: 93 << 30,
            mem_available_bytes: 9 << 30,
            psi_some_avg10: Some(0.0),
            psi_some_total_us: Some(1_000_000),
            ..Default::default()
        };
        assert_eq!(
            real_ctrl.evaluate(&r0, 40 << 30, 46 << 30, t0),
            RamAction::Hold
        );
        let r1 = MemSnapshot {
            psi_some_total_us: Some(1_050_000),
            ..r0
        };
        assert_eq!(
            real_ctrl.evaluate(&r1, 40 << 30, 46 << 30, t0 + Duration::from_secs(1)),
            RamAction::Hold
        );
        assert_eq!(real_ctrl.last_pressure_reason(), Some("psi"));
        let r2 = MemSnapshot {
            psi_some_total_us: Some(1_150_000),
            ..r0
        };
        assert_eq!(
            real_ctrl.evaluate(&r2, 40 << 30, 46 << 30, t0 + Duration::from_secs(3)),
            RamAction::Shrink {
                target_release_bytes: 512 << 20
            }
        );
        assert_eq!(real_ctrl.last_pressure_reason(), Some("psi"));

        let mut emerg_ctrl = RamBudgetController::new(None);
        assert_eq!(
            emerg_ctrl.evaluate(&r0, 40 << 30, 46 << 30, t0),
            RamAction::Hold
        );
        let r_emerg = MemSnapshot {
            psi_some_total_us: Some(1_200_000),
            ..r0
        };
        assert_eq!(
            emerg_ctrl.evaluate(&r_emerg, 40 << 30, 46 << 30, t0 + Duration::from_secs(1)),
            RamAction::Shrink {
                target_release_bytes: 512 << 20
            }
        );
        assert_eq!(emerg_ctrl.last_pressure_reason(), Some("psi"));
    }
}
