use crate::HalError;
use serde::Serialize;
use std::ffi::CString;

const NVML_CLOCK_SM: libc::c_uint = 1;
const NVML_CLOCK_MEM: libc::c_uint = 2;
const NVML_TEMPERATURE_GPU: libc::c_uint = 0;

const NVML_THROTTLE_BITS: &[(u64, &str)] = &[
    (0x0000_0000_0000_0001, "gpu_idle"),
    (0x0000_0000_0000_0002, "applications_clocks_setting"),
    (0x0000_0000_0000_0004, "sw_power_cap"),
    (0x0000_0000_0000_0008, "hw_slowdown"),
    (0x0000_0000_0000_0010, "sync_boost"),
    (0x0000_0000_0000_0020, "sw_thermal_slowdown"),
    (0x0000_0000_0000_0040, "hw_thermal_slowdown"),
    (0x0000_0000_0000_0080, "hw_power_brake_slowdown"),
    (0x0000_0000_0000_0100, "display_clock_setting"),
];

pub fn decode_nvml_throttle_reasons(mask: u64) -> Vec<&'static str> {
    let mut out = Vec::new();
    for &(bit, label) in NVML_THROTTLE_BITS {
        if (mask & bit) != 0 {
            out.push(label);
        }
    }
    out
}

#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct NvmlTelemetrySnapshot {
    pub power_w: Option<f64>,
    pub sm_clock_mhz: Option<u32>,
    pub mem_clock_mhz: Option<u32>,
    pub max_sm_clock_mhz: Option<u32>,
    pub max_mem_clock_mhz: Option<u32>,
    pub throttle_reasons_mask: Option<u64>,
    pub throttle_reasons: Vec<&'static str>,
    pub temp_c: Option<u32>,
    pub vram_used_mib: Option<u64>,
    pub vram_total_mib: Option<u64>,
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

type NvmlGetPowerFn = unsafe extern "C" fn(*mut libc::c_void, *mut libc::c_uint) -> libc::c_int;
type NvmlGetClockFn =
    unsafe extern "C" fn(*mut libc::c_void, libc::c_uint, *mut libc::c_uint) -> libc::c_int;
type NvmlGetReasonsFn = unsafe extern "C" fn(*mut libc::c_void, *mut u64) -> libc::c_int;
type NvmlGetTempFn =
    unsafe extern "C" fn(*mut libc::c_void, libc::c_uint, *mut libc::c_uint) -> libc::c_int;
type NvmlGetMemFn = unsafe extern "C" fn(*mut libc::c_void, *mut NvmlMemory) -> libc::c_int;
type NvmlGetMemV2Fn = unsafe extern "C" fn(*mut libc::c_void, *mut NvmlMemoryV2) -> libc::c_int;

pub struct NvmlTelemetryReader {
    lib: *mut libc::c_void,
    device: *mut libc::c_void,
    nvml_shutdown: unsafe extern "C" fn() -> libc::c_int,
    nvml_get_power_usage: Option<NvmlGetPowerFn>,
    nvml_get_clock_info: Option<NvmlGetClockFn>,
    nvml_get_max_clock_info: Option<NvmlGetClockFn>,
    nvml_get_event_reasons: Option<NvmlGetReasonsFn>,
    nvml_get_throttle_reasons: Option<NvmlGetReasonsFn>,
    nvml_get_temperature: Option<NvmlGetTempFn>,
    nvml_get_memory_info_v2: Option<NvmlGetMemV2Fn>,
    nvml_get_memory_info: Option<NvmlGetMemFn>,
}

unsafe impl Send for NvmlTelemetryReader {}
unsafe impl Sync for NvmlTelemetryReader {}

impl NvmlTelemetryReader {
    pub fn open(device_idx: u32) -> Option<Self> {
        Self::try_open(device_idx).ok()
    }

    pub fn try_open(device_idx: u32) -> Result<Self, HalError> {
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

        let nvml_get_power_usage = unsafe { load_sym(lib, "nvmlDeviceGetPowerUsage") }.ok();
        let nvml_get_clock_info = unsafe { load_sym(lib, "nvmlDeviceGetClockInfo") }.ok();
        let nvml_get_max_clock_info = unsafe { load_sym(lib, "nvmlDeviceGetMaxClockInfo") }.ok();
        let nvml_get_event_reasons =
            unsafe { load_sym(lib, "nvmlDeviceGetCurrentClocksEventReasons") }.ok();
        let nvml_get_throttle_reasons =
            unsafe { load_sym(lib, "nvmlDeviceGetCurrentClocksThrottleReasons") }.ok();
        let nvml_get_temperature = unsafe { load_sym(lib, "nvmlDeviceGetTemperature") }.ok();
        let nvml_get_memory_info_v2 = unsafe { load_sym(lib, "nvmlDeviceGetMemoryInfo_v2") }.ok();
        let nvml_get_memory_info = unsafe { load_sym(lib, "nvmlDeviceGetMemoryInfo") }.ok();

        let rc = unsafe { nvml_init() };
        if rc != 0 {
            unsafe { libc::dlclose(lib) };
            return Err(HalError::Nvml(format!("nvmlInit_v2 failed: {rc}")));
        }
        let mut device: *mut libc::c_void = std::ptr::null_mut();
        let rc = unsafe { nvml_get_handle(device_idx, &mut device) };
        if rc != 0 || device.is_null() {
            unsafe {
                nvml_shutdown();
                libc::dlclose(lib);
            }
            return Err(HalError::Nvml(format!(
                "nvmlDeviceGetHandleByIndex_v2({device_idx}) failed: {rc}"
            )));
        }

        Ok(Self {
            lib,
            device,
            nvml_shutdown,
            nvml_get_power_usage,
            nvml_get_clock_info,
            nvml_get_max_clock_info,
            nvml_get_event_reasons,
            nvml_get_throttle_reasons,
            nvml_get_temperature,
            nvml_get_memory_info_v2,
            nvml_get_memory_info,
        })
    }

    pub fn sample(&self) -> NvmlTelemetrySnapshot {
        let power_w = self.nvml_get_power_usage.and_then(|f| {
            let mut mw: libc::c_uint = 0;
            let rc = unsafe { f(self.device, &mut mw) };
            if rc == 0 {
                Some(mw as f64 / 1000.0)
            } else {
                None
            }
        });

        let query_clock = |opt_fn: Option<NvmlGetClockFn>, domain: libc::c_uint| -> Option<u32> {
            let f = opt_fn?;
            let mut mhz: libc::c_uint = 0;
            let rc = unsafe { f(self.device, domain, &mut mhz) };
            if rc == 0 { Some(mhz) } else { None }
        };

        let sm_clock_mhz = query_clock(self.nvml_get_clock_info, NVML_CLOCK_SM);
        let mem_clock_mhz = query_clock(self.nvml_get_clock_info, NVML_CLOCK_MEM);
        let max_sm_clock_mhz = query_clock(self.nvml_get_max_clock_info, NVML_CLOCK_SM);
        let max_mem_clock_mhz = query_clock(self.nvml_get_max_clock_info, NVML_CLOCK_MEM);

        let throttle_reasons_mask = self
            .nvml_get_event_reasons
            .and_then(|f| {
                let mut mask = 0u64;
                let rc = unsafe { f(self.device, &mut mask) };
                if rc == 0 { Some(mask) } else { None }
            })
            .or_else(|| {
                let f = self.nvml_get_throttle_reasons?;
                let mut mask = 0u64;
                let rc = unsafe { f(self.device, &mut mask) };
                if rc == 0 { Some(mask) } else { None }
            });
        let throttle_reasons = throttle_reasons_mask
            .map(decode_nvml_throttle_reasons)
            .unwrap_or_default();

        let temp_c = self.nvml_get_temperature.and_then(|f| {
            let mut t: libc::c_uint = 0;
            let rc = unsafe { f(self.device, NVML_TEMPERATURE_GPU, &mut t) };
            if rc == 0 { Some(t) } else { None }
        });

        let mut vram_pair: Option<(u64, u64)> = None;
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
                vram_pair = Some((mem.used >> 20, mem.total >> 20));
            }
        }
        if vram_pair.is_none()
            && let Some(get_v1) = self.nvml_get_memory_info
        {
            let mut mem = NvmlMemory {
                total: 0,
                free: 0,
                used: 0,
            };
            let rc = unsafe { get_v1(self.device, &mut mem) };
            if rc == 0 && mem.total > 0 {
                vram_pair = Some((mem.used >> 20, mem.total >> 20));
            }
        }

        NvmlTelemetrySnapshot {
            power_w,
            sm_clock_mhz,
            mem_clock_mhz,
            max_sm_clock_mhz,
            max_mem_clock_mhz,
            throttle_reasons_mask,
            throttle_reasons,
            temp_c,
            vram_used_mib: vram_pair.map(|(u, _)| u),
            vram_total_mib: vram_pair.map(|(_, t)| t),
        }
    }
}

impl Drop for NvmlTelemetryReader {
    fn drop(&mut self) {
        unsafe {
            (self.nvml_shutdown)();
            libc::dlclose(self.lib);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{NvmlTelemetryReader, decode_nvml_throttle_reasons};

    #[test]
    fn decode_nvml_throttle_reasons_covers_all_documented_bits() {
        assert!(decode_nvml_throttle_reasons(0).is_empty());
        assert_eq!(decode_nvml_throttle_reasons(0x001), vec!["gpu_idle"]);
        assert_eq!(
            decode_nvml_throttle_reasons(0x004 | 0x020 | 0x080),
            vec![
                "sw_power_cap",
                "sw_thermal_slowdown",
                "hw_power_brake_slowdown",
            ]
        );
        assert_eq!(
            decode_nvml_throttle_reasons(0x1ff),
            vec![
                "gpu_idle",
                "applications_clocks_setting",
                "sw_power_cap",
                "hw_slowdown",
                "sync_boost",
                "sw_thermal_slowdown",
                "hw_thermal_slowdown",
                "hw_power_brake_slowdown",
                "display_clock_setting",
            ]
        );
    }

    #[test]
    fn nvml_telemetry_reader_best_effort_live_smoke() {
        if let Some(reader) = NvmlTelemetryReader::open(0) {
            let snap = reader.sample();
            if let Some(total) = snap.vram_total_mib {
                assert!(total > 0);
            }
            if let Some(sm) = snap.sm_clock_mhz {
                assert!(sm > 0);
            }
            if let Some(temp) = snap.temp_c {
                assert!(temp < 130);
            }
            if let Some(mask) = snap.throttle_reasons_mask {
                assert_eq!(snap.throttle_reasons, decode_nvml_throttle_reasons(mask));
            }
        }
    }
}
