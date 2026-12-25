use caldera_hal::{futex_wait, futex_wait_timeout};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

pub const MAX_UMWAIT_US: u64 = 20;
pub const UMWAIT_CTRL_C02: u32 = 0;
pub const MWAITX_ECX_TIMER_ENABLE: u32 = 0x2;
const MWAITX_EAX_HINT_C1: u32 = 0x0;
const MAX_ACTIVE_FUTEX_TIMEOUT_NS: u64 = 5_000_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaitOutcome {
    Immediate,
    Umwait,
    Mwaitx,
    Futex,
}

#[cfg(target_arch = "x86_64")]
#[inline]
pub fn rdtsc() -> u64 {
    unsafe { std::arch::x86_64::_rdtsc() }
}

#[cfg(not(target_arch = "x86_64"))]
#[inline]
pub fn rdtsc() -> u64 {
    0
}

pub fn has_waitpkg() -> bool {
    static WAITPKG: OnceLock<bool> = OnceLock::new();
    *WAITPKG.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            let max_leaf = std::arch::x86_64::__cpuid(0).eax;
            if max_leaf < 7 {
                return false;
            }
            let leaf7 = std::arch::x86_64::__cpuid_count(7, 0);
            (leaf7.ecx & (1 << 5)) != 0
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}

pub fn has_mwaitx() -> bool {
    static MWAITX: OnceLock<bool> = OnceLock::new();
    *MWAITX.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            let max_ext = std::arch::x86_64::__cpuid(0x8000_0000).eax;
            if max_ext < 0x8000_0001 {
                return false;
            }
            let ext1 = std::arch::x86_64::__cpuid(0x8000_0001);
            (ext1.ecx & (1 << 29)) != 0
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}

pub fn tsc_ticks_per_us() -> u64 {
    static TICKS_PER_US: OnceLock<u64> = OnceLock::new();
    *TICKS_PER_US.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            let max_leaf = std::arch::x86_64::__cpuid(0).eax;
            if max_leaf >= 0x15 {
                let leaf15 = std::arch::x86_64::__cpuid(0x15);
                if leaf15.eax != 0 && leaf15.ebx != 0 && leaf15.ecx != 0 {
                    let hz = (leaf15.ecx as u64)
                        .saturating_mul(leaf15.ebx as u64)
                        .checked_div(leaf15.eax as u64)
                        .unwrap_or(0);
                    let per_us = hz / 1_000_000;
                    if per_us > 0 {
                        return per_us;
                    }
                }
            }
            if max_leaf >= 0x16 {
                let leaf16 = std::arch::x86_64::__cpuid(0x16);
                let base_mhz = (leaf16.eax & 0xffff) as u64;
                if base_mhz > 0 {
                    return base_mhz;
                }
            }
            let t0 = Instant::now();
            let c0 = rdtsc();
            std::thread::sleep(Duration::from_millis(2));
            let c1 = rdtsc();
            let elapsed_us = t0.elapsed().as_micros() as u64;
            if let Some(rate) = c1.wrapping_sub(c0).checked_div(elapsed_us)
                && rate > 0
            {
                return rate;
            }
            3_000
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            1
        }
    })
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn umonitor_ptr(addr: *const u8) {
    unsafe {
        std::arch::asm!(
            ".byte 0xf3, 0x0f, 0xae, 0xf0",
            in("rax") addr,
            options(nostack, preserves_flags),
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn umwait_c02_deadline(deadline: u64) -> bool {
    let lo = deadline as u32;
    let hi = (deadline >> 32) as u32;
    let timed_out: u8;
    unsafe {
        std::arch::asm!(
            ".byte 0xf2, 0x0f, 0xae, 0xf1",
            "setc {out}",
            in("ecx") UMWAIT_CTRL_C02,
            in("eax") lo,
            in("edx") hi,
            out = out(reg_byte) timed_out,
            options(nostack),
        );
    }
    timed_out != 0
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn monitorx_ptr(addr: *const u8) {
    unsafe {
        std::arch::asm!(
            ".byte 0x0f, 0x01, 0xfa",
            in("rax") addr,
            in("ecx") 0u32,
            in("edx") 0u32,
            options(nostack, preserves_flags),
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn mwaitx_timed(timeout_tsc: u32) {
    unsafe {
        std::arch::asm!(
            "xchg rbx, {tmp}",
            ".byte 0x0f, 0x01, 0xfb",
            "xchg rbx, {tmp}",
            tmp = inout(reg) (timeout_tsc as u64) => _,
            in("eax") MWAITX_EAX_HINT_C1,
            in("ecx") MWAITX_ECX_TIMER_ENABLE,
            options(nostack),
        );
    }
}

struct SleepCounterGuard<'a>(&'a AtomicU32);

impl Drop for SleepCounterGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

#[inline]
fn try_umwait_c02(
    atom: &AtomicU32,
    expected: u32,
    max_umwait_us: u64,
    umwait_max_tsc: Option<u32>,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        let clamped_us = max_umwait_us.min(MAX_UMWAIT_US);
        if clamped_us > 0 && has_waitpkg() {
            let budget_tsc = clamped_us.saturating_mul(tsc_ticks_per_us());
            let step_cap = umwait_max_tsc
                .map(|v| v as u64)
                .filter(|&v| v > 0)
                .unwrap_or(budget_tsc)
                .min(budget_tsc);
            let end_tsc = rdtsc().wrapping_add(budget_tsc);
            loop {
                let now = rdtsc();
                let remaining = end_tsc.wrapping_sub(now) as i64;
                if remaining <= 0 {
                    break;
                }
                unsafe {
                    umonitor_ptr(atom as *const AtomicU32 as *const u8);
                }
                if atom.load(Ordering::Acquire) != expected {
                    return true;
                }
                let step = (remaining as u64).min(step_cap);
                let deadline = now.wrapping_add(step);
                let _ = unsafe { umwait_c02_deadline(deadline) };
                if atom.load(Ordering::Acquire) != expected {
                    return true;
                }
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (atom, expected, max_umwait_us, umwait_max_tsc);
    false
}

#[inline]
fn try_mwaitx(
    atom: &AtomicU32,
    expected: u32,
    max_umwait_us: u64,
    umwait_max_tsc: Option<u32>,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        let clamped_us = max_umwait_us.min(MAX_UMWAIT_US);
        if clamped_us > 0 && !has_waitpkg() && has_mwaitx() {
            let budget_tsc = clamped_us.saturating_mul(tsc_ticks_per_us());
            let step_cap = umwait_max_tsc
                .map(|v| v as u64)
                .filter(|&v| v > 0)
                .unwrap_or(budget_tsc)
                .min(budget_tsc)
                .min(u32::MAX as u64);
            let end_tsc = rdtsc().wrapping_add(budget_tsc);
            loop {
                let now = rdtsc();
                let remaining = end_tsc.wrapping_sub(now) as i64;
                if remaining <= 0 {
                    break;
                }
                unsafe {
                    monitorx_ptr(atom as *const AtomicU32 as *const u8);
                }
                if atom.load(Ordering::Acquire) != expected {
                    return true;
                }
                let step = (remaining as u64).min(step_cap).min(u32::MAX as u64) as u32;
                if step == 0 {
                    break;
                }
                unsafe {
                    mwaitx_timed(step);
                }
                if atom.load(Ordering::Acquire) != expected {
                    return true;
                }
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (atom, expected, max_umwait_us, umwait_max_tsc);
    false
}

#[inline]
fn try_user_wait(
    atom: &AtomicU32,
    expected: u32,
    max_umwait_us: u64,
    umwait_max_tsc: Option<u32>,
) -> Option<WaitOutcome> {
    if try_umwait_c02(atom, expected, max_umwait_us, umwait_max_tsc) {
        return Some(WaitOutcome::Umwait);
    }
    if try_mwaitx(atom, expected, max_umwait_us, umwait_max_tsc) {
        return Some(WaitOutcome::Mwaitx);
    }
    None
}

pub fn wait_until_ne_umwait_futex(
    atom: &AtomicU32,
    expected: u32,
    sleeping_counter: Option<&AtomicU32>,
    max_umwait_us: u64,
    umwait_max_tsc: Option<u32>,
) -> WaitOutcome {
    if atom.load(Ordering::Acquire) != expected {
        return WaitOutcome::Immediate;
    }

    if let Some(outcome) = try_user_wait(atom, expected, max_umwait_us, umwait_max_tsc) {
        return outcome;
    }

    if let Some(counter) = sleeping_counter {
        counter.fetch_add(1, Ordering::SeqCst);
        let _guard = SleepCounterGuard(counter);
        while atom.load(Ordering::SeqCst) == expected {
            futex_wait(atom, expected);
            if atom.load(Ordering::Acquire) != expected {
                return WaitOutcome::Futex;
            }
            if let Some(outcome) = try_user_wait(atom, expected, max_umwait_us, umwait_max_tsc) {
                return outcome;
            }
        }
    } else {
        while atom.load(Ordering::Acquire) == expected {
            futex_wait(atom, expected);
            if atom.load(Ordering::Acquire) != expected {
                return WaitOutcome::Futex;
            }
            if let Some(outcome) = try_user_wait(atom, expected, max_umwait_us, umwait_max_tsc) {
                return outcome;
            }
        }
    }
    WaitOutcome::Futex
}

#[allow(clippy::too_many_arguments)]
pub fn wait_until_ne_umwait_futex_active(
    atom: &AtomicU32,
    stop: &AtomicU32,
    expected: u32,
    sleeping_counter: Option<&AtomicU32>,
    max_umwait_us: u64,
    umwait_max_tsc: Option<u32>,
    wake_state: &AtomicU32,
    active_window_refs: &AtomicU32,
    active_futex_timeout_ns: u64,
) -> WaitOutcome {
    if atom.load(Ordering::Acquire) != expected || stop.load(Ordering::Acquire) != 0 {
        return WaitOutcome::Immediate;
    }

    if let Some(outcome) = try_user_wait(atom, expected, max_umwait_us, umwait_max_tsc) {
        return outcome;
    }

    let base_timeout_ns = active_futex_timeout_ns.max(10_000);
    let mut cur_timeout_ns = base_timeout_ns;

    if let Some(counter) = sleeping_counter {
        counter.fetch_add(1, Ordering::SeqCst);
        let _guard = SleepCounterGuard(counter);
        while atom.load(Ordering::SeqCst) == expected && stop.load(Ordering::SeqCst) == 0 {
            if active_window_refs.load(Ordering::SeqCst) > 0 {
                futex_wait_timeout(atom, expected, cur_timeout_ns);
                cur_timeout_ns = cur_timeout_ns
                    .saturating_mul(2)
                    .min(MAX_ACTIVE_FUTEX_TIMEOUT_NS);
            } else {
                let ws = wake_state.load(Ordering::SeqCst);
                if active_window_refs.load(Ordering::SeqCst) > 0 {
                    continue;
                }
                if atom.load(Ordering::SeqCst) != expected || stop.load(Ordering::SeqCst) != 0 {
                    return WaitOutcome::Futex;
                }
                futex_wait(wake_state, ws);
                cur_timeout_ns = base_timeout_ns;
            }
            if atom.load(Ordering::Acquire) != expected || stop.load(Ordering::Acquire) != 0 {
                return WaitOutcome::Futex;
            }
            if cur_timeout_ns <= 160_000
                && let Some(outcome) = try_user_wait(atom, expected, max_umwait_us, umwait_max_tsc)
            {
                return outcome;
            }
        }
    } else {
        while atom.load(Ordering::Acquire) == expected && stop.load(Ordering::Acquire) == 0 {
            if active_window_refs.load(Ordering::SeqCst) > 0 {
                futex_wait_timeout(atom, expected, cur_timeout_ns);
                cur_timeout_ns = cur_timeout_ns
                    .saturating_mul(2)
                    .min(MAX_ACTIVE_FUTEX_TIMEOUT_NS);
            } else {
                let ws = wake_state.load(Ordering::SeqCst);
                if active_window_refs.load(Ordering::SeqCst) > 0 {
                    continue;
                }
                if atom.load(Ordering::SeqCst) != expected || stop.load(Ordering::SeqCst) != 0 {
                    return WaitOutcome::Futex;
                }
                futex_wait(wake_state, ws);
                cur_timeout_ns = base_timeout_ns;
            }
            if atom.load(Ordering::Acquire) != expected || stop.load(Ordering::Acquire) != 0 {
                return WaitOutcome::Futex;
            }
            if cur_timeout_ns <= 160_000
                && let Some(outcome) = try_user_wait(atom, expected, max_umwait_us, umwait_max_tsc)
            {
                return outcome;
            }
        }
    }
    WaitOutcome::Futex
}
