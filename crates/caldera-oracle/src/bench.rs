use crate::profile_diff::{NvmlBenchSummary, NvmlSnapshotReport};
use crate::{BenchReport, OracleError};
use caldera_hal::{EnergyMeter, EnergySample, NvmlTelemetryReader, NvmlTelemetrySnapshot};
use serde::{Deserialize, Serialize};
use std::fs;
use std::time::{Duration, Instant};

pub fn nvml_snapshot_to_report(snap: NvmlTelemetrySnapshot) -> NvmlSnapshotReport {
    NvmlSnapshotReport {
        power_w: snap.power_w,
        sm_clock_mhz: snap.sm_clock_mhz,
        max_sm_clock_mhz: snap.max_sm_clock_mhz,
        mem_clock_mhz: snap.mem_clock_mhz,
        max_mem_clock_mhz: snap.max_mem_clock_mhz,
        temp_c: snap.temp_c,
        vram_used_mib: snap.vram_used_mib,
        vram_total_mib: snap.vram_total_mib,
        throttle_reasons_mask: snap.throttle_reasons_mask,
        throttle_reasons: snap
            .throttle_reasons
            .into_iter()
            .map(str::to_string)
            .collect(),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ZswapSource {
    DebugfsStoredPages,
    ProcMeminfoZswapped,
    CgroupMemoryStatZswapped,
    ProcVmstatZswpout,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ZswapReading {
    pub pages: i64,
    pub source: ZswapSource,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProcCpuTicks {
    pub utime: u64,
    pub stime: u64,
    pub clk_tck: u64,
}

impl ProcCpuTicks {
    pub fn total_ticks(&self) -> u64 {
        self.utime.saturating_add(self.stime)
    }
}

pub fn system_page_size() -> u64 {
    let v = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if v > 0 { v as u64 } else { 4096 }
}

pub fn system_clk_tck() -> u64 {
    let v = unsafe { libc::sysconf(libc::_SC_CLK_TCK) };
    if v > 0 { v as u64 } else { 100 }
}

pub fn parse_zswap_pages_from_meminfo(raw: &str, page_size: u64) -> Option<i64> {
    let ps = page_size.max(1);
    for line in raw.lines() {
        let mut it = line.split_whitespace();
        let Some(key) = it.next() else { continue };
        if key == "Zswapped:"
            && let Some(val) = it.next()
            && let Ok(kib) = val.parse::<u64>()
        {
            let pages = kib.saturating_mul(1024) / ps;
            return i64::try_from(pages).ok();
        }
    }
    None
}

pub fn parse_zswap_pages_from_cgroup_stat(raw: &str, page_size: u64) -> Option<i64> {
    let ps = page_size.max(1);
    for line in raw.lines() {
        let mut it = line.split_whitespace();
        let Some(key) = it.next() else { continue };
        if key == "zswapped"
            && let Some(val) = it.next()
            && let Ok(bytes) = val.parse::<u64>()
        {
            return i64::try_from(bytes / ps).ok();
        }
    }
    None
}

pub fn parse_zswap_pages_from_vmstat(raw: &str) -> Option<i64> {
    for line in raw.lines() {
        let mut it = line.split_whitespace();
        let Some(key) = it.next() else { continue };
        if key == "zswpout"
            && let Some(val) = it.next()
            && let Ok(pages) = val.parse::<i64>()
        {
            return Some(pages);
        }
    }
    None
}

pub fn read_zswap_pages() -> Option<ZswapReading> {
    if let Ok(raw) = fs::read_to_string("/sys/kernel/debug/zswap/stored_pages")
        && let Ok(pages) = raw.trim().parse::<i64>()
    {
        return Some(ZswapReading {
            pages,
            source: ZswapSource::DebugfsStoredPages,
        });
    }
    let ps = system_page_size();
    if let Ok(raw) = fs::read_to_string("/proc/meminfo")
        && let Some(pages) = parse_zswap_pages_from_meminfo(&raw, ps)
    {
        return Some(ZswapReading {
            pages,
            source: ZswapSource::ProcMeminfoZswapped,
        });
    }
    if let Ok(raw) = fs::read_to_string("/sys/fs/cgroup/memory.stat")
        && let Some(pages) = parse_zswap_pages_from_cgroup_stat(&raw, ps)
    {
        return Some(ZswapReading {
            pages,
            source: ZswapSource::CgroupMemoryStatZswapped,
        });
    }
    if let Ok(raw) = fs::read_to_string("/proc/vmstat")
        && let Some(pages) = parse_zswap_pages_from_vmstat(&raw)
    {
        return Some(ZswapReading {
            pages,
            source: ZswapSource::ProcVmstatZswpout,
        });
    }
    None
}

pub fn parse_proc_stat_ticks(raw: &str) -> Option<(u64, u64)> {
    let (_, after_comm) = raw.rsplit_once(')')?;
    let mut fields = after_comm.split_whitespace();
    let utime = fields.nth(11)?.parse::<u64>().ok()?;
    let stime = fields.next()?.parse::<u64>().ok()?;
    Some((utime, stime))
}

pub fn read_self_cpu_ticks() -> Option<ProcCpuTicks> {
    let raw = fs::read_to_string("/proc/self/stat").ok()?;
    let (utime, stime) = parse_proc_stat_ticks(&raw)?;
    Some(ProcCpuTicks {
        utime,
        stime,
        clk_tck: system_clk_tck(),
    })
}

pub fn parse_vm_hwm_kib(raw: &str) -> Option<u64> {
    for line in raw.lines() {
        let mut it = line.split_whitespace();
        let Some(key) = it.next() else { continue };
        if key == "VmHWM:"
            && let Some(val) = it.next()
            && let Ok(kib) = val.parse::<u64>()
        {
            return Some(kib);
        }
    }
    None
}

pub fn read_self_vm_hwm_kib() -> Option<u64> {
    let raw = fs::read_to_string("/proc/self/status").ok()?;
    parse_vm_hwm_kib(&raw)
}

pub fn parse_smaps_rollup_ram_kib(raw: &str) -> Option<u64> {
    let mut rss: Option<u64> = None;
    for line in raw.lines() {
        let mut it = line.split_whitespace();
        let Some(key) = it.next() else { continue };
        if key == "Pss:"
            && let Some(val) = it.next()
            && let Ok(kib) = val.parse::<u64>()
        {
            return Some(kib);
        }
        if key == "Rss:"
            && let Some(val) = it.next()
            && let Ok(kib) = val.parse::<u64>()
        {
            rss = Some(kib);
        }
    }
    rss
}

pub fn read_self_ram_kib() -> Option<u64> {
    if let Ok(raw) = fs::read_to_string("/proc/self/smaps_rollup")
        && let Some(kib) = parse_smaps_rollup_ram_kib(&raw)
    {
        return Some(kib);
    }
    read_self_vm_hwm_kib()
}

pub fn compute_host_cpu_pct(start: ProcCpuTicks, end: ProcCpuTicks, wall: Duration) -> f64 {
    let wall_secs = wall.as_secs_f64();
    if wall_secs <= 0.0 || end.clk_tck == 0 {
        return 0.0;
    }
    let delta_ticks = end.total_ticks().saturating_sub(start.total_ticks());
    let cpu_secs = delta_ticks as f64 / end.clk_tck as f64;
    normalize_f64((cpu_secs / wall_secs) * 100.0)
}

fn normalize_f64(v: f64) -> f64 {
    if !v.is_finite() || v == 0.0 { 0.0 } else { v }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchConfig {
    pub device: String,
    pub cc: String,
    pub prefill_tokens: usize,
}

#[derive(Debug, Clone)]
pub struct DeterministicBenchInput {
    pub prefill_duration: Duration,
    pub decode_duration: Duration,
    pub decode_tokens: usize,
    pub start_cpu: ProcCpuTicks,
    pub end_cpu: ProcCpuTicks,
    pub start_zswap_pages: Option<i64>,
    pub end_zswap_pages: Option<i64>,
    pub vram_peak_mib: u64,
    pub ram_peak_mib: u64,
    pub energy_joules: Option<f64>,
    pub expert_vram_hit_pct: f64,
    pub oracle_kl_div: Option<f64>,
}

pub struct BenchRunner {
    config: BenchConfig,
    start_wall: Instant,
    first_token_at: Option<Instant>,
    start_cpu: Option<ProcCpuTicks>,
    start_zswap: Option<ZswapReading>,
    energy_meter: Option<EnergyMeter>,
    start_energy: Option<EnergySample>,
    steady_start_energy: Option<EnergySample>,
    nvml_reader: Option<NvmlTelemetryReader>,
    nvml_post_warmup: Option<NvmlSnapshotReport>,
    nvml_post_prefill: Option<NvmlSnapshotReport>,
    decode_tokens: usize,
    vram_peak_mib: u64,
    ram_peak_mib: u64,
    energy_joules: Option<f64>,
    expert_hits: u64,
    expert_misses: u64,
    expert_hit_pct_override: Option<f64>,
    oracle_kl_div: Option<f64>,
}

impl BenchRunner {
    pub fn start(config: BenchConfig) -> Self {
        let initial_ram_mib = read_self_ram_kib().map(|k| k / 1024).unwrap_or(0);
        let energy_meter = Some(EnergyMeter::open_best_effort(0));
        let gpu_active = !config.cc.eq_ignore_ascii_case("cpu")
            && !config.device.to_ascii_lowercase().starts_with("cpu");
        let nvml_reader = if gpu_active {
            NvmlTelemetryReader::open(0)
        } else {
            None
        };
        let nvml_post_warmup = nvml_reader
            .as_ref()
            .map(|r| nvml_snapshot_to_report(r.sample()));
        Self {
            config,
            start_wall: Instant::now(),
            first_token_at: None,
            start_cpu: read_self_cpu_ticks(),
            start_zswap: read_zswap_pages(),
            start_energy: energy_meter.as_ref().map(EnergyMeter::sample),
            energy_meter,
            steady_start_energy: None,
            nvml_reader,
            nvml_post_warmup,
            nvml_post_prefill: None,
            decode_tokens: 0,
            vram_peak_mib: 0,
            ram_peak_mib: initial_ram_mib,
            energy_joules: None,
            expert_hits: 0,
            expert_misses: 0,
            expert_hit_pct_override: None,
            oracle_kl_div: None,
        }
    }

    pub fn mark_first_token(&mut self) {
        if self.first_token_at.is_none() {
            self.first_token_at = Some(Instant::now());
            self.steady_start_energy = self.energy_meter.as_ref().map(EnergyMeter::sample);
            self.nvml_post_prefill = self
                .nvml_reader
                .as_ref()
                .map(|r| nvml_snapshot_to_report(r.sample()));
        }
    }

    pub fn record_decode_token(&mut self) {
        self.record_decode_tokens(1);
    }

    pub fn record_decode_tokens(&mut self, count: usize) {
        if self.first_token_at.is_none() && count > 0 {
            self.first_token_at = Some(Instant::now());
            self.steady_start_energy = self.energy_meter.as_ref().map(EnergyMeter::sample);
            self.nvml_post_prefill = self
                .nvml_reader
                .as_ref()
                .map(|r| nvml_snapshot_to_report(r.sample()));
        }
        self.decode_tokens += count;
    }

    pub fn record_vram_peak_mib(&mut self, mib: u64) {
        self.vram_peak_mib = self.vram_peak_mib.max(mib);
    }

    pub fn record_ram_peak_mib(&mut self, mib: u64) {
        self.ram_peak_mib = self.ram_peak_mib.max(mib);
    }

    pub fn record_energy_joules(&mut self, joules: f64) {
        self.energy_joules = Some(joules);
    }

    pub fn record_expert_cache_counts(&mut self, vram_hits: u64, cpu_misses: u64) {
        self.expert_hits += vram_hits;
        self.expert_misses += cpu_misses;
    }

    pub fn set_expert_vram_hit_pct(&mut self, pct: f64) {
        self.expert_hit_pct_override = Some(pct);
    }

    pub fn set_oracle_kl_div(&mut self, kl: f64) {
        self.oracle_kl_div = Some(kl);
    }

    pub fn zswap_source(&self) -> Option<ZswapSource> {
        self.start_zswap.map(|z| z.source)
    }

    pub fn finish(self) -> BenchReport {
        self.finish_with_nvml().0
    }

    pub fn finish_with_nvml(self) -> (BenchReport, Option<NvmlBenchSummary>, Duration) {
        let end_wall = Instant::now();
        let nvml_post_decode = self
            .nvml_reader
            .as_ref()
            .map(|r| nvml_snapshot_to_report(r.sample()));
        let steady_energy = self.energy_meter.as_ref().and_then(|meter| {
            let s0 = self.steady_start_energy.or(self.start_energy)?;
            Some(meter.elapsed_energy(&s0))
        });
        let end_cpu = read_self_cpu_ticks();
        let end_zswap = read_zswap_pages();
        let end_ram_mib = read_self_ram_kib().map(|k| k / 1024).unwrap_or(0);

        let total_wall = end_wall.saturating_duration_since(self.start_wall);
        let prefill_duration = self
            .first_token_at
            .map(|t| t.saturating_duration_since(self.start_wall))
            .unwrap_or(total_wall);
        let decode_duration = self
            .first_token_at
            .map(|t| end_wall.saturating_duration_since(t))
            .unwrap_or(Duration::ZERO);

        let expert_vram_hit_pct = if let Some(ov) = self.expert_hit_pct_override {
            ov
        } else {
            let total = self.expert_hits + self.expert_misses;
            if total > 0 {
                (self.expert_hits as f64 / total as f64) * 100.0
            } else {
                0.0
            }
        };

        let (start_z, end_z) = match (self.start_zswap, end_zswap) {
            (Some(a), Some(b)) if a.source == b.source => (Some(a.pages), Some(b.pages)),
            _ => (None, None),
        };

        let energy_joules = self
            .energy_joules
            .or_else(|| steady_energy.and_then(|e| e.total_joules));
        let decode_secs = decode_duration.as_secs_f64();
        let decode_avg_power_w = steady_energy
            .and_then(|e| e.gpu_joules)
            .filter(|j| j.is_finite() && *j >= 0.0 && decode_secs > 0.0)
            .map(|j| normalize_f64(j / decode_secs))
            .or_else(|| nvml_post_decode.as_ref().and_then(|s| s.power_w));
        let post_prefill = self.nvml_post_prefill.or(self.nvml_post_warmup);
        let nvml_summary =
            NvmlBenchSummary::from_snapshots(post_prefill, nvml_post_decode, decode_avg_power_w);

        let fallback_ticks = ProcCpuTicks {
            utime: 0,
            stime: 0,
            clk_tck: system_clk_tck(),
        };
        let input = DeterministicBenchInput {
            prefill_duration,
            decode_duration,
            decode_tokens: self.decode_tokens,
            start_cpu: self.start_cpu.unwrap_or(fallback_ticks),
            end_cpu: end_cpu.unwrap_or(fallback_ticks),
            start_zswap_pages: start_z,
            end_zswap_pages: end_z,
            vram_peak_mib: self.vram_peak_mib,
            ram_peak_mib: self.ram_peak_mib.max(end_ram_mib),
            energy_joules,
            expert_vram_hit_pct,
            oracle_kl_div: self.oracle_kl_div,
        };
        let report = Self::from_deterministic(&self.config, &input);
        (report, nvml_summary, decode_duration)
    }

    pub fn from_deterministic(
        config: &BenchConfig,
        input: &DeterministicBenchInput,
    ) -> BenchReport {
        let ttft_ms = normalize_f64(input.prefill_duration.as_nanos() as f64 / 1_000_000.0);
        let prefill_secs = input.prefill_duration.as_secs_f64();
        let prefill_tok_s = if config.prefill_tokens > 0 && prefill_secs > 0.0 {
            normalize_f64(config.prefill_tokens as f64 / prefill_secs)
        } else {
            0.0
        };
        let decode_secs = input.decode_duration.as_secs_f64();
        let (tpot_ms, decode_tok_s) = if input.decode_tokens > 0 && decode_secs > 0.0 {
            let tpot = (input.decode_duration.as_nanos() as f64 / 1_000_000.0)
                / input.decode_tokens as f64;
            let tps = input.decode_tokens as f64 / decode_secs;
            (normalize_f64(tpot), normalize_f64(tps))
        } else {
            (0.0, 0.0)
        };
        let steady_j_per_tok = input.energy_joules.and_then(|j| {
            if input.decode_tokens > 0 && j.is_finite() {
                Some(normalize_f64(j / input.decode_tokens as f64))
            } else {
                None
            }
        });
        let total_wall = input.prefill_duration.saturating_add(input.decode_duration);
        let host_cpu_pct = compute_host_cpu_pct(input.start_cpu, input.end_cpu, total_wall);
        let zswap_delta_pages = match (input.start_zswap_pages, input.end_zswap_pages) {
            (Some(s), Some(e)) => e.saturating_sub(s).max(0),
            _ => 0,
        };
        BenchReport {
            device: config.device.clone(),
            cc: config.cc.clone(),
            ttft_ms,
            tpot_ms,
            decode_tok_s,
            prefill_tok_s,
            steady_j_per_tok,
            vram_peak_mib: input.vram_peak_mib,
            ram_peak_mib: input.ram_peak_mib,
            zswap_delta_pages,
            expert_vram_hit_pct: normalize_f64(input.expert_vram_hit_pct),
            host_cpu_pct,
            oracle_kl_div: input
                .oracle_kl_div
                .filter(|v| v.is_finite())
                .map(normalize_f64),
        }
    }
}

impl BenchReport {
    pub fn to_json(&self) -> Result<String, OracleError> {
        Ok(serde_json::to_string(self)?)
    }

    pub fn to_json_pretty(&self) -> Result<String, OracleError> {
        Ok(serde_json::to_string_pretty(self)?)
    }
}
