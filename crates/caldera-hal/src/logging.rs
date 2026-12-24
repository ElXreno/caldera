use serde::{Deserialize, Serialize};
use std::io::{self, Write};
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LogLevel {
    Warn = 0,
    Info = 1,
    Debug = 2,
}

impl LogLevel {
    pub const fn as_str(self) -> &'static str {
        match self {
            LogLevel::Warn => "warn",
            LogLevel::Info => "info",
            LogLevel::Debug => "debug",
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            LogLevel::Warn => "WARN",
            LogLevel::Info => "INFO",
            LogLevel::Debug => "DEBUG",
        }
    }

    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "warn" | "warning" => Ok(LogLevel::Warn),
            "info" => Ok(LogLevel::Info),
            "debug" => Ok(LogLevel::Debug),
            other => Err(format!(
                "invalid --log-level '{other}' (expected warn, info, or debug)"
            )),
        }
    }

    fn from_u8(v: u8) -> Self {
        match v {
            0 => LogLevel::Warn,
            2 => LogLevel::Debug,
            _ => LogLevel::Info,
        }
    }
}

static GLOBAL_LOG_LEVEL: AtomicU8 = AtomicU8::new(LogLevel::Info as u8);

pub fn set_log_level(level: LogLevel) {
    GLOBAL_LOG_LEVEL.store(level as u8, Ordering::Release);
}

pub fn log_level() -> LogLevel {
    LogLevel::from_u8(GLOBAL_LOG_LEVEL.load(Ordering::Acquire))
}

pub fn log_enabled(level: LogLevel) -> bool {
    (level as u8) <= GLOBAL_LOG_LEVEL.load(Ordering::Acquire)
}

pub fn format_utc_timestamp(now: SystemTime) -> String {
    let dur = now.duration_since(UNIX_EPOCH).unwrap_or_default();
    let secs = dur.as_secs();
    let millis = dur.subsec_millis();
    let days = (secs / 86_400) as i64;
    let (year, month, day) = civil_from_days(days);
    let rem = secs % 86_400;
    let hour = rem / 3600;
    let min = (rem % 3600) / 60;
    let sec = rem % 60;
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{min:02}:{sec:02}.{millis:03}Z")
}

pub fn format_log_record(level: LogLevel, target: &str, msg: &str, now: SystemTime) -> String {
    let ts = format_utc_timestamp(now);
    let lbl = level.label();
    format!("{ts} {lbl:<5} [{target}] {msg}")
}

pub fn log_line(level: LogLevel, target: &str, msg: &str) {
    if !log_enabled(level) {
        return;
    }
    let line = format_log_record(level, target, msg, SystemTime::now());
    let mut err = io::stderr().lock();
    let _ = writeln!(err, "{line}");
}

pub fn log_warn(target: &str, msg: &str) {
    log_line(LogLevel::Warn, target, msg);
}

pub fn log_info(target: &str, msg: &str) {
    log_line(LogLevel::Info, target, msg);
}

pub fn log_debug(target: &str, msg: &str) {
    log_line(LogLevel::Debug, target, msg);
}

fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    (year, m as u32, d as u32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn log_level_parsing_and_timestamp_formatting() {
        assert_eq!(LogLevel::parse("warn").unwrap(), LogLevel::Warn);
        assert_eq!(LogLevel::parse("WARNING").unwrap(), LogLevel::Warn);
        assert_eq!(LogLevel::parse("info").unwrap(), LogLevel::Info);
        assert_eq!(LogLevel::parse("Debug").unwrap(), LogLevel::Debug);
        assert!(LogLevel::parse("trace").is_err());

        let t = UNIX_EPOCH + Duration::from_millis(1_700_000_000_123);
        assert_eq!(format_utc_timestamp(t), "2023-11-14T22:13:20.123Z");
        let rec = format_log_record(LogLevel::Info, "req", "POST /v1/messages 200", t);
        assert_eq!(
            rec,
            "2023-11-14T22:13:20.123Z INFO  [req] POST /v1/messages 200"
        );
    }
}
