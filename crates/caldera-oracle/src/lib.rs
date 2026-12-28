mod bench;
mod golden;
mod profile_diff;
mod verify;

use caldera_core::{CalderaEngine, CapturedTrace, PolicyConfig, capture_cpu_golden_trace};
use caldera_hal::DType;
use serde::{Deserialize, Serialize};
use std::path::Path;
use thiserror::Error;

pub use bench::{
    BenchConfig, BenchRunner, DeterministicBenchInput, ProcCpuTicks, ZswapReading, ZswapSource,
    compute_host_cpu_pct, nvml_snapshot_to_report, parse_proc_stat_ticks,
    parse_smaps_rollup_ram_kib, parse_vm_hwm_kib, parse_zswap_pages_from_cgroup_stat,
    parse_zswap_pages_from_meminfo, parse_zswap_pages_from_vmstat, read_self_cpu_ticks,
    read_self_ram_kib, read_self_vm_hwm_kib, read_zswap_pages, system_clk_tck, system_page_size,
};
pub use golden::{GOLDEN_MAGIC, GOLDEN_VERSION, GoldenTrace, LayerTrace};
pub use profile_diff::{
    ACTIVE_THROTTLE_REASONS, BenchDetailReport, BenchDiffReport, BenchRunConfig, DiffOptions,
    ExpertLayerDelta, ExpertLayerMapEntry, FastPathsReport, GpuPhasesUsPerStep,
    GpuSamplerStatsReport, GrammarStatsReport, LayerGpuTimingEntry, LayerHotspotDiff,
    LoopBreakerStatsReport, MetricDelta, MetricDirection, MetricStatus, MtpStatsReport,
    NvmlBenchSummary, NvmlDiff, NvmlSnapshotReport, PROFILE_SCHEMA_VERSION, ProfileDetailReport,
    RooflineReport, SuffixLookupStatsReport, SummaryVerdict, VheadStatsReport,
    build_profile_detail_report, compare_bench_reports, compute_vram_roofline_gb_s,
    format_diff_table, sanitize_model_id,
};
pub use verify::{
    GoldenParityReport, LayerParityReport, LogitsParityReport, ParityThresholds, topk_overlap,
    verify_golden_trace,
};

#[derive(Debug, Error)]
pub enum OracleError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("engine error: {0}")]
    Engine(#[from] caldera_core::EngineError),
    #[error("invalid golden trace: {0}")]
    InvalidTrace(String),
    #[error("unsupported golden trace version: {0}")]
    UnsupportedVersion(u32),
    #[error("golden trace checksum mismatch: expected {expected:#018x}, stored {stored:#018x}")]
    ChecksumMismatch { expected: u64, stored: u64 },
}

pub fn captured_trace_to_golden(trace: CapturedTrace) -> GoldenTrace {
    GoldenTrace {
        model_id: trace.model_id,
        prompt_tokens: trace.prompt_tokens,
        hidden_size: trace.hidden_size,
        vocab_size: trace.vocab_size,
        layers: trace
            .layers
            .into_iter()
            .map(|l| LayerTrace {
                layer_idx: l.layer_idx,
                hidden_state: l.hidden_state,
                router_logits: l.router_logits,
                topk_ids: l.topk_ids,
            })
            .collect(),
        final_logits: trace.final_logits,
    }
}

pub fn run_mistral5_sequential_oracle(
    model_path: &Path,
    golden_path: &Path,
    tokens: &[u32],
    abl_proj: Option<&Path>,
    lora: Option<&Path>,
    kv_dtype: DType,
    thresholds: &ParityThresholds,
) -> Result<GoldenParityReport, OracleError> {
    {
        let cpu_trace = capture_cpu_golden_trace(model_path, tokens, abl_proj, lora)?;
        let golden = captured_trace_to_golden(cpu_trace);
        golden.save(golden_path)?;
    }
    let reference = GoldenTrace::load(golden_path)?;
    let mut policy = PolicyConfig::default_for(model_path.to_path_buf());
    policy.ctx_size = 4096.max(tokens.len() + 64);
    policy.kv_dtype = kv_dtype;
    policy.abl_proj = abl_proj.map(Path::to_path_buf);
    policy.lora = lora.map(Path::to_path_buf);
    let engine = CalderaEngine::load(policy)?;
    let gpu_trace = engine.capture_prefill_trace(tokens)?;
    let candidate = captured_trace_to_golden(gpu_trace);
    Ok(verify_golden_trace(&reference, &candidate, thresholds))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParityMetrics {
    pub cosine_similarity: f64,
    pub max_abs_err: f64,
    pub rmse: f64,
    pub top1_match: bool,
    pub kl_divergence: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchReport {
    pub device: String,
    pub cc: String,
    pub ttft_ms: f64,
    pub tpot_ms: f64,
    pub decode_tok_s: f64,
    pub prefill_tok_s: f64,
    pub steady_j_per_tok: Option<f64>,
    pub vram_peak_mib: u64,
    pub ram_peak_mib: u64,
    pub zswap_delta_pages: i64,
    pub expert_vram_hit_pct: f64,
    pub host_cpu_pct: f64,
    pub oracle_kl_div: Option<f64>,
}

pub fn compare_tensors(reference: &[f32], candidate: &[f32]) -> ParityMetrics {
    assert_eq!(reference.len(), candidate.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut max_abs = 0.0f64;
    let mut sq_err = 0.0f64;
    let mut top_ref_i = 0usize;
    let mut top_can_i = 0usize;
    let mut top_ref_v = f32::NEG_INFINITY;
    let mut top_can_v = f32::NEG_INFINITY;

    for (i, (&a, &b)) in reference.iter().zip(candidate.iter()).enumerate() {
        let af = a as f64;
        let bf = b as f64;
        dot += af * bf;
        na += af * af;
        nb += bf * bf;
        let d = (af - bf).abs();
        if d.is_nan() || d > max_abs {
            max_abs = d;
        }
        sq_err += d * d;
        if a > top_ref_v {
            top_ref_v = a;
            top_ref_i = i;
        }
        if b > top_can_v {
            top_can_v = b;
            top_can_i = i;
        }
    }
    let denom = na.sqrt() * nb.sqrt();
    let cos = if denom > 0.0 { dot / denom } else { 1.0 };
    let rmse = if !reference.is_empty() {
        (sq_err / reference.len() as f64).sqrt()
    } else {
        0.0
    };
    ParityMetrics {
        cosine_similarity: cos,
        max_abs_err: max_abs,
        rmse,
        top1_match: top_ref_i == top_can_i,
        kl_divergence: None,
    }
}

pub fn logits_kl_divergence(ref_logits: &[f32], cand_logits: &[f32]) -> f64 {
    assert_eq!(ref_logits.len(), cand_logits.len());
    let softmax = |v: &[f32]| -> Vec<f64> {
        let m = v.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let exps: Vec<f64> = v.iter().map(|&x| (x as f64 - m).exp()).collect();
        let s: f64 = exps.iter().sum();
        exps.into_iter().map(|e| (e / s).max(1e-30)).collect()
    };
    let p = softmax(ref_logits);
    let q = softmax(cand_logits);
    p.iter()
        .zip(q.iter())
        .map(|(&pi, &qi)| pi * (pi / qi).ln())
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn sample_trace() -> GoldenTrace {
        GoldenTrace {
            model_id: "qwen3-1.7b-bf16".to_string(),
            prompt_tokens: vec![1, 42, 1337, 99],
            hidden_size: 8,
            vocab_size: 6,
            layers: vec![
                LayerTrace {
                    layer_idx: 0,
                    hidden_state: vec![0.5, -1.25, 2.0, 0.75, -0.5, 1.5, 0.25, -2.0],
                    router_logits: Some(vec![1.2, 0.5, 3.4, -0.8, 2.1, 0.1]),
                    topk_ids: Some(vec![2, 4]),
                },
                LayerTrace {
                    layer_idx: 1,
                    hidden_state: vec![-0.25, 1.75, -0.5, 2.25, 0.125, -1.0, 0.875, 1.125],
                    router_logits: None,
                    topk_ids: None,
                },
            ],
            final_logits: vec![0.1, 4.2, -1.3, 2.5, 0.9, -0.4],
        }
    }

    #[test]
    fn parity_and_kl_exact_for_identical() {
        let a = vec![1.0f32, 2.5, -0.5, 4.0];
        let m = compare_tensors(&a, &a);
        assert!((m.cosine_similarity - 1.0).abs() < 1e-12);
        assert_eq!(m.max_abs_err, 0.0);
        assert!(m.top1_match);
        assert!(logits_kl_divergence(&a, &a).abs() < 1e-12);
    }

    #[test]
    fn golden_trace_binary_roundtrip_and_corruption_detection() {
        let trace = sample_trace();
        let bytes = trace.to_bytes().unwrap();
        assert_eq!(&bytes[..8], &GOLDEN_MAGIC);
        let decoded = GoldenTrace::from_bytes(&bytes).unwrap();
        assert_eq!(decoded, trace);

        let path =
            std::env::temp_dir().join(format!("caldera_golden_test_{}.bin", std::process::id()));
        trace.save(&path).unwrap();
        let loaded = GoldenTrace::load(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(loaded, trace);

        let mut corrupted = bytes.clone();
        corrupted[24] ^= 0x01;
        assert!(matches!(
            GoldenTrace::from_bytes(&corrupted),
            Err(OracleError::ChecksumMismatch { .. })
        ));
    }

    #[test]
    fn verify_golden_trace_pass_and_per_layer_failure_json() {
        let reference = sample_trace();
        let mut near = reference.clone();
        near.layers[0].hidden_state[0] += 1e-4;
        near.final_logits[1] += 5e-4;

        let pass_rep = verify_golden_trace(&reference, &near, &ParityThresholds::bf16());
        assert!(pass_rep.passed);
        assert!(pass_rep.failed_layers.is_empty());
        assert_eq!(pass_rep.layers.len(), 2);
        assert_eq!(pass_rep.layers[0].topk_overlap, Some(1.0));
        assert!(pass_rep.layers[0].kl_divergence.unwrap() < 1e-12);
        assert!(pass_rep.final_logits.as_ref().unwrap().top1_match);

        let json_str = pass_rep.to_json().unwrap();
        let val: serde_json::Value = serde_json::from_str(&json_str).unwrap();
        let l0 = &val["layers"][0];
        assert!(l0.get("cos_sim").is_some());
        assert!(l0.get("max_abs_err").is_some());
        assert!(l0.get("rmse").is_some());
        assert!(l0.get("top1_match").is_some());
        assert!(l0.get("kl_divergence").is_some());
        assert!(l0.get("topk_overlap").is_some());

        let mut bad = reference.clone();
        bad.layers[0].topk_ids = Some(vec![2, 5]);
        bad.layers[1].hidden_state[3] += 1.5;
        bad.final_logits[3] = 10.0;
        let fail_rep = verify_golden_trace(&reference, &bad, &ParityThresholds::bf16());
        assert!(!fail_rep.passed);
        assert_eq!(fail_rep.failed_layers, vec![0, 1]);
        assert_eq!(fail_rep.layers[0].topk_overlap, Some(0.5));
        assert!(!fail_rep.layers[0].passed);
        assert!(!fail_rep.layers[1].passed);
        assert!(!fail_rep.final_logits.as_ref().unwrap().passed);
        assert!(!fail_rep.final_logits.as_ref().unwrap().top1_match);
    }

    #[test]
    fn bench_runner_parsers_live_proc_and_deterministic_json() {
        let stat_line =
            "1234 (caldera (worker) 0) S 1 1 1 0 -1 4194304 10 0 0 0 15 5 0 0 20 0 1 0 100";
        assert_eq!(parse_proc_stat_ticks(stat_line), Some((15, 5)));

        let meminfo =
            "MemTotal:       96000000 kB\nZswap:             4096 kB\nZswapped:         16384 kB\n";
        assert_eq!(parse_zswap_pages_from_meminfo(meminfo, 4096), Some(4096));

        let cgroup_stat = "anon 1000\nzswapped 81920\n";
        assert_eq!(
            parse_zswap_pages_from_cgroup_stat(cgroup_stat, 4096),
            Some(20)
        );

        let vmstat = "pswpin 10\nzswpin 5\nzswpout 42\n";
        assert_eq!(parse_zswap_pages_from_vmstat(vmstat), Some(42));

        let status = "Name:\tcaldera\nVmHWM:\t   65536 kB\nVmRSS:\t   32768 kB\n";
        assert_eq!(parse_vm_hwm_kib(status), Some(65536));
        let smaps = "0000-ffff ---p 0000 00:00 0 [rollup]\nRss:              50492912 kB\nPss:              50492832 kB\n";
        assert_eq!(parse_smaps_rollup_ram_kib(smaps), Some(50492832));

        let live_ticks = read_self_cpu_ticks().unwrap();
        assert!(live_ticks.clk_tck > 0);
        assert!(read_self_vm_hwm_kib().unwrap() > 0);
        assert!(read_self_ram_kib().unwrap() > 0);
        assert!(read_zswap_pages().is_some());

        let cfg = BenchConfig {
            device: "NVIDIA GeForce RTX 5090 Laptop GPU".to_string(),
            cc: "12.0".to_string(),
            prefill_tokens: 1024,
        };
        let det = DeterministicBenchInput {
            prefill_duration: Duration::from_millis(200),
            decode_duration: Duration::from_millis(1000),
            decode_tokens: 160,
            start_cpu: ProcCpuTicks {
                utime: 10,
                stime: 2,
                clk_tck: 100,
            },
            end_cpu: ProcCpuTicks {
                utime: 10,
                stime: 3,
                clk_tck: 100,
            },
            start_zswap_pages: Some(100),
            end_zswap_pages: Some(100),
            vram_peak_mib: 18432,
            ram_peak_mib: 4096,
            energy_joules: Some(400.0),
            expert_vram_hit_pct: 78.5,
            oracle_kl_div: Some(0.00025),
        };
        let rep_a = BenchRunner::from_deterministic(&cfg, &det);
        let rep_b = BenchRunner::from_deterministic(&cfg, &det);
        assert_eq!(rep_a, rep_b);
        assert_eq!(rep_a.to_json().unwrap(), rep_b.to_json().unwrap());
        assert!((rep_a.ttft_ms - 200.0).abs() < 1e-9);
        assert!((rep_a.prefill_tok_s - 5120.0).abs() < 1e-9);
        assert!((rep_a.tpot_ms - 6.25).abs() < 1e-9);
        assert!((rep_a.decode_tok_s - 160.0).abs() < 1e-9);
        assert_eq!(rep_a.steady_j_per_tok, Some(2.5));
        assert_eq!(rep_a.zswap_delta_pages, 0);
        assert!((rep_a.host_cpu_pct - (1.0 / 120.0 * 100.0)).abs() < 1e-6);

        let mut live = BenchRunner::start(cfg);
        live.mark_first_token();
        std::thread::sleep(Duration::from_millis(5));
        live.record_decode_tokens(4);
        live.record_vram_peak_mib(1024);
        live.record_expert_cache_counts(18, 2);
        live.set_oracle_kl_div(0.0);
        let live_rep = live.finish();
        assert_eq!(live_rep.vram_peak_mib, 1024);
        assert!(live_rep.ram_peak_mib >= 1);
        assert!((live_rep.expert_vram_hit_pct - 90.0).abs() < 1e-9);
        assert!(live_rep.decode_tok_s > 0.0);
        assert!(live_rep.host_cpu_pct >= 0.0);
        let live_json = live_rep.to_json().unwrap();
        let val: serde_json::Value = serde_json::from_str(&live_json).unwrap();
        for key in [
            "device",
            "cc",
            "ttft_ms",
            "tpot_ms",
            "decode_tok_s",
            "prefill_tok_s",
            "steady_j_per_tok",
            "vram_peak_mib",
            "ram_peak_mib",
            "zswap_delta_pages",
            "expert_vram_hit_pct",
            "host_cpu_pct",
            "oracle_kl_div",
        ] {
            assert!(val.get(key).is_some(), "missing BenchReport key {key}");
        }
        let parsed: BenchReport = serde_json::from_str(&live_json).unwrap();
        assert_eq!(parsed.device, live_rep.device);
        assert_eq!(parsed.cc, live_rep.cc);
        assert_eq!(parsed.vram_peak_mib, live_rep.vram_peak_mib);
        assert_eq!(parsed.ram_peak_mib, live_rep.ram_peak_mib);
        assert_eq!(parsed.zswap_delta_pages, live_rep.zswap_delta_pages);
        assert!((parsed.ttft_ms - live_rep.ttft_ms).abs() < 1e-9);
        assert!((parsed.tpot_ms - live_rep.tpot_ms).abs() < 1e-9);
        assert!(
            (parsed.decode_tok_s - live_rep.decode_tok_s).abs()
                <= live_rep.decode_tok_s.abs() * 1e-12 + 1e-9
        );
        assert!(
            (parsed.prefill_tok_s - live_rep.prefill_tok_s).abs()
                <= live_rep.prefill_tok_s.abs() * 1e-12 + 1e-9
        );
        assert!((parsed.expert_vram_hit_pct - live_rep.expert_vram_hit_pct).abs() < 1e-9);
        assert!((parsed.host_cpu_pct - live_rep.host_cpu_pct).abs() < 1e-9);
        assert_eq!(parsed.oracle_kl_div, live_rep.oracle_kl_div);
        match (parsed.steady_j_per_tok, live_rep.steady_j_per_tok) {
            (Some(a), Some(b)) => assert!((a - b).abs() <= b.abs() * 1e-12 + 1e-9),
            (None, None) => {}
            (a, b) => panic!("steady_j_per_tok mismatch: {a:?} vs {b:?}"),
        }
        let meter = caldera_hal::EnergyMeter::open_best_effort(0);
        if meter.has_rapl() || meter.has_nvml() {
            assert!(live_rep.steady_j_per_tok.is_some());
        }
    }

    #[test]
    fn golden_trace_errors_and_nan_rejection() {
        let trace = sample_trace();
        let mut bytes = trace.to_bytes().unwrap();
        bytes.push(0xff);
        assert!(matches!(
            GoldenTrace::from_bytes(&bytes),
            Err(OracleError::InvalidTrace(_))
        ));

        let mut bad_magic = trace.to_bytes().unwrap();
        bad_magic[0] = b'X';
        assert!(matches!(
            GoldenTrace::from_bytes(&bad_magic),
            Err(OracleError::InvalidTrace(_))
        ));

        let mut bad_ver = trace.to_bytes().unwrap();
        bad_ver[8..12].copy_from_slice(&99u32.to_le_bytes());
        assert!(matches!(
            GoldenTrace::from_bytes(&bad_ver),
            Err(OracleError::UnsupportedVersion(99))
        ));

        let mut nan_cand = trace.clone();
        nan_cand.layers[0].hidden_state[2] = f32::NAN;
        nan_cand.final_logits[0] = f32::INFINITY;
        let rep = verify_golden_trace(&trace, &nan_cand, &ParityThresholds::quantized());
        assert!(!rep.passed);
        assert_eq!(rep.failed_layers, vec![0]);
        assert!(!rep.final_logits.as_ref().unwrap().passed);
        let parsed: serde_json::Value = serde_json::from_str(&rep.to_json().unwrap()).unwrap();
        assert_eq!(parsed["passed"], serde_json::Value::Bool(false));

        let mut short_cand = trace.clone();
        short_cand.layers.pop();
        let rep_short = verify_golden_trace(&trace, &short_cand, &ParityThresholds::strict());
        assert!(!rep_short.passed);
        assert!(!rep_short.failure_reasons.is_empty());

        let m5 = ParityThresholds::mistral5();
        assert!((m5.min_cos_sim - 0.999).abs() < 1e-12);
        assert!((m5.max_kl_divergence - 1e-3).abs() < 1e-12);
        assert!((m5.min_topk_overlap - 0.875).abs() < 1e-12);
        assert!(m5.require_top1_match);
        assert!((m5.max_abs_err - 2.5).abs() < 1e-12);
        assert!((m5.max_rmse - 0.25).abs() < 1e-12);

        let mut wide_cand = trace.clone();
        wide_cand.layers[0].hidden_state = wide_cand.layers[0]
            .hidden_state
            .iter()
            .map(|&x| x * 100.0)
            .collect();
        let mut wide_ref = trace.clone();
        wide_ref.layers[0].hidden_state = wide_ref.layers[0]
            .hidden_state
            .iter()
            .map(|&x| x * 100.0)
            .collect();
        wide_cand.layers[0].hidden_state[0] += 0.18;
        assert!(!verify_golden_trace(&wide_ref, &wide_cand, &ParityThresholds::quantized()).passed);
        assert!(verify_golden_trace(&wide_ref, &wide_cand, &m5).passed);
    }
}
