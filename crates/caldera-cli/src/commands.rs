use crate::{
    AuxModelsHost, AuxOnlyService, DeferredEngineService, EngineService, ModelRegistryService,
    ServeConfig,
};
use caldera_codec::{
    ChatCodec, DeepSeekV41Codec, GgufChatCodec, HfChatCodec, LoopBreakerMode, MistralTekkenCodec,
};
use caldera_core::{
    BackendMode, CalderaEngine, CapturedTrace, DaemonRuntime, DaemonRuntimeConfig,
    DeepSeekV4Sidecars, PolicyConfig, RequestPriority, SamplingParams,
    capture_cpu_golden_trace_with_sidecars, is_basalt_path, is_deepseek_v4_gguf,
    is_deepseek_v4_path, is_gguf_path,
};
use caldera_cuda::{CudaRuntime, VRAM_BROKER_SLAB_BYTES, VramBrokerConfig};
use caldera_formats::{BasaltFile, DSparkExl3File, Exl3PackFile, GgufFile};
use caldera_hal::{DType, HardwareCaps, LogLevel, log_info, set_log_level};
use caldera_oracle::{
    BenchConfig, BenchDetailReport, BenchReport, BenchRunConfig, BenchRunner, DiffOptions,
    GoldenParityReport, GoldenTrace, NvmlBenchSummary, ParityThresholds,
    build_profile_detail_report, captured_trace_to_golden, compare_bench_reports,
    format_diff_table, run_mistral5_sequential_oracle, sanitize_model_id, verify_golden_trace,
};
use serde_json::{Value, json};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};

pub fn version_string() -> String {
    let ver = env!("CARGO_PKG_VERSION");
    let hash = option_env!("CALDERA_GIT_HASH").unwrap_or("");
    if hash.is_empty() {
        format!("caldera {ver}")
    } else {
        format!("caldera {ver} ({hash})")
    }
}

pub fn top_level_help() -> String {
    format!(
        "{}\nPure-Rust CUDA inference engine for hybrid MoE and dense GQA models.\n\n\
Usage:\n  caldera <SUBCOMMAND> [OPTIONS]\n  caldera [--help | -h | --version | -V]\n\n\
Subcommands:\n  \
serve     Start the OpenAI and Anthropic compatible HTTP inference server\n  \
bench     Run prefill/decode throughput and memory benchmark (or --diff two reports)\n  \
diff      Compare two bench JSON reports offline and classify regressions\n  \
oracle    Capture or verify layer-by-layer parity against a golden trace\n  \
inspect   Print detected CPU, RAM, GPU, and optional .basalt metadata as JSON\n  \
help      Show help for caldera or a specific subcommand\n\n\
Options:\n  \
-h, --help      Print help information and exit\n  \
-V, --version   Print version and git revision and exit\n\n\
Examples:\n  \
caldera inspect\n  \
caldera serve --model /path/to/model.basalt --port 8100\n  \
caldera bench --model /path/to/model.basalt --prompt-len 128 --gen-len 64 --profile-detail --out run.json\n  \
caldera diff base.json cand.json --fail-on-regress-pct 5.0",
        version_string()
    )
}

pub fn help_text_for(subcommand: &str) -> Option<&'static str> {
    match subcommand {
        "serve" => Some(SERVE_HELP),
        "bench" => Some(BENCH_HELP),
        "diff" => Some(DIFF_HELP),
        "oracle" => Some(ORACLE_HELP),
        "inspect" => Some(INSPECT_HELP),
        _ => None,
    }
}

const SERVE_HELP: &str = "\
Start the Caldera HTTP inference server (OpenAI /v1/chat/completions, /v1/embeddings, Anthropic /v1/messages, /v1/rerank, /rerank, and /v1/control endpoints).

Usage:
  caldera serve (--config <PATH> | --model <PATH> | --embed-model <PATH> | --rerank-model <PATH>) [OPTIONS]

Options:
  --config <PATH>              Path to JSON multi-model registry configuration
  --model <PATH>               Path to .basalt, .gguf file, or safetensors directory
  --embed-model <PATH>         Path to GGUF embedding model kept in host RAM (0 MiB idle VRAM)
  --rerank-model <PATH>        Path to GGUF reranker model kept in host RAM (0 MiB idle VRAM)
  --tokenizer <PATH>           Override tokenizer directory, .gguf, or .basalt path
  --backend <auto|cuda|cpu>    Execution backend (default: auto)
  --host <ADDR>                Bind address (default: 127.0.0.1)
  --port <PORT>                Bind port (default: 8100)
  --served-model-name <NAME>   Public model identifier advertised on API endpoints
  --ctx-size <TOKENS>          Context window size (default: 1048576 for .basalt, 32768 otherwise)
  --kv-dtype <fp8|mxfp8|nvfp4|int8|bf16|fp16> KV cache element dtype (default: model native for .basalt, bf16 otherwise)
  --abl-proj <PATH>            Runtime refusal projection sidecar (.abl4)
  --lora <PATH>                Dense LoRA adapter merged at load time (.lora or .gguf)
  --trunk <PATH>               Mistral5 trunk overlay (.trunk, repeatable)
  --exl3-experts <PATH>        DeepSeek-V4.1 EXL3 routed expert pack (XOL3EXP1)
  --exl3-mirror <PATH>         Optional secondary EXL3 expert mirror pack for striping
  --rank <PATH>                Optional calibration expert rank file (rank.bin)
  --engram <PATH>              Optional DeepSeek-V4.1 Engram directory or GGUF (repeatable)
  --dspark <PATH>              Optional DSpark MTP sidecar GGUF
  --dspark-exl3 <PATH>         Optional DSpark EXL3 expert pack (XOL3DSP1)
  --mmproj <PATH>              Optional DeepSeek-V4.1 vision projector GGUF
  --dense-requant <q6_k|none>  Optional load-time dense Q8_0 requantization mode
  --route-bias <F32>           Optional DeepSeek-V4.1 decode VRAM router bias
  --route-bias-file <F32>      Optional DeepSeek-V4.1 decode disk-tier router penalty
  --loop-breaker <MODE>        Loop breaker mode: off|observe|nudge|full (default: nudge for .basalt, observe otherwise)
  --spec <0..=15>              Speculative decode depth (default: model native for .basalt, 0 otherwise)
  --no-mtp                     Disable multi-token prediction drafting
  --allow-bg-batch-2           Allow concurrent background batch-2 decoding (default)
  --no-bg-batch-2              Disable concurrent background batch-2 decoding
  --max-running <1..=8>        Maximum concurrent running sequence slots (default: 2)
  --max-ram-gib <GIB>          Override maximum host RAM pool size in GiB
  --vram-headroom-mib <MIB>    Free VRAM headroom guarded by NVML watcher in MiB (default: 768)
  --park-dir <PATH>            Directory for persistent FlatCake prefix parking bundles
  --idle-unload-secs <SECS>    Release GPU context after idle seconds for D3cold (default: 0 = off)
  --web-dir <PATH>             Optional override directory for web monitoring UI static assets
  --no-ui-monitor              Disable in-memory API request ring buffer under /api/ui/
  --log-level <warn|info|debug> Metadata-only log verbosity (default: info)
  -h, --help                   Print this help message and exit

Examples:
  caldera serve --model /path/to/Mistral-5-Nano-Preview-MXFP4.basalt --port 8100
  caldera serve --model /path/to/model.basalt --embed-model /path/to/embed.gguf --rerank-model /path/to/rerank.gguf
  caldera serve --embed-model /path/to/embed.gguf --rerank-model /path/to/rerank.gguf --port 8096";

const BENCH_HELP: &str = "\
Run synthetic prefill and decode throughput benchmarks on the active GPU, or diff two saved JSON reports offline.

Usage:
  caldera bench --model <PATH> [OPTIONS]
  caldera bench --diff <BASE.json> <CAND.json> [DIFF OPTIONS]

Options:
  --model <PATH>               Path to .basalt, .gguf file, or safetensors directory (required unless --diff)
  --backend <auto|cuda|cpu>    Execution backend (default: auto)
  --prompt-len <TOKENS>        Prompt length in tokens (default: 16)
  --gen-len <TOKENS>           Generated tokens per run (default: 16)
  --ctx-size <TOKENS>          Context window size (default: 4096)
  --kv-dtype <fp8|nvfp4|int8|bf16> KV cache element dtype (default: model native for .basalt, bf16 otherwise)
  --abl-proj <PATH>            Runtime refusal projection sidecar (.abl4)
  --lora <PATH>                Dense LoRA adapter (.lora or .gguf)
  --trunk <PATH>               Mistral5 trunk overlay (.trunk, repeatable)
  --exl3-experts <PATH>        DeepSeek-V4.1 EXL3 routed expert pack (XOL3EXP1)
  --exl3-mirror <PATH>         Optional secondary EXL3 expert mirror pack
  --rank <PATH>                Optional calibration expert rank file
  --engram <PATH>              Optional DeepSeek-V4.1 Engram directory or GGUF (repeatable)
  --dspark <PATH>              Optional DSpark MTP sidecar GGUF
  --dspark-exl3 <PATH>         Optional DSpark EXL3 expert pack (XOL3DSP1)
  --mmproj <PATH>              Optional DeepSeek-V4.1 vision projector GGUF
  --dense-requant <q6_k|none>  Optional load-time dense Q8_0 requantization mode
  --route-bias <F32>           Optional DeepSeek-V4.1 decode VRAM router bias
  --route-bias-file <F32>      Optional DeepSeek-V4.1 decode disk-tier router penalty
  --loop-breaker <MODE>        Loop breaker mode: off|observe|nudge|full
  --spec <0..=4>               Speculative decode depth (default: 3 for .basalt, 0 otherwise)
  --no-mtp                     Disable multi-token prediction drafting
  --allow-bg-batch-2           Enable concurrent background batch-2 decoding
  --no-bg-batch-2              Disable concurrent background batch-2 decoding
  --max-running <1..=8>        Maximum concurrent running sequence slots (default: 2)
  --max-ram-gib <GIB>          Override maximum host RAM pool size in GiB
  --log-level <warn|info|debug> Log verbosity (default: info)
  --json                       Emit report or diff as pretty JSON
  --profile                    Print legacy Mistral-5 phase and GPU-synced profiles to stderr
  --profile-detail             Enable single-run in-graph GPU timestamps, NVML, roofline, and fast-path detail
  --out <FILE>                 Write JSON report (or diff output) to file
  --diff <BASE> <CAND>         Compare two saved bench JSON reports offline (no GPU or --model needed)
  --threshold-pct <F64>        Noise floor percentage for --diff (default: 2.0)
  --fail-on-regress-pct <F64>  Exit 1 if a headline or GPU phase regresses beyond this percentage
  --strict                     Fail on regressions even when an NVML throttle confounder is detected
  -h, --help                   Print this help message and exit

Examples:
  caldera bench --model /path/to/model.basalt --prompt-len 128 --gen-len 64 --profile-detail --out run.json
  caldera bench --diff base.json cand.json --threshold-pct 2.0 --fail-on-regress-pct 5.0";

const DIFF_HELP: &str = "\
Compare two saved Caldera bench JSON reports offline and classify regressions.

Usage:
  caldera diff <BASE.json> <CAND.json> [OPTIONS]

Options:
  --threshold-pct <F64>        Noise floor percentage (default: 2.0)
  --fail-on-regress-pct <F64>  Exit 1 if a headline or GPU phase regresses beyond this percentage
  --strict                     Fail on regressions even when an NVML throttle confounder is detected
  --json                       Emit BenchDiffReport as pretty JSON instead of ASCII table
  --out <FILE>                 Write diff output to file
  -h, --help                   Print this help message and exit

Examples:
  caldera diff base.json cand.json
  caldera diff base.json cand.json --json --fail-on-regress-pct 5.0 --strict";

const ORACLE_HELP: &str = "\
Capture or verify numerical parity against a CPU or GPU golden trace.

Usage:
  caldera oracle --model <PATH> (--dump <FILE> | --verify <FILE> | --sequential) [OPTIONS]

Options:
  --model <PATH>               Path to .basalt file or safetensors directory (required)
  --dump <FILE>                Capture and write golden trace binary
  --verify <FILE>              Verify GPU prefill against existing golden trace binary
  --sequential                 Run sequential CPU reference then GPU verification (for .basalt)
  --cpu-ref                    Capture golden trace using CPU reference implementation
  --tokens <CSV>               Comma-separated token IDs (default: 1,2,3,4,5,6,7,8)
  --kv-dtype <fp8|nvfp4|int8|bf16> KV cache element dtype (default: model native for .basalt, bf16 otherwise)
  --thresholds <PROFILE>       Parity thresholds: bf16|quantized|mistral5|strict
  --abl-proj <PATH>            Runtime refusal projection sidecar (.abl4)
  --lora <PATH>                Dense LoRA adapter (.lora or .gguf)
  --trunk <PATH>               Mistral5 trunk overlay (.trunk, repeatable)
  --exl3-experts <PATH>        DeepSeek-V4.1 EXL3 routed expert pack (XOL3EXP1)
  --exl3-mirror <PATH>         Optional secondary EXL3 expert mirror pack
  --rank <PATH>                Optional calibration expert rank file
  --engram <PATH>              Optional DeepSeek-V4.1 Engram directory or GGUF (repeatable)
  --dspark <PATH>              Optional DSpark MTP sidecar GGUF
  --dspark-exl3 <PATH>         Optional DSpark EXL3 expert pack (XOL3DSP1)
  --mmproj <PATH>              Optional DeepSeek-V4.1 vision projector GGUF
  --dense-requant <q6_k|none>  Optional load-time dense Q8_0 requantization mode
  --route-bias <F32>           Optional DeepSeek-V4.1 decode VRAM router bias
  --route-bias-file <F32>      Optional DeepSeek-V4.1 decode disk-tier router penalty
  --log-level <warn|info|debug> Log verbosity (default: info)
  -h, --help                   Print this help message and exit

Examples:
  caldera oracle --model /path/to/model.basalt --tokens 1,1468,1504 --dump golden.bin --sequential";

const INSPECT_HELP: &str = "\
Inspect detected host CPU topology, RAM, CUDA GPU capabilities, and optional .basalt file metadata.

Usage:
  caldera inspect [--model <PATH> | <PATH>] [OPTIONS]

Options:
  --model <PATH>               Optional .basalt or .gguf model file to inspect
  --exl3-experts <PATH>        Optional DeepSeek-V4.1 EXL3 routed expert pack to inspect
  --exl3-mirror <PATH>         Optional secondary EXL3 expert mirror pack
  --rank <PATH>                Optional calibration expert rank file
  --engram <PATH>              Optional DeepSeek-V4.1 Engram path (repeatable)
  --dspark <PATH>              Optional DSpark MTP sidecar GGUF
  --dspark-exl3 <PATH>         Optional DSpark EXL3 expert pack to inspect
  --mmproj <PATH>              Optional DeepSeek-V4.1 vision projector GGUF
  --dense-requant <q6_k|none>  Optional dense requantization mode
  --route-bias <F32>           Optional decode VRAM router bias
  --route-bias-file <F32>      Optional decode disk-tier router penalty
  --log-level <warn|info|debug> Log verbosity (default: info)
  -h, --help                   Print this help message and exit

Examples:
  caldera inspect
  caldera inspect --model /path/to/model.basalt";

fn has_help_flag(args: &[String]) -> bool {
    args.iter().any(|a| a == "-h" || a == "--help")
}

pub fn captured_to_golden(trace: CapturedTrace) -> GoldenTrace {
    captured_trace_to_golden(trace)
}

pub fn parse_kv_dtype(s: &str) -> Result<DType, String> {
    match s.to_ascii_lowercase().as_str() {
        "bf16" => Ok(DType::Bf16),
        "f16" | "fp16" => Ok(DType::F16),
        "fp8" | "fp8_e4m3" | "e4m3" => Ok(DType::Fp8E4m3),
        "mxfp8" => Ok(DType::MxFp8),
        "nvfp4" | "fp4" => Ok(DType::NvFp4),
        "int8" | "q8_0" => Ok(DType::Q8_0),
        other => Err(format!(
            "unsupported --kv-dtype '{other}' (use bf16, fp16, fp8, mxfp8, nvfp4, or int8)"
        )),
    }
}

pub fn parse_loop_breaker(s: &str) -> Result<LoopBreakerMode, String> {
    match s.to_ascii_lowercase().as_str() {
        "off" => Ok(LoopBreakerMode::Off),
        "observe" => Ok(LoopBreakerMode::Observe),
        "nudge" => Ok(LoopBreakerMode::Nudge),
        "full" => Ok(LoopBreakerMode::Full),
        other => Err(format!(
            "unsupported --loop-breaker '{other}' (use off|observe|nudge|full)"
        )),
    }
}

pub fn parse_thresholds(s: &str) -> Result<ParityThresholds, String> {
    match s.to_ascii_lowercase().as_str() {
        "bf16" => Ok(ParityThresholds::bf16()),
        "quantized" | "fp8" | "mxfp4" => Ok(ParityThresholds::quantized()),
        "mistral5" | "basalt" => Ok(ParityThresholds::mistral5()),
        "strict" | "f32" => Ok(ParityThresholds::strict()),
        other => Err(format!(
            "unsupported --thresholds '{other}' (use bf16|quantized|mistral5|strict)"
        )),
    }
}

pub fn parse_spec_depth(s: &str) -> Result<usize, String> {
    let v = s.parse::<usize>().map_err(|e| format!("bad --spec: {e}"))?;
    if v > 15 {
        return Err(format!("unsupported --spec '{v}' (expected 0..=15)"));
    }
    Ok(v)
}

pub fn parse_max_running(s: &str) -> Result<usize, String> {
    let v = s
        .parse::<usize>()
        .map_err(|e| format!("bad --max-running: {e}"))?;
    if !(1..=8).contains(&v) {
        return Err(format!("unsupported --max-running '{v}' (expected 1..=8)"));
    }
    Ok(v)
}

fn next_flag_val(args: &[String], idx: &mut usize, flag: &str) -> Result<String, String> {
    if *idx + 1 >= args.len() {
        return Err(format!("missing value for {flag}"));
    }
    *idx += 1;
    Ok(args[*idx].clone())
}

fn try_parse_ds41_sidecar_flag(
    arg: &str,
    args: &[String],
    idx: &mut usize,
    sidecars: &mut DeepSeekV4Sidecars,
) -> Option<Result<(), String>> {
    match arg {
        "--exl3-experts" => Some(
            next_flag_val(args, idx, arg).map(|v| sidecars.exl3_experts = Some(PathBuf::from(v))),
        ),
        "--exl3-mirror" => Some(
            next_flag_val(args, idx, arg).map(|v| sidecars.exl3_mirror = Some(PathBuf::from(v))),
        ),
        "--rank" => {
            Some(next_flag_val(args, idx, arg).map(|v| sidecars.rank = Some(PathBuf::from(v))))
        }
        "--engram" => {
            Some(next_flag_val(args, idx, arg).map(|v| sidecars.engram.push(PathBuf::from(v))))
        }
        "--dspark" => {
            Some(next_flag_val(args, idx, arg).map(|v| sidecars.dspark = Some(PathBuf::from(v))))
        }
        "--dspark-exl3" => Some(
            next_flag_val(args, idx, arg).map(|v| sidecars.dspark_exl3 = Some(PathBuf::from(v))),
        ),
        "--mmproj" => {
            Some(next_flag_val(args, idx, arg).map(|v| sidecars.mmproj = Some(PathBuf::from(v))))
        }
        "--dense-requant" => Some(next_flag_val(args, idx, arg).and_then(|v| {
            let t = v.trim();
            if t.eq_ignore_ascii_case("q6_k")
                || t.eq_ignore_ascii_case("q6k")
                || t.eq_ignore_ascii_case("none")
            {
                sidecars.dense_requant = Some(v);
                Ok(())
            } else {
                Err(format!(
                    "unsupported --dense-requant '{v}' (use q6_k or none)"
                ))
            }
        })),
        "--route-bias" => Some(next_flag_val(args, idx, arg).and_then(|v| {
            let parsed = v
                .parse::<f32>()
                .map_err(|e| format!("bad --route-bias: {e}"))?;
            if !parsed.is_finite() {
                return Err("--route-bias must be finite".to_string());
            }
            sidecars.route_bias = Some(parsed);
            Ok(())
        })),
        "--route-bias-file" => Some(next_flag_val(args, idx, arg).and_then(|v| {
            let parsed = v
                .parse::<f32>()
                .map_err(|e| format!("bad --route-bias-file: {e}"))?;
            if !parsed.is_finite() {
                return Err("--route-bias-file must be finite".to_string());
            }
            sidecars.route_bias_file = Some(parsed);
            Ok(())
        })),
        _ => None,
    }
}

fn push_incompatible_ds41_flags(sidecars: &DeepSeekV4Sidecars, bad_flags: &mut Vec<&'static str>) {
    if sidecars.exl3_experts.is_some() {
        bad_flags.push("--exl3-experts");
    }
    if sidecars.exl3_mirror.is_some() {
        bad_flags.push("--exl3-mirror");
    }
    if sidecars.rank.is_some() {
        bad_flags.push("--rank");
    }
    if !sidecars.engram.is_empty() {
        bad_flags.push("--engram");
    }
    if sidecars.dspark.is_some() {
        bad_flags.push("--dspark");
    }
    if sidecars.dspark_exl3.is_some() {
        bad_flags.push("--dspark-exl3");
    }
    if sidecars.mmproj.is_some() {
        bad_flags.push("--mmproj");
    }
    if sidecars.dense_requant.is_some() {
        bad_flags.push("--dense-requant");
    }
    if sidecars.route_bias.is_some() {
        bad_flags.push("--route-bias");
    }
    if sidecars.route_bias_file.is_some() {
        bad_flags.push("--route-bias-file");
    }
}

fn inspect_ds41_sidecars(sidecars: &DeepSeekV4Sidecars) -> Result<Option<Value>, String> {
    if *sidecars == DeepSeekV4Sidecars::default() {
        return Ok(None);
    }
    let exl3_info = match sidecars.exl3_experts {
        Some(ref p) => {
            let pack = Exl3PackFile::open(p).map_err(|e| format!("{}: {e}", p.display()))?;
            Some(json!({
                "path": p.display().to_string(),
                "n_layers": pack.header.n_layers,
                "n_experts": pack.header.n_experts,
                "n_embd": pack.header.n_embd,
                "n_ff": pack.header.n_ff,
                "top_k": pack.header.top_k,
                "swiglu_limit": pack.header.swiglu_limit,
                "file_bytes": pack.file_len,
                "rate_classes": pack.rate_classes.len(),
            }))
        }
        None => None,
    };
    let dspark_exl3_info = match sidecars.dspark_exl3 {
        Some(ref p) => {
            let dsp = DSparkExl3File::open(p).map_err(|e| format!("{}: {e}", p.display()))?;
            Some(json!({
                "path": p.display().to_string(),
                "n_blocks": dsp.header.n_blocks,
                "n_experts": dsp.header.n_experts,
                "n_embd": dsp.header.n_embd,
                "n_ff": dsp.header.n_ff,
                "swiglu_limit": dsp.header.swiglu_limit,
            }))
        }
        None => None,
    };
    Ok(Some(json!({
        "exl3_experts": exl3_info,
        "exl3_mirror": sidecars.exl3_mirror.as_ref().map(|p| p.display().to_string()),
        "rank": sidecars.rank.as_ref().map(|p| p.display().to_string()),
        "engram": sidecars.engram.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
        "dspark": sidecars.dspark.as_ref().map(|p| p.display().to_string()),
        "dspark_exl3": dspark_exl3_info,
        "mmproj": sidecars.mmproj.as_ref().map(|p| p.display().to_string()),
        "dense_requant": sidecars.dense_requant,
        "route_bias": sidecars.route_bias,
        "route_bias_file": sidecars.route_bias_file,
    })))
}

pub fn inspect_basalt(path: &Path) -> Result<Value, String> {
    let bf = BasaltFile::open(path).map_err(|e| e.to_string())?;
    let sections: Vec<Value> = bf
        .sections()
        .iter()
        .map(|s| {
            json!({
                "name": s.name,
                "offset": s.offset,
                "bytes": s.bytes,
                "part": s.part,
            })
        })
        .collect();
    let experts_layout = bf.experts_layout.as_ref().map(|el| {
        json!({
            "n_expert": el.n_expert,
            "layers": el.entries.len(),
            "total_bytes": el.total_bytes,
            "blob_bytes": el.entries.first().map(|e| e.blob_bytes).unwrap_or(0),
        })
    });
    let meta = bf.meta.as_ref().map(|m| {
        let m5 = m.mistral5_config().ok();
        let mg = m.muse_glimmer_config().ok();
        let q4 = m.qwen4_config().ok();
        json!({
            "format": m.format,
            "version": m.version,
            "name": m.name,
            "arch": m.architecture(),
            "tensors_count": m.tensors.len(),
            "mistral5": m5.map(|c| json!({
                "block_count": c.block_count,
                "context_length": c.context_length,
                "embedding_length": c.embedding_length,
                "vocab_size": c.vocab_size,
                "expert_count": c.expert_count,
                "expert_used_count": c.expert_used_count,
                "expert_layer_count": c.expert_layer_count,
                "nextn_depth": c.nextn_depth,
            })),
            "muse_glimmer": mg.map(|c| json!({
                "block_count": c.block_count,
                "context_length": c.context_length,
                "embedding_length": c.embedding_length,
                "feed_forward_length": c.feed_forward_length,
                "vocab_size": c.vocab_size,
                "sliding_window": c.sliding_window,
                "has_dflash": c.dflash.is_some(),
                "has_vision": c.vision.is_some(),
            })),
            "qwen4": q4.map(|c| json!({
                "block_count": c.block_count,
                "context_length": c.context_length,
                "embedding_length": c.embedding_length,
                "vocab_size": c.vocab_size,
                "expert_count": c.expert_count,
                "expert_used_count": c.expert_used_count,
                "full_attention_interval": c.full_attention_interval,
                "hc_count": c.hc_count,
                "ple_layers": c.ple_layers.len(),
            })),
        })
    });
    Ok(json!({
        "path": path.display().to_string(),
        "version": bf.header.version,
        "file_bytes": bf.header.file_bytes,
        "sections": sections,
        "experts_layout": experts_layout,
        "meta": meta,
    }))
}

pub fn inspect_gguf(path: &Path) -> Result<Value, String> {
    let gguf = GgufFile::open(path).map_err(|e| e.to_string())?;
    let ds41 = gguf.parse_deepseek41_meta().ok();
    let q4 = if ds41.is_some() {
        None
    } else {
        gguf.parse_qwen4exp_meta().ok()
    };
    let hf = if ds41.is_some() {
        None
    } else {
        gguf.to_hf_config().ok()
    };
    Ok(json!({
        "path": path.display().to_string(),
        "version": gguf.header.version,
        "shard_count": gguf.shard_count(),
        "architecture": gguf.architecture(),
        "name": gguf.meta_str("general.name"),
        "tensor_count": gguf.tensors.len(),
        "total_tensor_bytes": gguf.total_tensor_bytes(),
        "deepseek41": ds41.map(|c| json!({
            "num_layers": c.num_layers,
            "hidden_size": c.hidden_size,
            "vocab_size": c.vocab_size,
            "max_position_embeddings": c.max_position_embeddings,
            "num_attention_heads": c.num_attention_heads,
            "num_kv_heads": c.num_kv_heads,
            "head_dim": c.head_dim,
            "rope_dim": c.rope_dim,
            "q_lora_rank": c.q_lora_rank,
            "o_lora_rank": c.o_lora_rank,
            "o_groups": c.o_groups,
            "sliding_window": c.sliding_window,
            "num_experts": c.num_experts,
            "num_experts_per_tok": c.num_experts_per_tok,
            "moe_intermediate_size": c.moe_intermediate_size,
            "num_shared_experts": c.num_shared_experts,
            "hc_count": c.hc_count,
            "swiglu_limit": c.swiglu_limit,
            "attn_o_fp8": c.attn_o_fp8,
            "kv_sources": c.kv_sources,
            "index_sources": c.index_sources,
            "engram_layers": c.engram_layers,
            "engram_rows": c.engram_rows,
            "image_token_id": c.image_token_id,
        })),
        "qwen4exp": q4.map(|c| json!({
            "block_count": c.block_count,
            "context_length": c.context_length,
            "embedding_length": c.embedding_length,
            "vocab_size": c.vocab_size,
            "expert_count": c.expert_count,
            "expert_used_count": c.expert_used_count,
            "hyper_connection_count": c.hyper_connection_count,
            "hyper_connection_low_rank": c.hyper_connection_low_rank,
            "indexer_kpool": c.indexer_kpool,
            "ple_layers": c.ple.as_ref().map_or(0, |p| p.layers.len()),
        })),
        "hf": hf.map(|h| json!({
            "model_type": h.model_type,
            "block_count": h.num_hidden_layers,
            "context_length": h.max_position_embeddings,
            "embedding_length": h.hidden_size,
            "vocab_size": h.vocab_size,
            "num_local_experts": h.num_local_experts,
            "num_experts_per_tok": h.num_experts_per_tok,
        })),
    }))
}

fn is_xolotl_ds41_tokenizer_dir(dir: &Path) -> bool {
    dir.is_dir()
        && dir.join("vocab.json").is_file()
        && dir.join("merges.txt").is_file()
        && dir.join("token_type.json").is_file()
}

fn is_deepseek41_gguf_tokenizer(gguf: &GgufFile) -> bool {
    is_deepseek_v4_gguf(gguf)
        || gguf
            .meta_str("tokenizer.ggml.pre")
            .is_some_and(|p| p.eq_ignore_ascii_case("joyai-llm"))
}

fn load_gguf_chat_codec(path: &Path) -> Result<Arc<dyn ChatCodec>, String> {
    let gguf = GgufFile::open(path).map_err(|e| e.to_string())?;
    if is_deepseek41_gguf_tokenizer(&gguf) {
        match DeepSeekV41Codec::from_gguf(&gguf) {
            Ok(c) => return Ok(Arc::new(c)),
            Err(gguf_err) => {
                if let Some(parent) = path.parent() {
                    let sib = parent.join("tokenizer");
                    if is_xolotl_ds41_tokenizer_dir(&sib) {
                        let c =
                            DeepSeekV41Codec::from_xolotl_dir(&sib).map_err(|e| e.to_string())?;
                        return Ok(Arc::new(c));
                    }
                }
                return Err(gguf_err.to_string());
            }
        }
    }
    let c = GgufChatCodec::from_gguf(&gguf).map_err(|e| e.to_string())?;
    Ok(Arc::new(c))
}

fn load_basalt_chat_codec(path: &Path) -> Result<Arc<dyn ChatCodec>, String> {
    if let Ok(bf) = BasaltFile::open(path)
        && bf.meta.as_ref().is_some_and(|m| m.arch == "museglimmer")
    {
        let c =
            caldera_codec::MuseGlimmerCodec::from_basalt_file(path).map_err(|e| e.to_string())?;
        return Ok(Arc::new(c));
    }
    let c = MistralTekkenCodec::from_basalt_file(path).map_err(|e| e.to_string())?;
    Ok(Arc::new(c))
}

pub fn load_chat_codec(
    model_path: &Path,
    tokenizer_dir: Option<&Path>,
) -> Result<Arc<dyn ChatCodec>, String> {
    if let Some(dir) = tokenizer_dir {
        if is_basalt_path(dir) {
            return load_basalt_chat_codec(dir);
        }
        if is_gguf_path(dir) {
            return load_gguf_chat_codec(dir);
        }
        if is_xolotl_ds41_tokenizer_dir(dir) {
            let c = DeepSeekV41Codec::from_xolotl_dir(dir).map_err(|e| e.to_string())?;
            return Ok(Arc::new(c));
        }
        if dir.join("tokenizer.json").is_file() || !is_gguf_path(model_path) {
            let c = HfChatCodec::from_dir(dir).map_err(|e| e.to_string())?;
            return Ok(Arc::new(c));
        }
        return load_gguf_chat_codec(model_path);
    }
    if is_basalt_path(model_path) {
        return load_basalt_chat_codec(model_path);
    }
    if is_gguf_path(model_path) {
        return load_gguf_chat_codec(model_path);
    }
    let tok_dir = if model_path.is_dir() {
        model_path.to_path_buf()
    } else {
        model_path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."))
    };
    if is_xolotl_ds41_tokenizer_dir(&tok_dir) {
        let c = DeepSeekV41Codec::from_xolotl_dir(&tok_dir).map_err(|e| e.to_string())?;
        return Ok(Arc::new(c));
    }
    let c = HfChatCodec::from_dir(&tok_dir)
        .map_err(|e| format!("failed to load tokenizer from {}: {e}", tok_dir.display()))?;
    Ok(Arc::new(c))
}

pub fn cmd_inspect() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let tail = if args.first().map(String::as_str) == Some("inspect") {
        &args[1..]
    } else {
        &args[..]
    };
    cmd_inspect_args(tail)
}

pub fn cmd_inspect_args(tail: &[String]) -> ExitCode {
    if has_help_flag(tail) {
        println!("{INSPECT_HELP}");
        return ExitCode::SUCCESS;
    }
    let mut basalt_path: Option<PathBuf> = None;
    let mut deepseek_v4 = DeepSeekV4Sidecars::default();
    let mut i = 0usize;
    while i < tail.len() {
        let arg = tail[i].as_str();
        if let Some(res) = try_parse_ds41_sidecar_flag(arg, tail, &mut i, &mut deepseek_v4) {
            if let Err(e) = res {
                eprintln!("caldera inspect: {e}");
                return ExitCode::from(2);
            }
        } else if arg == "--model" {
            match next_flag_val(tail, &mut i, arg) {
                Ok(v) => basalt_path = Some(PathBuf::from(v)),
                Err(e) => {
                    eprintln!("caldera inspect: {e}");
                    return ExitCode::from(2);
                }
            }
        } else if arg == "--log-level" {
            match next_flag_val(tail, &mut i, arg).and_then(|v| LogLevel::parse(&v)) {
                Ok(lvl) => set_log_level(lvl),
                Err(e) => {
                    eprintln!("caldera inspect: {e}");
                    return ExitCode::from(2);
                }
            }
        } else if !arg.starts_with('-') && basalt_path.is_none() {
            basalt_path = Some(PathBuf::from(arg));
        } else {
            eprintln!("caldera inspect: unknown flag {arg}");
            return ExitCode::from(2);
        }
        i += 1;
    }

    let caps = HardwareCaps::detect();
    let (resolved_backend, gpu) = match CudaRuntime::new(0) {
        Ok(rt) => (
            "cuda",
            json!({
                "name": rt.info.name,
                "cc": format!("{}.{}", rt.info.cc_major, rt.info.cc_minor),
                "sm_count": rt.info.sm_count,
                "l2_mib": rt.info.l2_bytes as f64 / 1_048_576.0,
                "smem_per_sm_kb": rt.info.smem_per_sm / 1024,
                "smem_per_cta_kb": rt.info.smem_per_cta / 1024,
                "vram_free_gib": rt.info.vram_free as f64 / 1_073_741_824.0,
                "vram_total_gib": rt.info.vram_total as f64 / 1_073_741_824.0,
                "stream_mem_ops": rt.info.can_stream_mem_ops,
            }),
        ),
        Err(e) => ("cpu", json!({ "error": e.to_string() })),
    };

    let (basalt, gguf_info) = match basalt_path {
        Some(ref p) if is_basalt_path(p) => match inspect_basalt(p) {
            Ok(v) => (Some(v), None),
            Err(e) => {
                eprintln!("caldera inspect: failed to inspect {}: {e}", p.display());
                return ExitCode::from(1);
            }
        },
        Some(ref p) if is_gguf_path(p) => match inspect_gguf(p) {
            Ok(v) => (None, Some(v)),
            Err(e) => {
                eprintln!("caldera inspect: failed to inspect {}: {e}", p.display());
                return ExitCode::from(1);
            }
        },
        Some(ref p) => {
            eprintln!("caldera inspect: unsupported model file {}", p.display());
            return ExitCode::from(2);
        }
        None => (None, None),
    };

    let mut report = json!({
        "backend": resolved_backend,
        "cpu": {
            "total_logical": caps.cpu.total_logical,
            "has_avx2": caps.cpu.has_avx2,
            "has_fma": caps.cpu.has_fma,
            "has_avx512f": caps.cpu.has_avx512f,
            "has_avx512vnni": caps.cpu.has_avx512vnni,
            "has_avx512bf16": caps.cpu.has_avx512bf16,
            "has_mwaitx": caps.cpu.has_mwaitx,
        },
        "hardware": caps,
        "recommended_host_core": caps.cpu.host_core(),
        "recommended_moe_workers": caps.cpu.moe_worker_cores(),
        "recommended_grammar_cores": caps.cpu.grammar_cores(),
        "gpu": gpu,
    });
    if let Some(b) = basalt {
        report["basalt"] = b;
    }
    if let Some(g) = gguf_info {
        report["gguf"] = g;
    }
    match inspect_ds41_sidecars(&deepseek_v4) {
        Ok(Some(sc)) => {
            report["deepseek41_sidecars"] = sc;
        }
        Ok(None) => {}
        Err(e) => {
            eprintln!("caldera inspect: failed to inspect sidecars: {e}");
            return ExitCode::from(1);
        }
    }
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    ExitCode::SUCCESS
}

fn format_kv_dtype_label(dt: DType) -> &'static str {
    match dt {
        DType::F32 => "f32",
        DType::F16 => "fp16",
        DType::Bf16 => "bf16",
        DType::Fp8E4m3 => "fp8",
        DType::MxFp8 => "mxfp8",
        DType::MxFp4 => "mxfp4",
        DType::NvFp4 => "nvfp4",
        DType::Q8_0 => "int8",
    }
}

fn parse_non_negative_f64(flag: &str, raw: &str) -> Result<f64, String> {
    let v = raw.parse::<f64>().map_err(|e| format!("bad {flag}: {e}"))?;
    if !v.is_finite() || v < 0.0 {
        return Err(format!("{flag} must be a non-negative finite number"));
    }
    Ok(v)
}

pub fn run_bench_engine(
    engine: &CalderaEngine,
    prompt_len: usize,
    gen_len: usize,
) -> Result<(BenchReport, Vec<u32>), String> {
    run_bench_engine_seeded(engine, prompt_len, gen_len, 1)
}

fn run_bench_engine_seeded(
    engine: &CalderaEngine,
    prompt_len: usize,
    gen_len: usize,
    seed: usize,
) -> Result<(BenchReport, Vec<u32>), String> {
    let (report, tokens, _, _) = run_bench_engine_full(engine, prompt_len, gen_len, seed)?;
    Ok((report, tokens))
}

fn run_bench_engine_full(
    engine: &CalderaEngine,
    prompt_len: usize,
    gen_len: usize,
    seed: usize,
) -> Result<(BenchReport, Vec<u32>, Option<NvmlBenchSummary>, Duration), String> {
    let vocab = engine.config().vocab_size.max(2);
    let prompt_tokens: Vec<u32> = (0..prompt_len.max(1))
        .map(|i| ((i * 7 + seed) % vocab) as u32)
        .collect();
    let warmup_tokens: Vec<u32> = (0..prompt_len.clamp(1, 256))
        .map(|i| ((i * 11 + 3) % vocab) as u32)
        .collect();

    let _ = engine
        .run_generation_unmasked(
            &warmup_tokens,
            24,
            SamplingParams::greedy(),
            RequestPriority::Interactive,
            false,
            |_| Ok(true),
        )
        .map_err(|e| e.to_string())?;

    engine.reset_bench_state();
    let mut runner = BenchRunner::start(BenchConfig {
        device: engine.device_name().to_string(),
        cc: engine.device_cc().to_string(),
        prefill_tokens: prompt_tokens.len(),
    });
    let mut first = true;
    let run = engine
        .run_generation_unmasked(
            &prompt_tokens,
            gen_len,
            SamplingParams::greedy(),
            RequestPriority::Interactive,
            false,
            |_| {
                if first {
                    runner.mark_first_token();
                    first = false;
                } else {
                    runner.record_decode_token();
                }
                Ok(true)
            },
        )
        .map_err(|e| e.to_string())?;
    if first {
        runner.mark_first_token();
    }
    let tel = engine.telemetry();
    runner.record_vram_peak_mib(tel.vram_peak_mib);
    runner.set_expert_vram_hit_pct(tel.expert_hit_pct as f64);
    let (report, nvml, decode_dur) = runner.finish_with_nvml();
    Ok((report, run.generated_tokens, nvml, decode_dur))
}

pub fn run_oracle_verify_engine(
    engine: &CalderaEngine,
    reference: &GoldenTrace,
    thresholds: &ParityThresholds,
) -> Result<GoldenParityReport, String> {
    let captured = engine
        .capture_prefill_trace(&reference.prompt_tokens)
        .map_err(|e| e.to_string())?;
    let candidate = captured_to_golden(captured);
    Ok(verify_golden_trace(reference, &candidate, thresholds))
}

pub fn cmd_serve(args: &[String]) -> ExitCode {
    if has_help_flag(args) {
        println!("{SERVE_HELP}");
        return ExitCode::SUCCESS;
    }
    let mut config_path: Option<PathBuf> = None;
    let mut model_path: Option<PathBuf> = None;
    let mut embed_model_path: Option<PathBuf> = None;
    let mut rerank_model_path: Option<PathBuf> = None;
    let mut tokenizer_dir: Option<PathBuf> = None;
    let mut host: Option<String> = None;
    let mut port: Option<u16> = None;
    let mut ctx_size: Option<usize> = None;
    let mut kv_dtype: Option<DType> = None;
    let mut abl_proj: Option<PathBuf> = None;
    let mut lora: Option<PathBuf> = None;
    let mut trunk_overlays: Vec<PathBuf> = Vec::new();
    let mut loop_breaker: Option<LoopBreakerMode> = None;
    let mut spec_depth: Option<usize> = None;
    let mut no_mtp = false;
    let mut allow_bg_batch_2: Option<bool> = None;
    let mut max_running: Option<usize> = None;
    let mut max_ram_gib: Option<u64> = None;
    let mut vram_headroom_mib: Option<usize> = None;
    let mut park_dir: Option<PathBuf> = None;
    let mut idle_unload_secs: Option<u64> = None;
    let mut log_level: Option<LogLevel> = None;
    let mut served_model_name: Option<String> = None;
    let mut web_dir: Option<PathBuf> = None;
    let mut ui_monitor_override: Option<bool> = None;
    let mut backend_override: Option<BackendMode> = None;
    let mut deepseek_v4 = DeepSeekV4Sidecars::default();

    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        let res =
            if let Some(r) = try_parse_ds41_sidecar_flag(arg, args, &mut i, &mut deepseek_v4) {
                r
            } else {
                match arg {
                    "--config" => next_flag_val(args, &mut i, arg)
                        .map(|v| config_path = Some(PathBuf::from(v))),
                    "--model" => next_flag_val(args, &mut i, arg)
                        .map(|v| model_path = Some(PathBuf::from(v))),
                    "--embed-model" => next_flag_val(args, &mut i, arg)
                        .map(|v| embed_model_path = Some(PathBuf::from(v))),
                    "--rerank-model" => next_flag_val(args, &mut i, arg)
                        .map(|v| rerank_model_path = Some(PathBuf::from(v))),
                    "--tokenizer" => next_flag_val(args, &mut i, arg)
                        .map(|v| tokenizer_dir = Some(PathBuf::from(v))),
                    "--backend" => next_flag_val(args, &mut i, arg)
                        .and_then(|v| BackendMode::parse(&v))
                        .map(|v| backend_override = Some(v)),
                    "--host" => next_flag_val(args, &mut i, arg).map(|v| host = Some(v)),
                    "--port" => next_flag_val(args, &mut i, arg)
                        .and_then(|v| v.parse::<u16>().map_err(|e| format!("bad --port: {e}")))
                        .map(|v| port = Some(v)),
                    "--ctx-size" => next_flag_val(args, &mut i, arg)
                        .and_then(|v| {
                            v.parse::<usize>()
                                .map_err(|e| format!("bad --ctx-size: {e}"))
                        })
                        .map(|v| ctx_size = Some(v)),
                    "--kv-dtype" => next_flag_val(args, &mut i, arg)
                        .and_then(|v| parse_kv_dtype(&v))
                        .map(|v| kv_dtype = Some(v)),
                    "--abl-proj" => {
                        next_flag_val(args, &mut i, arg).map(|v| abl_proj = Some(PathBuf::from(v)))
                    }
                    "--lora" => {
                        next_flag_val(args, &mut i, arg).map(|v| lora = Some(PathBuf::from(v)))
                    }
                    "--trunk" => next_flag_val(args, &mut i, arg)
                        .map(|v| trunk_overlays.push(PathBuf::from(v))),
                    "--loop-breaker" => next_flag_val(args, &mut i, arg)
                        .and_then(|v| parse_loop_breaker(&v))
                        .map(|v| loop_breaker = Some(v)),
                    "--spec" => next_flag_val(args, &mut i, arg)
                        .and_then(|v| parse_spec_depth(&v))
                        .map(|v| spec_depth = Some(v)),
                    "--no-mtp" => {
                        no_mtp = true;
                        Ok(())
                    }
                    "--allow-bg-batch-2" => {
                        allow_bg_batch_2 = Some(true);
                        Ok(())
                    }
                    "--no-bg-batch-2" => {
                        allow_bg_batch_2 = Some(false);
                        Ok(())
                    }
                    "--max-running" => next_flag_val(args, &mut i, arg)
                        .and_then(|v| parse_max_running(&v))
                        .map(|v| max_running = Some(v)),
                    "--max-ram-gib" => next_flag_val(args, &mut i, arg)
                        .and_then(|v| {
                            v.parse::<u64>()
                                .map_err(|e| format!("bad --max-ram-gib: {e}"))
                        })
                        .map(|v| max_ram_gib = Some(v)),
                    "--vram-headroom-mib" => next_flag_val(args, &mut i, arg)
                        .and_then(|v| {
                            v.parse::<usize>()
                                .map_err(|e| format!("bad --vram-headroom-mib: {e}"))
                        })
                        .map(|v| vram_headroom_mib = Some(v)),
                    "--park-dir" => {
                        next_flag_val(args, &mut i, arg).map(|v| park_dir = Some(PathBuf::from(v)))
                    }
                    "--idle-unload-secs" => next_flag_val(args, &mut i, arg)
                        .and_then(|v| {
                            v.parse::<u64>()
                                .map_err(|e| format!("bad --idle-unload-secs: {e}"))
                        })
                        .map(|v| idle_unload_secs = Some(v)),
                    "--web-dir" => {
                        next_flag_val(args, &mut i, arg).map(|v| web_dir = Some(PathBuf::from(v)))
                    }
                    "--no-ui-monitor" => {
                        ui_monitor_override = Some(false);
                        Ok(())
                    }
                    "--log-level" => next_flag_val(args, &mut i, arg)
                        .and_then(|v| LogLevel::parse(&v))
                        .map(|v| log_level = Some(v)),
                    "--served-model-name" => {
                        next_flag_val(args, &mut i, arg).map(|v| served_model_name = Some(v))
                    }
                    other => Err(format!("unknown flag for serve: {other}")),
                }
            };
        if let Err(e) = res {
            eprintln!("caldera serve: {e}");
            return ExitCode::from(2);
        }
        i += 1;
    }

    if let Some(cfg_path) = config_path {
        let mut bad_flags = Vec::new();
        if model_path.is_some() {
            bad_flags.push("--model");
        }
        if tokenizer_dir.is_some() {
            bad_flags.push("--tokenizer");
        }
        if ctx_size.is_some() {
            bad_flags.push("--ctx-size");
        }
        if kv_dtype.is_some() {
            bad_flags.push("--kv-dtype");
        }
        if abl_proj.is_some() {
            bad_flags.push("--abl-proj");
        }
        if lora.is_some() {
            bad_flags.push("--lora");
        }
        if !trunk_overlays.is_empty() {
            bad_flags.push("--trunk");
        }
        if loop_breaker.is_some() {
            bad_flags.push("--loop-breaker");
        }
        if spec_depth.is_some() {
            bad_flags.push("--spec");
        }
        if no_mtp {
            bad_flags.push("--no-mtp");
        }
        if allow_bg_batch_2.is_some() {
            bad_flags.push("--allow-bg-batch-2/--no-bg-batch-2");
        }
        if max_running.is_some() {
            bad_flags.push("--max-running");
        }
        if max_ram_gib.is_some() {
            bad_flags.push("--max-ram-gib");
        }
        if vram_headroom_mib.is_some() {
            bad_flags.push("--vram-headroom-mib");
        }
        if park_dir.is_some() {
            bad_flags.push("--park-dir");
        }
        if idle_unload_secs.is_some() {
            bad_flags.push("--idle-unload-secs");
        }
        if served_model_name.is_some() {
            bad_flags.push("--served-model-name");
        }
        push_incompatible_ds41_flags(&deepseek_v4, &mut bad_flags);
        if !bad_flags.is_empty() {
            eprintln!(
                "caldera serve: flags incompatible with --config: {}",
                bad_flags.join(", ")
            );
            return ExitCode::from(2);
        }
        let mut serve_cfg = match ServeConfig::from_file(&cfg_path) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("caldera serve: {e}");
                return ExitCode::from(2);
            }
        };
        if let Some(b) = backend_override {
            serve_cfg.backend = b;
        }
        let resolved_log = match log_level {
            Some(l) => l,
            None => match serve_cfg.log_level.as_deref() {
                Some(s) => match LogLevel::parse(s) {
                    Ok(l) => l,
                    Err(e) => {
                        eprintln!("caldera serve: {e}");
                        return ExitCode::from(2);
                    }
                },
                None => LogLevel::Info,
            },
        };
        set_log_level(resolved_log);

        let bind_host = host
            .or_else(|| serve_cfg.host.clone())
            .unwrap_or_else(|| "127.0.0.1".to_string());
        let bind_port = port.or(serve_cfg.port).unwrap_or(8090);
        let addr: SocketAddr = match format!("{bind_host}:{bind_port}").parse() {
            Ok(a) => a,
            Err(e) => {
                eprintln!("caldera serve: invalid listen address {bind_host}:{bind_port}: {e}");
                return ExitCode::from(2);
            }
        };

        let rt = match tokio::runtime::Runtime::new() {
            Ok(r) => r,
            Err(e) => {
                eprintln!("caldera serve: failed to start tokio runtime: {e}");
                return ExitCode::from(1);
            }
        };

        let ui_monitor_enabled = ui_monitor_override.or(serve_cfg.ui_monitor).unwrap_or(true);
        let server_cfg = caldera_server::ServerConfig {
            web_dir,
            ui_monitor_enabled,
        };
        let deferred_svc = Arc::new(DeferredEngineService::new(None));
        let run_res: Result<(), String> = rt.block_on(async move {
            let listener = tokio::net::TcpListener::bind(addr)
                .await
                .map_err(|e| format!("failed to bind {addr}: {e}"))?;
            let bound_addr = listener.local_addr().unwrap_or(addr);
            let serve_svc = Arc::clone(&deferred_svc);
            let mut server_task = tokio::spawn(async move {
                caldera_server::serve_listener_with_config(listener, serve_svc, server_cfg).await
            });

            let load_svc = Arc::clone(&deferred_svc);
            let load_handle = tokio::task::spawn_blocking(move || {
                let load_t0 = Instant::now();
                let eff_embed = embed_model_path.or_else(|| serve_cfg.embed_model.clone());
                let eff_rerank = rerank_model_path.or_else(|| serve_cfg.rerank_model.clone());
                let shared_daemon = if serve_cfg.backend == BackendMode::Cpu
                    || eff_embed.is_some()
                    || eff_rerank.is_some()
                    || !serve_cfg.preload.is_empty()
                {
                    let dcfg = ModelRegistryService::daemon_config_for(&serve_cfg);
                    Some(
                        DaemonRuntime::new(dcfg)
                            .map_err(|e| format!("daemon runtime init failed: {e}"))?,
                    )
                } else {
                    None
                };
                let aux = if eff_embed.is_some() || eff_rerank.is_some() {
                    let daemon = shared_daemon
                        .as_ref()
                        .expect("shared_daemon initialized when aux models are configured");
                    Some(Arc::new(AuxModelsHost::load_with_daemon(
                        Arc::clone(daemon),
                        eff_embed.as_deref(),
                        eff_rerank.as_deref(),
                    )?))
                } else {
                    None
                };
                let registry = Arc::new(ModelRegistryService::from_config_with_daemon(
                    &serve_cfg,
                    shared_daemon,
                    aux.clone(),
                )?);
                let wall_load_s = load_t0.elapsed().as_secs_f64();
                let models_csv = registry.model_ids().join(",");
                let preload_label = if serve_cfg.preload.is_empty() {
                    "none".to_string()
                } else {
                    serve_cfg.preload.join(",")
                };
                let embed_label = aux
                    .as_ref()
                    .and_then(|a| a.embed_model_id())
                    .unwrap_or("none");
                let rerank_label = aux
                    .as_ref()
                    .and_then(|a| a.rerank_model_id())
                    .unwrap_or("none");
                let aux_ram_mib = aux
                    .as_ref()
                    .map(|a| (a.pinned_host_bytes() as u64) / (1 << 20))
                    .unwrap_or(0);
                let resolved_backend_str = registry
                    .daemon()
                    .map(|d| d.resolved_backend().as_str())
                    .unwrap_or(serve_cfg.backend.as_str());
                log_info(
                    "serve",
                    &format!(
                        "{} mode=registry backend={} models=\"{}\" preload=\"{}\" embed_model=\"{}\" rerank_model=\"{}\" aux_ram_mib={} load_s={:.3} listen={bound_addr}",
                        version_string(),
                        resolved_backend_str,
                        models_csv,
                        preload_label,
                        embed_label,
                        rerank_label,
                        aux_ram_mib,
                        wall_load_s,
                    ),
                );
                load_svc.set_ready_registry(registry);
                Ok::<(), String>(())
            });

            let load_res = load_handle
                .await
                .map_err(|e| format!("registry init task failed: {e}"))?;
            if let Err(e) = load_res {
                server_task.abort();
                return Err(e);
            }

            match (&mut server_task).await {
                Ok(Ok(())) => Ok(()),
                Ok(Err(e)) => Err(format!("server error: {e}")),
                Err(e) => Err(format!("server task panicked: {e}")),
            }
        });
        if let Err(e) = run_res {
            eprintln!("caldera serve: {e}");
            return ExitCode::from(1);
        }
        return ExitCode::SUCCESS;
    }

    set_log_level(log_level.unwrap_or(LogLevel::Info));
    let host = host.unwrap_or_else(|| "127.0.0.1".to_string());
    let port = port.unwrap_or(8100);

    if model_path.is_none() && embed_model_path.is_none() && rerank_model_path.is_none() {
        eprintln!(
            "caldera serve: at least one of --model, --embed-model, or --rerank-model is required"
        );
        return ExitCode::from(2);
    }

    let resolved_backend = backend_override.unwrap_or(BackendMode::Auto);
    let llm_setup = if let Some(model_path) = model_path {
        let is_basalt = is_basalt_path(&model_path);
        let is_ds41 = is_deepseek_v4_path(&model_path);
        let codec = match load_chat_codec(&model_path, tokenizer_dir.as_deref()) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("caldera serve: {e}");
                return ExitCode::from(1);
            }
        };
        let mut policy = PolicyConfig::default_for(model_path);
        policy.backend = resolved_backend;
        policy.ctx_size = ctx_size.unwrap_or(if is_basalt || is_ds41 {
            policy.ctx_size
        } else {
            32_768
        });
        policy.kv_dtype = kv_dtype.unwrap_or(if is_basalt || is_ds41 {
            policy.kv_dtype
        } else {
            DType::Bf16
        });
        policy.abl_proj = abl_proj;
        policy.lora = lora;
        policy.trunk_overlays = trunk_overlays;
        let resolved_lb = loop_breaker.unwrap_or(if is_basalt || is_ds41 {
            LoopBreakerMode::Nudge
        } else {
            LoopBreakerMode::Observe
        });
        policy.loop_breaker = resolved_lb;
        if let Some(depth) = spec_depth {
            policy.spec_depth = depth;
        }
        if no_mtp {
            policy.use_mtp = false;
        }
        if let Some(bg) = allow_bg_batch_2 {
            policy.allow_bg_batch_2 = bg;
        }
        if let Some(mr) = max_running {
            policy.max_running = mr;
        }
        policy.max_ram_gib = max_ram_gib;
        if let Some(headroom) = vram_headroom_mib {
            policy.vram_headroom_mib = headroom;
            policy.vram_headroom_explicit = true;
        }
        policy.park_dir = park_dir;
        policy.idle_unload_secs = idle_unload_secs.unwrap_or(0);
        policy.deepseek_v4 = deepseek_v4;
        Some((policy, codec, resolved_lb))
    } else {
        None
    };

    let addr: SocketAddr = match format!("{host}:{port}").parse() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("caldera serve: invalid listen address {host}:{port}: {e}");
            return ExitCode::from(2);
        }
    };

    let rt = match tokio::runtime::Runtime::new() {
        Ok(r) => r,
        Err(e) => {
            eprintln!("caldera serve: failed to start tokio runtime: {e}");
            return ExitCode::from(1);
        }
    };

    let server_cfg = caldera_server::ServerConfig {
        web_dir,
        ui_monitor_enabled: ui_monitor_override.unwrap_or(true),
    };
    let deferred_svc = Arc::new(DeferredEngineService::new(served_model_name.clone()));
    let run_res: Result<(), String> = rt.block_on(async move {
        let listener = tokio::net::TcpListener::bind(addr)
            .await
            .map_err(|e| format!("failed to bind {addr}: {e}"))?;
        let bound_addr = listener.local_addr().unwrap_or(addr);
        let serve_svc = Arc::clone(&deferred_svc);
        let mut server_task = tokio::spawn(async move {
            caldera_server::serve_listener_with_config(listener, serve_svc, server_cfg).await
        });

        let load_svc = Arc::clone(&deferred_svc);
        let load_handle = tokio::task::spawn_blocking(move || {
            let load_t0 = Instant::now();
            if let Some((policy, codec, resolved_lb)) = llm_setup {
                let single_idle_unload_secs = policy.idle_unload_secs;
                let dcfg = DaemonRuntimeConfig::from_policy(&policy);
                let daemon = DaemonRuntime::new(dcfg)
                    .map_err(|e| format!("daemon runtime init failed: {e}"))?;
                let engine = Arc::new(
                    CalderaEngine::load_with_daemon(policy, daemon)
                        .map_err(|e| format!("failed to load model: {e}"))?,
                );
                let aux = if embed_model_path.is_some() || rerank_model_path.is_some() {
                    Some(Arc::new(AuxModelsHost::load_with_daemon(
                        Arc::clone(engine.daemon()),
                        embed_model_path.as_deref(),
                        rerank_model_path.as_deref(),
                    )?))
                } else {
                    None
                };
                let wall_load_s = load_t0.elapsed().as_secs_f64();
                let info = engine.startup_info();
                let load_gb = info.load_bytes as f64 / 1e9;
                let load_s = wall_load_s;
                let load_gb_s = if load_s > 0.0 && info.load_bytes > 0 {
                    load_gb / load_s
                } else {
                    0.0
                };
                let kv_label = match info.kv_dtype {
                    DType::NvFp4 => "nvfp4",
                    DType::MxFp8 => "mxfp8",
                    DType::Q8_0 => "int8",
                    DType::F16 => "fp16",
                    DType::Fp8E4m3 => "fp8",
                    DType::Bf16 => "bf16",
                    other => {
                        let _ = other;
                        "other"
                    }
                };
                let served_label = served_model_name
                    .as_deref()
                    .unwrap_or(info.model_id.as_str());
                let embed_label = aux
                    .as_ref()
                    .and_then(|a| a.embed_model_id())
                    .unwrap_or("none");
                let rerank_label = aux
                    .as_ref()
                    .and_then(|a| a.rerank_model_id())
                    .unwrap_or("none");
                let aux_ram_mib = aux
                    .as_ref()
                    .map(|a| (a.pinned_host_bytes() as u64) / (1 << 20))
                    .unwrap_or(0);
                log_info(
                    "serve",
                    &format!(
                        "{} gpu=\"{}\" cc={} vram_total_mib={} model=\"{}\" path=\"{}\" embed_model=\"{}\" rerank_model=\"{}\" aux_ram_mib={} abl4={} lora={} ctx_size={} kv_dtype={} bg_batch_2={} load_gb={:.2} load_s={:.3} load_gb_s={:.2} vram_split_mib=weights:{}/experts:{}/kv:{}/free:{} listen={bound_addr}",
                        version_string(),
                        info.device_name,
                        info.device_cc,
                        info.vram_total_mib,
                        served_label,
                        info.model_path.display(),
                        embed_label,
                        rerank_label,
                        aux_ram_mib,
                        info.abl4.as_deref().unwrap_or("none"),
                        info.lora.as_deref().unwrap_or("none"),
                        info.ctx_size,
                        kv_label,
                        if info.allow_bg_batch_2 { "on" } else { "off" },
                        load_gb,
                        load_s,
                        load_gb_s,
                        info.vram_weights_mib,
                        info.vram_experts_mib,
                        info.vram_kv_mib,
                        info.vram_free_mib,
                    ),
                );
                load_svc.set_ready(Arc::new(
                    EngineService::new_with_served_name(
                        engine,
                        codec,
                        resolved_lb,
                        served_model_name,
                    )
                    .with_aux(aux)
                    .with_aux_idle_unload_secs(single_idle_unload_secs),
                ));
            } else {
                let headroom_bytes = vram_headroom_mib.unwrap_or(768).saturating_mul(1 << 20);
                let dcfg = DaemonRuntimeConfig {
                    backend: resolved_backend,
                    vram_broker: VramBrokerConfig {
                        budget_bytes: None,
                        headroom_bytes,
                        slab_bytes: VRAM_BROKER_SLAB_BYTES,
                        enforce_live_headroom: headroom_bytes > 0,
                    },
                    vram_headroom_explicit: vram_headroom_mib.is_some(),
                    spawn_nvml_watcher: resolved_backend != BackendMode::Cpu && headroom_bytes > 0,
                    ..DaemonRuntimeConfig::default()
                };
                let daemon = DaemonRuntime::new(dcfg)
                    .map_err(|e| format!("daemon runtime init failed: {e}"))?;
                let aux = Arc::new(AuxModelsHost::load_with_daemon(
                    daemon,
                    embed_model_path.as_deref(),
                    rerank_model_path.as_deref(),
                )?);
                let wall_load_s = load_t0.elapsed().as_secs_f64();
                let (vram_used_mib, vram_free_mib) = aux.vram_used_free_mib();
                let aux_ram_mib = (aux.pinned_host_bytes() as u64) / (1 << 20);
                log_info(
                    "serve",
                    &format!(
                        "{} gpu=\"{}\" cc={} vram_total_mib={} mode=aux_only embed_model=\"{}\" rerank_model=\"{}\" aux_ram_mib={} vram_used_mib={} vram_free_mib={} load_s={:.2} listen={bound_addr}",
                        version_string(),
                        aux.device_name(),
                        aux.device_cc(),
                        aux.vram_total_mib(),
                        aux.embed_model_id().unwrap_or("none"),
                        aux.rerank_model_id().unwrap_or("none"),
                        aux_ram_mib,
                        vram_used_mib,
                        vram_free_mib,
                        wall_load_s,
                    ),
                );
                load_svc.set_ready_aux_only(Arc::new(
                    AuxOnlyService::new(aux, served_model_name)
                        .with_idle_unload_secs(idle_unload_secs.unwrap_or(0)),
                ));
            }
            Ok::<(), String>(())
        });

        let load_res = load_handle
            .await
            .map_err(|e| format!("model load task failed: {e}"))?;
        if let Err(e) = load_res {
            server_task.abort();
            return Err(e);
        }

        match (&mut server_task).await {
            Ok(Ok(())) => Ok(()),
            Ok(Err(e)) => Err(format!("server error: {e}")),
            Err(e) => Err(format!("server task panicked: {e}")),
        }
    });
    if let Err(e) = run_res {
        eprintln!("caldera serve: {e}");
        return ExitCode::from(1);
    }
    ExitCode::SUCCESS
}

fn run_bench_diff(
    base_path: &Path,
    cand_path: &Path,
    opts: DiffOptions,
    json_out: bool,
    out_path: Option<&Path>,
) -> ExitCode {
    let base = match BenchDetailReport::load(base_path) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("caldera diff: failed to load {}: {e}", base_path.display());
            return ExitCode::from(1);
        }
    };
    let cand = match BenchDetailReport::load(cand_path) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("caldera diff: failed to load {}: {e}", cand_path.display());
            return ExitCode::from(1);
        }
    };
    let diff = compare_bench_reports(&base, &cand, &opts);
    let rendered = if json_out {
        match diff.to_json_pretty() {
            Ok(s) => s,
            Err(e) => {
                eprintln!("caldera diff: failed to serialize diff report: {e}");
                return ExitCode::from(1);
            }
        }
    } else {
        format_diff_table(&diff)
    };
    if let Some(path) = out_path
        && let Err(e) = std::fs::write(path, &rendered)
    {
        eprintln!("caldera diff: failed to write {}: {e}", path.display());
        return ExitCode::from(1);
    }
    println!("{rendered}");
    if diff.should_fail(&opts) {
        ExitCode::from(1)
    } else {
        ExitCode::SUCCESS
    }
}

pub fn cmd_diff(args: &[String]) -> ExitCode {
    if has_help_flag(args) {
        println!("{DIFF_HELP}");
        return ExitCode::SUCCESS;
    }
    let mut positional: Vec<PathBuf> = Vec::new();
    let mut threshold_pct: f64 = DiffOptions::default().threshold_pct;
    let mut fail_on_regress_pct: Option<f64> = None;
    let mut strict = false;
    let mut json_out = false;
    let mut out_path: Option<PathBuf> = None;

    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        let res = match arg {
            "--diff" => {
                if i + 2 >= args.len() {
                    Err("--diff requires <BASE.json> <CAND.json>".to_string())
                } else {
                    positional.push(PathBuf::from(&args[i + 1]));
                    positional.push(PathBuf::from(&args[i + 2]));
                    i += 2;
                    Ok(())
                }
            }
            "--threshold-pct" => next_flag_val(args, &mut i, arg)
                .and_then(|v| parse_non_negative_f64(arg, &v))
                .map(|v| threshold_pct = v),
            "--fail-on-regress-pct" => next_flag_val(args, &mut i, arg)
                .and_then(|v| parse_non_negative_f64(arg, &v))
                .map(|v| fail_on_regress_pct = Some(v)),
            "--strict" => {
                strict = true;
                Ok(())
            }
            "--json" => {
                json_out = true;
                Ok(())
            }
            "--out" => next_flag_val(args, &mut i, arg).map(|v| out_path = Some(PathBuf::from(v))),
            other if other.starts_with('-') => Err(format!("unknown flag for diff: {other}")),
            other => {
                positional.push(PathBuf::from(other));
                Ok(())
            }
        };
        if let Err(e) = res {
            eprintln!("caldera diff: {e}");
            return ExitCode::from(2);
        }
        i += 1;
    }

    if positional.len() != 2 {
        eprintln!("caldera diff: expected <BASE.json> <CAND.json>");
        return ExitCode::from(2);
    }
    let opts = DiffOptions {
        threshold_pct,
        fail_on_regress_pct,
        strict,
        ..DiffOptions::default()
    };
    run_bench_diff(
        &positional[0],
        &positional[1],
        opts,
        json_out,
        out_path.as_deref(),
    )
}

pub fn cmd_bench(args: &[String]) -> ExitCode {
    if has_help_flag(args) {
        println!("{BENCH_HELP}");
        return ExitCode::SUCCESS;
    }
    let mut model_path: Option<PathBuf> = None;
    let mut prompt_len: usize = 16;
    let mut gen_len: usize = 16;
    let mut ctx_size: usize = 4096;
    let mut kv_dtype: Option<DType> = None;
    let mut abl_proj: Option<PathBuf> = None;
    let mut lora: Option<PathBuf> = None;
    let mut trunk_overlays: Vec<PathBuf> = Vec::new();
    let mut loop_breaker: Option<LoopBreakerMode> = None;
    let mut spec_depth: Option<usize> = None;
    let mut no_mtp = false;
    let mut allow_bg_batch_2: Option<bool> = None;
    let mut max_running: Option<usize> = None;
    let mut max_ram_gib: Option<u64> = None;
    let mut backend_override: Option<BackendMode> = None;
    let mut json_out = false;
    let mut profile = false;
    let mut profile_detail = false;
    let mut out_path: Option<PathBuf> = None;
    let mut diff_pair: Option<(PathBuf, PathBuf)> = None;
    let mut threshold_pct: f64 = DiffOptions::default().threshold_pct;
    let mut fail_on_regress_pct: Option<f64> = None;
    let mut strict = false;
    let mut deepseek_v4 = DeepSeekV4Sidecars::default();

    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        let res = if let Some(r) = try_parse_ds41_sidecar_flag(arg, args, &mut i, &mut deepseek_v4)
        {
            r
        } else {
            match arg {
                "--model" => {
                    next_flag_val(args, &mut i, arg).map(|v| model_path = Some(PathBuf::from(v)))
                }
                "--backend" => next_flag_val(args, &mut i, arg)
                    .and_then(|v| BackendMode::parse(&v))
                    .map(|v| backend_override = Some(v)),
                "--prompt-len" => next_flag_val(args, &mut i, arg)
                    .and_then(|v| {
                        v.parse::<usize>()
                            .map_err(|e| format!("bad --prompt-len: {e}"))
                    })
                    .map(|v| prompt_len = v),
                "--gen-len" => next_flag_val(args, &mut i, arg)
                    .and_then(|v| {
                        v.parse::<usize>()
                            .map_err(|e| format!("bad --gen-len: {e}"))
                    })
                    .map(|v| gen_len = v),
                "--ctx-size" => next_flag_val(args, &mut i, arg)
                    .and_then(|v| {
                        v.parse::<usize>()
                            .map_err(|e| format!("bad --ctx-size: {e}"))
                    })
                    .map(|v| ctx_size = v),
                "--kv-dtype" => next_flag_val(args, &mut i, arg)
                    .and_then(|v| parse_kv_dtype(&v))
                    .map(|v| kv_dtype = Some(v)),
                "--abl-proj" => {
                    next_flag_val(args, &mut i, arg).map(|v| abl_proj = Some(PathBuf::from(v)))
                }
                "--lora" => next_flag_val(args, &mut i, arg).map(|v| lora = Some(PathBuf::from(v))),
                "--trunk" => {
                    next_flag_val(args, &mut i, arg).map(|v| trunk_overlays.push(PathBuf::from(v)))
                }
                "--loop-breaker" => next_flag_val(args, &mut i, arg)
                    .and_then(|v| parse_loop_breaker(&v))
                    .map(|v| loop_breaker = Some(v)),
                "--spec" => next_flag_val(args, &mut i, arg)
                    .and_then(|v| parse_spec_depth(&v))
                    .map(|v| spec_depth = Some(v)),
                "--no-mtp" => {
                    no_mtp = true;
                    Ok(())
                }
                "--allow-bg-batch-2" => {
                    allow_bg_batch_2 = Some(true);
                    Ok(())
                }
                "--no-bg-batch-2" => {
                    allow_bg_batch_2 = Some(false);
                    Ok(())
                }
                "--max-running" => next_flag_val(args, &mut i, arg)
                    .and_then(|v| parse_max_running(&v))
                    .map(|v| max_running = Some(v)),
                "--max-ram-gib" => next_flag_val(args, &mut i, arg)
                    .and_then(|v| {
                        v.parse::<u64>()
                            .map_err(|e| format!("bad --max-ram-gib: {e}"))
                    })
                    .map(|v| max_ram_gib = Some(v)),
                "--log-level" => next_flag_val(args, &mut i, arg)
                    .and_then(|v| LogLevel::parse(&v))
                    .map(set_log_level),
                "--json" => {
                    json_out = true;
                    Ok(())
                }
                "--profile" => {
                    profile = true;
                    Ok(())
                }
                "--profile-detail" => {
                    profile_detail = true;
                    Ok(())
                }
                "--out" => {
                    next_flag_val(args, &mut i, arg).map(|v| out_path = Some(PathBuf::from(v)))
                }
                "--diff" => {
                    if i + 2 >= args.len() {
                        Err("--diff requires <BASE.json> <CAND.json>".to_string())
                    } else {
                        diff_pair =
                            Some((PathBuf::from(&args[i + 1]), PathBuf::from(&args[i + 2])));
                        i += 2;
                        Ok(())
                    }
                }
                "--threshold-pct" => next_flag_val(args, &mut i, arg)
                    .and_then(|v| parse_non_negative_f64(arg, &v))
                    .map(|v| threshold_pct = v),
                "--fail-on-regress-pct" => next_flag_val(args, &mut i, arg)
                    .and_then(|v| parse_non_negative_f64(arg, &v))
                    .map(|v| fail_on_regress_pct = Some(v)),
                "--strict" => {
                    strict = true;
                    Ok(())
                }
                other => Err(format!("unknown flag for bench: {other}")),
            }
        };
        if let Err(e) = res {
            eprintln!("caldera bench: {e}");
            return ExitCode::from(2);
        }
        i += 1;
    }

    if let Some((base_path, cand_path)) = diff_pair {
        let opts = DiffOptions {
            threshold_pct,
            fail_on_regress_pct,
            strict,
            ..DiffOptions::default()
        };
        return run_bench_diff(&base_path, &cand_path, opts, json_out, out_path.as_deref());
    }

    let Some(model_path) = model_path else {
        eprintln!("caldera bench: --model <path> is required");
        return ExitCode::from(2);
    };
    let is_basalt = is_basalt_path(&model_path);
    let is_ds41 = is_deepseek_v4_path(&model_path);

    let mut policy = PolicyConfig::default_for(model_path);
    policy.backend = backend_override.unwrap_or(BackendMode::Auto);
    let Some(min_ctx) = prompt_len
        .checked_add(gen_len)
        .and_then(|v| v.checked_add(64))
    else {
        eprintln!("caldera bench: prompt_len + gen_len + 64 overflow");
        return ExitCode::from(2);
    };
    policy.ctx_size = ctx_size.max(min_ctx);
    policy.kv_dtype = kv_dtype.unwrap_or(if is_basalt || is_ds41 {
        policy.kv_dtype
    } else {
        DType::Bf16
    });
    policy.abl_proj = abl_proj;
    policy.lora = lora;
    policy.trunk_overlays = trunk_overlays;
    policy.loop_breaker = loop_breaker.unwrap_or(if is_basalt || is_ds41 {
        LoopBreakerMode::Nudge
    } else {
        LoopBreakerMode::Observe
    });
    if let Some(depth) = spec_depth {
        policy.spec_depth = depth;
    }
    if no_mtp {
        policy.use_mtp = false;
    }
    if let Some(bg) = allow_bg_batch_2 {
        policy.allow_bg_batch_2 = bg;
    }
    if let Some(mr) = max_running {
        policy.max_running = mr;
    }
    policy.max_ram_gib = max_ram_gib;
    policy.deepseek_v4 = deepseek_v4;

    let load_t0 = Instant::now();
    let dcfg = DaemonRuntimeConfig::from_policy(&policy);
    let daemon = match DaemonRuntime::new(dcfg) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("caldera bench: daemon runtime init failed: {e}");
            return ExitCode::from(1);
        }
    };
    let engine = match CalderaEngine::load_with_daemon(policy, daemon) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("caldera bench: failed to load model: {e}");
            return ExitCode::from(1);
        }
    };
    let load_ms = load_t0.elapsed().as_secs_f64() * 1000.0;
    let load_bytes = engine.model_load_bytes();
    let load_gb_s = if load_ms > 0.0 && load_bytes > 0 {
        (load_bytes as f64 / 1e9) / (load_ms / 1000.0)
    } else {
        0.0
    };

    if profile_detail {
        let _ = engine.set_profile_timestamps(true);
    }
    let (report, _, nvml_summary, decode_dur) =
        match run_bench_engine_full(&engine, prompt_len, gen_len, 1) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("caldera bench: execution failed: {e}");
                return ExitCode::from(1);
            }
        };

    if let Some(ds_prof) = engine.deepseek_v4_phase_profile() {
        let total_exp = ds_prof
            .decode_hit_experts
            .saturating_add(ds_prof.decode_pcie_experts)
            .saturating_add(ds_prof.decode_cpu_experts)
            .saturating_add(ds_prof.decode_fileg_experts);
        let hit_pct = if total_exp > 0 {
            (ds_prof.decode_hit_experts as f64 / total_exp as f64) * 100.0
        } else {
            100.0
        };
        log_info(
            "ds41_prof",
            &format!(
                "experts hit={}({:.1}%) pcie={} cpu={} fileg={} ms readback={:.1} pcie={:.1} cpu={:.1} fileg={:.1} dspark calls={} drafted={} ms={:.1}",
                ds_prof.decode_hit_experts,
                hit_pct,
                ds_prof.decode_pcie_experts,
                ds_prof.decode_cpu_experts,
                ds_prof.decode_fileg_experts,
                ds_prof.decode_readback_ns as f64 / 1e6,
                ds_prof.decode_pcie_ns as f64 / 1e6,
                ds_prof.decode_cpu_ns as f64 / 1e6,
                ds_prof.decode_fileg_ns as f64 / 1e6,
                ds_prof.dspark_calls,
                ds_prof.dspark_drafted_tokens,
                ds_prof.dspark_draft_ns as f64 / 1e6,
            ),
        );
    }

    if profile_detail {
        let eng_detail = engine.engine_profile_detail();
        let run_config = BenchRunConfig {
            model_id: sanitize_model_id(&engine.config().model_id),
            arch: eng_detail.arch_name.clone(),
            prompt_len,
            gen_len,
            ctx_size: eng_detail.ctx_size,
            kv_dtype: format_kv_dtype_label(eng_detail.kv_dtype).to_string(),
            spec_depth: eng_detail.spec_depth,
            use_mtp: eng_detail.use_mtp,
            profile_timestamps_enabled: eng_detail.profile_timestamps_enabled,
        };
        let prof_report =
            build_profile_detail_report(&eng_detail, nvml_summary, decode_dur.as_secs_f64());
        let detail_report = BenchDetailReport::new(
            report.clone(),
            load_ms,
            load_gb_s,
            Some(run_config),
            Some(prof_report),
        );
        let payload = match detail_report.to_json_pretty() {
            Ok(s) => s,
            Err(e) => {
                eprintln!("caldera bench: failed to serialize detail report: {e}");
                return ExitCode::from(1);
            }
        };
        if let Some(ref path) = out_path
            && let Err(e) = std::fs::write(path, &payload)
        {
            eprintln!("caldera bench: failed to write {}: {e}", path.display());
            return ExitCode::from(1);
        }
        if json_out {
            println!("{payload}");
        } else {
            let prof = detail_report.profile_detail.as_ref();
            let vram_bw = prof.map_or(0.0, |p| {
                if p.roofline.achieved_vram_gb_s_gpu_active > 0.0 {
                    p.roofline.achieved_vram_gb_s_gpu_active
                } else {
                    p.roofline.achieved_vram_gb_s_wall
                }
            });
            let util_pct = prof.map_or(0.0, |p| {
                if p.roofline.vram_roofline_util_pct > 0.0 {
                    p.roofline.vram_roofline_util_pct
                } else if p.roofline.vram_roofline_gb_s > 0.0 && vram_bw > 0.0 {
                    100.0 * vram_bw / p.roofline.vram_roofline_gb_s
                } else {
                    0.0
                }
            });
            let step_us = prof.map_or(0.0, |p| p.gpu_phases_us_per_step.step_gpu_total_us);
            let bell_us = prof.map_or(0.0, |p| p.gpu_phases_us_per_step.bell_wait_exposed_us);
            println!(
                "device={} cc={} load_ms={:.1} load_gb_s={:.2} ttft_ms={:.2} tpot_ms={:.2} decode_tok_s={:.2} vram_peak_mib={} vram_bw_gb_s={:.1} roofline_pct={:.1} step_gpu_us={:.1} bell_exposed_us={:.1}",
                report.device,
                report.cc,
                load_ms,
                load_gb_s,
                report.ttft_ms,
                report.tpot_ms,
                report.decode_tok_s,
                report.vram_peak_mib,
                vram_bw,
                util_pct,
                step_us,
                bell_us,
            );
        }
        if profile && let Some(live_prof) = engine.mistral5_profile() {
            eprintln!(
                "=== LIVE PROFILE ===\n{}",
                serde_json::to_string_pretty(&live_prof).unwrap()
            );
            engine.set_profile_gpu_phases(true);
            let _ = run_bench_engine_seeded(&engine, prompt_len, gen_len.min(16), 13);
            engine.set_profile_gpu_phases(false);
            if let Some(gpu_prof) = engine.mistral5_profile() {
                eprintln!(
                    "=== GPU-SYNCED PHASE PROFILE ===\n{}",
                    serde_json::to_string_pretty(&gpu_prof).unwrap()
                );
            }
        }
        return ExitCode::SUCCESS;
    }

    if profile && let Some(live_prof) = engine.mistral5_profile() {
        eprintln!(
            "=== LIVE PROFILE ===\n{}",
            serde_json::to_string_pretty(&live_prof).unwrap()
        );
        engine.set_profile_gpu_phases(true);
        let _ = run_bench_engine_seeded(&engine, prompt_len, gen_len.min(16), 13);
        engine.set_profile_gpu_phases(false);
        if let Some(gpu_prof) = engine.mistral5_profile() {
            eprintln!(
                "=== GPU-SYNCED PHASE PROFILE ===\n{}",
                serde_json::to_string_pretty(&gpu_prof).unwrap()
            );
        }
    }

    if json_out || out_path.is_some() {
        let mut val = serde_json::to_value(&report).unwrap();
        if let Some(obj) = val.as_object_mut() {
            obj.insert("load_ms".to_string(), json!(load_ms));
            obj.insert("load_s".to_string(), json!(load_ms / 1000.0));
            obj.insert("load_gb_s".to_string(), json!(load_gb_s));
        }
        let payload = serde_json::to_string_pretty(&val).unwrap();
        if let Some(ref path) = out_path
            && let Err(e) = std::fs::write(path, &payload)
        {
            eprintln!("caldera bench: failed to write {}: {e}", path.display());
            return ExitCode::from(1);
        }
        if json_out {
            println!("{payload}");
            return ExitCode::SUCCESS;
        }
    }

    println!(
        "device={} cc={} load_ms={:.1} load_gb_s={:.2} ttft_ms={:.2} tpot_ms={:.2} decode_tok_s={:.2} vram_peak_mib={} host_cpu_pct={:.2} zswap_delta_pages={}",
        report.device,
        report.cc,
        load_ms,
        load_gb_s,
        report.ttft_ms,
        report.tpot_ms,
        report.decode_tok_s,
        report.vram_peak_mib,
        report.host_cpu_pct,
        report.zswap_delta_pages
    );
    ExitCode::SUCCESS
}

pub fn cmd_oracle(args: &[String]) -> ExitCode {
    if has_help_flag(args) {
        println!("{ORACLE_HELP}");
        return ExitCode::SUCCESS;
    }
    let mut model_path: Option<PathBuf> = None;
    let mut dump_path: Option<PathBuf> = None;
    let mut verify_path: Option<PathBuf> = None;
    let mut abl_proj: Option<PathBuf> = None;
    let mut lora: Option<PathBuf> = None;
    let mut trunk_overlays: Vec<PathBuf> = Vec::new();
    let mut tokens: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 8];
    let mut kv_dtype: Option<DType> = None;
    let mut thresholds: Option<ParityThresholds> = None;
    let mut max_ram_gib: Option<u64> = None;
    let mut cpu_ref = false;
    let mut sequential = false;
    let mut deepseek_v4 = DeepSeekV4Sidecars::default();

    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        let res =
            if let Some(r) = try_parse_ds41_sidecar_flag(arg, args, &mut i, &mut deepseek_v4) {
                r
            } else {
                match arg {
                    "--model" => next_flag_val(args, &mut i, arg)
                        .map(|v| model_path = Some(PathBuf::from(v))),
                    "--dump" => {
                        next_flag_val(args, &mut i, arg).map(|v| dump_path = Some(PathBuf::from(v)))
                    }
                    "--verify" => next_flag_val(args, &mut i, arg)
                        .map(|v| verify_path = Some(PathBuf::from(v))),
                    "--abl-proj" => {
                        next_flag_val(args, &mut i, arg).map(|v| abl_proj = Some(PathBuf::from(v)))
                    }
                    "--lora" => {
                        next_flag_val(args, &mut i, arg).map(|v| lora = Some(PathBuf::from(v)))
                    }
                    "--trunk" => next_flag_val(args, &mut i, arg)
                        .map(|v| trunk_overlays.push(PathBuf::from(v))),
                    "--tokens" => next_flag_val(args, &mut i, arg).and_then(|v| {
                        let parsed: Result<Vec<u32>, _> = v
                            .split(',')
                            .filter(|s| !s.trim().is_empty())
                            .map(|s| s.trim().parse::<u32>())
                            .collect();
                        parsed
                            .map_err(|e| format!("bad --tokens: {e}"))
                            .map(|t| tokens = t)
                    }),
                    "--kv-dtype" => next_flag_val(args, &mut i, arg)
                        .and_then(|v| parse_kv_dtype(&v))
                        .map(|v| kv_dtype = Some(v)),
                    "--thresholds" => next_flag_val(args, &mut i, arg)
                        .and_then(|v| parse_thresholds(&v))
                        .map(|v| thresholds = Some(v)),
                    "--max-ram-gib" => next_flag_val(args, &mut i, arg)
                        .and_then(|v| {
                            v.parse::<u64>()
                                .map_err(|e| format!("bad --max-ram-gib: {e}"))
                        })
                        .map(|v| max_ram_gib = Some(v)),
                    "--cpu-ref" => {
                        cpu_ref = true;
                        Ok(())
                    }
                    "--sequential" => {
                        sequential = true;
                        Ok(())
                    }
                    "--log-level" => next_flag_val(args, &mut i, arg)
                        .and_then(|v| LogLevel::parse(&v))
                        .map(set_log_level),
                    other => Err(format!("unknown flag for oracle: {other}")),
                }
            };
        if let Err(e) = res {
            eprintln!("caldera oracle: {e}");
            return ExitCode::from(2);
        }
        i += 1;
    }

    let Some(model_path) = model_path else {
        eprintln!("caldera oracle: --model <path> is required");
        return ExitCode::from(2);
    };
    if dump_path.is_none() && verify_path.is_none() && !sequential {
        eprintln!(
            "caldera oracle: either --dump <golden.bin> or --verify <golden.bin> is required"
        );
        return ExitCode::from(2);
    }

    let is_basalt = is_basalt_path(&model_path);
    let is_ds41 = is_deepseek_v4_path(&model_path);
    let default_kv = PolicyConfig::default_for(model_path.clone()).kv_dtype;
    let resolved_kv = kv_dtype.unwrap_or(if is_basalt || is_ds41 {
        default_kv
    } else {
        DType::Bf16
    });
    let resolved_thresholds = thresholds.unwrap_or_else(|| {
        if is_basalt || is_ds41 {
            ParityThresholds::mistral5()
        } else {
            ParityThresholds::bf16()
        }
    });

    if is_ds41 && sequential {
        let golden_path = dump_path
            .as_deref()
            .or(verify_path.as_deref())
            .unwrap_or_else(|| Path::new("golden.bin"));
        let captured = match capture_cpu_golden_trace_with_sidecars(
            &model_path,
            &tokens,
            abl_proj.as_deref(),
            lora.as_deref(),
            &deepseek_v4,
        ) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("caldera oracle: cpu reference failed: {e}");
                return ExitCode::from(1);
            }
        };
        let reference = captured_to_golden(captured);
        if let Err(e) = reference.save(golden_path) {
            eprintln!(
                "caldera oracle: failed to save {}: {e}",
                golden_path.display()
            );
            return ExitCode::from(1);
        }
        let mut policy = PolicyConfig::default_for(model_path);
        policy.ctx_size = 4096.max(tokens.len() + 64);
        policy.kv_dtype = resolved_kv;
        policy.abl_proj = abl_proj;
        policy.lora = lora;
        policy.trunk_overlays = trunk_overlays;
        policy.max_ram_gib = max_ram_gib;
        policy.deepseek_v4 = deepseek_v4;
        let engine = match CalderaEngine::load(policy) {
            Ok(e) => e,
            Err(e) => {
                eprintln!("caldera oracle: failed to load model: {e}");
                return ExitCode::from(1);
            }
        };
        let report = match run_oracle_verify_engine(&engine, &reference, &resolved_thresholds) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("caldera oracle: verification failed: {e}");
                return ExitCode::from(1);
            }
        };
        println!("{}", report.to_json_pretty().unwrap());
        return if report.passed {
            ExitCode::SUCCESS
        } else {
            ExitCode::from(1)
        };
    }

    if sequential || (is_basalt && dump_path.is_some() && verify_path.is_some()) {
        let golden_path = dump_path
            .as_deref()
            .or(verify_path.as_deref())
            .unwrap_or_else(|| Path::new("golden.bin"));
        let report = match run_mistral5_sequential_oracle(
            &model_path,
            golden_path,
            &tokens,
            abl_proj.as_deref(),
            lora.as_deref(),
            resolved_kv,
            &resolved_thresholds,
        ) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("caldera oracle: sequential verification failed: {e}");
                return ExitCode::from(1);
            }
        };
        println!("{}", report.to_json_pretty().unwrap());
        return if report.passed {
            ExitCode::SUCCESS
        } else {
            ExitCode::from(1)
        };
    }

    if cpu_ref && let Some(ref path) = dump_path {
        let captured = match capture_cpu_golden_trace_with_sidecars(
            &model_path,
            &tokens,
            abl_proj.as_deref(),
            lora.as_deref(),
            &deepseek_v4,
        ) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("caldera oracle: cpu reference failed: {e}");
                return ExitCode::from(1);
            }
        };
        let golden = captured_to_golden(captured);
        if let Err(e) = golden.save(path) {
            eprintln!("caldera oracle: failed to save {}: {e}", path.display());
            return ExitCode::from(1);
        }
        let summary = json!({
            "saved": path.display().to_string(),
            "model_id": golden.model_id,
            "prompt_tokens": golden.prompt_tokens.len(),
            "layers": golden.layers.len(),
            "hidden_size": golden.hidden_size,
            "vocab_size": golden.vocab_size,
        });
        println!("{}", serde_json::to_string_pretty(&summary).unwrap());
        if verify_path.is_none() {
            return ExitCode::SUCCESS;
        }
    }

    let mut policy = PolicyConfig::default_for(model_path);
    policy.ctx_size = 4096.max(tokens.len() + 64);
    policy.kv_dtype = resolved_kv;
    policy.abl_proj = abl_proj;
    policy.lora = lora;
    policy.trunk_overlays = trunk_overlays;
    policy.max_ram_gib = max_ram_gib;
    policy.deepseek_v4 = deepseek_v4;
    let engine = match CalderaEngine::load(policy) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("caldera oracle: failed to load model: {e}");
            return ExitCode::from(1);
        }
    };

    if !cpu_ref && let Some(ref path) = dump_path {
        let captured = match engine.capture_prefill_trace(&tokens) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("caldera oracle: prefill failed: {e}");
                return ExitCode::from(1);
            }
        };
        let golden = captured_to_golden(captured);
        if let Err(e) = golden.save(path) {
            eprintln!("caldera oracle: failed to save {}: {e}", path.display());
            return ExitCode::from(1);
        }
        let summary = json!({
            "saved": path.display().to_string(),
            "model_id": golden.model_id,
            "prompt_tokens": golden.prompt_tokens.len(),
            "layers": golden.layers.len(),
            "hidden_size": golden.hidden_size,
            "vocab_size": golden.vocab_size,
        });
        println!("{}", serde_json::to_string_pretty(&summary).unwrap());
    }

    if let Some(ref path) = verify_path {
        let reference = match GoldenTrace::load(path) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("caldera oracle: failed to load {}: {e}", path.display());
                return ExitCode::from(1);
            }
        };
        let report = match run_oracle_verify_engine(&engine, &reference, &resolved_thresholds) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("caldera oracle: verification failed: {e}");
                return ExitCode::from(1);
            }
        };
        println!("{}", report.to_json_pretty().unwrap());
        if !report.passed {
            return ExitCode::from(1);
        }
    }

    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_parsers_and_basalt_inspect_live() {
        assert_eq!(parse_spec_depth("0").unwrap(), 0);
        assert_eq!(parse_spec_depth("3").unwrap(), 3);
        assert_eq!(parse_spec_depth("4").unwrap(), 4);
        assert_eq!(parse_spec_depth("15").unwrap(), 15);
        assert!(parse_spec_depth("16").is_err());
        assert_eq!(parse_max_running("1").unwrap(), 1);
        assert_eq!(parse_max_running("2").unwrap(), 2);
        assert_eq!(parse_max_running("4").unwrap(), 4);
        assert_eq!(parse_max_running("8").unwrap(), 8);
        assert!(parse_max_running("0").is_err());
        assert!(parse_max_running("9").is_err());
        assert_eq!(parse_loop_breaker("nudge").unwrap(), LoopBreakerMode::Nudge);
        assert_eq!(parse_kv_dtype("fp8").unwrap(), DType::Fp8E4m3);
        assert_eq!(parse_kv_dtype("nvfp4").unwrap(), DType::NvFp4);
        assert_eq!(parse_kv_dtype("int8").unwrap(), DType::Q8_0);
        assert_eq!(
            parse_thresholds("mistral5").unwrap().max_abs_err,
            ParityThresholds::mistral5().max_abs_err
        );

        if let Some(real_basalt_os) = std::env::var_os("CALDERA_TEST_MISTRAL5_MODEL") {
            let real_basalt = Path::new(&real_basalt_os);
            if real_basalt.is_file() {
                assert!(is_basalt_path(real_basalt));
                let val = inspect_basalt(real_basalt).unwrap();
                assert_eq!(val["meta"]["arch"], "mistral5");
                assert_eq!(val["experts_layout"]["n_expert"], 512);
                let codec = load_chat_codec(real_basalt, None).unwrap();
                assert_eq!(codec.dialect(), caldera_codec::ChatDialect::MistralTekken);
            }
        }

        assert!(version_string().starts_with("caldera "));
        assert!(top_level_help().contains("serve"));
        assert!(help_text_for("serve").unwrap().contains("--log-level"));
        assert!(help_text_for("serve").unwrap().contains("--embed-model"));
        assert!(help_text_for("serve").unwrap().contains("--rerank-model"));
        assert!(help_text_for("serve").unwrap().contains("--park-dir"));
        assert!(
            help_text_for("serve")
                .unwrap()
                .contains("--idle-unload-secs")
        );
        assert!(help_text_for("bench").unwrap().contains("--prompt-len"));
        assert!(help_text_for("bench").unwrap().contains("--profile-detail"));
        assert!(help_text_for("bench").unwrap().contains("--diff"));
        assert!(help_text_for("bench").unwrap().contains("--out"));
        assert!(
            help_text_for("diff")
                .unwrap()
                .contains("--fail-on-regress-pct")
        );
        assert!(help_text_for("oracle").unwrap().contains("--sequential"));
        assert!(help_text_for("inspect").unwrap().contains("--model"));
        for sub in ["serve", "bench", "oracle", "inspect"] {
            let h = help_text_for(sub).unwrap();
            for flag in [
                "--exl3-experts",
                "--exl3-mirror",
                "--rank",
                "--engram",
                "--dspark",
                "--dspark-exl3",
                "--mmproj",
                "--dense-requant",
                "--route-bias",
            ] {
                assert!(h.contains(flag), "missing {flag} in {sub} help");
            }
        }
        assert_eq!(cmd_serve(&["--help".to_string()]), ExitCode::SUCCESS);
        assert_eq!(cmd_bench(&["-h".to_string()]), ExitCode::SUCCESS);
        assert_eq!(cmd_diff(&["--help".to_string()]), ExitCode::SUCCESS);
        assert_eq!(cmd_oracle(&["--help".to_string()]), ExitCode::SUCCESS);
        assert_eq!(cmd_inspect_args(&["-h".to_string()]), ExitCode::SUCCESS);
    }

    fn fixture_bench_detail(
        decode_tok_s: f64,
        sm_clock_mhz: u32,
        throttled: bool,
    ) -> BenchDetailReport {
        let bench = BenchReport {
            device: "Demo GPU".to_string(),
            cc: "12.0".to_string(),
            ttft_ms: 100.0,
            tpot_ms: 1000.0 / decode_tok_s,
            decode_tok_s,
            prefill_tok_s: 3200.0,
            steady_j_per_tok: Some(1.0),
            vram_peak_mib: 16384,
            ram_peak_mib: 4096,
            zswap_delta_pages: 0,
            expert_vram_hit_pct: 90.0,
            host_cpu_pct: 25.0,
            oracle_kl_div: None,
        };
        let run_config = BenchRunConfig {
            model_id: "demo-model".to_string(),
            arch: "Mistral5Hybrid".to_string(),
            prompt_len: 128,
            gen_len: 128,
            ctx_size: 4096,
            kv_dtype: "fp8".to_string(),
            spec_depth: 3,
            use_mtp: true,
            profile_timestamps_enabled: true,
        };
        let nvml = NvmlBenchSummary {
            power_w: Some(140.0),
            decode_avg_power_w: Some(138.0),
            sm_clock_mhz: Some(sm_clock_mhz),
            max_sm_clock_mhz: Some(2500),
            mem_clock_mhz: Some(14000),
            max_mem_clock_mhz: Some(14000),
            temp_c: Some(68),
            peak_temp_c: Some(70),
            vram_used_mib: Some(16384),
            vram_total_mib: Some(24576),
            throttle_reasons_mask: Some(if throttled { 0x4 } else { 0 }),
            throttle_reasons: if throttled {
                vec!["sw_power_cap".to_string()]
            } else {
                Vec::new()
            },
            post_prefill: None,
            post_decode: None,
        };
        let mut prof = caldera_oracle::ProfileDetailReport::default();
        prof.gpu_phases_us_per_step.step_gpu_total_us = 1_000_000.0 / decode_tok_s;
        prof.nvml = Some(nvml);
        BenchDetailReport::new(bench, 1500.0, 12.0, Some(run_config), Some(prof))
    }

    #[test]
    fn cli_bench_diff_table_json_confounder_and_strict_exit_codes() {
        let dir =
            std::env::temp_dir().join(format!("caldera_cli_diff_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let base_path = dir.join("base.json");
        let reg_path = dir.join("reg.json");
        let conf_path = dir.join("conf.json");
        let table_out = dir.join("diff.txt");
        let json_out = dir.join("diff.json");

        fixture_bench_detail(120.0, 2400, false)
            .save(&base_path)
            .unwrap();
        fixture_bench_detail(100.0, 2400, false)
            .save(&reg_path)
            .unwrap();
        fixture_bench_detail(100.0, 2000, true)
            .save(&conf_path)
            .unwrap();

        let base_s = base_path.display().to_string();
        let reg_s = reg_path.display().to_string();
        let conf_s = conf_path.display().to_string();
        let table_s = table_out.display().to_string();
        let json_s = json_out.display().to_string();

        let rc_table = cmd_bench(&[
            "--diff".to_string(),
            base_s.clone(),
            reg_s.clone(),
            "--out".to_string(),
            table_s.clone(),
        ]);
        assert_eq!(rc_table, ExitCode::SUCCESS);
        let table_raw = std::fs::read_to_string(&table_out).unwrap();
        assert!(table_raw.contains("VERDICT: REGRESSED"));
        assert!(table_raw.contains("decode_tok_s"));

        let rc_json = cmd_bench(&[
            "--diff".to_string(),
            base_s.clone(),
            reg_s.clone(),
            "--json".to_string(),
            "--out".to_string(),
            json_s.clone(),
        ]);
        assert_eq!(rc_json, ExitCode::SUCCESS);
        let diff_rep: caldera_oracle::BenchDiffReport =
            serde_json::from_str(&std::fs::read_to_string(&json_out).unwrap()).unwrap();
        assert_eq!(
            diff_rep.summary_verdict,
            caldera_oracle::SummaryVerdict::Regressed
        );

        let rc_fail = cmd_bench(&[
            "--diff".to_string(),
            base_s.clone(),
            reg_s.clone(),
            "--fail-on-regress-pct".to_string(),
            "5.0".to_string(),
        ]);
        assert_eq!(rc_fail, ExitCode::from(1));

        let rc_conf = cmd_bench(&[
            "--diff".to_string(),
            base_s.clone(),
            conf_s.clone(),
            "--fail-on-regress-pct".to_string(),
            "5.0".to_string(),
        ]);
        assert_eq!(rc_conf, ExitCode::SUCCESS);

        let rc_strict = cmd_bench(&[
            "--diff".to_string(),
            base_s.clone(),
            conf_s.clone(),
            "--fail-on-regress-pct".to_string(),
            "5.0".to_string(),
            "--strict".to_string(),
        ]);
        assert_eq!(rc_strict, ExitCode::from(1));

        let rc_subcmd = cmd_diff(&[
            base_s,
            conf_s,
            "--fail-on-regress-pct".to_string(),
            "5.0".to_string(),
            "--strict".to_string(),
        ]);
        assert_eq!(rc_subcmd, ExitCode::from(1));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
