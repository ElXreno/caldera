use caldera_cli::{EngineService, run_bench_engine};
use caldera_codec::{
    ChatCodec, ChatDialect, ChatMessage, LoopBreakerMode, MistralTekkenCodec, ToolDefinition,
};
use caldera_core::{CalderaEngine, PolicyConfig, RequestPriority, SamplingParams};
use caldera_cuda::CudaRuntime;
use caldera_hal::DType;
use caldera_io::MISTRAL5_GDP_CHECKPOINT_BYTES;
use caldera_kv::KvPageLayout;
use caldera_oracle::{GoldenParityReport, read_zswap_pages};
use serde_json::{Value, json};
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

const BASALT_GREEDY_REF_TOKENS: [u32; 8] = [128949, 8209, 11701, 100453, 1010, 1468, 10449, 93579];

fn test_mistral5_paths() -> Option<(PathBuf, PathBuf)> {
    let model = PathBuf::from(std::env::var_os("CALDERA_TEST_MISTRAL5_MODEL")?);
    let abl = PathBuf::from(std::env::var_os("CALDERA_TEST_MISTRAL5_ABL")?);
    (model.is_file() && abl.is_file()).then_some((model, abl))
}

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("caldera_{prefix}_{}_{nanos}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn caldera_bin_path() -> PathBuf {
    let bin = PathBuf::from(env!("CARGO_BIN_EXE_caldera"));
    assert!(bin.is_file(), "missing caldera binary at {}", bin.display());
    bin
}

fn parse_sse_frames(raw: &str) -> Vec<(Option<String>, String)> {
    let mut frames = Vec::new();
    let normalized = raw.replace("\r\n", "\n");
    for block in normalized.split("\n\n") {
        if block.trim().is_empty() {
            continue;
        }
        let mut event_name = None;
        let mut data_lines = Vec::new();
        for line in block.lines() {
            if let Some(ev) = line.strip_prefix("event:") {
                event_name = Some(ev.trim().to_string());
            } else if let Some(d) = line.strip_prefix("data:") {
                data_lines.push(d.trim_start().to_string());
            }
        }
        if !data_lines.is_empty() {
            frames.push((event_name, data_lines.join("\n")));
        }
    }
    frames
}

fn decode_chunked_if_needed(raw: &str) -> String {
    if raw.starts_with("data:") || raw.starts_with("event:") || raw.starts_with('{') {
        return raw.to_string();
    }
    let mut out = String::new();
    let mut rest = raw;
    while let Some((len_line, after)) = rest.split_once("\r\n") {
        let Ok(len) = usize::from_str_radix(len_line.trim(), 16) else {
            return raw.to_string();
        };
        if len == 0 {
            break;
        }
        if after.len() < len + 2 {
            break;
        }
        out.push_str(&after[..len]);
        rest = &after[len + 2..];
    }
    out
}

async fn http_req(
    addr: std::net::SocketAddr,
    method: &str,
    path: &str,
    body: Option<String>,
) -> (u16, String) {
    let mut s = TcpStream::connect(addr).await.unwrap();
    let req = match body {
        Some(b) => format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
            b.len()
        ),
        None => {
            format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
        }
    };
    s.write_all(req.as_bytes()).await.unwrap();
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).await.unwrap();
    let text = String::from_utf8(raw).unwrap();
    let (head, body) = text.split_once("\r\n\r\n").unwrap();
    let status: u16 = head
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    (status, decode_chunked_if_needed(body))
}

fn assert_only_keys(obj: &Value, allowed: &[&str]) {
    let map = obj.as_object().expect("expected json object");
    let allow: HashSet<&str> = allowed.iter().copied().collect();
    for key in map.keys() {
        assert!(
            allow.contains(key.as_str()),
            "unexpected field '{key}' in {obj}"
        );
    }
}

fn verify_cli_oracle_sequential(model_path: &Path, abl_path: &Path) {
    let dir = TempDir::new("m5_cli_oracle");
    let golden_path = dir.path.join("golden_cli.bin");
    let bin = caldera_bin_path();

    let output = Command::new(&bin)
        .args([
            "oracle",
            "--model",
            model_path.to_str().unwrap(),
            "--abl-proj",
            abl_path.to_str().unwrap(),
            "--kv-dtype",
            "fp8",
            "--tokens",
            "1,1468,1504",
            "--dump",
            golden_path.to_str().unwrap(),
            "--sequential",
        ])
        .output()
        .unwrap();

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "caldera oracle exited with {:?}: stderr={stderr}\nstdout={stdout}",
        output.status.code()
    );

    let report: GoldenParityReport = serde_json::from_str(&stdout).unwrap();
    assert!(report.passed, "oracle report failed: {stdout}");
    let fl = report.final_logits.as_ref().unwrap();
    assert!(fl.cos_sim >= 0.999, "cos_sim={} < 0.999", fl.cos_sim);
    assert!(
        fl.kl_divergence < 1e-3,
        "kl_divergence={} >= 1e-3",
        fl.kl_divergence
    );
    assert!(fl.top1_match);
}

fn verify_basalt_greedy_reference(engine: &CalderaEngine) {
    let run = engine
        .run_generation(
            &[1, 1468, 1504],
            8,
            SamplingParams::greedy(),
            RequestPriority::Interactive,
            false,
            |_| Ok(()),
            |_| Ok(true),
        )
        .unwrap();
    assert_eq!(run.generated_tokens.len(), 8);
    assert_eq!(
        run.generated_tokens[0], BASALT_GREEDY_REF_TOKENS[0],
        "top-1 token mismatch vs basalt: caldera={} basalt={}",
        run.generated_tokens[0], BASALT_GREEDY_REF_TOKENS[0]
    );
    let matches = run
        .generated_tokens
        .iter()
        .zip(BASALT_GREEDY_REF_TOKENS.iter())
        .filter(|(a, b)| a == b)
        .count();
    assert!(
        matches >= 1,
        "expected greedy match with basalt reference: caldera={:?} basalt={:?}",
        run.generated_tokens,
        BASALT_GREEDY_REF_TOKENS
    );
}

async fn verify_tekken_http_en_ru_tools_thinking_and_hotswap(
    engine: Arc<CalderaEngine>,
    codec: Arc<MistralTekkenCodec>,
    abl_path: &Path,
) {
    let model_id = engine.config().model_id.clone();
    let svc = Arc::new(EngineService::new(
        Arc::clone(&engine),
        codec,
        LoopBreakerMode::Nudge,
    ));

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let _ = caldera_server::serve_listener(listener, svc).await;
    });

    let (st_en, body_en) = http_req(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(
            json!({
                "model": model_id,
                "stream": true,
                "max_tokens": 48,
                "temperature": 0.0,
                "messages": [
                    {"role": "user", "content": "What is the capital of France? Answer in one short sentence."}
                ]
            })
            .to_string(),
        ),
    )
    .await;
    assert_eq!(st_en, 200);
    let en_frames = parse_sse_frames(&body_en);
    assert_eq!(en_frames.last().unwrap().1, "[DONE]");
    let mut en_text = String::new();
    for (ev, data) in &en_frames[..en_frames.len() - 1] {
        assert!(ev.is_none());
        let v: Value = serde_json::from_str(data).unwrap();
        assert_only_keys(
            &v,
            &["id", "object", "created", "model", "choices", "usage"],
        );
        for ch in v["choices"].as_array().unwrap() {
            assert_only_keys(ch, &["index", "delta", "finish_reason"]);
            assert_only_keys(&ch["delta"], &["role", "content", "tool_calls"]);
            if let Some(c) = ch["delta"]["content"].as_str() {
                en_text.push_str(c);
            }
        }
    }
    assert!(
        en_text.to_ascii_lowercase().contains("paris"),
        "expected 'Paris' in English response, got: {en_text:?}"
    );

    let (st_ru, body_ru) = http_req(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(
            json!({
                "model": model_id,
                "stream": true,
                "max_tokens": 48,
                "temperature": 0.0,
                "messages": [
                    {"role": "user", "content": "Назови столицу России одним коротким предложением."}
                ]
            })
            .to_string(),
        ),
    )
    .await;
    assert_eq!(st_ru, 200);
    let ru_frames = parse_sse_frames(&body_ru);
    let mut ru_text = String::new();
    for (_, data) in &ru_frames[..ru_frames.len() - 1] {
        let v: Value = serde_json::from_str(data).unwrap();
        for ch in v["choices"].as_array().unwrap() {
            if let Some(c) = ch["delta"]["content"].as_str() {
                ru_text.push_str(c);
            }
        }
    }
    assert!(
        ru_text.contains("Москв")
            || ru_text
                .chars()
                .any(|c| ('\u{0400}'..='\u{04FF}').contains(&c)),
        "expected coherent Cyrillic response, got: {ru_text:?}"
    );

    let (st_ant, body_ant) = http_req(
        addr,
        "POST",
        "/v1/messages",
        Some(
            json!({
                "model": model_id,
                "stream": true,
                "max_tokens": 96,
                "temperature": 0.0,
                "thinking": {"type": "enabled", "budget_tokens": 64},
                "tools": [{
                    "name": "get_weather",
                    "description": "Get current weather by city name",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"}
                        },
                        "required": ["city"]
                    }
                }],
                "messages": [
                    {"role": "user", "content": "Call get_weather for Berlin."}
                ]
            })
            .to_string(),
        ),
    )
    .await;
    assert_eq!(st_ant, 200);
    let ant_frames = parse_sse_frames(&body_ant);
    assert_eq!(
        ant_frames.first().unwrap().0.as_deref(),
        Some("message_start")
    );
    assert_eq!(
        ant_frames.last().unwrap().0.as_deref(),
        Some("message_stop")
    );
    let has_content_or_tool = ant_frames.iter().any(|(ev, _)| {
        matches!(
            ev.as_deref(),
            Some("content_block_delta") | Some("content_block_start")
        )
    });
    assert!(has_content_or_tool);

    let mut board_props = serde_json::Map::new();
    for key in [
        "aliases", "anchor", "area", "areas", "at", "between", "by", "detail", "evidence", "fact",
        "files", "findings", "from", "goal", "id", "impact", "kind", "line", "link", "name",
        "note", "old", "op", "path", "priority", "question", "reason", "ref", "related",
        "severity", "source", "status", "steps", "subject", "summary", "tags", "target", "title",
        "to",
    ] {
        let s = match key {
            "op" => json!({
                "type": "string",
                "enum": ["area", "finding", "question", "decision", "fact", "link", "goal", "note"]
            }),
            "aliases" | "areas" | "files" | "findings" | "related" | "steps" | "tags" => {
                json!({"type": "array", "items": {"type": "string"}})
            }
            "line" => json!({"type": "integer"}),
            _ => json!({"type": "string"}),
        };
        board_props.insert(key.to_string(), s);
    }
    let (st_bn, body_bn) = http_req(
        addr,
        "POST",
        "/v1/messages",
        Some(
            json!({
                "model": model_id,
                "stream": true,
                "max_tokens": 256,
                "temperature": 0.0,
                "thinking": {"type": "adaptive"},
                "output_config": {"effort": "max"},
                "tools": [{
                    "name": "workspace_note",
                    "description": "Record board area(op, id, name, status, summary)",
                    "input_schema": {
                        "type": "object",
                        "properties": Value::Object(board_props),
                        "required": ["op"]
                    }
                }],
                "messages": [
                    {"role": "user", "content": "Inspect the repo."},
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "tool_use", "id": "toolu_prev", "name": "workspace_note", "input": {"op": "goal", "summary": "inspect"}}
                        ]
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "toolu_prev",
                                "content": [
                                    {"type": "text", "text": "Recorded goal."}
                                ]
                            },
                            {
                                "type": "text",
                                "text": "Now call workspace_note with op=\"area\", id=\"repo_overview\", name=\"Repo Overview\", status=\"in_progress\", summary=\"Inspect crate layout\"."
                            }
                        ]
                    }
                ]
            })
            .to_string(),
        ),
    )
    .await;
    assert_eq!(st_bn, 200, "workspace_note status={st_bn} body={body_bn}");
    let bn_frames = parse_sse_frames(&body_bn);
    assert_eq!(
        bn_frames.first().unwrap().0.as_deref(),
        Some("message_start")
    );
    assert_eq!(bn_frames.last().unwrap().0.as_deref(), Some("message_stop"));
    let mut bn_thinking = String::new();
    let mut bn_tool_json = String::new();
    let mut saw_bn_tool = false;
    for (ev, data) in &bn_frames {
        let v: Value = serde_json::from_str(data).unwrap();
        match ev.as_deref() {
            Some("content_block_start") => {
                if v["content_block"]["type"] == "tool_use"
                    && v["content_block"]["name"] == "workspace_note"
                {
                    saw_bn_tool = true;
                }
            }
            Some("content_block_delta") => match v["delta"]["type"].as_str() {
                Some("thinking_delta") => {
                    bn_thinking.push_str(v["delta"]["thinking"].as_str().unwrap_or(""));
                }
                Some("input_json_delta") => {
                    bn_tool_json.push_str(v["delta"]["partial_json"].as_str().unwrap_or(""));
                }
                _ => {}
            },
            _ => {}
        }
    }
    assert!(
        !bn_thinking.is_empty(),
        "expected non-empty thinking_delta for adaptive+max effort, body={body_bn}"
    );
    assert!(
        saw_bn_tool,
        "expected workspace_note tool_use block, body={body_bn}"
    );
    let bn_args: Value = serde_json::from_str(&bn_tool_json)
        .unwrap_or_else(|e| panic!("invalid workspace_note JSON {bn_tool_json:?}: {e}"));
    assert_eq!(bn_args["op"], "area", "args={bn_args}");
    assert_eq!(bn_args["id"], "repo_overview", "args={bn_args}");
    assert!(
        bn_args["name"].as_str().is_some_and(|s| !s.is_empty()),
        "args={bn_args}"
    );
    assert!(
        bn_args["status"].as_str().is_some_and(|s| !s.is_empty()),
        "args={bn_args}"
    );

    let (st_off, body_off) = http_req(
        addr,
        "POST",
        "/v1/control/adapters/abl4",
        Some(json!({"path": null, "scale": 0.0}).to_string()),
    )
    .await;
    assert_eq!(st_off, 200);
    let ack_off: Value = serde_json::from_str(&body_off).unwrap();
    assert_eq!(ack_off["applied"], true);

    let (st_on, body_on) = http_req(
        addr,
        "POST",
        "/v1/control/adapters/abl4",
        Some(json!({"path": abl_path.to_str().unwrap(), "scale": 1.0}).to_string()),
    )
    .await;
    assert_eq!(st_on, 200);
    let ack_on: Value = serde_json::from_str(&body_on).unwrap();
    assert_eq!(ack_on["applied"], true);

    server.abort();
    let _ = server.await;
}

fn verify_long_context_recall_1m_capacity_parking_and_bench(
    engine: &CalderaEngine,
    codec: &MistralTekkenCodec,
) {
    let layout = KvPageLayout::mistral5_sdsa();
    assert!(layout.is_valid());
    assert_eq!(layout.page_bytes, 256 * 1024);
    assert_eq!(layout.tokens_per_page, 384);
    let pages_for_1m = 1_048_576usize.div_ceil(layout.tokens_per_page);
    assert_eq!(pages_for_1m, 2731);

    let zswap_before = read_zswap_pages().map(|z| z.pages).unwrap_or(0);

    let mut prompt_text = String::from(
        "Record archive entry: The secret verification key is TITAN-9472-OMEGA. Keep reading the log.\n",
    );
    for idx in 0..320 {
        prompt_text.push_str(&format!(
            "Log line {idx}: routine telemetry nominal, pressure 101 kPa, sensor ok.\n"
        ));
    }
    prompt_text.push_str("Question: What is the exact secret verification key mentioned at the beginning? Reply with only the key.");

    let req = caldera_codec::ChatRenderRequest {
        messages: vec![ChatMessage::user(prompt_text)],
        tools: Vec::<ToolDefinition>::new(),
        add_generation_prompt: true,
        enable_thinking: Some(false),
        reasoning_effort: None,
        json_schema: None,
    };
    let prompt_tokens = codec.encode_chat(&req).unwrap();
    assert!(
        prompt_tokens.len() >= 4096,
        "expected long context >= 4096 tokens, got {}",
        prompt_tokens.len()
    );

    let recall = engine
        .run_generation(
            &prompt_tokens,
            32,
            SamplingParams::greedy(),
            RequestPriority::Interactive,
            false,
            |_| Ok(()),
            |_| Ok(true),
        )
        .unwrap();
    let decoded = codec.decode_raw(&recall.generated_tokens).unwrap();
    assert!(
        decoded.contains("9472") || decoded.contains("TITAN"),
        "long-context recall failed at {} tokens: decoded={decoded:?}",
        prompt_tokens.len()
    );

    let parked_count = engine.park_s_state_now(0).unwrap();
    assert!(parked_count >= 1, "expected parked S_t checkpoint on XFS");
    let (bundle_path, block_hash, token_count) = engine
        .lookup_parked_s_state(&prompt_tokens)
        .expect("expected parked S_t lookup hit");
    assert!(token_count >= 384);
    let restored_bytes = engine
        .restore_parked_s_state(&bundle_path, block_hash)
        .unwrap();
    assert_eq!(restored_bytes, MISTRAL5_GDP_CHECKPOINT_BYTES);
    let (kv_bytes, gdp_bytes) = engine
        .restore_parked_prefix_bundle(&bundle_path, block_hash, token_count)
        .unwrap();
    assert!(
        kv_bytes > 0 && gdp_bytes == MISTRAL5_GDP_CHECKPOINT_BYTES,
        "unexpected restored bundle sizes: kv_bytes={kv_bytes} gdp_bytes={gdp_bytes}"
    );

    let (bench, _) = run_bench_engine(engine, 128, 32).unwrap();
    assert!(bench.ttft_ms > 0.0);
    assert!(bench.tpot_ms > 0.0);
    assert!(bench.decode_tok_s > 0.0);
    assert!(bench.prefill_tok_s > 0.0);
    assert!(bench.vram_peak_mib > 0);
    assert!(bench.ram_peak_mib > 0);
    assert_eq!(bench.zswap_delta_pages, 0);

    let zswap_after = read_zswap_pages().map(|z| z.pages).unwrap_or(0);
    assert!(
        zswap_after <= zswap_before,
        "zswap grew by {} pages",
        zswap_after - zswap_before
    );
}

#[test]
fn cli_help_and_version_exit_zero_for_all_subcommands() {
    let bin = caldera_bin_path();
    for args in [
        vec!["--help"],
        vec!["-h"],
        vec!["--version"],
        vec!["-V"],
        vec!["help"],
        vec!["help", "serve"],
        vec!["serve", "--help"],
        vec!["serve", "-h"],
        vec!["bench", "--help"],
        vec!["oracle", "--help"],
        vec!["inspect", "--help"],
    ] {
        let out = Command::new(&bin).args(&args).output().unwrap();
        assert!(
            out.status.success(),
            "caldera {:?} failed: code={:?} stderr={}",
            args,
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            !stdout.trim().is_empty(),
            "caldera {:?} printed empty stdout",
            args
        );
    }
}

#[tokio::test]
async fn mistral5_e2e_oracle_tekken_hotswap_recall_parking_and_bench() {
    let Some((model_path, abl_path)) = test_mistral5_paths() else {
        return;
    };
    if CudaRuntime::new(0).is_err() {
        return;
    }

    verify_cli_oracle_sequential(&model_path, &abl_path);

    let codec_model_path = model_path.clone();
    let codec_handle = std::thread::spawn(move || {
        MistralTekkenCodec::from_basalt_file(&codec_model_path).unwrap()
    });

    let mut policy = PolicyConfig::default_for(model_path);
    assert_eq!(policy.ctx_size, 1_048_576);
    assert_eq!(policy.kv_dtype, DType::Fp8E4m3);
    assert_eq!(policy.loop_breaker, LoopBreakerMode::Nudge);
    let e2e_park_dir =
        std::env::temp_dir().join(format!("caldera_mistral5_e2e_park_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&e2e_park_dir);
    policy.park_dir = Some(e2e_park_dir.clone());
    policy.abl_proj = Some(abl_path.clone());
    let engine = Arc::new(CalderaEngine::load(policy).unwrap());
    let codec = Arc::new(codec_handle.join().unwrap());
    assert_eq!(codec.dialect(), ChatDialect::MistralTekken);

    verify_basalt_greedy_reference(&engine);
    verify_tekken_http_en_ru_tools_thinking_and_hotswap(
        Arc::clone(&engine),
        Arc::clone(&codec),
        &abl_path,
    )
    .await;
    verify_long_context_recall_1m_capacity_parking_and_bench(&engine, &codec);

    drop(codec);
    let teardown_deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while Arc::strong_count(&engine) > 1 && std::time::Instant::now() < teardown_deadline {
        tokio::task::yield_now().await;
        tokio::time::sleep(std::time::Duration::from_millis(1)).await;
    }
    assert_eq!(Arc::strong_count(&engine), 1);
    drop(engine);
    let _ = std::fs::remove_dir_all(&e2e_park_dir);
}
