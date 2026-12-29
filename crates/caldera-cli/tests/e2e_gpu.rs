use caldera_cli::{EngineService, captured_to_golden, run_bench_engine};
use caldera_codec::{ChatDialect, HfChatCodec, LoopBreakerMode};
use caldera_core::{CalderaEngine, PolicyConfig, RequestPriority, SamplingParams};
use caldera_cpu::f32_to_bf16;
use caldera_cuda::CudaRuntime;
use caldera_formats::{Abl4File, Abl4Header, Abl4Layer, SafetensorsModel};
use caldera_hal::DType;
use caldera_models::{CpuDenseGqaRef, ModelConfig};
use caldera_oracle::{
    GoldenTrace, LayerTrace, ParityThresholds, compare_tensors, verify_golden_trace,
};
use serde_json::{Value, json};
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::Mutex as AsyncMutex;

static GPU_TEST_MUTEX: AsyncMutex<()> = AsyncMutex::const_new(());

struct Lcg(u64);

impl Lcg {
    fn next_f32(&mut self, scale: f32) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((self.0 >> 40) as u32) as f32 / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }
}

fn bf16_vec_bytes(rng: &mut Lcg, n: usize, scale: f32, bias: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(n * 2);
    for _ in 0..n {
        let v = rng.next_f32(scale) + bias;
        out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
    }
    out
}

fn build_safetensors(entries: &[(&str, &str, &[usize], Vec<u8>)]) -> Vec<u8> {
    let mut hdr_map = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, dtype, shape, data) in entries {
        let start = payload.len() as u64;
        payload.extend_from_slice(data);
        let end = payload.len() as u64;
        hdr_map.insert(
            (*name).to_string(),
            json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, end]
            }),
        );
    }
    let hdr_bytes = serde_json::to_vec(&Value::Object(hdr_map)).unwrap();
    let mut out = Vec::with_capacity(8 + hdr_bytes.len() + payload.len());
    out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&hdr_bytes);
    out.extend_from_slice(&payload);
    out
}

fn byte_level_tokenizer_json(dialect: ChatDialect) -> String {
    let mut vocab = serde_json::Map::new();
    let mut id = 0usize;
    for byte in 0x20u8..=0x7eu8 {
        let sym = if byte == b' ' {
            "\u{0120}".to_string()
        } else {
            (byte as char).to_string()
        };
        vocab.insert(sym, json!(id));
        id += 1;
    }
    vocab.insert("\u{010a}".to_string(), json!(id));
    id += 1;

    let specials: &[&str] = match dialect {
        ChatDialect::Qwen => &[
            "<|im_start|>",
            "<|im_end|>",
            "<|endoftext|>",
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
        ],
        ChatDialect::Llama => &[
            "<|begin_of_text|>",
            "<|end_of_text|>",
            "<|start_header_id|>",
            "<|end_header_id|>",
            "<|eot_id|>",
        ],
        ChatDialect::MistralTekken => &["<s>", "</s>", "[INST]", "[/INST]"],
        ChatDialect::MuseGlimmer => &[
            "<|begin_of_text|>",
            "<|end_of_text|>",
            "<|start|>",
            "<|message|>",
            "<|eom|>",
            "<|eot|>",
        ],
        ChatDialect::DeepSeekV41 => &[
            "<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}>",
            "<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>",
            "<\u{ff5c}User\u{ff5c}>",
            "<\u{ff5c}Assistant\u{ff5c}>",
            "<\u{ff5c}System\u{ff5c}>",
            "<think>",
            "</think>",
        ],
    };
    let mut added_tokens = Vec::new();
    for &tok in specials {
        added_tokens.push(json!({
            "id": id,
            "content": tok,
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
            "special": true
        }));
        id += 1;
    }

    json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added_tokens,
        "normalizer": null,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": false
        },
        "post_processor": null,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": false
        },
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": false,
            "vocab": vocab,
            "merges": []
        }
    })
    .to_string()
}

fn create_synthetic_model_dir(
    tag: &str,
    qk_norm: bool,
    attention_bias: bool,
    tie_embeddings: bool,
    prefix: &str,
) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "caldera_e2e_{}_{}_{}",
        tag,
        std::process::id(),
        if qk_norm { "qknorm" } else { "llama" }
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let hidden = 128usize;
    let num_layers = 2usize;
    let num_q_heads = 4usize;
    let num_kv_heads = 2usize;
    let head_dim = 32usize;
    let q_dim = num_q_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;
    let inter = 256usize;
    let vocab = 256usize;

    let mut rng = Lcg(0x1234_5678_9abc_def0 ^ if qk_norm { 0x55 } else { 0xaa });
    let mut entries: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    entries.push((
        format!("{prefix}embed_tokens.weight"),
        "BF16",
        vec![vocab, hidden],
        bf16_vec_bytes(&mut rng, vocab * hidden, 0.25, 0.0),
    ));
    entries.push((
        format!("{prefix}norm.weight"),
        "BF16",
        vec![hidden],
        bf16_vec_bytes(&mut rng, hidden, 0.1, 1.0),
    ));
    if !tie_embeddings {
        entries.push((
            "lm_head.weight".to_string(),
            "BF16",
            vec![vocab, hidden],
            bf16_vec_bytes(&mut rng, vocab * hidden, 0.15, 0.0),
        ));
    }
    entries.push((
        "model.visual.dummy.weight".to_string(),
        "BF16",
        vec![8, 8],
        bf16_vec_bytes(&mut rng, 64, 0.1, 0.0),
    ));

    for l in 0..num_layers {
        let lp = format!("{prefix}layers.{l}");
        entries.push((
            format!("{lp}.input_layernorm.weight"),
            "BF16",
            vec![hidden],
            bf16_vec_bytes(&mut rng, hidden, 0.1, 1.0),
        ));
        entries.push((
            format!("{lp}.post_attention_layernorm.weight"),
            "BF16",
            vec![hidden],
            bf16_vec_bytes(&mut rng, hidden, 0.1, 1.0),
        ));
        entries.push((
            format!("{lp}.self_attn.q_proj.weight"),
            "BF16",
            vec![q_dim, hidden],
            bf16_vec_bytes(&mut rng, q_dim * hidden, 0.1, 0.0),
        ));
        entries.push((
            format!("{lp}.self_attn.k_proj.weight"),
            "BF16",
            vec![kv_dim, hidden],
            bf16_vec_bytes(&mut rng, kv_dim * hidden, 0.1, 0.0),
        ));
        entries.push((
            format!("{lp}.self_attn.v_proj.weight"),
            "BF16",
            vec![kv_dim, hidden],
            bf16_vec_bytes(&mut rng, kv_dim * hidden, 0.1, 0.0),
        ));
        entries.push((
            format!("{lp}.self_attn.o_proj.weight"),
            "BF16",
            vec![hidden, q_dim],
            bf16_vec_bytes(&mut rng, hidden * q_dim, 0.1, 0.0),
        ));
        if attention_bias {
            entries.push((
                format!("{lp}.self_attn.q_proj.bias"),
                "BF16",
                vec![q_dim],
                bf16_vec_bytes(&mut rng, q_dim, 0.05, 0.0),
            ));
            entries.push((
                format!("{lp}.self_attn.k_proj.bias"),
                "BF16",
                vec![kv_dim],
                bf16_vec_bytes(&mut rng, kv_dim, 0.05, 0.0),
            ));
            entries.push((
                format!("{lp}.self_attn.v_proj.bias"),
                "BF16",
                vec![kv_dim],
                bf16_vec_bytes(&mut rng, kv_dim, 0.05, 0.0),
            ));
        }
        if qk_norm {
            entries.push((
                format!("{lp}.self_attn.q_norm.weight"),
                "BF16",
                vec![head_dim],
                bf16_vec_bytes(&mut rng, head_dim, 0.1, 1.0),
            ));
            entries.push((
                format!("{lp}.self_attn.k_norm.weight"),
                "BF16",
                vec![head_dim],
                bf16_vec_bytes(&mut rng, head_dim, 0.1, 1.0),
            ));
        }
        entries.push((
            format!("{lp}.mlp.gate_proj.weight"),
            "BF16",
            vec![inter, hidden],
            bf16_vec_bytes(&mut rng, inter * hidden, 0.1, 0.0),
        ));
        entries.push((
            format!("{lp}.mlp.up_proj.weight"),
            "BF16",
            vec![inter, hidden],
            bf16_vec_bytes(&mut rng, inter * hidden, 0.1, 0.0),
        ));
        entries.push((
            format!("{lp}.mlp.down_proj.weight"),
            "BF16",
            vec![hidden, inter],
            bf16_vec_bytes(&mut rng, hidden * inter, 0.1, 0.0),
        ));
    }

    let borrowed: Vec<(&str, &str, &[usize], Vec<u8>)> = entries
        .into_iter()
        .map(|(n, d, s, b)| {
            (
                Box::leak(n.into_boxed_str()) as &str,
                d,
                Box::leak(s.into_boxed_slice()) as &[usize],
                b,
            )
        })
        .collect();
    let st_bytes = build_safetensors(&borrowed);
    fs::write(dir.join("model.safetensors"), &st_bytes).unwrap();

    let model_type = if qk_norm {
        "qwen3"
    } else if attention_bias {
        "qwen2"
    } else {
        "llama"
    };
    let arch = if qk_norm {
        "Qwen3ForCausalLM"
    } else if attention_bias {
        "Qwen2ForCausalLM"
    } else {
        "LlamaForCausalLM"
    };
    let cfg_json = json!({
        "architectures": [arch],
        "model_type": model_type,
        "hidden_size": hidden,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_q_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "intermediate_size": inter,
        "vocab_size": vocab,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": tie_embeddings,
        "attention_bias": attention_bias,
        "qk_norm": qk_norm,
        "max_position_embeddings": 2048
    });
    fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&cfg_json).unwrap(),
    )
    .unwrap();

    let dialect = if qk_norm || attention_bias {
        ChatDialect::Qwen
    } else {
        ChatDialect::Llama
    };
    fs::write(
        dir.join("tokenizer.json"),
        byte_level_tokenizer_json(dialect),
    )
    .unwrap();

    dir
}

fn create_offdiag_abl4(path: &Path, hidden: usize, num_layers: usize) {
    let mut layers = Vec::with_capacity(num_layers);
    for l in 0..num_layers {
        let mut basis = vec![0.0f32; hidden * 2];
        if l == 0 {
            basis[0] = 1.0;
            basis[3] = 1.0;
        }
        layers.push(Abl4Layer {
            layer_index: l,
            rank: if l == 0 { 2 } else { 0 },
            hidden_size: hidden,
            max_rank: 2,
            attn_matrix: if l == 0 {
                vec![0.5, 0.25, 0.0, 0.5]
            } else {
                vec![0.0; 4]
            },
            mlp_matrix: vec![0.0; 4],
            basis,
        });
    }
    let abl = Abl4File {
        path: None,
        header: Abl4Header {
            hidden_size: hidden,
            num_layers,
            max_rank: 2,
        },
        layers,
    };
    let mut buf = Vec::new();
    abl.write_to(&mut buf).unwrap();
    fs::write(path, &buf).unwrap();
}

fn self_vm_swap_kib() -> u64 {
    let Ok(status) = fs::read_to_string("/proc/self/status") else {
        return 0;
    };
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmSwap:") {
            return rest
                .split_whitespace()
                .next()
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(0);
        }
    }
    0
}

fn create_synthetic_abl4(path: &Path, hidden: usize, num_layers: usize) {
    let mut layers = Vec::with_capacity(num_layers);
    for l in 0..num_layers {
        let mut basis = vec![0.0f32; hidden];
        if l == 0 {
            basis[0] = 1.0;
        }
        layers.push(Abl4Layer {
            layer_index: l,
            rank: usize::from(l == 0),
            hidden_size: hidden,
            max_rank: 1,
            attn_matrix: vec![if l == 0 { 0.5 } else { 0.0 }],
            mlp_matrix: vec![if l == 0 { 0.25 } else { 0.0 }],
            basis,
        });
    }
    let abl = Abl4File {
        path: None,
        header: Abl4Header {
            hidden_size: hidden,
            num_layers,
            max_rank: 1,
        },
        layers,
    };
    let mut buf = Vec::new();
    abl.write_to(&mut buf).unwrap();
    fs::write(path, &buf).unwrap();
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

fn assert_only_keys(obj: &Value, allowed: &[&str]) {
    let map = obj.as_object().expect("expected json object");
    let allow: HashSet<&str> = allowed.iter().copied().collect();
    for key in map.keys() {
        assert!(
            allow.contains(key.as_str()),
            "unexpected custom field '{key}' in {obj}"
        );
    }
}

fn run_synthetic_parity_case(
    tag: &str,
    qk_norm: bool,
    attention_bias: bool,
    tie_embeddings: bool,
    prefix: &str,
) {
    let dir = create_synthetic_model_dir(tag, qk_norm, attention_bias, tie_embeddings, prefix);
    let prompt = vec![5u32, 17, 42, 88, 123, 9];
    let decode_steps = 8usize;

    let st = SafetensorsModel::open(&dir).unwrap();
    let cfg = ModelConfig::load_for_path(&dir, &st, DType::Bf16).unwrap();
    assert_eq!(cfg.qk_norm, qk_norm);
    assert_eq!(cfg.attention_bias, attention_bias);
    assert_eq!(cfg.tie_word_embeddings, tie_embeddings);

    let mut cpu_ref = CpuDenseGqaRef::load(&st, cfg.clone(), None).unwrap();
    let cpu_prefill = cpu_ref.forward_tokens(&prompt);
    let mut cpu_tokens = Vec::with_capacity(decode_steps);
    let mut cur_logits = cpu_prefill.logits.clone();
    for step in 0..decode_steps {
        let (tok, _) =
            caldera_core::sample_next_token(&cur_logits, &SamplingParams::greedy(), step as u64);
        cpu_tokens.push(tok);
        if step + 1 < decode_steps {
            cur_logits = cpu_ref.forward_tokens(&[tok]).logits;
        }
    }

    let mut policy = PolicyConfig::default_for(dir.clone());
    policy.ctx_size = 1536;
    policy.kv_dtype = DType::Bf16;
    let engine = CalderaEngine::load(policy).unwrap();

    let run = engine
        .run_generation(
            &prompt,
            decode_steps,
            SamplingParams::greedy(),
            RequestPriority::Interactive,
            true,
            |_| Ok(()),
            |_| Ok(true),
        )
        .unwrap();
    assert_eq!(
        run.generated_tokens, cpu_tokens,
        "case {tag} token mismatch"
    );

    let ref_trace = GoldenTrace {
        model_id: cfg.model_id.clone(),
        prompt_tokens: prompt.clone(),
        hidden_size: cfg.hidden_size as u32,
        vocab_size: cfg.vocab_size as u32,
        layers: cpu_prefill
            .layers
            .into_iter()
            .map(|l| LayerTrace {
                layer_idx: l.layer_idx,
                hidden_state: l.hidden_state,
                router_logits: None,
                topk_ids: None,
            })
            .collect(),
        final_logits: cpu_prefill.logits,
    };
    let cand_trace = captured_to_golden(run.trace.unwrap());

    let golden_path = dir.join("golden.bin");
    ref_trace.save(&golden_path).unwrap();
    let loaded_ref = GoldenTrace::load(&golden_path).unwrap();

    let thresholds = ParityThresholds {
        min_cos_sim: 0.9999,
        max_abs_err: 0.1,
        max_rmse: 0.025,
        require_top1_match: true,
        max_kl_divergence: 1e-3,
        min_topk_overlap: 1.0,
    };
    let report = verify_golden_trace(&loaded_ref, &cand_trace, &thresholds);
    assert!(
        report.passed,
        "case {tag} parity failed: {}",
        report.to_json_pretty().unwrap()
    );
    for l in &report.layers {
        assert!(
            l.cos_sim >= 0.9999,
            "case {tag} layer {} cos={}",
            l.layer_idx,
            l.cos_sim
        );
    }
    let fl = report.final_logits.as_ref().unwrap();
    assert!(fl.top1_match);
    assert!(fl.kl_divergence < 1e-3);
    assert!(fl.cos_sim >= 0.9999);
    eprintln!(
        "synthetic {tag}: layers={} min_cos={:.7} final_cos={:.7} kl={:.3e} tokens={:?}",
        report.layers.len(),
        report
            .layers
            .iter()
            .map(|l| l.cos_sim)
            .fold(f64::INFINITY, f64::min),
        fl.cos_sim,
        fl.kl_divergence,
        run.generated_tokens
    );

    let offdiag_path = dir.join("offdiag.abl4");
    create_offdiag_abl4(&offdiag_path, cfg.hidden_size, cfg.num_layers);
    let offdiag_err = engine.swap_abl4(Some(&offdiag_path), 1.0).unwrap_err();
    assert!(
        offdiag_err.to_string().contains("off-diagonal"),
        "expected off-diagonal error, got: {offdiag_err}"
    );

    let abl_path = dir.join("test.abl4");
    create_synthetic_abl4(&abl_path, cfg.hidden_size, cfg.num_layers);
    engine.swap_abl4(Some(&abl_path), 1.0).unwrap();
    let abl = Abl4File::open(&abl_path).unwrap();
    cpu_ref.reset_cache();
    cpu_ref.set_abl4(&abl, 1.0);
    let cpu_abl = cpu_ref.forward_tokens(&prompt);
    let gpu_abl = engine.capture_prefill_trace(&prompt).unwrap();
    let abl_cos = compare_tensors(&cpu_abl.logits, &gpu_abl.final_logits).cosine_similarity;
    assert!(abl_cos >= 0.9999, "case {tag} abl4 cos={abl_cos}");
    engine.swap_abl4(None, 1.0).unwrap();

    let long_prompt: Vec<u32> = (0..514u32).map(|i| (i * 7 + 3) % 256).collect();
    let _ = engine
        .run_generation(
            &long_prompt,
            2,
            SamplingParams::greedy(),
            RequestPriority::Interactive,
            false,
            |_| Ok(()),
            |_| Ok(true),
        )
        .unwrap();
    assert_eq!(engine.prefix_cache_len(), 1);

    let mut long_prompt2 = long_prompt[..512].to_vec();
    long_prompt2.extend((0..514u32).map(|i| (i * 11 + 5) % 256));
    let mut swapped_mid_decode = false;
    let interleaved = engine
        .run_generation(
            &long_prompt2,
            3,
            SamplingParams::greedy(),
            RequestPriority::Interactive,
            false,
            |_| Ok(()),
            |info| {
                if info.step == 0 && !swapped_mid_decode {
                    engine.swap_abl4(Some(&abl_path), 1.0)?;
                    swapped_mid_decode = true;
                }
                Ok(true)
            },
        )
        .unwrap();
    assert!(swapped_mid_decode);
    assert_eq!(interleaved.generated_tokens.len(), 3);
    assert_eq!(engine.prefix_cache_len(), 0);
    assert_eq!(engine.kv_allocated_pages(), 0);
    engine.swap_abl4(None, 1.0).unwrap();

    let (bench, _) = run_bench_engine(&engine, 8, 8).unwrap();
    assert!(bench.decode_tok_s > 0.0);
    assert!(bench.ttft_ms > 0.0);
    assert_eq!(self_vm_swap_kib(), 0);
    assert_eq!(engine.kv_allocated_pages(), 0);

    if qk_norm {
        let mut fp8_policy = PolicyConfig::default_for(dir.clone());
        fp8_policy.ctx_size = 512;
        fp8_policy.kv_dtype = DType::Fp8E4m3;
        let fp8_engine = CalderaEngine::load(fp8_policy).unwrap();
        let fp8_trace = fp8_engine.capture_prefill_trace(&prompt).unwrap();
        let fp8_cos =
            compare_tensors(&loaded_ref.final_logits, &fp8_trace.final_logits).cosine_similarity;
        assert!(fp8_cos >= 0.995, "case {tag} fp8 kv cos={fp8_cos}");
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn live_synthetic_llama_qwen2_qwen3_gpu_parity_and_decode() {
    let _gpu_guard = GPU_TEST_MUTEX.blocking_lock();
    if CudaRuntime::new(0).is_err() {
        eprintln!("SKIPPING live_synthetic_llama_qwen2_qwen3_gpu_parity_and_decode: no CUDA GPU");
        return;
    }
    run_synthetic_parity_case("llama_dense", false, false, false, "model.");
    run_synthetic_parity_case("qwen3_qknorm", true, false, true, "model.language_model.");
    run_synthetic_parity_case("qwen2_bias", false, true, false, "model.");
}

#[tokio::test]
async fn live_tcp_openai_and_anthropic_sse_backed_by_real_gpu_engine() {
    let _gpu_guard = GPU_TEST_MUTEX.lock().await;
    if CudaRuntime::new(0).is_err() {
        eprintln!(
            "SKIPPING live_tcp_openai_and_anthropic_sse_backed_by_real_gpu_engine: no CUDA GPU"
        );
        return;
    }
    let dir = create_synthetic_model_dir("live_http", true, false, false, "model.");
    let codec = Arc::new(HfChatCodec::from_dir(&dir).unwrap());
    let mut policy = PolicyConfig::default_for(dir.clone());
    policy.ctx_size = 512;
    policy.kv_dtype = DType::Bf16;
    let engine = Arc::new(CalderaEngine::load(policy).unwrap());
    let model_id = engine.config().model_id.clone();
    let svc = Arc::new(EngineService::new(engine, codec, LoopBreakerMode::Observe));

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let _ = caldera_server::serve_listener(listener, svc).await;
    });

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

    let (st_models, body_models) = http_req(addr, "GET", "/v1/models", None).await;
    assert_eq!(st_models, 200);
    let mval: Value = serde_json::from_str(&body_models).unwrap();
    assert_eq!(mval["data"][0]["id"], model_id);

    let (st_tel, body_tel) = http_req(addr, "GET", "/v1/control/telemetry", None).await;
    assert_eq!(st_tel, 200);
    let tval: Value = serde_json::from_str(&body_tel).unwrap();
    assert_only_keys(
        &tval,
        &[
            "active_model",
            "vram_used_mib",
            "vram_free_mib",
            "ram_pool_mib",
            "host_vmm_mapped_mib",
            "host_vmm_total_mib",
            "disk_fallback_reads",
            "disk_fallback_ms",
            "last_ram_event",
            "expert_hit_pct",
            "active_requests",
            "loop_breaker_events",
            "models",
            "vram_broker",
            "host_memory_broker",
            "gpu_scheduler",
        ],
    );
    assert!(tval["models"].is_array());
    assert!(tval["vram_broker"].is_object());
    assert!(tval["host_memory_broker"].is_object());
    assert!(tval["gpu_scheduler"].is_object());

    let (st_tap, body_tap) = http_req(
        addr,
        "POST",
        "/v1/control/debug/taps",
        Some(
            json!({
                "enabled": false,
                "layers": [0],
                "capture_hidden": true,
                "capture_router_logits": false,
                "capture_final_logits": true
            })
            .to_string(),
        ),
    )
    .await;
    assert_eq!(st_tap, 200);
    let tap_val: Value = serde_json::from_str(&body_tap).unwrap();
    assert_eq!(tap_val["enabled"], false);
    assert_eq!(tap_val["overhead_active"], false);

    let (st_oai, body_oai) = http_req(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(
            json!({
                "model": model_id,
                "stream": true,
                "max_tokens": 6,
                "temperature": 0.0,
                "messages": [{"role": "user", "content": "Hello GPU"}]
            })
            .to_string(),
        ),
    )
    .await;
    assert_eq!(st_oai, 200);
    let oai_frames = parse_sse_frames(&body_oai);
    assert!(oai_frames.len() >= 3);
    assert_eq!(oai_frames.last().unwrap().1, "[DONE]");
    for (ev, data) in &oai_frames[..oai_frames.len() - 1] {
        assert!(ev.is_none());
        let v: Value = serde_json::from_str(data).unwrap();
        assert_only_keys(
            &v,
            &["id", "object", "created", "model", "choices", "usage"],
        );
        assert_eq!(v["object"], "chat.completion.chunk");
        for ch in v["choices"].as_array().unwrap() {
            assert_only_keys(ch, &["index", "delta", "finish_reason"]);
            assert_only_keys(&ch["delta"], &["role", "content", "tool_calls"]);
        }
    }
    let last_oai: Value = serde_json::from_str(&oai_frames[oai_frames.len() - 2].1).unwrap();
    let fr = last_oai["choices"][0]["finish_reason"].as_str().unwrap();
    assert!(matches!(fr, "stop" | "length"));

    let (st_ant, body_ant) = http_req(
        addr,
        "POST",
        "/v1/messages",
        Some(
            json!({
                "model": model_id,
                "stream": true,
                "max_tokens": 6,
                "temperature": 0.0,
                "messages": [{"role": "user", "content": "Hello GPU"}]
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
    let msg_delta_frame = ant_frames
        .iter()
        .find(|(ev, _)| ev.as_deref() == Some("message_delta"))
        .expect("missing message_delta");
    let md: Value = serde_json::from_str(&msg_delta_frame.1).unwrap();
    assert_only_keys(&md, &["type", "delta", "usage"]);
    assert_only_keys(&md["delta"], &["stop_reason", "stop_sequence"]);
    let sr = md["delta"]["stop_reason"].as_str().unwrap();
    assert!(matches!(sr, "end_turn" | "max_tokens"));

    let (st_idle, body_idle) = http_req(addr, "POST", "/v1/control/idle-release", None).await;
    assert_eq!(st_idle, 200);
    let idle_val: Value = serde_json::from_str(&body_idle).unwrap();
    assert_eq!(idle_val["released"], true);
    assert_eq!(idle_val["vram_used_mib"], 0);

    let (st_after, _) = http_req(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(
            json!({
                "model": model_id,
                "max_tokens": 4,
                "temperature": 0.0,
                "messages": [{"role": "user", "content": "wake"}]
            })
            .to_string(),
        ),
    )
    .await;
    assert_eq!(st_after, 200);

    server.abort();
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn live_real_weight_qwen3_4b_bf16_layer0_parity_and_bench() {
    let _gpu_guard = GPU_TEST_MUTEX.blocking_lock();
    let Some(model_path_str) = std::env::var_os("CALDERA_TEST_QWEN3VL_4B_SAFETENSORS") else {
        return;
    };
    let model_path = Path::new(&model_path_str);
    if !model_path.is_file() || CudaRuntime::new(0).is_err() {
        eprintln!(
            "SKIPPING live_real_weight_qwen3_4b_bf16_layer0_parity_and_bench: missing {} or CUDA GPU",
            model_path.display()
        );
        return;
    }

    let prompt: Vec<u32> = (0..16u32).map(|i| 100 + i * 37).collect();
    let cpu_prompt = prompt.clone();
    let cpu_model_path = model_path.to_path_buf();
    let cpu_handle = std::thread::spawn(move || {
        let st = SafetensorsModel::open(&cpu_model_path).unwrap();
        let cfg = ModelConfig::load_for_path(&cpu_model_path, &st, DType::Bf16).unwrap();
        let mut cpu_l0 = CpuDenseGqaRef::load(&st, cfg, Some(1)).unwrap();
        cpu_l0.forward_tokens(&cpu_prompt)
    });

    let mut policy = PolicyConfig::default_for(model_path.to_path_buf());
    policy.ctx_size = 2048;
    policy.kv_dtype = DType::Bf16;
    let engine = CalderaEngine::load(policy).unwrap();
    assert_eq!(engine.config().hidden_size, 2560);
    assert_eq!(engine.config().num_layers, 36);
    assert_eq!(engine.config().num_q_heads, 32);
    assert_eq!(engine.config().num_kv_heads, 8);
    assert_eq!(engine.config().head_dim, 128);
    assert!(engine.config().qk_norm);
    assert!(engine.config().tie_word_embeddings);

    let gpu_trace = engine.capture_prefill_trace(&prompt).unwrap();
    assert_eq!(gpu_trace.layers.len(), 36);
    assert_eq!(gpu_trace.final_logits.len(), 151_936);
    assert!(gpu_trace.final_logits.iter().all(|v| v.is_finite()));

    let cpu_out = cpu_handle.join().unwrap();
    let l0_metrics = compare_tensors(
        &cpu_out.layers[0].hidden_state,
        &gpu_trace.layers[0].hidden_state,
    );
    assert!(
        l0_metrics.cosine_similarity >= 0.999,
        "qwen3-4b layer0 cos_sim={} max_abs_err={} rmse={}",
        l0_metrics.cosine_similarity,
        l0_metrics.max_abs_err,
        l0_metrics.rmse
    );

    let (bench, gen_tokens) = run_bench_engine(&engine, 16, 16).unwrap();
    assert_eq!(gen_tokens.len(), 16);
    assert!(gen_tokens.iter().all(|&t| (t as usize) < 151_936));
    assert!(bench.ttft_ms > 0.0);
    assert!(bench.tpot_ms > 0.0);
    assert!(bench.decode_tok_s > 0.0);
    assert!(bench.vram_peak_mib >= 7000);
    assert_eq!(self_vm_swap_kib(), 0);
    if bench.ttft_ms < 2000.0 {
        assert!(bench.zswap_delta_pages <= 0);
    }
    eprintln!(
        "Qwen3-4B BF16 layer0 parity: cos_sim={:.6} max_abs_err={:.4e} rmse={:.4e}",
        l0_metrics.cosine_similarity, l0_metrics.max_abs_err, l0_metrics.rmse
    );
    eprintln!("Qwen3-4B BF16 BenchReport: {}", bench.to_json().unwrap());
}
