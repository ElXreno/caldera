use crate::router::AppState;
use crate::service::{EmbeddingsRequest, InferenceService, RerankRequest};
use crate::{ServerError, log_request_error, resolve_request_id, with_request_id};
use axum::Json;
use axum::extract::State;
use axum::extract::rejection::JsonRejection;
use axum::http::{HeaderMap, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use caldera_core::log_info;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::sync::Arc;

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum EmbeddingsInputWire {
    Single(String),
    Batch(Vec<String>),
    Tokens(Vec<u32>),
    TokenBatch(Vec<Vec<u32>>),
}

#[derive(Debug, Deserialize)]
pub struct EmbeddingsWireRequest {
    #[serde(default)]
    model: Option<String>,
    input: EmbeddingsInputWire,
    #[serde(default)]
    encoding_format: Option<String>,
    #[serde(default)]
    dimensions: Option<usize>,
}

#[derive(Debug, Serialize)]
#[serde(untagged)]
enum EmbeddingVectorWire {
    Float(Vec<f32>),
    Base64(String),
}

#[derive(Debug, Serialize)]
struct EmbeddingDataWire {
    object: &'static str,
    index: usize,
    embedding: EmbeddingVectorWire,
}

#[derive(Debug, Serialize)]
struct AuxUsageWire {
    prompt_tokens: u32,
    total_tokens: u32,
}

#[derive(Debug, Serialize)]
struct EmbeddingsWireResponse {
    object: &'static str,
    data: Vec<EmbeddingDataWire>,
    model: String,
    usage: AuxUsageWire,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum RerankDocWire {
    Text(String),
    Object { text: String },
}

impl RerankDocWire {
    fn into_text(self) -> String {
        match self {
            Self::Text(s) => s,
            Self::Object { text } => text,
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct RerankWireRequest {
    #[serde(default)]
    model: Option<String>,
    query: String,
    #[serde(alias = "texts")]
    documents: Vec<RerankDocWire>,
    #[serde(default)]
    top_n: Option<usize>,
    #[serde(default)]
    return_documents: Option<bool>,
    #[serde(default)]
    instruction: Option<String>,
}

#[derive(Debug, Serialize)]
struct RerankDocEcho {
    text: String,
}

#[derive(Debug, Serialize)]
struct RerankResultWire {
    index: usize,
    relevance_score: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    document: Option<RerankDocEcho>,
}

#[derive(Debug, Serialize)]
struct RerankWireResponse {
    model: String,
    object: &'static str,
    results: Vec<RerankResultWire>,
    usage: AuxUsageWire,
}

fn encode_base64_bytes(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn encode_f32_le_base64(vals: &[f32]) -> String {
    let mut raw = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    encode_base64_bytes(&raw)
}

fn aux_error_response<S>(
    state: &AppState<S>,
    req_id: &str,
    path: &str,
    err: ServerError,
) -> Response {
    let (status, err_type) = match &err {
        ServerError::BadRequest(_) => (StatusCode::BAD_REQUEST, "invalid_request_error"),
        ServerError::NotFound(_) => (StatusCode::NOT_FOUND, "not_found_error"),
        ServerError::ServiceUnavailable(_) => {
            (StatusCode::SERVICE_UNAVAILABLE, "service_unavailable_error")
        }
        ServerError::Internal(_) => (StatusCode::INTERNAL_SERVER_ERROR, "api_error"),
    };
    log_request_error(
        Some(&state.monitor),
        req_id,
        "POST",
        path,
        status.as_u16(),
        err_type,
    );
    let resp = (
        status,
        Json(json!({
            "error": {
                "message": err.to_string(),
                "type": err_type,
                "param": serde_json::Value::Null,
                "code": serde_json::Value::Null
            }
        })),
    )
        .into_response();
    with_request_id(resp, req_id)
}

pub async fn embeddings<S: InferenceService>(
    State(state): State<AppState<S>>,
    headers: HeaderMap,
    payload: Result<Json<EmbeddingsWireRequest>, JsonRejection>,
) -> Response {
    let path = "/v1/embeddings";
    let req_id = resolve_request_id(&headers);
    let Json(wire) = match payload {
        Ok(j) => j,
        Err(rej) => {
            return aux_error_response(
                &state,
                &req_id,
                path,
                ServerError::BadRequest(rej.body_text()),
            );
        }
    };

    let want_base64 = match wire.encoding_format.as_deref() {
        None => false,
        Some(fmt) if fmt.eq_ignore_ascii_case("float") => false,
        Some(fmt) if fmt.eq_ignore_ascii_case("base64") => true,
        Some(fmt) => {
            return aux_error_response(
                &state,
                &req_id,
                path,
                ServerError::BadRequest(format!(
                    "unsupported encoding_format '{fmt}' (use float or base64)"
                )),
            );
        }
    };
    if wire.dimensions == Some(0) {
        return aux_error_response(
            &state,
            &req_id,
            path,
            ServerError::BadRequest("dimensions must be >= 1".to_string()),
        );
    }

    let (inputs, token_inputs) = match wire.input {
        EmbeddingsInputWire::Single(s) => (vec![s], Vec::new()),
        EmbeddingsInputWire::Batch(v) => (v, Vec::new()),
        EmbeddingsInputWire::Tokens(toks) => (Vec::new(), vec![toks]),
        EmbeddingsInputWire::TokenBatch(batch) => (Vec::new(), batch),
    };
    let valid_text = !inputs.is_empty() && !inputs.iter().any(String::is_empty);
    let valid_tokens = !token_inputs.is_empty() && !token_inputs.iter().any(Vec::is_empty);
    if !valid_text && !valid_tokens {
        return aux_error_response(
            &state,
            &req_id,
            path,
            ServerError::BadRequest("input must be non-empty".to_string()),
        );
    }

    let input_count = inputs.len().max(token_inputs.len());
    let req = EmbeddingsRequest {
        model: wire.model,
        inputs,
        token_inputs,
        dimensions: wire.dimensions,
        encoding_format: wire.encoding_format,
    };
    let svc = Arc::clone(&state.service);
    let res = match tokio::task::spawn_blocking(move || svc.embeddings(req)).await {
        Ok(r) => r,
        Err(e) => Err(ServerError::Internal(format!(
            "embeddings worker failed: {e}"
        ))),
    };

    match res {
        Ok(out) => {
            let msg = format!(
                "POST {path} req_id={req_id} status=200 inputs={input_count} in_tok={} borrow_ms={:.1} compute_ms={:.1} total_ms={:.1}",
                out.prompt_tokens, out.borrow_ms, out.compute_ms, out.total_ms
            );
            log_info("req", &msg);
            state.monitor.push_log("INFO", "req", &msg);
            let data = out
                .data
                .into_iter()
                .map(|item| EmbeddingDataWire {
                    object: "embedding",
                    index: item.index,
                    embedding: if want_base64 {
                        EmbeddingVectorWire::Base64(encode_f32_le_base64(&item.embedding))
                    } else {
                        EmbeddingVectorWire::Float(item.embedding)
                    },
                })
                .collect();
            let body = EmbeddingsWireResponse {
                object: "list",
                data,
                model: out.model,
                usage: AuxUsageWire {
                    prompt_tokens: out.prompt_tokens,
                    total_tokens: out.prompt_tokens,
                },
            };
            with_request_id((StatusCode::OK, Json(body)).into_response(), &req_id)
        }
        Err(err) => aux_error_response(&state, &req_id, path, err),
    }
}

pub async fn rerank<S: InferenceService>(
    State(state): State<AppState<S>>,
    headers: HeaderMap,
    uri: Uri,
    payload: Result<Json<RerankWireRequest>, JsonRejection>,
) -> Response {
    let path = uri.path().to_string();
    let req_id = resolve_request_id(&headers);
    let Json(wire) = match payload {
        Ok(j) => j,
        Err(rej) => {
            return aux_error_response(
                &state,
                &req_id,
                &path,
                ServerError::BadRequest(rej.body_text()),
            );
        }
    };

    if wire.query.trim().is_empty() {
        return aux_error_response(
            &state,
            &req_id,
            &path,
            ServerError::BadRequest("query must not be empty".to_string()),
        );
    }

    let documents: Vec<String> = wire
        .documents
        .into_iter()
        .map(RerankDocWire::into_text)
        .collect();
    if documents.is_empty() {
        return aux_error_response(
            &state,
            &req_id,
            &path,
            ServerError::BadRequest("documents must not be empty".to_string()),
        );
    }

    if wire.top_n == Some(0) {
        let model = wire
            .model
            .filter(|m| !m.trim().is_empty())
            .or_else(|| state.service.served_model_name())
            .unwrap_or_default();
        let body = RerankWireResponse {
            model,
            object: "list",
            results: Vec::new(),
            usage: AuxUsageWire {
                prompt_tokens: 0,
                total_tokens: 0,
            },
        };
        return with_request_id((StatusCode::OK, Json(body)).into_response(), &req_id);
    }

    let return_docs = wire.return_documents.unwrap_or(false);
    let doc_count = documents.len();
    let echo_docs = if return_docs {
        Some(documents.clone())
    } else {
        None
    };

    let req = RerankRequest {
        model: wire.model,
        query: wire.query,
        documents,
        top_n: wire.top_n,
        instruction: wire.instruction,
    };
    let svc = Arc::clone(&state.service);
    let res = match tokio::task::spawn_blocking(move || svc.rerank(req)).await {
        Ok(r) => r,
        Err(e) => Err(ServerError::Internal(format!("rerank worker failed: {e}"))),
    };

    match res {
        Ok(out) => {
            let msg = format!(
                "POST {path} req_id={req_id} status=200 docs={doc_count} returned={} in_tok={} borrow_ms={:.1} compute_ms={:.1} total_ms={:.1}",
                out.results.len(),
                out.prompt_tokens,
                out.borrow_ms,
                out.compute_ms,
                out.total_ms
            );
            log_info("req", &msg);
            state.monitor.push_log("INFO", "req", &msg);
            let results = out
                .results
                .into_iter()
                .map(|r| {
                    let document = echo_docs
                        .as_ref()
                        .and_then(|docs| docs.get(r.index))
                        .map(|text| RerankDocEcho { text: text.clone() });
                    RerankResultWire {
                        index: r.index,
                        relevance_score: r.relevance_score,
                        document,
                    }
                })
                .collect();
            let body = RerankWireResponse {
                model: out.model,
                object: "list",
                results,
                usage: AuxUsageWire {
                    prompt_tokens: out.prompt_tokens,
                    total_tokens: out.prompt_tokens,
                },
            };
            with_request_id((StatusCode::OK, Json(body)).into_response(), &req_id)
        }
        Err(err) => aux_error_response(&state, &req_id, &path, err),
    }
}
