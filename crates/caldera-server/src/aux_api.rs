use crate::service::{EmbeddingsRequest, InferenceService, RerankRequest};
use crate::{ServerError, log_request_error};
use axum::Json;
use axum::extract::State;
use axum::http::{StatusCode, Uri};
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
struct EmbeddingDataWire {
    object: &'static str,
    index: usize,
    embedding: Vec<f32>,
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

fn aux_error_response(path: &str, err: ServerError) -> Response {
    let (status, err_type) = match &err {
        ServerError::BadRequest(_) => (StatusCode::BAD_REQUEST, "invalid_request_error"),
        ServerError::NotFound(_) => (StatusCode::NOT_FOUND, "not_found_error"),
        ServerError::ServiceUnavailable(_) => {
            (StatusCode::SERVICE_UNAVAILABLE, "service_unavailable_error")
        }
        ServerError::Internal(_) => (StatusCode::INTERNAL_SERVER_ERROR, "api_error"),
    };
    log_request_error("POST", path, status.as_u16(), err_type);
    (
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
        .into_response()
}

pub async fn embeddings<S: InferenceService>(
    State(service): State<Arc<S>>,
    Json(wire): Json<EmbeddingsWireRequest>,
) -> Response {
    let path = "/v1/embeddings";
    if let Some(ref fmt) = wire.encoding_format
        && !fmt.eq_ignore_ascii_case("float")
    {
        return aux_error_response(
            path,
            ServerError::BadRequest(format!("unsupported encoding_format '{fmt}' (use float)")),
        );
    }
    if wire.dimensions == Some(0) {
        return aux_error_response(
            path,
            ServerError::BadRequest("dimensions must be >= 1".to_string()),
        );
    }
    let inputs = match wire.input {
        EmbeddingsInputWire::Single(s) => vec![s],
        EmbeddingsInputWire::Batch(v) => v,
    };
    if inputs.is_empty() || inputs.iter().any(|s| s.is_empty()) {
        return aux_error_response(
            path,
            ServerError::BadRequest("input must be non-empty".to_string()),
        );
    }

    let input_count = inputs.len();
    let req = EmbeddingsRequest {
        model: wire.model,
        inputs,
        dimensions: wire.dimensions,
    };
    let svc = Arc::clone(&service);
    let res = match tokio::task::spawn_blocking(move || svc.embeddings(req)).await {
        Ok(r) => r,
        Err(e) => Err(ServerError::Internal(format!(
            "embeddings worker failed: {e}"
        ))),
    };

    match res {
        Ok(out) => {
            log_info(
                "req",
                &format!(
                    "POST {path} status=200 inputs={input_count} in_tok={} borrow_ms={:.1} compute_ms={:.1} total_ms={:.1}",
                    out.prompt_tokens, out.borrow_ms, out.compute_ms, out.total_ms
                ),
            );
            let data = out
                .data
                .into_iter()
                .map(|item| EmbeddingDataWire {
                    object: "embedding",
                    index: item.index,
                    embedding: item.embedding,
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
            (StatusCode::OK, Json(body)).into_response()
        }
        Err(err) => aux_error_response(path, err),
    }
}

pub async fn rerank<S: InferenceService>(
    State(service): State<Arc<S>>,
    uri: Uri,
    Json(wire): Json<RerankWireRequest>,
) -> Response {
    let path = uri.path().to_string();
    let documents: Vec<String> = wire
        .documents
        .into_iter()
        .map(RerankDocWire::into_text)
        .collect();
    if documents.is_empty() {
        return aux_error_response(
            &path,
            ServerError::BadRequest("documents must not be empty".to_string()),
        );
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
    };
    let svc = Arc::clone(&service);
    let res = match tokio::task::spawn_blocking(move || svc.rerank(req)).await {
        Ok(r) => r,
        Err(e) => Err(ServerError::Internal(format!("rerank worker failed: {e}"))),
    };

    match res {
        Ok(out) => {
            log_info(
                "req",
                &format!(
                    "POST {path} status=200 docs={doc_count} returned={} in_tok={} borrow_ms={:.1} compute_ms={:.1} total_ms={:.1}",
                    out.results.len(),
                    out.prompt_tokens,
                    out.borrow_ms,
                    out.compute_ms,
                    out.total_ms
                ),
            );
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
            (StatusCode::OK, Json(body)).into_response()
        }
        Err(err) => aux_error_response(&path, err),
    }
}
