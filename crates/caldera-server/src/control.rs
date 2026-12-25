use crate::router::AppState;
use crate::service::{DebugTapConfig, InferenceService, SwapAbl4Request, SwapLoraRequest};
use crate::{ServerError, resolve_request_id, with_request_id};
use axum::Json;
use axum::extract::State;
use axum::extract::rejection::JsonRejection;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use serde::Serialize;
use std::sync::Arc;

#[derive(Debug, Serialize)]
struct ControlErrorBody {
    error: String,
}

#[derive(Debug, Serialize)]
struct HealthBody {
    loaded: bool,
}

pub async fn get_health<S: InferenceService>(
    State(state): State<AppState<S>>,
    headers: HeaderMap,
) -> Response {
    let req_id = resolve_request_id(&headers);
    let loaded = state.service.is_loaded();
    let status = if loaded {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    with_request_id(
        (status, Json(HealthBody { loaded })).into_response(),
        &req_id,
    )
}

pub async fn get_telemetry<S: InferenceService>(
    State(state): State<AppState<S>>,
    headers: HeaderMap,
) -> Response {
    let req_id = resolve_request_id(&headers);
    let tel = state.service.telemetry();
    with_request_id((StatusCode::OK, Json(tel)).into_response(), &req_id)
}

pub async fn swap_abl4<S: InferenceService>(
    State(state): State<AppState<S>>,
    headers: HeaderMap,
    payload: Result<Json<SwapAbl4Request>, JsonRejection>,
) -> Response {
    let req_id = resolve_request_id(&headers);
    let Json(req) = match payload {
        Ok(j) => j,
        Err(rej) => return control_bad_json(&state, &req_id, rej),
    };
    let svc = Arc::clone(&state.service);
    let res = match tokio::task::spawn_blocking(move || svc.swap_abl4(req)).await {
        Ok(r) => r,
        Err(e) => Err(ServerError::Internal(format!("abl4 worker failed: {e}"))),
    };
    let resp = match res {
        Ok(ack) => (StatusCode::OK, Json(ack)).into_response(),
        Err(err) => control_error(&state, &req_id, err),
    };
    with_request_id(resp, &req_id)
}

pub async fn swap_lora<S: InferenceService>(
    State(state): State<AppState<S>>,
    headers: HeaderMap,
    payload: Result<Json<SwapLoraRequest>, JsonRejection>,
) -> Response {
    let req_id = resolve_request_id(&headers);
    let Json(req) = match payload {
        Ok(j) => j,
        Err(rej) => return control_bad_json(&state, &req_id, rej),
    };
    let svc = Arc::clone(&state.service);
    let res = match tokio::task::spawn_blocking(move || svc.swap_lora(req)).await {
        Ok(r) => r,
        Err(e) => Err(ServerError::Internal(format!("lora worker failed: {e}"))),
    };
    let resp = match res {
        Ok(ack) => (StatusCode::OK, Json(ack)).into_response(),
        Err(err) => control_error(&state, &req_id, err),
    };
    with_request_id(resp, &req_id)
}

pub async fn get_debug_taps<S: InferenceService>(
    State(state): State<AppState<S>>,
    headers: HeaderMap,
) -> Response {
    let req_id = resolve_request_id(&headers);
    let status = state.service.get_debug_taps();
    with_request_id((StatusCode::OK, Json(status)).into_response(), &req_id)
}

pub async fn set_debug_taps<S: InferenceService>(
    State(state): State<AppState<S>>,
    headers: HeaderMap,
    payload: Result<Json<DebugTapConfig>, JsonRejection>,
) -> Response {
    let req_id = resolve_request_id(&headers);
    let Json(req) = match payload {
        Ok(j) => j,
        Err(rej) => return control_bad_json(&state, &req_id, rej),
    };
    let svc = Arc::clone(&state.service);
    let res = match tokio::task::spawn_blocking(move || svc.set_debug_taps(req)).await {
        Ok(r) => r,
        Err(e) => Err(ServerError::Internal(format!(
            "debug taps worker failed: {e}"
        ))),
    };
    let resp = match res {
        Ok(status) => (StatusCode::OK, Json(status)).into_response(),
        Err(err) => control_error(&state, &req_id, err),
    };
    with_request_id(resp, &req_id)
}

pub async fn idle_release<S: InferenceService>(
    State(state): State<AppState<S>>,
    headers: HeaderMap,
) -> Response {
    let req_id = resolve_request_id(&headers);
    let svc = Arc::clone(&state.service);
    let res = match tokio::task::spawn_blocking(move || svc.idle_release()).await {
        Ok(r) => r,
        Err(e) => Err(ServerError::Internal(format!(
            "idle-release worker failed: {e}"
        ))),
    };
    let resp = match res {
        Ok(ack) => {
            let msg = format!(
                "POST /v1/control/idle-release req_id={req_id} status=200 released={} already_released={} active_requests={} vram_used_mib={}",
                ack.released, ack.already_released, ack.active_requests, ack.vram_used_mib
            );
            caldera_core::log_info("control", &msg);
            state.monitor.push_log("INFO", "control", &msg);
            (StatusCode::OK, Json(ack)).into_response()
        }
        Err(err) => control_error(&state, &req_id, err),
    };
    with_request_id(resp, &req_id)
}

fn control_bad_json<S>(state: &AppState<S>, req_id: &str, rej: JsonRejection) -> Response {
    let msg = format!("control bad json req_id={req_id} status=400");
    caldera_core::log_warn("control", &msg);
    state.monitor.push_log("WARN", "control", &msg);
    with_request_id(
        (
            StatusCode::BAD_REQUEST,
            Json(ControlErrorBody {
                error: rej.body_text(),
            }),
        )
            .into_response(),
        req_id,
    )
}

fn control_error<S>(state: &AppState<S>, req_id: &str, err: ServerError) -> Response {
    let status = match &err {
        ServerError::BadRequest(_) => StatusCode::BAD_REQUEST,
        ServerError::NotFound(_) => StatusCode::NOT_FOUND,
        ServerError::ServiceUnavailable(_) => StatusCode::SERVICE_UNAVAILABLE,
        ServerError::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
    };
    let msg = format!(
        "control endpoint error req_id={req_id} status={}",
        status.as_u16()
    );
    caldera_core::log_warn("control", &msg);
    state.monitor.push_log("WARN", "control", &msg);
    (
        status,
        Json(ControlErrorBody {
            error: err.to_string(),
        }),
    )
        .into_response()
}
