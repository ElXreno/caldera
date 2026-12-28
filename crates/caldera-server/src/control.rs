use crate::monitor::parse_query_params;
use crate::router::AppState;
use crate::service::{
    DebugTapConfig, IdleReleaseRequest, InferenceService, ProfileControlRequest, SwapAbl4Request,
    SwapLoraRequest,
};
use crate::{ServerError, resolve_request_id, with_request_id};
use axum::Json;
use axum::body::Bytes;
use axum::extract::rejection::JsonRejection;
use axum::extract::{Path as AxumPath, RawQuery, State};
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
    let tel = state.service.control_telemetry();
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
    RawQuery(raw_query): RawQuery,
) -> Response {
    let req_id = resolve_request_id(&headers);
    let params = parse_query_params(raw_query.as_deref());
    let model = params.get("model").map(String::as_str);
    let status = state.service.get_debug_taps_for(model);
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

pub async fn get_profile<S: InferenceService>(
    State(state): State<AppState<S>>,
    headers: HeaderMap,
    RawQuery(raw_query): RawQuery,
) -> Response {
    let req_id = resolve_request_id(&headers);
    let params = parse_query_params(raw_query.as_deref());
    let model = params.get("model").cloned();
    let svc = Arc::clone(&state.service);
    let res =
        match tokio::task::spawn_blocking(move || svc.get_profile_detail(model.as_deref())).await {
            Ok(r) => r,
            Err(e) => Err(ServerError::Internal(format!("profile worker failed: {e}"))),
        };
    let resp = match res {
        Ok(profile) => (StatusCode::OK, Json(profile)).into_response(),
        Err(err) => control_error(&state, &req_id, err),
    };
    with_request_id(resp, &req_id)
}

pub async fn set_profile<S: InferenceService>(
    State(state): State<AppState<S>>,
    headers: HeaderMap,
    payload: Result<Json<ProfileControlRequest>, JsonRejection>,
) -> Response {
    let req_id = resolve_request_id(&headers);
    let Json(req) = match payload {
        Ok(j) => j,
        Err(rej) => return control_bad_json(&state, &req_id, rej),
    };
    let svc = Arc::clone(&state.service);
    let res = match tokio::task::spawn_blocking(move || svc.set_profile_control(req)).await {
        Ok(r) => r,
        Err(e) => Err(ServerError::Internal(format!("profile worker failed: {e}"))),
    };
    let resp = match res {
        Ok(profile) => (StatusCode::OK, Json(profile)).into_response(),
        Err(err) => control_error(&state, &req_id, err),
    };
    with_request_id(resp, &req_id)
}

pub async fn idle_release<S: InferenceService>(
    State(state): State<AppState<S>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let req_id = resolve_request_id(&headers);
    let req = if body.is_empty() || body.iter().all(u8::is_ascii_whitespace) {
        IdleReleaseRequest::default()
    } else {
        match serde_json::from_slice::<IdleReleaseRequest>(&body) {
            Ok(parsed) => parsed,
            Err(err) => {
                let msg = format!("control bad json req_id={req_id} status=400");
                caldera_core::log_warn("control", &msg);
                state.monitor.push_log("WARN", "control", &msg);
                return with_request_id(
                    (
                        StatusCode::BAD_REQUEST,
                        Json(ControlErrorBody {
                            error: err.to_string(),
                        }),
                    )
                        .into_response(),
                    &req_id,
                );
            }
        }
    };
    let svc = Arc::clone(&state.service);
    let model = req.model.clone();
    let res =
        match tokio::task::spawn_blocking(move || svc.idle_release_model(model.as_deref())).await {
            Ok(r) => r,
            Err(e) => Err(ServerError::Internal(format!(
                "idle-release worker failed: {e}"
            ))),
        };
    let resp = match res {
        Ok(ack) => {
            let msg = format!(
                "POST /v1/control/idle-release req_id={req_id} status=200 model={} released={} already_released={} active_requests={} vram_used_mib={}",
                req.model.as_deref().unwrap_or("*"),
                ack.released,
                ack.already_released,
                ack.active_requests,
                ack.vram_used_mib
            );
            caldera_core::log_info("control", &msg);
            state.monitor.push_log("INFO", "control", &msg);
            if ack.released {
                let models = state.service.models_state();
                state.monitor.broadcast_models_changed(&models);
            }
            (StatusCode::OK, Json(ack)).into_response()
        }
        Err(err) => control_error(&state, &req_id, err),
    };
    with_request_id(resp, &req_id)
}

pub async fn load_model<S: InferenceService>(
    State(state): State<AppState<S>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let req_id = resolve_request_id(&headers);
    let svc = Arc::clone(&state.service);
    let model_id = id.clone();
    let res = match tokio::task::spawn_blocking(move || svc.load_model(&model_id)).await {
        Ok(r) => r,
        Err(e) => Err(ServerError::Internal(format!("load worker failed: {e}"))),
    };
    let resp = match res {
        Ok(model_state) => {
            let msg = format!("POST /v1/control/models/{id}/load req_id={req_id} status=200");
            caldera_core::log_info("control", &msg);
            state.monitor.push_log("INFO", "models", &msg);
            let models = state.service.models_state();
            state.monitor.broadcast_models_changed(&models);
            (StatusCode::OK, Json(model_state)).into_response()
        }
        Err(err) => control_error(&state, &req_id, err),
    };
    with_request_id(resp, &req_id)
}

pub async fn unload_model<S: InferenceService>(
    State(state): State<AppState<S>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let req_id = resolve_request_id(&headers);
    let svc = Arc::clone(&state.service);
    let model_id = id.clone();
    let res = match tokio::task::spawn_blocking(move || svc.unload_model(&model_id)).await {
        Ok(r) => r,
        Err(e) => Err(ServerError::Internal(format!("unload worker failed: {e}"))),
    };
    let resp = match res {
        Ok(ack) => {
            let msg = format!("POST /v1/control/models/{id}/unload req_id={req_id} status=200");
            caldera_core::log_info("control", &msg);
            state.monitor.push_log("INFO", "models", &msg);
            let models = state.service.models_state();
            state.monitor.broadcast_models_changed(&models);
            (StatusCode::OK, Json(ack)).into_response()
        }
        Err(err) => control_error(&state, &req_id, err),
    };
    with_request_id(resp, &req_id)
}

pub async fn demote_model<S: InferenceService>(
    State(state): State<AppState<S>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let req_id = resolve_request_id(&headers);
    let svc = Arc::clone(&state.service);
    let model_id = id.clone();
    let res = match tokio::task::spawn_blocking(move || svc.demote_model(&model_id)).await {
        Ok(r) => r,
        Err(e) => Err(ServerError::Internal(format!("demote worker failed: {e}"))),
    };
    let resp = match res {
        Ok(model_state) => {
            let msg = format!("POST /v1/control/models/{id}/demote req_id={req_id} status=200");
            caldera_core::log_info("control", &msg);
            state.monitor.push_log("INFO", "models", &msg);
            let models = state.service.models_state();
            state.monitor.broadcast_models_changed(&models);
            (StatusCode::OK, Json(model_state)).into_response()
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
