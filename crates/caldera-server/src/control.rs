use crate::service::{
    DebugTapConfig, DebugTapStatus, InferenceService, SwapAbl4Request, SwapLoraRequest,
};
use crate::{ServerError, TelemetryMetadata};
use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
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

pub async fn get_health<S: InferenceService>(State(service): State<Arc<S>>) -> Response {
    let loaded = service.is_loaded();
    let status = if loaded {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    (status, Json(HealthBody { loaded })).into_response()
}

pub async fn get_telemetry<S: InferenceService>(
    State(service): State<Arc<S>>,
) -> Json<TelemetryMetadata> {
    Json(service.telemetry())
}

pub async fn swap_abl4<S: InferenceService>(
    State(service): State<Arc<S>>,
    Json(req): Json<SwapAbl4Request>,
) -> Response {
    match service.swap_abl4(req) {
        Ok(ack) => (StatusCode::OK, Json(ack)).into_response(),
        Err(err) => control_error(err),
    }
}

pub async fn swap_lora<S: InferenceService>(
    State(service): State<Arc<S>>,
    Json(req): Json<SwapLoraRequest>,
) -> Response {
    match service.swap_lora(req) {
        Ok(ack) => (StatusCode::OK, Json(ack)).into_response(),
        Err(err) => control_error(err),
    }
}

pub async fn get_debug_taps<S: InferenceService>(
    State(service): State<Arc<S>>,
) -> Json<DebugTapStatus> {
    Json(service.get_debug_taps())
}

pub async fn set_debug_taps<S: InferenceService>(
    State(service): State<Arc<S>>,
    Json(req): Json<DebugTapConfig>,
) -> Response {
    match service.set_debug_taps(req) {
        Ok(status) => (StatusCode::OK, Json(status)).into_response(),
        Err(err) => control_error(err),
    }
}

pub async fn idle_release<S: InferenceService>(State(service): State<Arc<S>>) -> Response {
    match service.idle_release() {
        Ok(ack) => {
            caldera_core::log_info(
                "control",
                &format!(
                    "POST /v1/control/idle-release status=200 released={} already_released={} active_requests={} vram_used_mib={}",
                    ack.released, ack.already_released, ack.active_requests, ack.vram_used_mib
                ),
            );
            (StatusCode::OK, Json(ack)).into_response()
        }
        Err(err) => control_error(err),
    }
}

fn control_error(err: ServerError) -> Response {
    let status = match &err {
        ServerError::BadRequest(_) => StatusCode::BAD_REQUEST,
        ServerError::NotFound(_) => StatusCode::NOT_FOUND,
        ServerError::ServiceUnavailable(_) => StatusCode::SERVICE_UNAVAILABLE,
        ServerError::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
    };
    caldera_core::log_warn(
        "control",
        &format!("control endpoint error status={}", status.as_u16()),
    );
    (
        status,
        Json(ControlErrorBody {
            error: err.to_string(),
        }),
    )
        .into_response()
}
