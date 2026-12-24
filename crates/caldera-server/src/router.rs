use crate::service::InferenceService;
use crate::{ServerError, anthropic, aux_api, control, openai};
use axum::Router;
use axum::extract::DefaultBodyLimit;
use axum::routing::{get, post};
use std::net::SocketAddr;
use std::sync::Arc;
use tokio::net::TcpListener;

const MAX_REQUEST_BODY_BYTES: usize = 256 * 1024 * 1024;

pub fn build_router<S: InferenceService>(service: Arc<S>) -> Router {
    Router::new()
        .route("/health", get(control::get_health::<S>))
        .route("/v1/models", get(openai::list_models::<S>))
        .route("/v1/chat/completions", post(openai::chat_completions::<S>))
        .route("/v1/messages", post(anthropic::create_message::<S>))
        .route("/v1/embeddings", post(aux_api::embeddings::<S>))
        .route("/v1/rerank", post(aux_api::rerank::<S>))
        .route("/rerank", post(aux_api::rerank::<S>))
        .route("/v1/control/telemetry", get(control::get_telemetry::<S>))
        .route("/v1/control/adapters/abl4", post(control::swap_abl4::<S>))
        .route("/v1/control/adapters/lora", post(control::swap_lora::<S>))
        .route(
            "/v1/control/debug/taps",
            get(control::get_debug_taps::<S>).post(control::set_debug_taps::<S>),
        )
        .route("/v1/control/idle-release", post(control::idle_release::<S>))
        .layer(DefaultBodyLimit::max(MAX_REQUEST_BODY_BYTES))
        .with_state(service)
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
    caldera_core::log_info("serve", "shutdown signal received, parking state");
}

pub async fn serve_listener<S: InferenceService>(
    listener: TcpListener,
    service: Arc<S>,
) -> Result<(), ServerError> {
    let app = build_router(service);
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .map_err(|e| ServerError::Internal(e.to_string()))
}

pub async fn serve<S: InferenceService>(
    addr: SocketAddr,
    service: Arc<S>,
) -> Result<(), ServerError> {
    let listener = TcpListener::bind(addr)
        .await
        .map_err(|e| ServerError::Internal(e.to_string()))?;
    serve_listener(listener, service).await
}
