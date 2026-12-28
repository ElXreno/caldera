use crate::monitor::ApiMonitor;
use crate::service::InferenceService;
use crate::{ServerError, anthropic, aux_api, control, monitor, openai};
use axum::Router;
use axum::extract::DefaultBodyLimit;
use axum::routing::{get, post};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use tokio::net::TcpListener;
use tokio::sync::Notify;

const MAX_REQUEST_BODY_BYTES: usize = 256 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub web_dir: Option<PathBuf>,
    pub ui_monitor_enabled: bool,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            web_dir: None,
            ui_monitor_enabled: true,
        }
    }
}

pub struct AppState<S> {
    pub service: Arc<S>,
    pub monitor: Arc<ApiMonitor>,
    pub shutdown: Arc<Notify>,
    pub shutdown_flag: Arc<AtomicBool>,
    pub web_dir: Option<PathBuf>,
}

impl<S> Clone for AppState<S> {
    fn clone(&self) -> Self {
        Self {
            service: Arc::clone(&self.service),
            monitor: Arc::clone(&self.monitor),
            shutdown: Arc::clone(&self.shutdown),
            shutdown_flag: Arc::clone(&self.shutdown_flag),
            web_dir: self.web_dir.clone(),
        }
    }
}

pub fn build_router<S: InferenceService>(service: Arc<S>) -> Router {
    build_router_with_config(service, ServerConfig::default())
}

pub fn build_router_with_config<S: InferenceService>(
    service: Arc<S>,
    config: ServerConfig,
) -> Router {
    build_router_inner(
        service,
        config,
        Arc::new(Notify::new()),
        Arc::new(AtomicBool::new(false)),
    )
    .0
}

pub fn build_router_with_shutdown<S: InferenceService>(
    service: Arc<S>,
    config: ServerConfig,
    shutdown: Arc<Notify>,
    shutdown_flag: Arc<AtomicBool>,
) -> Router {
    build_router_inner(service, config, shutdown, shutdown_flag).0
}

fn build_router_inner<S: InferenceService>(
    service: Arc<S>,
    config: ServerConfig,
    shutdown: Arc<Notify>,
    shutdown_flag: Arc<AtomicBool>,
) -> (Router, Arc<ApiMonitor>) {
    let mon = Arc::new(ApiMonitor::new(config.ui_monitor_enabled));
    let state = AppState {
        service,
        monitor: Arc::clone(&mon),
        shutdown,
        shutdown_flag,
        web_dir: config.web_dir,
    };

    let router = Router::new()
        .route("/", get(monitor::serve_index::<S>))
        .route("/web/{file}", get(monitor::serve_web_asset::<S>))
        .route("/api/ui/state", get(monitor::get_ui_state::<S>))
        .route("/api/ui/events", get(monitor::get_ui_events::<S>))
        .route("/api/ui/requests", get(monitor::list_ui_requests::<S>))
        .route(
            "/api/ui/requests/clear",
            post(monitor::clear_ui_requests::<S>),
        )
        .route("/api/ui/requests/{id}", get(monitor::get_ui_request::<S>))
        .route(
            "/api/ui/requests/{id}/cancel",
            post(monitor::cancel_ui_request::<S>),
        )
        .route(
            "/api/ui/models/{id}/load",
            post(monitor::load_ui_model::<S>),
        )
        .route(
            "/api/ui/models/{id}/demote",
            post(monitor::demote_ui_model::<S>),
        )
        .route(
            "/api/ui/models/{id}/unload",
            post(monitor::unload_ui_model::<S>),
        )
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
        .route(
            "/v1/control/profile",
            get(control::get_profile::<S>).post(control::set_profile::<S>),
        )
        .route("/v1/control/idle-release", post(control::idle_release::<S>))
        .route(
            "/v1/control/models/{id}/load",
            post(control::load_model::<S>),
        )
        .route(
            "/v1/control/models/{id}/demote",
            post(control::demote_model::<S>),
        )
        .route(
            "/v1/control/models/{id}/unload",
            post(control::unload_model::<S>),
        )
        .layer(DefaultBodyLimit::max(MAX_REQUEST_BODY_BYTES))
        .with_state(state);

    (router, mon)
}

async fn shutdown_signal(
    shutdown: Arc<Notify>,
    shutdown_flag: Arc<AtomicBool>,
    monitor: Arc<ApiMonitor>,
) {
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
    shutdown_flag.store(true, Ordering::Release);
    monitor.cancel_all_active();
    shutdown.notify_waiters();
    monitor.push_log("INFO", "serve", "shutdown signal received, parking state");
    caldera_core::log_info("serve", "shutdown signal received, parking state");
}

pub async fn serve_listener<S: InferenceService>(
    listener: TcpListener,
    service: Arc<S>,
) -> Result<(), ServerError> {
    serve_listener_with_config(listener, service, ServerConfig::default()).await
}

pub async fn serve_listener_with_config<S: InferenceService>(
    listener: TcpListener,
    service: Arc<S>,
    config: ServerConfig,
) -> Result<(), ServerError> {
    let shutdown = Arc::new(Notify::new());
    let shutdown_flag = Arc::new(AtomicBool::new(false));
    let (app, mon) = build_router_inner(
        service,
        config,
        Arc::clone(&shutdown),
        Arc::clone(&shutdown_flag),
    );
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal(shutdown, shutdown_flag, mon))
        .await
        .map_err(|e| ServerError::Internal(e.to_string()))
}

pub async fn serve<S: InferenceService>(
    addr: SocketAddr,
    service: Arc<S>,
) -> Result<(), ServerError> {
    serve_with_config(addr, service, ServerConfig::default()).await
}

pub async fn serve_with_config<S: InferenceService>(
    addr: SocketAddr,
    service: Arc<S>,
    config: ServerConfig,
) -> Result<(), ServerError> {
    let listener = TcpListener::bind(addr)
        .await
        .map_err(|e| ServerError::Internal(e.to_string()))?;
    serve_listener_with_config(listener, service, config).await
}
