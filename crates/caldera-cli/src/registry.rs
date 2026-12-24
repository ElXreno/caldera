use crate::commands::{load_chat_codec, parse_kv_dtype, parse_loop_breaker};
use crate::{AuxModelsHost, EngineService};
use caldera_codec::LoopBreakerMode;
use caldera_core::{CalderaEngine, PolicyConfig, is_basalt_path};
use caldera_hal::{DType, log_info, log_warn};
use caldera_server::{
    ControlAck, DebugTapConfig, DebugTapStatus, EmbeddingsRequest, EmbeddingsResponse,
    GenerationRequest, GenerationStream, IdleReleaseAck, InferenceService, ModelDescriptor,
    RerankRequest, RerankResponse, ServerError, SwapAbl4Request, SwapLoraRequest,
    TelemetryMetadata,
};
use serde::Deserialize;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Deserialize)]
pub struct RegistryModelConfig {
    pub id: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    pub model: PathBuf,
    #[serde(default)]
    pub tokenizer: Option<PathBuf>,
    #[serde(default)]
    pub ctx_size: Option<usize>,
    #[serde(default)]
    pub kv_dtype: Option<String>,
    #[serde(default)]
    pub abl_proj: Option<PathBuf>,
    #[serde(default)]
    pub lora: Option<PathBuf>,
    #[serde(default)]
    pub loop_breaker: Option<String>,
    #[serde(default)]
    pub spec_depth: Option<usize>,
    #[serde(default)]
    pub no_mtp: bool,
    #[serde(default)]
    pub allow_bg_batch_2: Option<bool>,
    #[serde(default)]
    pub max_ram_gib: Option<u64>,
    #[serde(default)]
    pub vram_headroom_mib: Option<usize>,
    #[serde(default)]
    pub park_dir: Option<PathBuf>,
    #[serde(default)]
    pub idle_unload_secs: Option<u64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ServeConfig {
    #[serde(default)]
    pub host: Option<String>,
    #[serde(default)]
    pub port: Option<u16>,
    #[serde(default)]
    pub log_level: Option<String>,
    #[serde(default)]
    pub default_model: Option<String>,
    #[serde(default)]
    pub preload: Option<String>,
    #[serde(default)]
    pub embed_model: Option<PathBuf>,
    #[serde(default)]
    pub rerank_model: Option<PathBuf>,
    #[serde(default)]
    pub vram_headroom_mib: Option<usize>,
    #[serde(default)]
    pub idle_unload_secs: Option<u64>,
    #[serde(default)]
    pub models: Vec<RegistryModelConfig>,
}

impl ServeConfig {
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read config {}: {e}", path.display()))?;
        serde_json::from_str(&raw)
            .map_err(|e| format!("failed to parse config {}: {e}", path.display()))
    }
}

#[derive(Clone)]
struct ResolvedModelEntry {
    id: String,
    aliases: Vec<String>,
    policy: PolicyConfig,
    tokenizer_dir: Option<PathBuf>,
    loop_breaker: LoopBreakerMode,
    idle_unload_secs: u64,
}

struct ActiveModel {
    id: String,
    service: Arc<EngineService>,
    last_used_ms: Arc<AtomicU64>,
    idle_unload_secs: u64,
}

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn build_resolved_entries(cfg: &ServeConfig) -> Result<Vec<ResolvedModelEntry>, String> {
    let mut seen_ids = HashSet::new();
    let mut out = Vec::with_capacity(cfg.models.len());
    for m in &cfg.models {
        let id = m.id.trim().to_string();
        if id.is_empty() {
            return Err("registry model id must not be empty".to_string());
        }
        if !seen_ids.insert(id.clone()) {
            return Err(format!("duplicate model id or alias '{id}' in config"));
        }
        let mut aliases = Vec::with_capacity(m.aliases.len());
        for a in &m.aliases {
            let trimmed = a.trim().to_string();
            if trimmed.is_empty() {
                continue;
            }
            if !seen_ids.insert(trimmed.clone()) {
                return Err(format!("duplicate model id or alias '{trimmed}' in config"));
            }
            aliases.push(trimmed);
        }

        let is_basalt = is_basalt_path(&m.model);
        let mut policy = PolicyConfig::default_for(m.model.clone());
        policy.ctx_size = m
            .ctx_size
            .unwrap_or(if is_basalt { policy.ctx_size } else { 32_768 });
        let kv_dtype = match m.kv_dtype.as_deref() {
            Some(s) => Some(parse_kv_dtype(s)?),
            None => None,
        };
        policy.kv_dtype = kv_dtype.unwrap_or(if is_basalt {
            policy.kv_dtype
        } else {
            DType::Bf16
        });
        policy.abl_proj = m.abl_proj.clone();
        policy.lora = m.lora.clone();
        let resolved_lb = match m.loop_breaker.as_deref() {
            Some(s) => parse_loop_breaker(s)?,
            None => {
                if is_basalt {
                    LoopBreakerMode::Nudge
                } else {
                    LoopBreakerMode::Observe
                }
            }
        };
        policy.loop_breaker = resolved_lb;
        if let Some(depth) = m.spec_depth {
            if depth > 15 {
                return Err(format!(
                    "model '{id}': spec_depth must be in 0..=15, got {depth}"
                ));
            }
            policy.spec_depth = depth;
        }
        if m.no_mtp {
            policy.use_mtp = false;
        }
        if let Some(bg) = m.allow_bg_batch_2 {
            policy.allow_bg_batch_2 = bg;
        }
        policy.max_ram_gib = m.max_ram_gib;
        if let Some(headroom) = m.vram_headroom_mib.or(cfg.vram_headroom_mib) {
            policy.vram_headroom_mib = headroom;
        }
        policy.park_dir = m.park_dir.clone();
        policy.idle_unload_secs = 0;

        let idle_unload_secs = m.idle_unload_secs.or(cfg.idle_unload_secs).unwrap_or(0);

        out.push(ResolvedModelEntry {
            id,
            aliases,
            policy,
            tokenizer_dir: m.tokenizer.clone(),
            loop_breaker: resolved_lb,
            idle_unload_secs,
        });
    }
    Ok(out)
}

pub struct ModelRegistryService {
    entries: Vec<ResolvedModelEntry>,
    default_model: Option<String>,
    aux: Option<Arc<AuxModelsHost>>,
    active: Arc<RwLock<Option<ActiveModel>>>,
    swap_mu: Arc<Mutex<()>>,
    created: u64,
    idle_stop: Arc<(Mutex<bool>, Condvar)>,
    idle_thread: Mutex<Option<JoinHandle<()>>>,
}

impl ModelRegistryService {
    pub fn from_config(cfg: &ServeConfig, aux: Option<Arc<AuxModelsHost>>) -> Result<Self, String> {
        let entries = build_resolved_entries(cfg)?;
        if entries.is_empty() && aux.is_none() {
            return Err(
                "config must declare at least one model, embed_model, or rerank_model".to_string(),
            );
        }

        let default_model = if let Some(ref def) = cfg.default_model {
            let resolved = entries
                .iter()
                .find(|e| e.id == *def || e.aliases.iter().any(|a| a == def))
                .map(|e| e.id.clone())
                .ok_or_else(|| format!("default_model '{def}' not found in config models"))?;
            Some(resolved)
        } else {
            entries.first().map(|e| e.id.clone())
        };

        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(1_700_000_000);

        let active: Arc<RwLock<Option<ActiveModel>>> = Arc::new(RwLock::new(None));
        let swap_mu = Arc::new(Mutex::new(()));
        let idle_stop = Arc::new((Mutex::new(false), Condvar::new()));

        let any_idle = entries.iter().any(|e| e.idle_unload_secs > 0);
        let idle_handle = if any_idle {
            let stop_c = Arc::clone(&idle_stop);
            let active_c = Arc::clone(&active);
            let swap_c = Arc::clone(&swap_mu);
            Some(thread::spawn(move || {
                let (lock, cv) = &*stop_c;
                let mut stop = lock.lock().unwrap();
                while !*stop {
                    let (g, _) = cv.wait_timeout(stop, Duration::from_secs(1)).unwrap();
                    stop = g;
                    if *stop {
                        break;
                    }
                    drop(stop);
                    let should_unload = {
                        let guard = active_c.read().unwrap();
                        if let Some(ref cur) = *guard
                            && cur.idle_unload_secs > 0
                            && cur.service.in_flight() == 0
                        {
                            let idle_ms = now_epoch_ms()
                                .saturating_sub(cur.last_used_ms.load(Ordering::Acquire));
                            idle_ms >= cur.idle_unload_secs.saturating_mul(1000)
                        } else {
                            false
                        }
                    };
                    if should_unload && let Ok(_swap_guard) = swap_c.try_lock() {
                        let old = {
                            let mut guard = active_c.write().unwrap();
                            let still_idle = guard.as_ref().is_some_and(|cur| {
                                cur.idle_unload_secs > 0
                                    && cur.service.in_flight() == 0
                                    && now_epoch_ms()
                                        .saturating_sub(cur.last_used_ms.load(Ordering::Acquire))
                                        >= cur.idle_unload_secs.saturating_mul(1000)
                            });
                            if still_idle { guard.take() } else { None }
                        };
                        if let Some(old) = old {
                            let id = old.id.clone();
                            let _ = old.service.idle_release();
                            drop(old);
                            log_info("registry", &format!("idle-unloaded model=\"{id}\""));
                        }
                    }
                    stop = lock.lock().unwrap();
                }
            }))
        } else {
            None
        };

        let svc = Self {
            entries,
            default_model,
            aux,
            active,
            swap_mu,
            created,
            idle_stop,
            idle_thread: Mutex::new(idle_handle),
        };

        if let Some(ref preload) = cfg.preload {
            let target = svc
                .resolve_entry(preload)
                .map_err(|e| format!("preload failed: {e}"))?;
            svc.load_and_activate(&target)
                .map_err(|e| format!("preload '{}' failed: {e}", target.id))?;
        }

        Ok(svc)
    }

    pub fn model_ids(&self) -> Vec<String> {
        self.entries.iter().map(|e| e.id.clone()).collect()
    }

    pub fn resolve_model_id(&self, requested: &str) -> Result<String, ServerError> {
        self.resolve_entry(requested).map(|e| e.id)
    }

    fn resolve_entry(&self, requested: &str) -> Result<ResolvedModelEntry, ServerError> {
        let trimmed = requested.trim();
        let needle = if trimmed.is_empty() {
            self.default_model.as_deref().ok_or_else(|| {
                ServerError::NotFound("no LLM models configured in registry".to_string())
            })?
        } else {
            trimmed
        };
        self.entries
            .iter()
            .find(|e| e.id == needle || e.aliases.iter().any(|a| a == needle))
            .cloned()
            .ok_or_else(|| {
                let known: Vec<&str> = self.entries.iter().map(|e| e.id.as_str()).collect();
                ServerError::BadRequest(format!(
                    "unknown model '{needle}' (available: {})",
                    known.join(", ")
                ))
            })
    }

    fn unload_active_locked(&self) -> Option<String> {
        let old = self.active.write().unwrap().take()?;
        let old_id = old.id.clone();
        while old.service.in_flight() > 0 {
            thread::sleep(Duration::from_millis(20));
        }
        let _ = old.service.idle_release();
        drop(old);
        Some(old_id)
    }

    fn load_and_activate(
        &self,
        entry: &ResolvedModelEntry,
    ) -> Result<Arc<EngineService>, ServerError> {
        let _swap_guard = self.swap_mu.lock().unwrap();
        {
            let guard = self.active.read().unwrap();
            if let Some(ref cur) = *guard
                && cur.id == entry.id
            {
                cur.last_used_ms.store(now_epoch_ms(), Ordering::Release);
                return Ok(Arc::clone(&cur.service));
            }
        }

        let prev_id = self.unload_active_locked();
        let t0 = Instant::now();
        let codec = load_chat_codec(&entry.policy.model_path, entry.tokenizer_dir.as_deref())
            .map_err(|e| {
                ServerError::Internal(format!("failed to load codec for '{}': {e}", entry.id))
            })?;
        let engine = Arc::new(CalderaEngine::load(entry.policy.clone()).map_err(|e| {
            ServerError::Internal(format!("failed to load model '{}': {e}", entry.id))
        })?);
        let load_s = t0.elapsed().as_secs_f64();
        let info = engine.startup_info();
        let load_gb = info.load_bytes as f64 / 1e9;
        let load_gb_s = if load_s > 0.0 && info.load_bytes > 0 {
            load_gb / load_s
        } else {
            0.0
        };
        log_info(
            "registry",
            &format!(
                "loaded model=\"{}\" prev=\"{}\" load_gb={:.2} load_s={:.3} load_gb_s={:.2} vram_split_mib=weights:{}/experts:{}/kv:{}/free:{}",
                entry.id,
                prev_id.as_deref().unwrap_or("none"),
                load_gb,
                load_s,
                load_gb_s,
                info.vram_weights_mib,
                info.vram_experts_mib,
                info.vram_kv_mib,
                info.vram_free_mib,
            ),
        );
        let service = Arc::new(
            EngineService::new_with_served_name(
                engine,
                codec,
                entry.loop_breaker,
                Some(entry.id.clone()),
            )
            .with_aux(self.aux.clone()),
        );
        let active_entry = ActiveModel {
            id: entry.id.clone(),
            service: Arc::clone(&service),
            last_used_ms: Arc::new(AtomicU64::new(now_epoch_ms())),
            idle_unload_secs: entry.idle_unload_secs,
        };
        *self.active.write().unwrap() = Some(active_entry);
        Ok(service)
    }

    fn active_service(&self) -> Option<Arc<EngineService>> {
        self.active
            .read()
            .unwrap()
            .as_ref()
            .map(|a| Arc::clone(&a.service))
    }
}

impl Drop for ModelRegistryService {
    fn drop(&mut self) {
        {
            let (lock, cv) = &*self.idle_stop;
            *lock.lock().unwrap() = true;
            cv.notify_all();
        }
        if let Some(handle) = self.idle_thread.lock().unwrap().take() {
            let _ = handle.join();
        }
        let _swap_guard = self.swap_mu.lock().unwrap();
        let _ = self.unload_active_locked();
    }
}

impl InferenceService for ModelRegistryService {
    fn served_model_name(&self) -> Option<String> {
        None
    }

    fn list_models(&self) -> Vec<ModelDescriptor> {
        let mut out: Vec<ModelDescriptor> = self
            .entries
            .iter()
            .map(|e| ModelDescriptor {
                id: e.id.clone(),
                created: self.created,
                owned_by: "caldera".to_string(),
            })
            .collect();
        if let Some(ref aux) = self.aux {
            out.extend(aux.list_models());
        }
        out
    }

    fn telemetry(&self) -> TelemetryMetadata {
        if let Some(svc) = self.active_service() {
            return svc.telemetry();
        }
        let (vram_used_mib, vram_free_mib) = self
            .aux
            .as_ref()
            .map(|a| a.vram_used_free_mib())
            .unwrap_or((0, 0));
        TelemetryMetadata {
            active_model: String::new(),
            vram_used_mib,
            vram_free_mib,
            ram_pool_mib: self
                .aux
                .as_ref()
                .map(|a| (a.pinned_host_bytes() as u64) / (1 << 20))
                .unwrap_or(0),
            expert_hit_pct: 0.0,
            active_requests: 0,
            loop_breaker_events: 0,
        }
    }

    fn swap_abl4(&self, req: SwapAbl4Request) -> Result<ControlAck, ServerError> {
        let svc = self.active_service().ok_or_else(|| {
            ServerError::ServiceUnavailable("no active LLM model loaded".to_string())
        })?;
        svc.swap_abl4(req)
    }

    fn swap_lora(&self, req: SwapLoraRequest) -> Result<ControlAck, ServerError> {
        let svc = self.active_service().ok_or_else(|| {
            ServerError::ServiceUnavailable("no active LLM model loaded".to_string())
        })?;
        svc.swap_lora(req)
    }

    fn set_debug_taps(&self, req: DebugTapConfig) -> Result<DebugTapStatus, ServerError> {
        let svc = self.active_service().ok_or_else(|| {
            ServerError::ServiceUnavailable("no active LLM model loaded".to_string())
        })?;
        svc.set_debug_taps(req)
    }

    fn get_debug_taps(&self) -> DebugTapStatus {
        self.active_service()
            .map(|svc| svc.get_debug_taps())
            .unwrap_or_default()
    }

    fn idle_release(&self) -> Result<IdleReleaseAck, ServerError> {
        let _swap_guard = self.swap_mu.lock().unwrap();
        let active_in_flight = self
            .active
            .read()
            .unwrap()
            .as_ref()
            .map(|a| a.service.in_flight())
            .unwrap_or(0);
        if active_in_flight > 0 {
            return Ok(IdleReleaseAck {
                released: false,
                already_released: false,
                active_requests: active_in_flight,
                vram_used_mib: self.telemetry().vram_used_mib,
            });
        }
        let prev = self.unload_active_locked();
        let was_loaded = prev.is_some();
        if let Some(id) = prev {
            log_info(
                "registry",
                &format!("released model=\"{id}\" on control request"),
            );
        }
        let (vram_used_mib, _) = self
            .aux
            .as_ref()
            .map(|a| a.vram_used_free_mib())
            .unwrap_or((0, 0));
        Ok(IdleReleaseAck {
            released: was_loaded,
            already_released: !was_loaded,
            active_requests: 0,
            vram_used_mib,
        })
    }

    fn generate(&self, mut req: GenerationRequest) -> Result<GenerationStream, ServerError> {
        let entry = self.resolve_entry(&req.model)?;
        req.model = entry.id.clone();

        {
            let guard = self.active.read().unwrap();
            if let Some(ref cur) = *guard
                && cur.id == entry.id
            {
                cur.last_used_ms.store(now_epoch_ms(), Ordering::Release);
                return cur.service.generate(req);
            }
        }

        let _swap_guard = self.swap_mu.lock().unwrap();
        {
            let guard = self.active.read().unwrap();
            if let Some(ref cur) = *guard
                && cur.id == entry.id
            {
                cur.last_used_ms.store(now_epoch_ms(), Ordering::Release);
                return cur.service.generate(req);
            }
        }

        let prev_id = self.unload_active_locked();
        let t0 = Instant::now();
        let codec = load_chat_codec(&entry.policy.model_path, entry.tokenizer_dir.as_deref())
            .map_err(|e| {
                log_warn(
                    "registry",
                    &format!("codec load failed model=\"{}\": {e}", entry.id),
                );
                ServerError::Internal(format!("failed to load codec for '{}': {e}", entry.id))
            })?;
        let engine = Arc::new(CalderaEngine::load(entry.policy.clone()).map_err(|e| {
            log_warn(
                "registry",
                &format!("model load failed model=\"{}\": {e}", entry.id),
            );
            ServerError::Internal(format!("failed to load model '{}': {e}", entry.id))
        })?);
        let load_s = t0.elapsed().as_secs_f64();
        let info = engine.startup_info();
        let load_gb = info.load_bytes as f64 / 1e9;
        let load_gb_s = if load_s > 0.0 && info.load_bytes > 0 {
            load_gb / load_s
        } else {
            0.0
        };
        log_info(
            "registry",
            &format!(
                "loaded model=\"{}\" prev=\"{}\" load_gb={:.2} load_s={:.3} load_gb_s={:.2} vram_split_mib=weights:{}/experts:{}/kv:{}/free:{}",
                entry.id,
                prev_id.as_deref().unwrap_or("none"),
                load_gb,
                load_s,
                load_gb_s,
                info.vram_weights_mib,
                info.vram_experts_mib,
                info.vram_kv_mib,
                info.vram_free_mib,
            ),
        );
        let service = Arc::new(
            EngineService::new_with_served_name(
                engine,
                codec,
                entry.loop_breaker,
                Some(entry.id.clone()),
            )
            .with_aux(self.aux.clone()),
        );
        let stream = service.generate(req)?;
        let active_entry = ActiveModel {
            id: entry.id.clone(),
            service,
            last_used_ms: Arc::new(AtomicU64::new(now_epoch_ms())),
            idle_unload_secs: entry.idle_unload_secs,
        };
        *self.active.write().unwrap() = Some(active_entry);
        Ok(stream)
    }

    fn embeddings(&self, req: EmbeddingsRequest) -> Result<EmbeddingsResponse, ServerError> {
        let Some(ref aux) = self.aux else {
            return Err(ServerError::NotFound(
                "embeddings model is not loaded".to_string(),
            ));
        };
        aux.embeddings(req)
    }

    fn rerank(&self, req: RerankRequest) -> Result<RerankResponse, ServerError> {
        let Some(ref aux) = self.aux else {
            return Err(ServerError::NotFound(
                "reranker model is not loaded".to_string(),
            ));
        };
        aux.rerank(req)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_parses_config_resolves_aliases_and_rejects_unknown_model() {
        let raw = r#"{
            "host": "127.0.0.1",
            "port": 8090,
            "default_model": "mistral-5-nano",
            "idle_unload_secs": 3600,
            "models": [
                {
                    "id": "mistral-5-nano",
                    "aliases": ["mistral5"],
                    "model": "/mnt/models/mistral-5-nano-basalt/Mistral-5-Nano-Preview-MXFP4.basalt",
                    "ctx_size": 1048576,
                    "kv_dtype": "fp8"
                },
                {
                    "id": "muse-glimmer-1.5-30b",
                    "aliases": ["glimmer"],
                    "model": "/mnt/models/muse-glimmer-1.5-30b-nvfp4-basalt/Muse-Glimmer-1.5-30B-NVFP4-010.basalt",
                    "ctx_size": 524288,
                    "kv_dtype": "nvfp4"
                },
                {
                    "id": "qwen4-35b-a3b",
                    "aliases": ["qwen4"],
                    "model": "/mnt/models/qwen4-35b-a3b-stq-basalt/Qwen4-35B-A3B-STQ-4.000bpw-24GB.basalt",
                    "ctx_size": 262144,
                    "kv_dtype": "int8"
                }
            ]
        }"#;
        let cfg: ServeConfig = serde_json::from_str(raw).unwrap();
        let svc = ModelRegistryService::from_config(&cfg, None).unwrap();

        let ids: Vec<String> = svc.list_models().into_iter().map(|m| m.id).collect();
        assert_eq!(
            ids,
            vec!["mistral-5-nano", "muse-glimmer-1.5-30b", "qwen4-35b-a3b"]
        );
        assert_eq!(svc.resolve_model_id("").unwrap(), "mistral-5-nano");
        assert_eq!(svc.resolve_model_id("mistral5").unwrap(), "mistral-5-nano");
        assert_eq!(
            svc.resolve_model_id("glimmer").unwrap(),
            "muse-glimmer-1.5-30b"
        );
        assert_eq!(svc.resolve_model_id("qwen4").unwrap(), "qwen4-35b-a3b");
        assert!(svc.resolve_model_id("nonexistent").is_err());
        assert_eq!(svc.served_model_name(), None);
        assert!(svc.idle_release().unwrap().already_released);
    }
}
