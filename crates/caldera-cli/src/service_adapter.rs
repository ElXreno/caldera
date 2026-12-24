use crate::registry::ModelRegistryService;
use caldera_codec::{
    ChatCodec, ChatDialect, ChatRenderRequest, CodecError, GrammarEngine, LazyGrammarConfig,
    LoopBreakerMode, MaskAction, ParseEvent, RecoveryAction, StreamingToolParser, ToolParserConfig,
    apply_mask_to_logits, unclosed_think_close_tag,
};
use caldera_core::{CalderaEngine, DebugTapSettings, RequestPriority, SamplingParams};
use caldera_cuda::{CudaRuntime, NvrtcGemmBackend};
use caldera_models::{EmbedderModel, RerankerModel, l2_normalize_f32};
use caldera_server::{
    AbortReason, ControlAck, DebugTapConfig, DebugTapStatus, EmbeddingItem, EmbeddingsRequest,
    EmbeddingsResponse, GenerationEvent, GenerationMetrics, GenerationRequest, GenerationStop,
    GenerationStream, GenerationSummary, IdleReleaseAck, InferenceService, ModelDescriptor,
    RerankRequest, RerankResponse, RerankResultItem, ServerError, SwapAbl4Request, SwapLoraRequest,
    TelemetryMetadata, TokenUsage, ToolChoice,
};
use std::cell::RefCell;
use std::mem::ManuallyDrop;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;

pub struct AuxModelsHost {
    rt_ptr: *mut CudaRuntime,
    gemm: ManuallyDrop<Box<NvrtcGemmBackend<'static>>>,
    embedder: ManuallyDrop<Option<EmbedderModel<'static>>>,
    reranker: ManuallyDrop<Option<RerankerModel<'static>>>,
    run_mu: Mutex<()>,
    created: u64,
    device_name: String,
    device_cc: String,
    vram_total_mib: u64,
}

unsafe impl Send for AuxModelsHost {}
unsafe impl Sync for AuxModelsHost {}

impl AuxModelsHost {
    pub fn load(embed_path: Option<&Path>, rerank_path: Option<&Path>) -> Result<Self, String> {
        if embed_path.is_none() && rerank_path.is_none() {
            return Err("at least one of --embed-model or --rerank-model is required".to_string());
        }
        let rt_box = Box::new(CudaRuntime::new(0).map_err(|e| format!("cuda init failed: {e}"))?);
        let device_name = rt_box.info.name.clone();
        let device_cc = format!("{}.{}", rt_box.info.cc_major, rt_box.info.cc_minor);
        let vram_total_mib = (rt_box.info.vram_total as u64) / (1 << 20);
        let rt_ptr = Box::into_raw(rt_box);
        let rt_ref: &'static CudaRuntime = unsafe { &*rt_ptr };

        let gemm_box = match NvrtcGemmBackend::new(rt_ref, None) {
            Ok(g) => Box::new(g),
            Err(e) => {
                unsafe {
                    drop(Box::from_raw(rt_ptr));
                }
                return Err(format!("nvrtc gemm init failed: {e}"));
            }
        };
        let gemm_ref: &'static NvrtcGemmBackend<'static> =
            unsafe { &*(&*gemm_box as *const NvrtcGemmBackend<'static>) };

        let embedder = match embed_path {
            Some(p) => match EmbedderModel::open(rt_ref, gemm_ref, p) {
                Ok(m) => Some(m),
                Err(e) => {
                    drop(gemm_box);
                    unsafe {
                        drop(Box::from_raw(rt_ptr));
                    }
                    return Err(format!("failed to load embed model {}: {e}", p.display()));
                }
            },
            None => None,
        };

        let reranker = match rerank_path {
            Some(p) => match RerankerModel::open(rt_ref, gemm_ref, p) {
                Ok(m) => Some(m),
                Err(e) => {
                    drop(embedder);
                    drop(gemm_box);
                    unsafe {
                        drop(Box::from_raw(rt_ptr));
                    }
                    return Err(format!("failed to load rerank model {}: {e}", p.display()));
                }
            },
            None => None,
        };

        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(1_700_000_000);

        Ok(Self {
            rt_ptr,
            gemm: ManuallyDrop::new(gemm_box),
            embedder: ManuallyDrop::new(embedder),
            reranker: ManuallyDrop::new(reranker),
            run_mu: Mutex::new(()),
            created,
            device_name,
            device_cc,
            vram_total_mib,
        })
    }

    fn rt(&self) -> &CudaRuntime {
        unsafe { &*self.rt_ptr }
    }

    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    pub fn device_cc(&self) -> &str {
        &self.device_cc
    }

    pub fn vram_total_mib(&self) -> u64 {
        self.vram_total_mib
    }

    pub fn embed_model_id(&self) -> Option<&str> {
        self.embedder.as_ref().map(|m| m.config().model_id.as_str())
    }

    pub fn rerank_model_id(&self) -> Option<&str> {
        self.reranker.as_ref().map(|m| m.config().model_id.as_str())
    }

    pub fn pinned_host_bytes(&self) -> usize {
        let e = self
            .embedder
            .as_ref()
            .map(EmbedderModel::pinned_host_bytes)
            .unwrap_or(0);
        let r = self
            .reranker
            .as_ref()
            .map(RerankerModel::pinned_host_bytes)
            .unwrap_or(0);
        e + r
    }

    pub fn vram_used_free_mib(&self) -> (u64, u64) {
        let rt = self.rt();
        let _ = rt.bind_current_thread();
        match rt.free_vram() {
            Ok((free, total)) => (
                total.saturating_sub(free) as u64 / (1 << 20),
                free as u64 / (1 << 20),
            ),
            Err(_) => (0, 0),
        }
    }

    pub fn list_models(&self) -> Vec<ModelDescriptor> {
        let mut out = Vec::new();
        if let Some(ref emb) = *self.embedder {
            out.push(ModelDescriptor {
                id: emb.config().model_id.clone(),
                created: self.created,
                owned_by: "caldera".to_string(),
            });
        }
        if let Some(ref rr) = *self.reranker {
            out.push(ModelDescriptor {
                id: rr.config().model_id.clone(),
                created: self.created,
                owned_by: "caldera".to_string(),
            });
        }
        out
    }

    pub fn embeddings(&self, req: EmbeddingsRequest) -> Result<EmbeddingsResponse, ServerError> {
        let Some(ref emb) = *self.embedder else {
            return Err(ServerError::NotFound(
                "embeddings model is not loaded".to_string(),
            ));
        };
        let hidden = emb.config().hidden_size;
        if let Some(dims) = req.dimensions
            && dims > hidden
        {
            return Err(ServerError::BadRequest(format!(
                "dimensions {dims} exceeds model hidden_size {hidden}"
            )));
        }
        let refs: Vec<&str> = req.inputs.iter().map(String::as_str).collect();
        let res = {
            let _guard = self.run_mu.lock().unwrap();
            emb.embed_texts(&refs)
                .map_err(|e| ServerError::Internal(e.to_string()))?
        };
        let data = res
            .embeddings
            .into_iter()
            .enumerate()
            .map(|(index, mut vec)| {
                if let Some(dims) = req.dimensions
                    && dims < vec.len()
                {
                    vec.truncate(dims);
                    l2_normalize_f32(&mut vec);
                }
                EmbeddingItem {
                    index,
                    embedding: vec,
                }
            })
            .collect();
        Ok(EmbeddingsResponse {
            model: req
                .model
                .filter(|m| !m.trim().is_empty())
                .unwrap_or_else(|| emb.config().model_id.clone()),
            data,
            prompt_tokens: res.total_tokens as u32,
            borrow_ms: res.borrow_ms,
            compute_ms: res.h2d_compute_ms,
            total_ms: res.total_ms,
        })
    }

    pub fn rerank(&self, req: RerankRequest) -> Result<RerankResponse, ServerError> {
        let Some(ref rr) = *self.reranker else {
            return Err(ServerError::NotFound(
                "reranker model is not loaded".to_string(),
            ));
        };
        let refs: Vec<&str> = req.documents.iter().map(String::as_str).collect();
        let res = {
            let _guard = self.run_mu.lock().unwrap();
            rr.rerank(&req.query, &refs, req.top_n)
                .map_err(|e| ServerError::Internal(e.to_string()))?
        };
        let results = res
            .results
            .into_iter()
            .map(|r| RerankResultItem {
                index: r.index,
                relevance_score: r.relevance_score,
            })
            .collect();
        Ok(RerankResponse {
            model: req
                .model
                .filter(|m| !m.trim().is_empty())
                .unwrap_or_else(|| rr.config().model_id.clone()),
            results,
            prompt_tokens: res.total_tokens as u32,
            borrow_ms: res.borrow_ms,
            compute_ms: res.h2d_compute_ms,
            total_ms: res.total_ms,
        })
    }
}

impl Drop for AuxModelsHost {
    fn drop(&mut self) {
        let rt = self.rt();
        let _ = rt.bind_current_thread();
        let _ = rt.blocking_sync_compute();
        let _ = rt.blocking_sync_copy();
        unsafe {
            ManuallyDrop::drop(&mut self.reranker);
            ManuallyDrop::drop(&mut self.embedder);
            ManuallyDrop::drop(&mut self.gemm);
            drop(Box::from_raw(self.rt_ptr));
        }
    }
}

pub struct AuxOnlyService {
    aux: Arc<AuxModelsHost>,
    served_model_name: Option<String>,
}

impl AuxOnlyService {
    pub fn new(aux: Arc<AuxModelsHost>, served_model_name: Option<String>) -> Self {
        Self {
            aux,
            served_model_name: served_model_name.filter(|s| !s.trim().is_empty()),
        }
    }
}

impl InferenceService for AuxOnlyService {
    fn served_model_name(&self) -> Option<String> {
        self.served_model_name.clone()
    }

    fn list_models(&self) -> Vec<ModelDescriptor> {
        self.aux.list_models()
    }

    fn telemetry(&self) -> TelemetryMetadata {
        let (used_mib, free_mib) = self.aux.vram_used_free_mib();
        let active_model = self
            .served_model_name
            .clone()
            .or_else(|| self.aux.embed_model_id().map(ToOwned::to_owned))
            .or_else(|| self.aux.rerank_model_id().map(ToOwned::to_owned))
            .unwrap_or_default();
        TelemetryMetadata {
            active_model,
            vram_used_mib: used_mib,
            vram_free_mib: free_mib,
            ram_pool_mib: (self.aux.pinned_host_bytes() as u64) / (1 << 20),
            expert_hit_pct: 0.0,
            active_requests: 0,
            loop_breaker_events: 0,
        }
    }

    fn swap_abl4(&self, _req: SwapAbl4Request) -> Result<ControlAck, ServerError> {
        Err(ServerError::NotFound("no chat model is loaded".to_string()))
    }

    fn swap_lora(&self, _req: SwapLoraRequest) -> Result<ControlAck, ServerError> {
        Err(ServerError::NotFound("no chat model is loaded".to_string()))
    }

    fn set_debug_taps(&self, _req: DebugTapConfig) -> Result<DebugTapStatus, ServerError> {
        Err(ServerError::NotFound("no chat model is loaded".to_string()))
    }

    fn get_debug_taps(&self) -> DebugTapStatus {
        DebugTapStatus::default()
    }

    fn generate(&self, _req: GenerationRequest) -> Result<GenerationStream, ServerError> {
        Err(ServerError::NotFound("no chat model is loaded".to_string()))
    }

    fn embeddings(&self, req: EmbeddingsRequest) -> Result<EmbeddingsResponse, ServerError> {
        self.aux.embeddings(req)
    }

    fn rerank(&self, req: RerankRequest) -> Result<RerankResponse, ServerError> {
        self.aux.rerank(req)
    }
}

struct CodecStreamDecoder {
    codec: Arc<dyn ChatCodec>,
    anchor: Vec<u32>,
    anchor_str: String,
    pending: Vec<u32>,
}

impl CodecStreamDecoder {
    fn new(codec: Arc<dyn ChatCodec>) -> Self {
        Self {
            codec,
            anchor: Vec::new(),
            anchor_str: String::new(),
            pending: Vec::new(),
        }
    }

    fn step(&mut self, token: u32) -> Result<Option<String>, CodecError> {
        let mut buf = Vec::with_capacity(self.anchor.len() + self.pending.len() + 1);
        buf.extend_from_slice(&self.anchor);
        buf.extend_from_slice(&self.pending);
        buf.push(token);

        let full = self.codec.decode_raw(&buf)?;
        let delta = if !self.anchor_str.is_empty() && full.starts_with(&self.anchor_str) {
            &full[self.anchor_str.len()..]
        } else {
            full.as_str()
        };

        if delta.ends_with(char::REPLACEMENT_CHARACTER) && self.pending.len() < 7 {
            self.pending.push(token);
            return Ok(None);
        }

        let out = delta.to_string();
        self.pending.clear();
        let single = self.codec.decode_raw(&[token]).unwrap_or_default();
        if !single.contains(char::REPLACEMENT_CHARACTER) {
            self.anchor = vec![token];
            self.anchor_str = single;
        } else {
            self.anchor.clear();
            self.anchor_str.clear();
        }
        if out.is_empty() {
            Ok(None)
        } else {
            Ok(Some(out))
        }
    }
}

struct InFlightGuard(Arc<AtomicUsize>);

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

pub struct EngineService {
    engine: Arc<CalderaEngine>,
    codec: Arc<dyn ChatCodec>,
    grammar_engine: Option<Arc<GrammarEngine>>,
    loop_breaker_mode: LoopBreakerMode,
    served_model_name: Option<String>,
    aux: Option<Arc<AuxModelsHost>>,
    in_flight: Arc<AtomicUsize>,
    created: u64,
}

impl EngineService {
    pub fn new(
        engine: Arc<CalderaEngine>,
        codec: Arc<dyn ChatCodec>,
        loop_breaker_mode: LoopBreakerMode,
    ) -> Self {
        Self::new_with_served_name(engine, codec, loop_breaker_mode, None)
    }

    pub fn new_with_served_name(
        engine: Arc<CalderaEngine>,
        codec: Arc<dyn ChatCodec>,
        loop_breaker_mode: LoopBreakerMode,
        served_model_name: Option<String>,
    ) -> Self {
        let grammar_engine = GrammarEngine::from_chat_codec(codec.as_ref())
            .ok()
            .map(Arc::new);
        let tags = codec.dialect().tags();
        let mut stop_tokens = codec.eos_token_ids().to_vec();
        for tag in [
            Some(tags.tool_call_open),
            Some(tags.think_close),
            tags.alt_think_close,
        ]
        .into_iter()
        .flatten()
        {
            if let Ok(ids) = codec.encode(tag)
                && ids.len() == 1
                && !stop_tokens.contains(&ids[0])
            {
                stop_tokens.push(ids[0]);
            }
        }
        engine.set_paired_burst_stop_tokens(stop_tokens);
        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(1_700_000_000);
        Self {
            engine,
            codec,
            grammar_engine,
            loop_breaker_mode,
            served_model_name: served_model_name.filter(|s| !s.trim().is_empty()),
            aux: None,
            in_flight: Arc::new(AtomicUsize::new(0)),
            created,
        }
    }

    pub fn in_flight(&self) -> usize {
        self.in_flight.load(Ordering::Acquire)
    }

    pub fn with_aux(mut self, aux: Option<Arc<AuxModelsHost>>) -> Self {
        self.aux = aux;
        self
    }

    pub fn engine(&self) -> &Arc<CalderaEngine> {
        &self.engine
    }

    fn effective_model_id(&self) -> String {
        self.served_model_name
            .clone()
            .unwrap_or_else(|| self.engine.config().model_id.clone())
    }
}

#[derive(Clone)]
enum ReadyService {
    Engine(Arc<EngineService>),
    AuxOnly(Arc<AuxOnlyService>),
    Registry(Arc<ModelRegistryService>),
}

pub struct DeferredEngineService {
    inner: RwLock<Option<ReadyService>>,
    served_model_name: Option<String>,
}

impl DeferredEngineService {
    pub fn new(served_model_name: Option<String>) -> Self {
        Self {
            inner: RwLock::new(None),
            served_model_name: served_model_name.filter(|s| !s.trim().is_empty()),
        }
    }

    pub fn set_ready(&self, svc: Arc<EngineService>) {
        *self.inner.write().unwrap() = Some(ReadyService::Engine(svc));
    }

    pub fn set_ready_aux_only(&self, svc: Arc<AuxOnlyService>) {
        *self.inner.write().unwrap() = Some(ReadyService::AuxOnly(svc));
    }

    pub fn set_ready_registry(&self, svc: Arc<ModelRegistryService>) {
        *self.inner.write().unwrap() = Some(ReadyService::Registry(svc));
    }

    fn ready(&self) -> Result<ReadyService, ServerError> {
        self.inner
            .read()
            .unwrap()
            .clone()
            .ok_or_else(|| ServerError::ServiceUnavailable("model is still loading".to_string()))
    }
}

impl InferenceService for DeferredEngineService {
    fn is_loaded(&self) -> bool {
        self.inner.read().unwrap().is_some()
    }

    fn served_model_name(&self) -> Option<String> {
        match self.inner.read().unwrap().as_ref() {
            Some(ReadyService::Engine(svc)) => svc.served_model_name(),
            Some(ReadyService::AuxOnly(svc)) => svc.served_model_name(),
            Some(ReadyService::Registry(svc)) => svc.served_model_name(),
            None => self.served_model_name.clone(),
        }
    }

    fn list_models(&self) -> Vec<ModelDescriptor> {
        match self.inner.read().unwrap().as_ref() {
            Some(ReadyService::Engine(svc)) => svc.list_models(),
            Some(ReadyService::AuxOnly(svc)) => svc.list_models(),
            Some(ReadyService::Registry(svc)) => svc.list_models(),
            None => Vec::new(),
        }
    }

    fn telemetry(&self) -> TelemetryMetadata {
        match self.inner.read().unwrap().as_ref() {
            Some(ReadyService::Engine(svc)) => svc.telemetry(),
            Some(ReadyService::AuxOnly(svc)) => svc.telemetry(),
            Some(ReadyService::Registry(svc)) => svc.telemetry(),
            None => TelemetryMetadata {
                active_model: self.served_model_name.clone().unwrap_or_default(),
                vram_used_mib: 0,
                vram_free_mib: 0,
                ram_pool_mib: 0,
                expert_hit_pct: 0.0,
                active_requests: 0,
                loop_breaker_events: 0,
            },
        }
    }

    fn swap_abl4(&self, req: SwapAbl4Request) -> Result<ControlAck, ServerError> {
        match self.ready()? {
            ReadyService::Engine(svc) => svc.swap_abl4(req),
            ReadyService::AuxOnly(svc) => svc.swap_abl4(req),
            ReadyService::Registry(svc) => svc.swap_abl4(req),
        }
    }

    fn swap_lora(&self, req: SwapLoraRequest) -> Result<ControlAck, ServerError> {
        match self.ready()? {
            ReadyService::Engine(svc) => svc.swap_lora(req),
            ReadyService::AuxOnly(svc) => svc.swap_lora(req),
            ReadyService::Registry(svc) => svc.swap_lora(req),
        }
    }

    fn set_debug_taps(&self, req: DebugTapConfig) -> Result<DebugTapStatus, ServerError> {
        match self.ready()? {
            ReadyService::Engine(svc) => svc.set_debug_taps(req),
            ReadyService::AuxOnly(svc) => svc.set_debug_taps(req),
            ReadyService::Registry(svc) => svc.set_debug_taps(req),
        }
    }

    fn get_debug_taps(&self) -> DebugTapStatus {
        match self.inner.read().unwrap().as_ref() {
            Some(ReadyService::Engine(svc)) => svc.get_debug_taps(),
            Some(ReadyService::AuxOnly(svc)) => svc.get_debug_taps(),
            Some(ReadyService::Registry(svc)) => svc.get_debug_taps(),
            None => DebugTapStatus::default(),
        }
    }

    fn idle_release(&self) -> Result<IdleReleaseAck, ServerError> {
        match self.ready()? {
            ReadyService::Engine(svc) => svc.idle_release(),
            ReadyService::AuxOnly(svc) => svc.idle_release(),
            ReadyService::Registry(svc) => svc.idle_release(),
        }
    }

    fn generate(&self, req: GenerationRequest) -> Result<GenerationStream, ServerError> {
        match self.ready()? {
            ReadyService::Engine(svc) => svc.generate(req),
            ReadyService::AuxOnly(svc) => svc.generate(req),
            ReadyService::Registry(svc) => svc.generate(req),
        }
    }

    fn embeddings(&self, req: EmbeddingsRequest) -> Result<EmbeddingsResponse, ServerError> {
        match self.ready()? {
            ReadyService::Engine(svc) => svc.embeddings(req),
            ReadyService::AuxOnly(svc) => svc.embeddings(req),
            ReadyService::Registry(svc) => svc.embeddings(req),
        }
    }

    fn rerank(&self, req: RerankRequest) -> Result<RerankResponse, ServerError> {
        match self.ready()? {
            ReadyService::Engine(svc) => svc.rerank(req),
            ReadyService::AuxOnly(svc) => svc.rerank(req),
            ReadyService::Registry(svc) => svc.rerank(req),
        }
    }
}

impl InferenceService for EngineService {
    fn served_model_name(&self) -> Option<String> {
        self.served_model_name.clone()
    }

    fn list_models(&self) -> Vec<ModelDescriptor> {
        let mut out = vec![ModelDescriptor {
            id: self.effective_model_id(),
            created: self.created,
            owned_by: "caldera".to_string(),
        }];
        if let Some(ref aux) = self.aux {
            out.extend(aux.list_models());
        }
        out
    }

    fn telemetry(&self) -> TelemetryMetadata {
        let t = self.engine.telemetry();
        TelemetryMetadata {
            active_model: self.served_model_name.clone().unwrap_or(t.active_model),
            vram_used_mib: t.vram_used_mib,
            vram_free_mib: t.vram_free_mib,
            ram_pool_mib: t.ram_pool_mib,
            expert_hit_pct: t.expert_hit_pct,
            active_requests: t.active_requests,
            loop_breaker_events: t.loop_breaker_events,
        }
    }

    fn swap_abl4(&self, req: SwapAbl4Request) -> Result<ControlAck, ServerError> {
        let scale = req.scale.unwrap_or(1.0);
        let state = self
            .engine
            .swap_abl4(req.path.as_deref().map(Path::new), scale)
            .map_err(|e| ServerError::Internal(e.to_string()))?;
        Ok(ControlAck {
            applied: true,
            active_path: state.path,
            scale: state.scale,
        })
    }

    fn swap_lora(&self, req: SwapLoraRequest) -> Result<ControlAck, ServerError> {
        let scale = req.scale.unwrap_or(1.0);
        let state = self
            .engine
            .swap_lora(req.path.as_deref().map(Path::new), scale)
            .map_err(|e| ServerError::Internal(e.to_string()))?;
        Ok(ControlAck {
            applied: true,
            active_path: state.path,
            scale: state.scale,
        })
    }

    fn set_debug_taps(&self, req: DebugTapConfig) -> Result<DebugTapStatus, ServerError> {
        let applied = self.engine.set_debug_taps(DebugTapSettings {
            enabled: req.enabled,
            layers: req.layers,
            capture_hidden: req.capture_hidden,
            capture_router_logits: req.capture_router_logits,
            capture_final_logits: req.capture_final_logits,
        });
        Ok(DebugTapStatus {
            enabled: applied.enabled,
            layers: applied.layers,
            capture_hidden: applied.capture_hidden,
            capture_router_logits: applied.capture_router_logits,
            capture_final_logits: applied.capture_final_logits,
            overhead_active: applied.enabled,
        })
    }

    fn get_debug_taps(&self) -> DebugTapStatus {
        let s = self.engine.get_debug_taps();
        DebugTapStatus {
            enabled: s.enabled,
            layers: s.layers,
            capture_hidden: s.capture_hidden,
            capture_router_logits: s.capture_router_logits,
            capture_final_logits: s.capture_final_logits,
            overhead_active: s.enabled,
        }
    }

    fn idle_release(&self) -> Result<IdleReleaseAck, ServerError> {
        let res = self.engine.idle_release();
        Ok(IdleReleaseAck {
            released: res.released,
            already_released: res.already_released,
            active_requests: res.active_requests,
            vram_used_mib: res.vram_used_mib,
        })
    }

    fn generate(&self, req: GenerationRequest) -> Result<GenerationStream, ServerError> {
        let render_req = ChatRenderRequest {
            messages: req.messages.clone(),
            tools: req.prompt_tools.clone(),
            add_generation_prompt: true,
            enable_thinking: Some(req.enable_thinking),
            reasoning_effort: req.reasoning_effort.clone(),
            json_schema: req.json_schema.clone(),
        };
        let rendered_prompt = self
            .codec
            .render_chat(&render_req)
            .map_err(|e| ServerError::BadRequest(e.to_string()))?;
        let mut prompt_tokens = self
            .codec
            .encode(&rendered_prompt)
            .map_err(|e| ServerError::BadRequest(e.to_string()))?;
        if prompt_tokens.is_empty() {
            let fallback = if self.codec.dialect() == ChatDialect::MistralTekken {
                1
            } else {
                0
            };
            prompt_tokens.push(fallback);
        }

        let vocab = self.engine.config().vocab_size as u32;
        for t in &mut prompt_tokens {
            if *t >= vocab {
                *t %= vocab.max(1);
            }
        }

        let dialect = self.codec.dialect();
        let tags = dialect.tags();
        let disable_mistral_think = dialect == ChatDialect::MistralTekken
            && !req.enable_thinking
            && matches!(req.reasoning_effort.as_deref(), None | Some("none"));
        let mut persistent_banned = Vec::new();
        if disable_mistral_think {
            for tag in [Some(tags.think_open), tags.alt_think_open]
                .into_iter()
                .flatten()
            {
                if let Ok(ids) = self.codec.encode(tag)
                    && ids.len() == 1
                {
                    persistent_banned.push(ids[0]);
                }
            }
        }
        if req.tool_choice == ToolChoice::None
            && !req.prompt_tools.is_empty()
            && let Ok(ids) = self.codec.encode(tags.tool_call_open)
            && ids.len() == 1
        {
            persistent_banned.push(ids[0]);
        }

        let start_think_close = unclosed_think_close_tag(dialect, &rendered_prompt);
        let step0_allowed: Option<Vec<u32>> = match &req.tool_choice {
            ToolChoice::Any | ToolChoice::Tool(_)
                if req.enable_thinking && !disable_mistral_think && start_think_close.is_none() =>
            {
                let mut allowed = Vec::new();
                for tag in [
                    Some(tags.think_open),
                    tags.alt_think_open,
                    Some(tags.tool_call_open),
                ]
                .into_iter()
                .flatten()
                {
                    if let Ok(ids) = self.codec.encode(tag)
                        && ids.len() == 1
                        && !allowed.contains(&ids[0])
                    {
                        allowed.push(ids[0]);
                    }
                }
                if allowed.len() >= 2 {
                    Some(allowed)
                } else {
                    None
                }
            }
            _ => None,
        };

        let max_new_tokens = req.max_tokens.unwrap_or(256).max(1) as usize;
        let initial_sampling = SamplingParams {
            temperature: req.temperature.unwrap_or(0.0),
            top_p: req.top_p.unwrap_or(1.0),
            min_p: 0.0,
            seed: 0,
            banned_tokens: Vec::new(),
        };

        let (tx, rx) = mpsc::channel(64);
        let engine = Arc::clone(&self.engine);
        let codec = Arc::clone(&self.codec);
        let grammar_engine = self.grammar_engine.clone();
        let loop_mode = self.loop_breaker_mode;
        let prompt_len = prompt_tokens.len() as u32;
        self.in_flight.fetch_add(1, Ordering::AcqRel);
        let in_flight_guard = InFlightGuard(Arc::clone(&self.in_flight));

        tokio::task::spawn_blocking(move || {
            let _in_flight = in_flight_guard;
            let _ = tx.blocking_send(GenerationEvent::PromptUsage {
                prompt_tokens: prompt_len,
            });

            let eos_ids = codec.eos_token_ids().to_vec();
            let mut sampling = initial_sampling;
            let mut completion_tokens = 0u32;
            let mut saw_tool_calls = false;
            let mut aborted = false;
            let mut hit_eos = false;
            let mut hit_stop_seq: Option<String> = None;
            let mut emitted_any_client_event = false;
            let mut retry_used = false;

            let (mut parser, res) = loop {
                let active_tools = match &req.tool_choice {
                    ToolChoice::None => Vec::new(),
                    ToolChoice::Tool(name) => req
                        .tools
                        .iter()
                        .filter(|t| &t.name == name)
                        .cloned()
                        .collect(),
                    ToolChoice::Auto | ToolChoice::Any => req.tools.clone(),
                };
                let mut parser_cfg = ToolParserConfig::new(codec.dialect());
                parser_cfg.tools = active_tools.clone();
                parser_cfg.loop_breaker_mode = loop_mode;
                parser_cfg.json_answer = req.json_schema.is_some();
                parser_cfg.stop_on_tool_prefix = req.keep_tool_prefix
                    || (req.tool_choice == ToolChoice::None && !req.prompt_tools.is_empty());
                let mut parser =
                    StreamingToolParser::from_rendered_prompt(parser_cfg, &rendered_prompt);

                let allow_thinking_first = req.enable_thinking
                    && !disable_mistral_think
                    && (start_think_close.is_some() || step0_allowed.is_some());

                let grammar_ctrl = RefCell::new(if let Some(ref ge) = grammar_engine {
                    let built = if !active_tools.is_empty()
                        && codec.dialect() != ChatDialect::MuseGlimmer
                    {
                        let cfg = match &req.tool_choice {
                            ToolChoice::Any | ToolChoice::Tool(_) => {
                                LazyGrammarConfig::forced_tool_calls(
                                    codec.dialect(),
                                    active_tools.clone(),
                                    allow_thinking_first,
                                )
                            }
                            _ => {
                                if let Some(ref schema) = req.json_schema {
                                    LazyGrammarConfig::tool_calls_or_json_schema(
                                        codec.dialect(),
                                        active_tools.clone(),
                                        schema.clone(),
                                        start_think_close.is_some(),
                                    )
                                } else {
                                    LazyGrammarConfig::for_tool_calls(
                                        codec.dialect(),
                                        active_tools.clone(),
                                    )
                                }
                            }
                        };
                        ge.create_lazy_controller(cfg).ok()
                    } else if active_tools.is_empty()
                        && let Some(ref schema) = req.json_schema
                    {
                        ge.create_lazy_controller(LazyGrammarConfig::json_schema_after_think(
                            codec.dialect(),
                            schema.clone(),
                            start_think_close.is_some(),
                        ))
                        .ok()
                    } else {
                        None
                    };
                    built.map(|mut ctrl| {
                        if start_think_close.is_some() {
                            ctrl.set_in_think(true);
                        }
                        ctrl
                    })
                } else {
                    None
                });

                let pending_banned_tokens: RefCell<Vec<u32>> = RefCell::new(Vec::new());
                let grammar_stopped: RefCell<bool> = RefCell::new(false);
                let step_counter: RefCell<usize> = RefCell::new(0);
                let mut decode_stream = CodecStreamDecoder::new(Arc::clone(&codec));
                let mut text_tail = String::new();
                let mut retry_temp: Option<f32> = None;
                let mut failed_tool_token: Option<u32> = None;

                let single_tok_triggers = matches!(codec.dialect(), ChatDialect::MistralTekken)
                    && codec.encode("[TOOL_CALLS]").is_ok_and(|v| v.len() == 1)
                    && codec.encode("[/THINK]").is_ok_and(|v| v.len() == 1);
                let allow_paired_spec = step0_allowed.is_none()
                    && (grammar_ctrl.borrow().is_none() || single_tok_triggers);
                let res = engine.run_generation_lazy_mask(
                    &prompt_tokens,
                    max_new_tokens,
                    sampling.clone(),
                    RequestPriority::Interactive,
                    false,
                    &persistent_banned,
                    allow_paired_spec,
                    || {
                        (*step_counter.borrow() == 0 && step0_allowed.is_some())
                            || !pending_banned_tokens.borrow().is_empty()
                            || grammar_ctrl
                                .borrow()
                                .as_ref()
                                .is_some_and(|ctrl| ctrl.is_active())
                    },
                    |logits| {
                        if *step_counter.borrow() == 0
                            && let Some(ref allowed) = step0_allowed
                        {
                            for (idx, v) in logits.iter_mut().enumerate() {
                                if !allowed.contains(&(idx as u32)) {
                                    *v = f32::NEG_INFINITY;
                                }
                            }
                        }
                        for tok in pending_banned_tokens.borrow_mut().drain(..) {
                            let idx = tok as usize;
                            if idx < logits.len() {
                                logits[idx] = f32::NEG_INFINITY;
                            }
                        }
                        if let Some(ref mut ctrl) = *grammar_ctrl.borrow_mut() {
                            match ctrl.compute_mask() {
                                Ok(MaskAction::Mask(mask)) => {
                                    apply_mask_to_logits(&mask, logits);
                                }
                                Ok(MaskAction::Stop) => {
                                    *grammar_stopped.borrow_mut() = true;
                                    if let Some(&eos) = eos_ids.first() {
                                        for (idx, v) in logits.iter_mut().enumerate() {
                                            if idx as u32 != eos {
                                                *v = f32::NEG_INFINITY;
                                            }
                                        }
                                    }
                                }
                                Ok(MaskAction::Unconstrained) | Err(_) => {}
                            }
                        }
                        Ok(())
                    },
                    |info| {
                        *step_counter.borrow_mut() += 1;
                        completion_tokens += 1;
                        if *grammar_stopped.borrow() || eos_ids.contains(&info.token_id) {
                            hit_eos = true;
                            return Ok(false);
                        }
                        let piece = match decode_stream.step(info.token_id) {
                            Ok(Some(text)) => text,
                            Ok(None) => String::new(),
                            Err(_) => {
                                decode_stream = CodecStreamDecoder::new(Arc::clone(&codec));
                                decode_stream
                                    .step(info.token_id)
                                    .ok()
                                    .flatten()
                                    .unwrap_or_default()
                            }
                        };
                        if let Some(ref mut ctrl) = *grammar_ctrl.borrow_mut() {
                            let _ = ctrl.commit_token(info.token_id, &piece);
                        }
                        let step_out = parser.observe_token(info.token_id, info.p_max, &piece);
                        let mut hit_tool_prefix_stop = false;
                        match step_out.recovery {
                            RecoveryAction::None | RecoveryAction::Observed => {}
                            RecoveryAction::StopSequence => {
                                hit_tool_prefix_stop = true;
                            }
                            RecoveryAction::NudgeBanToken(ban) => {
                                pending_banned_tokens.borrow_mut().push(ban);
                            }
                            RecoveryAction::ForceCloseThinkAndRollback { rollback_tokens } => {
                                if let Some(ref mut ctrl) = *grammar_ctrl.borrow_mut() {
                                    let _ = ctrl.rollback(rollback_tokens);
                                }
                                decode_stream = CodecStreamDecoder::new(Arc::clone(&codec));
                            }
                            RecoveryAction::RollbackAndRetryTool {
                                rollback_tokens,
                                retry_temperature,
                            } => {
                                if let Some(ref mut ctrl) = *grammar_ctrl.borrow_mut() {
                                    let _ = ctrl.rollback(rollback_tokens);
                                }
                                decode_stream = CodecStreamDecoder::new(Arc::clone(&codec));
                                if !retry_used && !emitted_any_client_event {
                                    retry_temp = Some(retry_temperature);
                                    failed_tool_token = Some(info.token_id);
                                    return Ok(false);
                                }
                                pending_banned_tokens.borrow_mut().push(info.token_id);
                            }
                            RecoveryAction::AbortToolCall { .. } => {
                                aborted = true;
                            }
                        }
                        let usage = TokenUsage {
                            prompt_tokens: prompt_len,
                            completion_tokens,
                        };
                        for ev in step_out.events {
                            match &ev {
                                ParseEvent::TextDelta(t) => {
                                    text_tail.push_str(t);
                                    trim_text_tail(&mut text_tail, 256);
                                }
                                ParseEvent::ToolCallStart { .. }
                                | ParseEvent::ToolCallComplete(_) => saw_tool_calls = true,
                                ParseEvent::ToolCallAborted { .. } => aborted = true,
                                ParseEvent::ThinkingDelta(_)
                                | ParseEvent::ToolCallArgsDelta { .. } => {}
                            }
                            emitted_any_client_event = true;
                            if tx
                                .blocking_send(GenerationEvent::from_parse_event(ev, usage))
                                .is_err()
                            {
                                return Ok(false);
                            }
                            if aborted {
                                return Ok(false);
                            }
                        }
                        if aborted {
                            return Ok(false);
                        }
                        if hit_tool_prefix_stop {
                            hit_stop_seq = Some(tags.tool_call_open.to_string());
                            return Ok(false);
                        }
                        for stop_s in &req.stop_sequences {
                            if !stop_s.is_empty() && text_tail.ends_with(stop_s) {
                                hit_stop_seq = Some(stop_s.clone());
                                return Ok(false);
                            }
                        }
                        Ok(true)
                    },
                );

                if res.is_ok()
                    && let Some(temp) = retry_temp
                    && !retry_used
                {
                    retry_used = true;
                    aborted = false;
                    hit_eos = false;
                    hit_stop_seq = None;
                    saw_tool_calls = false;
                    sampling.temperature = temp;
                    sampling.seed = sampling.seed.wrapping_add(1);
                    if let Some(tok) = failed_tool_token {
                        sampling.banned_tokens.push(tok);
                    }
                    continue;
                }
                break (parser, res);
            };

            let usage = TokenUsage {
                prompt_tokens: prompt_len,
                completion_tokens,
            };
            match res {
                Ok(run) => {
                    if !aborted {
                        for ev in parser.finish() {
                            if matches!(ev, ParseEvent::ToolCallComplete(_)) {
                                saw_tool_calls = true;
                            }
                            if matches!(ev, ParseEvent::ToolCallAborted { .. }) {
                                aborted = true;
                            }
                            let _ = tx.blocking_send(GenerationEvent::from_parse_event(ev, usage));
                        }
                    }
                    if !aborted {
                        let stop = resolve_generation_stop(
                            saw_tool_calls,
                            hit_eos,
                            hit_stop_seq.is_some(),
                            run.hit_max_tokens,
                            completion_tokens,
                            max_new_tokens,
                        );
                        let ttft_ms = (run.ttft_ns as f64) / 1e6;
                        let dec_tok_s = if run.decode_ns > 0 && completion_tokens > 0 {
                            (completion_tokens as f64) / ((run.decode_ns as f64) / 1e9)
                        } else {
                            0.0
                        };
                        let metrics = GenerationMetrics {
                            cached_tokens: run.cached_tokens as u32,
                            ttft_ms,
                            dec_tok_s,
                            expert_hit_pct: run.expert_hit_pct,
                            mtp_accepted: run.mtp_accepted,
                            mtp_drafts: run.mtp_drafts,
                            batch_size: run.batch_size,
                        };
                        let _ = tx.blocking_send(GenerationEvent::Done(GenerationSummary {
                            stop,
                            stop_sequence: hit_stop_seq,
                            usage,
                            metrics,
                        }));
                    }
                }
                Err(_) => {
                    let _ = tx.blocking_send(GenerationEvent::Abort {
                        reason: AbortReason::InternalError,
                        usage,
                    });
                }
            }
        });

        Ok(rx)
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

fn trim_text_tail(text_tail: &mut String, max_bytes: usize) {
    if text_tail.len() > max_bytes {
        let mut cut = text_tail.len() - max_bytes;
        while cut < text_tail.len() && !text_tail.is_char_boundary(cut) {
            cut += 1;
        }
        text_tail.drain(..cut);
    }
}

fn resolve_generation_stop(
    saw_tool_calls: bool,
    hit_eos: bool,
    hit_stop_seq: bool,
    hit_max_tokens: bool,
    completion_tokens: u32,
    max_new_tokens: usize,
) -> GenerationStop {
    if saw_tool_calls {
        GenerationStop::ToolCalls
    } else if hit_eos {
        GenerationStop::Stop
    } else if hit_stop_seq {
        GenerationStop::StopSequence
    } else if hit_max_tokens || completion_tokens as usize >= max_new_tokens {
        GenerationStop::Length
    } else {
        GenerationStop::Stop
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use caldera_codec::HfChatCodec;
    use serde_json::json;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    fn gpt2_byte_to_unicode() -> [char; 256] {
        let mut bs: Vec<u8> = (b'!'..=b'~')
            .chain(0xa1u8..=0xacu8)
            .chain(0xaeu8..=0xffu8)
            .collect();
        let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
        let mut n = 0u32;
        for b in 0u8..=255u8 {
            if !bs.contains(&b) {
                bs.push(b);
                cs.push(256 + n);
                n += 1;
            }
        }
        let mut table = ['\0'; 256];
        for (b, c) in bs.into_iter().zip(cs) {
            table[b as usize] = char::from_u32(c).unwrap();
        }
        table
    }

    #[test]
    fn trim_text_tail_handles_multibyte_boundaries_without_growing() {
        let mut tail = "\u{1F600}".repeat(64);
        tail.push('a');
        assert_eq!(tail.len(), 257);
        trim_text_tail(&mut tail, 256);
        assert_eq!(tail.len(), 253);
        assert!(tail.ends_with('a'));

        for _ in 0..100 {
            tail.push('\u{1F600}');
            trim_text_tail(&mut tail, 256);
            assert!(tail.len() <= 256);
        }
    }

    #[test]
    fn resolve_generation_stop_prefers_eos_on_final_step() {
        assert_eq!(
            resolve_generation_stop(false, true, false, false, 8, 8),
            GenerationStop::Stop
        );
        assert_eq!(
            resolve_generation_stop(false, false, false, true, 8, 8),
            GenerationStop::Length
        );
        assert_eq!(
            resolve_generation_stop(false, false, true, false, 8, 8),
            GenerationStop::StopSequence
        );
        assert_eq!(
            resolve_generation_stop(true, true, false, false, 8, 8),
            GenerationStop::ToolCalls
        );
    }

    #[test]
    fn decode_stream_reassembles_split_multibyte_utf8() {
        let table = gpt2_byte_to_unicode();
        let mut vocab = serde_json::Map::new();
        for (b, ch) in table.iter().enumerate() {
            vocab.insert(ch.to_string(), json!(b));
        }
        let tok_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {
                    "id": 256,
                    "content": "<|im_end|>",
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": true
                }
            ],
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
        });
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "caldera_decode_stream_{}_{}",
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("tokenizer.json"),
            serde_json::to_vec(&tok_json).unwrap(),
        )
        .unwrap();
        let codec: Arc<dyn ChatCodec> = Arc::new(HfChatCodec::from_dir(&dir).unwrap());
        let generated = codec.encode("\u{20AC}\u{1F600}").unwrap();
        assert_eq!(generated.len(), 7);

        let mut stream = CodecStreamDecoder::new(Arc::clone(&codec));
        let mut out = String::new();
        for tok in generated {
            if let Some(piece) = stream.step(tok).unwrap() {
                assert!(!piece.contains(char::REPLACEMENT_CHARACTER));
                out.push_str(&piece);
            }
        }
        assert_eq!(out, "\u{20AC}\u{1F600}");
        let _ = fs::remove_dir_all(&dir);
    }

    async fn http_json(
        addr: std::net::SocketAddr,
        method: &str,
        path: &str,
        body: Option<&str>,
    ) -> (u16, serde_json::Value) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        let payload = body.unwrap_or("");
        let req = if body.is_some() {
            format!(
                "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                payload.len()
            )
        } else {
            format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
        };
        stream.write_all(req.as_bytes()).await.unwrap();
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).await.unwrap();
        let text = String::from_utf8(raw).unwrap();
        let (head, body_str) = text.split_once("\r\n\r\n").unwrap();
        let status: u16 = head
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        (status, serde_json::from_str(body_str).unwrap())
    }

    #[tokio::test]
    async fn aux_only_http_server_serves_real_embeddings_and_rerank() {
        let emb_path = Path::new("/mnt/models/aux/v5-small-retrieval-F16.gguf");
        let rr_path = Path::new("/mnt/models/aux/Qwen3-Reranker-0.6B-BF16.gguf");
        if !emb_path.exists() || !rr_path.exists() {
            return;
        }
        let aux = Arc::new(AuxModelsHost::load(Some(emb_path), Some(rr_path)).unwrap());
        let svc = Arc::new(AuxOnlyService::new(aux, None));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = caldera_server::serve_listener(listener, svc).await;
        });

        let (st, health) = http_json(addr, "GET", "/health", None).await;
        assert_eq!(st, 200);
        assert_eq!(health["loaded"], true);

        let (st, models) = http_json(addr, "GET", "/v1/models", None).await;
        assert_eq!(st, 200);
        assert_eq!(models["data"].as_array().unwrap().len(), 2);

        let emb_body = json!({
            "model": "v5-small-retrieval",
            "input": ["Rust CUDA inference engine", "NixOS flakes"],
            "dimensions": 256
        })
        .to_string();
        let (st, emb_json) = http_json(addr, "POST", "/v1/embeddings", Some(&emb_body)).await;
        assert_eq!(st, 200);
        assert_eq!(emb_json["object"], "list");
        let emb_data = emb_json["data"].as_array().unwrap();
        assert_eq!(emb_data.len(), 2);
        assert_eq!(emb_data[0]["embedding"].as_array().unwrap().len(), 256);

        let rr_body = json!({
            "query": "How to build a NixOS flake?",
            "documents": [
                "Chocolate cake baking recipe.",
                "Run nix build .#package to evaluate and build a Nix flake output."
            ],
            "top_n": 2,
            "return_documents": true
        })
        .to_string();
        for route in ["/v1/rerank", "/rerank"] {
            let (st, rr_json) = http_json(addr, "POST", route, Some(&rr_body)).await;
            assert_eq!(st, 200);
            let results = rr_json["results"].as_array().unwrap();
            assert_eq!(results.len(), 2);
            assert_eq!(results[0]["index"], 1);
            assert!(results[0]["relevance_score"].as_f64().unwrap() > 0.7);
            assert!(results[1]["relevance_score"].as_f64().unwrap() < 0.3);
            assert!(
                results[0]["document"]["text"]
                    .as_str()
                    .unwrap()
                    .contains("nix build")
            );
        }

        server.abort();
    }
}
