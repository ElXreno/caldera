use crate::cuda_src::{SM120_GENERAL_KERNELS_SRC, SM120_MMA_KERNELS_SRC};
use crate::deepseek_v4::DeepSeekV4Kernels;
use crate::deepseek_v4_src::DEEPSEEK_V4_KERNELS_SRC;
use crate::dflash2_src::SM120_DFLASH2_KERNELS_SRC;
use crate::farkv_src::SM120_FARKV_KERNELS_SRC;
use crate::mistral5_src::{MISTRAL5_GENERAL_KERNELS_SRC, MISTRAL5_MMA_KERNELS_SRC};
use crate::nvfp4_src::SM120_NVFP4_KERNELS_SRC;
use crate::qwen4_stq_src::SM120_QWEN4_STQ_KERNELS_SRC;
use crate::sm89::Sm89Kernels;
use crate::sm89_moe::Sm89MoeKernels;
use crate::sm89_moe_src::SM89_MOE_KERNELS_SRC;
use crate::sm89_src::SM89_KERNELS_SRC;
use crate::sm120_prefill_src::SM120_PREFILL_KERNELS_SRC;
use crate::{
    CudaError, CudaRuntime, CudaRuntimeRef, KernelLibrary, NvrtcGemmBackend, OwnedCuModule,
    OwnedKernelFn, VramBroker, VramBrokerConfig,
};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

const AUX_BUILTIN_SRC: &str = r#"#include <caldera/ptx_common.cuh>
#include <caldera/fp_cvt.cuh>

extern "C" __global__ void caldera_aux_pack_convert_bf16_to_f32(
    const u16* __restrict__ src,
    float* __restrict__ dst,
    u32 n
) {
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = bf16_to_f32(src[idx]);
    }
}
"#;

const VISION_BUILTIN_SRC: &str = r#"#include <caldera/ptx_common.cuh>
#include <caldera/fp_cvt.cuh>

extern "C" __global__ void caldera_vision_pack_normalize_u8_to_f32(
    const u8* __restrict__ src,
    float* __restrict__ dst,
    float scale,
    float bias,
    u32 n
) {
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = ((float)src[idx]) * scale + bias;
    }
}
"#;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum KernelPackId {
    CoreDense = 0,
    Mistral5 = 1,
    Qwen4 = 2,
    MuseGlimmer = 3,
    Vision = 4,
    Aux = 5,
    Sm89 = 6,
    Sm89Moe = 7,
    DeepSeekV4 = 8,
}

impl KernelPackId {
    pub const ALL: [KernelPackId; 9] = [
        KernelPackId::CoreDense,
        KernelPackId::Mistral5,
        KernelPackId::Qwen4,
        KernelPackId::MuseGlimmer,
        KernelPackId::Vision,
        KernelPackId::Aux,
        KernelPackId::Sm89,
        KernelPackId::Sm89Moe,
        KernelPackId::DeepSeekV4,
    ];

    pub const fn as_index(self) -> usize {
        self as usize
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            KernelPackId::CoreDense => "core_dense",
            KernelPackId::Mistral5 => "mistral5",
            KernelPackId::Qwen4 => "qwen4",
            KernelPackId::MuseGlimmer => "muse_glimmer",
            KernelPackId::Vision => "vision",
            KernelPackId::Aux => "aux",
            KernelPackId::Sm89 => "sm89",
            KernelPackId::Sm89Moe => "sm89_moe",
            KernelPackId::DeepSeekV4 => "deepseek_v4",
        }
    }
}

pub struct KernelPack {
    id: KernelPackId,
    modules: Vec<Arc<OwnedCuModule>>,
}

impl KernelPack {
    pub fn id(&self) -> KernelPackId {
        self.id
    }

    pub fn modules(&self) -> &[Arc<OwnedCuModule>] {
        &self.modules
    }

    pub fn primary_module(&self) -> Option<&Arc<OwnedCuModule>> {
        self.modules.first()
    }

    pub fn get_function(&self, name: &str) -> Result<OwnedKernelFn, CudaError> {
        let mut last_err = None;
        for m in &self.modules {
            match m.get_function(name) {
                Ok(f) => return Ok(f),
                Err(e) => last_err = Some(e),
            }
        }
        Err(last_err.unwrap_or_else(|| {
            CudaError::InvalidArg(format!(
                "kernel {name} not found in pack {}",
                self.id.as_str()
            ))
        }))
    }
}

pub struct KernelPackRegistry {
    rt: Arc<CudaRuntime>,
    cache_dir: Option<PathBuf>,
    packs: [OnceLock<Arc<KernelPack>>; 9],
    init_locks: [Mutex<()>; 9],
    custom_modules: Mutex<HashMap<(KernelPackId, String), Arc<OwnedCuModule>>>,
}

impl KernelPackRegistry {
    pub fn new(rt: impl CudaRuntimeRef, cache_dir: Option<PathBuf>) -> Self {
        Self {
            rt: rt.into_runtime_arc(),
            cache_dir,
            packs: [
                OnceLock::new(),
                OnceLock::new(),
                OnceLock::new(),
                OnceLock::new(),
                OnceLock::new(),
                OnceLock::new(),
                OnceLock::new(),
                OnceLock::new(),
                OnceLock::new(),
            ],
            init_locks: [
                Mutex::new(()),
                Mutex::new(()),
                Mutex::new(()),
                Mutex::new(()),
                Mutex::new(()),
                Mutex::new(()),
                Mutex::new(()),
                Mutex::new(()),
                Mutex::new(()),
            ],
            custom_modules: Mutex::new(HashMap::new()),
        }
    }

    pub fn cache_dir(&self) -> Option<&Path> {
        self.cache_dir.as_deref()
    }

    pub fn is_pack_loaded(&self, id: KernelPackId) -> bool {
        self.packs[id.as_index()].get().is_some()
    }

    pub fn loaded_pack_count(&self) -> usize {
        self.packs
            .iter()
            .filter(|slot| slot.get().is_some())
            .count()
    }

    pub fn get_pack(&self, id: KernelPackId) -> Result<Arc<KernelPack>, CudaError> {
        let idx = id.as_index();
        if let Some(existing) = self.packs[idx].get() {
            return Ok(Arc::clone(existing));
        }
        let _guard = self.init_locks[idx]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = self.packs[idx].get() {
            return Ok(Arc::clone(existing));
        }
        let built = Arc::new(self.compile_builtin_pack(id)?);
        let _ = self.packs[idx].set(Arc::clone(&built));
        Ok(built)
    }

    pub fn get_or_compile_module(
        &self,
        pack: KernelPackId,
        name: &str,
        src: &str,
        extra_opts: &[&str],
    ) -> Result<Arc<OwnedCuModule>, CudaError> {
        let key = (pack, name.to_string());
        {
            let guard = self
                .custom_modules
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = guard.get(&key) {
                return Ok(Arc::clone(existing));
            }
        }
        let compiled = OwnedCuModule::compile_and_load(
            &self.rt,
            name,
            src,
            extra_opts,
            self.cache_dir.as_deref(),
        )?;
        let mut guard = self
            .custom_modules
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let entry = guard.entry(key).or_insert_with(|| Arc::clone(&compiled));
        Ok(Arc::clone(entry))
    }

    fn compile_builtin_pack(&self, id: KernelPackId) -> Result<KernelPack, CudaError> {
        let arch_family_opt = format!("--gpu-architecture={}", self.rt.info.arch_family());
        let arch_acc_opt = format!("--gpu-architecture={}", self.rt.info.arch_accelerated());
        let caps = self.rt.caps();
        let is_sm120 = caps.mxfp_block_tc;
        let cache = self.cache_dir.as_deref();
        let mut modules = Vec::new();

        match id {
            KernelPackId::CoreDense => {
                modules.push(OwnedCuModule::compile_and_load(
                    &self.rt,
                    "core_dense_general",
                    SM120_GENERAL_KERNELS_SRC,
                    &[&arch_family_opt],
                    cache,
                )?);
                if is_sm120 {
                    modules.push(OwnedCuModule::compile_and_load(
                        &self.rt,
                        "core_dense_mma",
                        SM120_MMA_KERNELS_SRC,
                        &[&arch_acc_opt],
                        cache,
                    )?);
                }
            }
            KernelPackId::Mistral5 => {
                modules.push(OwnedCuModule::compile_and_load(
                    &self.rt,
                    "mistral5_general",
                    MISTRAL5_GENERAL_KERNELS_SRC,
                    &[&arch_family_opt],
                    cache,
                )?);
                if is_sm120 {
                    modules.push(OwnedCuModule::compile_and_load(
                        &self.rt,
                        "mistral5_mma",
                        MISTRAL5_MMA_KERNELS_SRC,
                        &[&arch_acc_opt],
                        cache,
                    )?);
                }
                if is_sm120 || caps.fp8_tc {
                    modules.push(OwnedCuModule::compile_and_load(
                        &self.rt,
                        "mistral5_sm120_prefill",
                        SM120_PREFILL_KERNELS_SRC,
                        &[&arch_acc_opt],
                        cache,
                    )?);
                }
            }
            KernelPackId::Qwen4 => {
                if is_sm120 {
                    modules.push(OwnedCuModule::compile_and_load(
                        &self.rt,
                        "qwen4_stq",
                        SM120_QWEN4_STQ_KERNELS_SRC,
                        &[&arch_acc_opt],
                        cache,
                    )?);
                    modules.push(OwnedCuModule::compile_and_load(
                        &self.rt,
                        "qwen4_dflash2",
                        SM120_DFLASH2_KERNELS_SRC,
                        &[&arch_acc_opt],
                        cache,
                    )?);
                } else {
                    modules.push(OwnedCuModule::compile_and_load(
                        &self.rt,
                        "qwen4_fallback_general",
                        SM120_GENERAL_KERNELS_SRC,
                        &[&arch_family_opt],
                        cache,
                    )?);
                }
            }
            KernelPackId::MuseGlimmer => {
                if is_sm120 {
                    modules.push(OwnedCuModule::compile_and_load(
                        &self.rt,
                        "muse_glimmer_nvfp4",
                        SM120_NVFP4_KERNELS_SRC,
                        &[&arch_acc_opt],
                        cache,
                    )?);
                    modules.push(OwnedCuModule::compile_and_load(
                        &self.rt,
                        "muse_glimmer_farkv",
                        SM120_FARKV_KERNELS_SRC,
                        &[&arch_acc_opt],
                        cache,
                    )?);
                    modules.push(OwnedCuModule::compile_and_load(
                        &self.rt,
                        "muse_glimmer_dflash2",
                        SM120_DFLASH2_KERNELS_SRC,
                        &[&arch_acc_opt],
                        cache,
                    )?);
                } else {
                    modules.push(OwnedCuModule::compile_and_load(
                        &self.rt,
                        "muse_glimmer_fallback_general",
                        SM120_GENERAL_KERNELS_SRC,
                        &[&arch_family_opt],
                        cache,
                    )?);
                }
            }
            KernelPackId::Vision => {
                modules.push(OwnedCuModule::compile_and_load(
                    &self.rt,
                    "caldera_vision_builtin",
                    VISION_BUILTIN_SRC,
                    &[&arch_family_opt],
                    cache,
                )?);
            }
            KernelPackId::Aux => {
                modules.push(OwnedCuModule::compile_and_load(
                    &self.rt,
                    "caldera_aux_builtin",
                    AUX_BUILTIN_SRC,
                    &[&arch_family_opt],
                    cache,
                )?);
            }
            KernelPackId::Sm89 => {
                let sm89_opt = if self.rt.info.is_sm89() {
                    "--gpu-architecture=sm_89"
                } else {
                    "--gpu-architecture=compute_89"
                };
                modules.push(OwnedCuModule::compile_and_load(
                    &self.rt,
                    "caldera_sm89_builtin",
                    SM89_KERNELS_SRC,
                    &[sm89_opt],
                    cache,
                )?);
            }
            KernelPackId::Sm89Moe => {
                let sm89_opt = if self.rt.info.is_sm89() {
                    "--gpu-architecture=sm_89"
                } else {
                    "--gpu-architecture=compute_89"
                };
                modules.push(OwnedCuModule::compile_and_load(
                    &self.rt,
                    "caldera_sm89_moe_builtin",
                    SM89_MOE_KERNELS_SRC,
                    &[sm89_opt],
                    cache,
                )?);
            }
            KernelPackId::DeepSeekV4 => {
                let ds4_opt = if is_sm120 {
                    arch_acc_opt.as_str()
                } else {
                    arch_family_opt.as_str()
                };
                modules.push(OwnedCuModule::compile_and_load(
                    &self.rt,
                    "caldera_deepseek_v4_builtin",
                    DEEPSEEK_V4_KERNELS_SRC,
                    &[ds4_opt],
                    cache,
                )?);
            }
        }

        Ok(KernelPack { id, modules })
    }

    fn has_external_refs(&self) -> (bool, usize) {
        let mut internal_rt_refs = 1usize;
        for slot in &self.packs {
            if let Some(pack) = slot.get() {
                if Arc::strong_count(pack) > 1 {
                    return (true, 0);
                }
                for m in pack.modules() {
                    if Arc::strong_count(m) > 1 {
                        return (true, 0);
                    }
                    internal_rt_refs += 1;
                }
            }
        }
        let guard = self
            .custom_modules
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for m in guard.values() {
            if Arc::strong_count(m) > 1 {
                return (true, 0);
            }
            internal_rt_refs += 1;
        }
        (false, internal_rt_refs)
    }
}

struct ActiveDeviceSession {
    rt: Arc<CudaRuntime>,
    kernel_library: OnceLock<Arc<KernelLibrary>>,
    kl_init_lock: Mutex<()>,
    gemm_backend: OnceLock<Arc<NvrtcGemmBackend>>,
    gemm_init_lock: Mutex<()>,
    sm89_kernels: OnceLock<Arc<Sm89Kernels>>,
    sm89_init_lock: Mutex<()>,
    sm89_moe_kernels: OnceLock<Arc<Sm89MoeKernels>>,
    sm89_moe_init_lock: Mutex<()>,
    pack_registry: Arc<KernelPackRegistry>,
    vram_broker: Arc<VramBroker>,
    active_clients: AtomicUsize,
}

impl ActiveDeviceSession {
    fn new(
        device_id: i32,
        vram_config: VramBrokerConfig,
        cache_dir: Option<PathBuf>,
    ) -> Result<Arc<Self>, CudaError> {
        let rt = CudaRuntime::new(device_id)?;
        let vram_broker = VramBroker::new(&rt, vram_config)?;
        let pack_registry = Arc::new(KernelPackRegistry::new(&rt, cache_dir));
        Ok(Arc::new(Self {
            rt,
            kernel_library: OnceLock::new(),
            kl_init_lock: Mutex::new(()),
            gemm_backend: OnceLock::new(),
            gemm_init_lock: Mutex::new(()),
            sm89_kernels: OnceLock::new(),
            sm89_init_lock: Mutex::new(()),
            sm89_moe_kernels: OnceLock::new(),
            sm89_moe_init_lock: Mutex::new(()),
            pack_registry,
            vram_broker,
            active_clients: AtomicUsize::new(0),
        }))
    }

    fn get_or_load_kernel_library(
        &self,
        cache_dir: Option<&Path>,
    ) -> Result<Arc<KernelLibrary>, CudaError> {
        if let Some(kl) = self.kernel_library.get() {
            return Ok(Arc::clone(kl));
        }
        let _guard = self.kl_init_lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(kl) = self.kernel_library.get() {
            return Ok(Arc::clone(kl));
        }
        let loaded = Arc::new(KernelLibrary::load(&self.rt, cache_dir)?);
        let _ = self.kernel_library.set(Arc::clone(&loaded));
        Ok(loaded)
    }

    fn get_or_load_gemm_backend(
        &self,
        cache_dir: Option<&Path>,
    ) -> Result<Arc<NvrtcGemmBackend>, CudaError> {
        if let Some(gb) = self.gemm_backend.get() {
            return Ok(Arc::clone(gb));
        }
        let _guard = self
            .gemm_init_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(gb) = self.gemm_backend.get() {
            return Ok(Arc::clone(gb));
        }
        let loaded = Arc::new(NvrtcGemmBackend::new(&self.rt, cache_dir)?);
        let _ = self.gemm_backend.set(Arc::clone(&loaded));
        Ok(loaded)
    }

    fn get_or_load_sm89_kernels(
        &self,
        cache_dir: Option<&Path>,
    ) -> Result<Arc<Sm89Kernels>, CudaError> {
        if let Some(k) = self.sm89_kernels.get() {
            return Ok(Arc::clone(k));
        }
        let _guard = self
            .sm89_init_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(k) = self.sm89_kernels.get() {
            return Ok(Arc::clone(k));
        }
        let loaded = Sm89Kernels::load(&self.rt, cache_dir)?;
        let _ = self.sm89_kernels.set(Arc::clone(&loaded));
        Ok(loaded)
    }

    fn get_or_load_sm89_moe_kernels(
        &self,
        cache_dir: Option<&Path>,
    ) -> Result<Arc<Sm89MoeKernels>, CudaError> {
        if let Some(k) = self.sm89_moe_kernels.get() {
            return Ok(Arc::clone(k));
        }
        let _guard = self
            .sm89_moe_init_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(k) = self.sm89_moe_kernels.get() {
            return Ok(Arc::clone(k));
        }
        let loaded = Sm89MoeKernels::load(&self.rt, cache_dir)?;
        let _ = self.sm89_moe_kernels.set(Arc::clone(&loaded));
        Ok(loaded)
    }

    fn can_release_for_d3cold(&self) -> bool {
        if self.active_clients.load(Ordering::Acquire) > 0 {
            return false;
        }
        if !self.vram_broker.is_idle() {
            return false;
        }
        if Arc::strong_count(&self.vram_broker) > 1 {
            return false;
        }
        if Arc::strong_count(&self.pack_registry) > 1 {
            return false;
        }
        let (pack_ext, pack_rt_refs) = self.pack_registry.has_external_refs();
        if pack_ext {
            return false;
        }
        let mut expected_rt_refs = 1usize + 1usize + pack_rt_refs;
        if let Some(kl) = self.kernel_library.get() {
            if Arc::strong_count(kl) > 1 {
                return false;
            }
            expected_rt_refs += 1;
        }
        if let Some(gb) = self.gemm_backend.get() {
            if Arc::strong_count(gb) > 1 {
                return false;
            }
            expected_rt_refs += 1;
        }
        if let Some(sm89) = self.sm89_kernels.get() {
            if Arc::strong_count(sm89) > 1 || sm89.has_external_module_refs() {
                return false;
            }
            expected_rt_refs += sm89.runtime_ref_count();
        }
        if let Some(sm89_moe) = self.sm89_moe_kernels.get() {
            if Arc::strong_count(sm89_moe) > 1 || sm89_moe.has_external_module_refs() {
                return false;
            }
            expected_rt_refs += sm89_moe.runtime_ref_count();
        }
        Arc::strong_count(&self.rt) == expected_rt_refs
    }
}

pub struct DeviceRuntimeLease {
    session: Arc<ActiveDeviceSession>,
}

impl Drop for DeviceRuntimeLease {
    fn drop(&mut self) {
        self.session.active_clients.fetch_sub(1, Ordering::AcqRel);
    }
}

pub struct SharedDeviceRuntime {
    device_id: i32,
    vram_config: VramBrokerConfig,
    cache_dir: Option<PathBuf>,
    session: Mutex<Option<Arc<ActiveDeviceSession>>>,
}

impl SharedDeviceRuntime {
    pub fn new(
        device_id: i32,
        vram_config: VramBrokerConfig,
        cache_dir: Option<PathBuf>,
    ) -> Result<Arc<Self>, CudaError> {
        let initial = ActiveDeviceSession::new(device_id, vram_config, cache_dir.clone())?;
        Ok(Arc::new(Self {
            device_id,
            vram_config,
            cache_dir,
            session: Mutex::new(Some(initial)),
        }))
    }

    pub fn new_lazy(
        device_id: i32,
        vram_config: VramBrokerConfig,
        cache_dir: Option<PathBuf>,
    ) -> Arc<Self> {
        Arc::new(Self {
            device_id,
            vram_config,
            cache_dir,
            session: Mutex::new(None),
        })
    }

    pub fn global(device_id: i32) -> Result<Arc<Self>, CudaError> {
        static GLOBALS: OnceLock<Mutex<HashMap<i32, Weak<SharedDeviceRuntime>>>> = OnceLock::new();
        let map_lock = GLOBALS.get_or_init(|| Mutex::new(HashMap::new()));
        let mut guard = map_lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(weak) = guard.get(&device_id)
            && let Some(existing) = weak.upgrade()
        {
            return Ok(existing);
        }
        let created = Self::new(device_id, VramBrokerConfig::default(), None)?;
        guard.insert(device_id, Arc::downgrade(&created));
        Ok(created)
    }

    fn ensure_session(&self) -> Result<Arc<ActiveDeviceSession>, CudaError> {
        let mut guard = self.session.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref s) = *guard {
            return Ok(Arc::clone(s));
        }
        let fresh =
            ActiveDeviceSession::new(self.device_id, self.vram_config, self.cache_dir.clone())?;
        *guard = Some(Arc::clone(&fresh));
        Ok(fresh)
    }

    pub fn device_id(&self) -> i32 {
        self.device_id
    }

    pub fn is_context_retained(&self) -> bool {
        self.session
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    pub fn acquire_client_lease(&self) -> Result<DeviceRuntimeLease, CudaError> {
        let session = self.ensure_session()?;
        session.active_clients.fetch_add(1, Ordering::AcqRel);
        Ok(DeviceRuntimeLease { session })
    }

    pub fn runtime(&self) -> Result<Arc<CudaRuntime>, CudaError> {
        Ok(Arc::clone(&self.ensure_session()?.rt))
    }

    pub fn vram_broker(&self) -> Result<Arc<VramBroker>, CudaError> {
        Ok(Arc::clone(&self.ensure_session()?.vram_broker))
    }

    pub fn vram_broker_snapshot_if_active(&self) -> crate::vram_broker::VramBrokerSnapshot {
        let guard = self.session.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref s) = *guard {
            s.vram_broker.snapshot()
        } else {
            crate::vram_broker::VramBrokerSnapshot {
                budget_bytes: self.vram_config.budget_bytes.unwrap_or(0),
                headroom_bytes: self.vram_config.headroom_bytes,
                slab_bytes: self.vram_config.slab_bytes,
                total_physical_slabs: 0,
                free_physical_slabs: 0,
                leased_by_owner: Vec::new(),
                transient_slabs: 0,
                swap_count: 0,
                reclaim_count: 0,
            }
        }
    }

    pub fn pack_registry(&self) -> Result<Arc<KernelPackRegistry>, CudaError> {
        Ok(Arc::clone(&self.ensure_session()?.pack_registry))
    }

    pub fn kernel_pack(&self, id: KernelPackId) -> Result<Arc<KernelPack>, CudaError> {
        self.ensure_session()?.pack_registry.get_pack(id)
    }

    pub fn is_kernel_pack_loaded(&self, id: KernelPackId) -> bool {
        let guard = self.session.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .as_ref()
            .is_some_and(|s| s.pack_registry.is_pack_loaded(id))
    }

    pub fn kernel_library(&self) -> Result<Arc<KernelLibrary>, CudaError> {
        let session = self.ensure_session()?;
        session.get_or_load_kernel_library(self.cache_dir.as_deref())
    }

    pub fn is_kernel_library_loaded(&self) -> bool {
        let guard = self.session.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .as_ref()
            .is_some_and(|s| s.kernel_library.get().is_some())
    }

    pub fn gemm_backend(&self) -> Result<Arc<NvrtcGemmBackend>, CudaError> {
        let session = self.ensure_session()?;
        session.get_or_load_gemm_backend(self.cache_dir.as_deref())
    }

    pub fn is_gemm_backend_loaded(&self) -> bool {
        let guard = self.session.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .as_ref()
            .is_some_and(|s| s.gemm_backend.get().is_some())
    }

    pub fn sm89_kernels(&self) -> Result<Arc<Sm89Kernels>, CudaError> {
        let session = self.ensure_session()?;
        session.get_or_load_sm89_kernels(self.cache_dir.as_deref())
    }

    pub fn is_sm89_kernels_loaded(&self) -> bool {
        let guard = self.session.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .as_ref()
            .is_some_and(|s| s.sm89_kernels.get().is_some())
    }

    pub fn sm89_moe_kernels(&self) -> Result<Arc<Sm89MoeKernels>, CudaError> {
        let session = self.ensure_session()?;
        session.get_or_load_sm89_moe_kernels(self.cache_dir.as_deref())
    }

    pub fn is_sm89_moe_kernels_loaded(&self) -> bool {
        let guard = self.session.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .as_ref()
            .is_some_and(|s| s.sm89_moe_kernels.get().is_some())
    }

    pub fn deepseek_v4_kernels(&self) -> Result<Arc<DeepSeekV4Kernels>, CudaError> {
        let pack = self.kernel_pack(KernelPackId::DeepSeekV4)?;
        DeepSeekV4Kernels::from_pack(&pack)
    }

    pub fn release_if_idle(&self) -> Result<bool, CudaError> {
        let mut guard = self.session.lock().unwrap_or_else(|e| e.into_inner());
        let Some(ref session) = *guard else {
            return Ok(false);
        };
        if Arc::strong_count(session) > 1 || !session.can_release_for_d3cold() {
            return Ok(false);
        }
        session.vram_broker.release_all_free_slabs()?;
        session.rt.bind_current_thread()?;
        unsafe {
            let _ = (session.rt.api.cu_ctx_synchronize)();
        }
        let dropped = guard.take();
        drop(dropped);
        Ok(true)
    }
}
