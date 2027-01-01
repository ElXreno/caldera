use crate::graph::{CuLaunchAttribute, CuLaunchConfig};
use crate::{
    CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
    CU_FUNC_ATTRIBUTE_NUM_REGS, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, CU_STREAM_NON_BLOCKING,
    CuDevicePtr, CuFunction, CuModule, CuStream, CudaError, CudaRuntime, CudaRuntimeRef, NvrtcApi,
    OwnedCuEvent, PinnedHostMmap, cu_ok, default_nvrtc_cache_dir,
};
use std::ffi::{CString, c_int, c_uint, c_void};
use std::marker::PhantomData;
use std::path::Path;
use std::sync::Arc;

pub struct GpuBuffer {
    rt: Arc<CudaRuntime>,
    ptr: CuDevicePtr,
    len: usize,
}

unsafe impl Send for GpuBuffer {}
unsafe impl Sync for GpuBuffer {}

impl GpuBuffer {
    pub fn empty(rt: impl CudaRuntimeRef) -> Self {
        Self {
            rt: rt.into_runtime_arc(),
            ptr: 0,
            len: 0,
        }
    }

    pub fn alloc(rt: impl CudaRuntimeRef, bytes: usize) -> Result<Self, CudaError> {
        let rt = rt.into_runtime_arc();
        if bytes == 0 {
            return Ok(Self { rt, ptr: 0, len: 0 });
        }
        rt.bind_current_thread()?;
        let mut ptr: CuDevicePtr = 0;
        unsafe {
            cu_ok((rt.api.cu_mem_alloc)(&mut ptr, bytes))?;
        }
        Ok(Self {
            rt,
            ptr,
            len: bytes,
        })
    }

    pub fn alloc_zeroed(
        rt: impl CudaRuntimeRef,
        bytes: usize,
        stream: CuStream,
    ) -> Result<Self, CudaError> {
        let buf = Self::alloc(rt, bytes)?;
        if bytes > 0 {
            buf.memset_async(0, 0, bytes, stream)?;
        }
        Ok(buf)
    }

    pub fn dev_ptr(&self) -> u64 {
        self.ptr
    }

    pub fn ptr_at(&self, byte_off: usize) -> Result<u64, CudaError> {
        if byte_off > self.len {
            return Err(CudaError::OutOfArena);
        }
        Ok(self.ptr + byte_off as u64)
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn runtime(&self) -> &Arc<CudaRuntime> {
        &self.rt
    }

    pub fn copy_from_slice_async<T: Copy>(
        &self,
        byte_off: usize,
        src: &[T],
        stream: CuStream,
    ) -> Result<(), CudaError> {
        let bytes = std::mem::size_of_val(src);
        let end = byte_off.checked_add(bytes).ok_or_else(|| {
            CudaError::InvalidArg("GpuBuffer::copy_from_slice_async offset overflow".into())
        })?;
        if end > self.len {
            return Err(CudaError::OutOfArena);
        }
        if bytes == 0 {
            return Ok(());
        }
        unsafe {
            cu_ok((self.rt.api.cu_memcpy_htod_async)(
                self.ptr + byte_off as u64,
                src.as_ptr() as *const c_void,
                bytes,
                stream,
            ))
        }
    }

    pub fn copy_to_slice_async<T: Copy>(
        &self,
        byte_off: usize,
        dst: &mut [T],
        stream: CuStream,
    ) -> Result<(), CudaError> {
        let bytes = std::mem::size_of_val(dst);
        let end = byte_off.checked_add(bytes).ok_or_else(|| {
            CudaError::InvalidArg("GpuBuffer::copy_to_slice_async offset overflow".into())
        })?;
        if end > self.len {
            return Err(CudaError::OutOfArena);
        }
        if bytes == 0 {
            return Ok(());
        }
        unsafe {
            cu_ok((self.rt.api.cu_memcpy_dtoh_async)(
                dst.as_mut_ptr() as *mut c_void,
                self.ptr + byte_off as u64,
                bytes,
                stream,
            ))
        }
    }

    pub fn copy_from_slice_sync<T: Copy>(
        &self,
        byte_off: usize,
        src: &[T],
    ) -> Result<(), CudaError> {
        self.copy_from_slice_async(byte_off, src, self.rt.compute_stream)?;
        self.rt.blocking_sync_compute()
    }

    pub fn copy_to_slice_sync<T: Copy>(
        &self,
        byte_off: usize,
        dst: &mut [T],
    ) -> Result<(), CudaError> {
        self.rt.blocking_sync_compute()?;
        let bytes = std::mem::size_of_val(dst);
        let end = byte_off.checked_add(bytes).ok_or_else(|| {
            CudaError::InvalidArg("GpuBuffer::copy_to_slice_sync offset overflow".into())
        })?;
        if end > self.len {
            return Err(CudaError::OutOfArena);
        }
        if bytes == 0 {
            return Ok(());
        }
        unsafe {
            cu_ok((self.rt.api.cu_memcpy_dtoh)(
                dst.as_mut_ptr() as *mut c_void,
                self.ptr + byte_off as u64,
                bytes,
            ))
        }
    }

    pub fn memset_async(
        &self,
        val: u8,
        byte_off: usize,
        len: usize,
        stream: CuStream,
    ) -> Result<(), CudaError> {
        let end = byte_off.checked_add(len).ok_or_else(|| {
            CudaError::InvalidArg("GpuBuffer::memset_async offset overflow".into())
        })?;
        if end > self.len {
            return Err(CudaError::OutOfArena);
        }
        if len == 0 {
            return Ok(());
        }
        unsafe {
            cu_ok((self.rt.api.cu_memset_d8_async)(
                self.ptr + byte_off as u64,
                val,
                len,
                stream,
            ))
        }
    }
}

impl Drop for GpuBuffer {
    fn drop(&mut self) {
        if self.ptr != 0 {
            let _ = self.rt.bind_current_thread();
            let _ = self.rt.free_bytes(self.ptr);
            self.ptr = 0;
            self.len = 0;
        }
    }
}

pub struct OwnedCuStream {
    rt: Arc<CudaRuntime>,
    stream: CuStream,
}

unsafe impl Send for OwnedCuStream {}
unsafe impl Sync for OwnedCuStream {}

impl OwnedCuStream {
    pub fn new(rt: impl CudaRuntimeRef, flags: u32) -> Result<Self, CudaError> {
        let rt = rt.into_runtime_arc();
        rt.bind_current_thread()?;
        let mut stream: CuStream = std::ptr::null_mut();
        unsafe {
            cu_ok((rt.api.cu_stream_create)(&mut stream, flags as c_uint))?;
        }
        Ok(Self { rt, stream })
    }

    pub fn new_non_blocking(rt: impl CudaRuntimeRef) -> Result<Self, CudaError> {
        Self::new(rt, CU_STREAM_NON_BLOCKING)
    }

    pub fn synchronize(&self) -> Result<(), CudaError> {
        self.rt.blocking_sync_stream(self.stream)
    }

    pub fn wait_event(&self, event: &OwnedCuEvent) -> Result<(), CudaError> {
        self.rt.stream_wait_event(self.stream, event.raw())
    }

    pub fn raw(&self) -> CuStream {
        self.stream
    }

    pub fn runtime(&self) -> &Arc<CudaRuntime> {
        &self.rt
    }
}

impl Drop for OwnedCuStream {
    fn drop(&mut self) {
        if !self.stream.is_null() {
            let _ = self.rt.bind_current_thread();
            let _ = self.rt.destroy_stream(self.stream);
            self.stream = std::ptr::null_mut();
        }
    }
}

pub struct OwnedCuModule {
    rt: Arc<CudaRuntime>,
    module: CuModule,
    name: String,
    cache_hit: bool,
    is_cubin: bool,
    cache_key: String,
}

unsafe impl Send for OwnedCuModule {}
unsafe impl Sync for OwnedCuModule {}

impl OwnedCuModule {
    pub fn compile_and_load(
        rt: impl CudaRuntimeRef,
        name: &str,
        src: &str,
        extra_opts: &[&str],
        cache_dir: Option<&Path>,
    ) -> Result<Arc<Self>, CudaError> {
        let rt = rt.into_runtime_arc();
        rt.bind_current_thread()?;
        let nvrtc = NvrtcApi::load()?;
        let default_cache = if cache_dir.is_none() {
            default_nvrtc_cache_dir()
        } else {
            None
        };
        let eff_cache = cache_dir.or(default_cache.as_deref());

        let mut explicit_arch: Option<&str> = None;
        let mut filtered_opts: Vec<&str> = Vec::with_capacity(extra_opts.len());
        for &opt in extra_opts {
            if let Some(a) = opt.strip_prefix("--gpu-architecture=") {
                explicit_arch = Some(a);
            } else if let Some(a) = opt.strip_prefix("-arch=") {
                explicit_arch = Some(a);
            } else {
                filtered_opts.push(opt);
            }
        }
        let default_arch = rt.info.arch_accelerated();
        let arch = explicit_arch.unwrap_or(&default_arch);

        let prog = nvrtc.compile_to_cubin_cached(
            name,
            src,
            arch,
            &filtered_opts,
            rt.info.driver_version,
            eff_cache,
        )?;
        let (module, loaded_prog) = nvrtc.load_module_with_options_fallback(
            &rt,
            prog,
            name,
            src,
            arch,
            &filtered_opts,
            eff_cache,
        )?;

        Ok(Arc::new(Self {
            rt,
            module,
            name: name.to_string(),
            cache_hit: loaded_prog.cache_hit,
            is_cubin: loaded_prog.is_cubin,
            cache_key: loaded_prog.cache_key,
        }))
    }

    pub fn get_function(self: &Arc<Self>, name: &str) -> Result<OwnedKernelFn, CudaError> {
        self.rt.bind_current_thread()?;
        let cname = CString::new(name).map_err(|_| {
            CudaError::InvalidArg("kernel function name contains interior NUL".into())
        })?;
        let mut func: CuFunction = std::ptr::null_mut();
        unsafe {
            cu_ok((self.rt.api.cu_module_get_function)(
                &mut func,
                self.module,
                cname.as_ptr(),
            ))?;
        }
        Ok(OwnedKernelFn {
            module: Arc::clone(self),
            func,
            name: name.to_string(),
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn cache_hit(&self) -> bool {
        self.cache_hit
    }

    pub fn is_cubin(&self) -> bool {
        self.is_cubin
    }

    pub fn cache_key(&self) -> &str {
        &self.cache_key
    }

    pub fn raw(&self) -> CuModule {
        self.module
    }

    pub fn runtime(&self) -> &Arc<CudaRuntime> {
        &self.rt
    }
}

impl Drop for OwnedCuModule {
    fn drop(&mut self) {
        if !self.module.is_null() {
            let _ = self.rt.bind_current_thread();
            unsafe {
                let _ = (self.rt.api.cu_module_unload)(self.module);
            }
            self.module = std::ptr::null_mut();
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub enum KernelArg {
    Ptr(u64),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Usize(usize),
}

impl KernelArg {
    #[inline]
    fn as_param_ptr(&self) -> *mut c_void {
        match self {
            KernelArg::Ptr(v) => (v as *const u64) as *mut c_void,
            KernelArg::U32(v) => (v as *const u32) as *mut c_void,
            KernelArg::I32(v) => (v as *const i32) as *mut c_void,
            KernelArg::U64(v) => (v as *const u64) as *mut c_void,
            KernelArg::I64(v) => (v as *const i64) as *mut c_void,
            KernelArg::F32(v) => (v as *const f32) as *mut c_void,
            KernelArg::F64(v) => (v as *const f64) as *mut c_void,
            KernelArg::Usize(v) => (v as *const usize) as *mut c_void,
        }
    }
}

#[derive(Clone)]
pub struct OwnedKernelFn {
    module: Arc<OwnedCuModule>,
    func: CuFunction,
    name: String,
}

unsafe impl Send for OwnedKernelFn {}
unsafe impl Sync for OwnedKernelFn {}

impl OwnedKernelFn {
    pub fn launch(
        &self,
        stream: CuStream,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        smem_bytes: u32,
        args: &[KernelArg],
    ) -> Result<(), CudaError> {
        self.launch_pdl(stream, grid, block, smem_bytes, false, args)
    }

    pub fn launch_pdl(
        &self,
        stream: CuStream,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        smem_bytes: u32,
        enable_pdl: bool,
        args: &[KernelArg],
    ) -> Result<(), CudaError> {
        if grid.0 == 0 || grid.1 == 0 || grid.2 == 0 {
            return Ok(());
        }
        if block.0 == 0 || block.1 == 0 || block.2 == 0 {
            return Err(CudaError::InvalidArg(
                "OwnedKernelFn::launch block dimensions must be non-zero".into(),
            ));
        }

        let mut stack_ptrs = [std::ptr::null_mut::<c_void>(); 32];
        let mut heap_ptrs: Vec<*mut c_void>;
        let param_ptrs: &mut [*mut c_void] = if args.len() <= stack_ptrs.len() {
            for (i, arg) in args.iter().enumerate() {
                stack_ptrs[i] = arg.as_param_ptr();
            }
            &mut stack_ptrs[..args.len()]
        } else {
            heap_ptrs = args.iter().map(KernelArg::as_param_ptr).collect();
            heap_ptrs.as_mut_slice()
        };

        let use_pdl = enable_pdl && self.module.rt.caps().pdl;
        let mut attr = CuLaunchAttribute::programmatic_stream_serialization(use_pdl);
        let cfg = CuLaunchConfig {
            grid_dim_x: grid.0,
            grid_dim_y: grid.1,
            grid_dim_z: grid.2,
            block_dim_x: block.0,
            block_dim_y: block.1,
            block_dim_z: block.2,
            shared_mem_bytes: smem_bytes,
            h_stream: stream,
            attrs: if use_pdl {
                &mut attr as *mut CuLaunchAttribute
            } else {
                std::ptr::null_mut()
            },
            num_attrs: if use_pdl { 1 } else { 0 },
        };

        let params_ptr = if param_ptrs.is_empty() {
            std::ptr::null_mut()
        } else {
            param_ptrs.as_mut_ptr()
        };
        unsafe {
            cu_ok((self.module.rt.api.cu_launch_kernel_ex)(
                &cfg,
                self.func,
                params_ptr,
                std::ptr::null_mut(),
            ))
        }
    }

    pub fn set_max_dynamic_smem(&self, bytes: u32) -> Result<(), CudaError> {
        let bytes_i32 = i32::try_from(bytes).map_err(|_| {
            CudaError::InvalidArg("dynamic shared memory bytes overflows i32".into())
        })?;
        unsafe {
            cu_ok((self.module.rt.api.cu_func_set_attribute)(
                self.func,
                CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                bytes_i32,
            ))
        }
    }

    pub fn set_preferred_shared_carveout(&self, percent: i32) -> Result<(), CudaError> {
        unsafe {
            cu_ok((self.module.rt.api.cu_func_set_attribute)(
                self.func, 9, percent,
            ))
        }
    }

    fn get_attr(&self, attr: c_int) -> Result<i32, CudaError> {
        let mut val = 0i32;
        unsafe {
            cu_ok((self.module.rt.api.cu_func_get_attribute)(
                &mut val, attr, self.func,
            ))?;
        }
        Ok(val)
    }

    pub fn local_size_bytes(&self) -> Result<i32, CudaError> {
        self.get_attr(CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)
    }

    pub fn num_regs(&self) -> Result<i32, CudaError> {
        self.get_attr(CU_FUNC_ATTRIBUTE_NUM_REGS)
    }

    pub fn shared_size_bytes(&self) -> Result<i32, CudaError> {
        self.get_attr(CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)
    }

    pub fn max_active_blocks_per_sm(
        &self,
        block_size: i32,
        dynamic_smem: usize,
    ) -> Result<i32, CudaError> {
        self.module
            .rt
            .max_active_blocks_per_sm(self.func, block_size, dynamic_smem)
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn raw(&self) -> CuFunction {
        self.func
    }

    pub fn module(&self) -> &Arc<OwnedCuModule> {
        &self.module
    }
}

pub struct AsyncStagingBuf<T: Copy + 'static> {
    done_ev: OwnedCuEvent,
    buf: PinnedHostMmap,
    len_elems: usize,
    in_use: bool,
    _marker: PhantomData<T>,
}

unsafe impl<T: Copy + Send + 'static> Send for AsyncStagingBuf<T> {}
unsafe impl<T: Copy + Sync + 'static> Sync for AsyncStagingBuf<T> {}

impl<T: Copy + 'static> AsyncStagingBuf<T> {
    pub fn new(rt: impl CudaRuntimeRef, len_elems: usize) -> Result<Self, CudaError> {
        let rt = rt.into_runtime_arc();
        let elem_size = std::mem::size_of::<T>();
        let elem_align = std::mem::align_of::<T>();
        if elem_size == 0 {
            return Err(CudaError::InvalidArg(
                "AsyncStagingBuf does not support zero-sized types".into(),
            ));
        }
        let byte_len = len_elems
            .checked_mul(elem_size)
            .ok_or_else(|| CudaError::InvalidArg("AsyncStagingBuf byte_len overflow".into()))?;
        let alloc_bytes = byte_len.max(4096);
        let buf = PinnedHostMmap::alloc_and_register(&rt, alloc_bytes, 0)?;
        if !(buf.as_ptr() as usize).is_multiple_of(elem_align) {
            return Err(CudaError::InvalidArg(format!(
                "AsyncStagingBuf alignment {} exceeds mmap alignment",
                elem_align
            )));
        }
        let done_ev = OwnedCuEvent::new_blocking(&rt)?;
        Ok(Self {
            done_ev,
            buf,
            len_elems,
            in_use: false,
            _marker: PhantomData,
        })
    }

    pub fn len(&self) -> usize {
        self.len_elems
    }

    pub fn is_empty(&self) -> bool {
        self.len_elems == 0
    }

    pub fn byte_len(&self) -> usize {
        self.len_elems * std::mem::size_of::<T>()
    }

    pub fn is_in_use(&self) -> bool {
        self.in_use
    }

    pub fn sync(&mut self) -> Result<(), CudaError> {
        if self.in_use {
            self.done_ev.synchronize()?;
            self.in_use = false;
        }
        Ok(())
    }

    pub fn write_mut(&mut self) -> Result<&mut [T], CudaError> {
        self.sync()?;
        if self.len_elems == 0 {
            Ok(&mut [])
        } else {
            Ok(unsafe {
                std::slice::from_raw_parts_mut(self.buf.as_mut_ptr() as *mut T, self.len_elems)
            })
        }
    }

    pub fn read_slice(&mut self) -> Result<&[T], CudaError> {
        self.sync()?;
        Ok(self.as_slice_unsync())
    }

    pub fn as_slice_unsync(&self) -> &[T] {
        if self.len_elems == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.buf.as_ptr() as *const T, self.len_elems) }
        }
    }

    pub fn copy_htod_async(
        &mut self,
        dst: u64,
        count: usize,
        stream: CuStream,
    ) -> Result<(), CudaError> {
        self.copy_htod_range_async(dst, 0, count, stream)
    }

    pub fn copy_htod_range_async(
        &mut self,
        dst: u64,
        elem_offset: usize,
        count: usize,
        stream: CuStream,
    ) -> Result<(), CudaError> {
        let end = elem_offset.checked_add(count).ok_or_else(|| {
            CudaError::InvalidArg("AsyncStagingBuf::copy_htod_range_async overflow".into())
        })?;
        if end > self.len_elems {
            return Err(CudaError::OutOfArena);
        }
        if count == 0 {
            return Ok(());
        }
        if self.in_use {
            self.done_ev.stream_wait(stream)?;
        }
        let elem_size = std::mem::size_of::<T>();
        let byte_off = elem_offset * elem_size;
        let bytes = count * elem_size;
        self.buf
            .runtime()
            .copy_htod_pinned_async(dst, &self.buf, byte_off, bytes, stream)?;
        self.done_ev.record(stream)?;
        self.in_use = true;
        Ok(())
    }

    pub fn copy_dtoh_async(
        &mut self,
        src: u64,
        count: usize,
        stream: CuStream,
    ) -> Result<(), CudaError> {
        self.copy_dtoh_range_async(src, 0, count, stream)
    }

    pub fn copy_dtoh_range_async(
        &mut self,
        src: u64,
        elem_offset: usize,
        count: usize,
        stream: CuStream,
    ) -> Result<(), CudaError> {
        let end = elem_offset.checked_add(count).ok_or_else(|| {
            CudaError::InvalidArg("AsyncStagingBuf::copy_dtoh_range_async overflow".into())
        })?;
        if end > self.len_elems {
            return Err(CudaError::OutOfArena);
        }
        if count == 0 {
            return Ok(());
        }
        if self.in_use {
            self.done_ev.stream_wait(stream)?;
        }
        let elem_size = std::mem::size_of::<T>();
        let byte_off = elem_offset * elem_size;
        let bytes = count * elem_size;
        let rt = Arc::clone(self.buf.runtime());
        rt.copy_dtoh_pinned_async(&mut self.buf, byte_off, src, bytes, stream)?;
        self.done_ev.record(stream)?;
        self.in_use = true;
        Ok(())
    }
}

impl<T: Copy + 'static> Drop for AsyncStagingBuf<T> {
    fn drop(&mut self) {
        if self.in_use {
            let _ = self.done_ev.synchronize();
            self.in_use = false;
        }
    }
}
