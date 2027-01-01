use crate::{
    CUDA_SUCCESS, CuDevicePtr, CuEvent, CuFunction, CuStream, CudaError, CudaRuntime,
    CudaRuntimeRef, cu_ok,
};
use caldera_hal::DType;
use std::ffi::{c_int, c_uint, c_void};
use std::sync::Arc;

pub type CuGraph = *mut c_void;
pub type CuGraphExec = *mut c_void;

pub const CU_STREAM_CAPTURE_MODE_GLOBAL: c_int = 0;
pub const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;
pub const CU_STREAM_CAPTURE_MODE_RELAXED: c_int = 2;

pub const CU_LAUNCH_ATTRIBUTE_IGNORE: c_int = 0;
pub const CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION: c_int = 6;

#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub struct CuLaunchAttribute {
    pub id: c_int,
    pub pad: [u8; 4],
    pub value: [u64; 8],
}

impl CuLaunchAttribute {
    pub fn programmatic_stream_serialization(allowed: bool) -> Self {
        let mut value = [0u64; 8];
        if allowed {
            value[0] = 1;
        }
        Self {
            id: CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
            pad: [0; 4],
            value,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CuLaunchConfig {
    pub grid_dim_x: c_uint,
    pub grid_dim_y: c_uint,
    pub grid_dim_z: c_uint,
    pub block_dim_x: c_uint,
    pub block_dim_y: c_uint,
    pub block_dim_z: c_uint,
    pub shared_mem_bytes: c_uint,
    pub h_stream: CuStream,
    pub attrs: *mut CuLaunchAttribute,
    pub num_attrs: c_uint,
}

#[derive(Debug, Clone, Copy)]
pub struct PdlLaunchConfig {
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared_mem_bytes: u32,
    pub enable_pdl: bool,
}

impl PdlLaunchConfig {
    pub fn new(grid: [u32; 3], block: [u32; 3], shared_mem_bytes: u32, enable_pdl: bool) -> Self {
        Self {
            grid,
            block,
            shared_mem_bytes,
            enable_pdl,
        }
    }

    #[allow(clippy::missing_safety_doc)]
    pub unsafe fn launch(
        &self,
        rt: &CudaRuntime,
        func: CuFunction,
        stream: CuStream,
        params: &mut [*mut c_void],
    ) -> Result<(), CudaError> {
        let use_pdl = self.enable_pdl && rt.info.caps().pdl;
        let mut attr = CuLaunchAttribute::programmatic_stream_serialization(use_pdl);
        let cfg = CuLaunchConfig {
            grid_dim_x: self.grid[0],
            grid_dim_y: self.grid[1],
            grid_dim_z: self.grid[2],
            block_dim_x: self.block[0],
            block_dim_y: self.block[1],
            block_dim_z: self.block[2],
            shared_mem_bytes: self.shared_mem_bytes,
            h_stream: stream,
            attrs: if use_pdl {
                &mut attr as *mut CuLaunchAttribute
            } else {
                std::ptr::null_mut()
            },
            num_attrs: if use_pdl { 1 } else { 0 },
        };
        unsafe {
            cu_ok((rt.api.cu_launch_kernel_ex)(
                &cfg,
                func,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            ))
        }
    }
}

pub struct SideStreamForkJoin {
    rt: Arc<CudaRuntime>,
    side_stream: CuStream,
    owns_stream: bool,
    fork_ev: CuEvent,
    join_ev: CuEvent,
}

unsafe impl Send for SideStreamForkJoin {}
unsafe impl Sync for SideStreamForkJoin {}

impl SideStreamForkJoin {
    pub fn for_runtime_side_stream(rt: impl CudaRuntimeRef) -> Result<Self, CudaError> {
        let rt = rt.into_runtime_arc();
        let side = rt.side_stream;
        Self::with_stream(rt, side, false)
    }

    pub fn new_dedicated(rt: impl CudaRuntimeRef) -> Result<Self, CudaError> {
        let rt = rt.into_runtime_arc();
        rt.bind_current_thread()?;
        let stream = rt.create_stream()?;
        match Self::with_stream(Arc::clone(&rt), stream, true) {
            Ok(s) => Ok(s),
            Err(e) => {
                let _ = rt.destroy_stream(stream);
                Err(e)
            }
        }
    }

    fn with_stream(
        rt: Arc<CudaRuntime>,
        side_stream: CuStream,
        owns_stream: bool,
    ) -> Result<Self, CudaError> {
        rt.bind_current_thread()?;
        let fork_ev = rt.create_event_disable_timing()?;
        let join_ev = match rt.create_event_disable_timing() {
            Ok(ev) => ev,
            Err(e) => {
                let _ = rt.destroy_event(fork_ev);
                return Err(e);
            }
        };
        Ok(Self {
            rt,
            side_stream,
            owns_stream,
            fork_ev,
            join_ev,
        })
    }

    pub fn runtime(&self) -> &Arc<CudaRuntime> {
        &self.rt
    }

    pub fn side_stream(&self) -> CuStream {
        self.side_stream
    }

    pub fn fork_event(&self) -> CuEvent {
        self.fork_ev
    }

    pub fn join_event(&self) -> CuEvent {
        self.join_ev
    }

    pub fn fork(&self, main_stream: CuStream) -> Result<CuStream, CudaError> {
        self.rt
            .fork_stream(main_stream, self.side_stream, self.fork_ev)?;
        Ok(self.side_stream)
    }

    pub fn join(&self, main_stream: CuStream) -> Result<(), CudaError> {
        self.rt
            .join_stream(main_stream, self.side_stream, self.join_ev)
    }

    pub fn fork_join<F>(&self, main_stream: CuStream, body: F) -> Result<(), CudaError>
    where
        F: FnOnce(CuStream, CuStream) -> Result<(), CudaError>,
    {
        let side = self.fork(main_stream)?;
        let res = body(main_stream, side);
        let join_res = self.join(main_stream);
        res?;
        join_res
    }
}

impl Drop for SideStreamForkJoin {
    fn drop(&mut self) {
        let _ = self.rt.bind_current_thread();
        let _ = self.rt.destroy_event(self.join_ev);
        let _ = self.rt.destroy_event(self.fork_ev);
        if self.owns_stream {
            let _ = self.rt.destroy_stream(self.side_stream);
        }
    }
}

struct StreamCaptureGuard<'a> {
    rt: &'a CudaRuntime,
    stream: CuStream,
    active: bool,
}

impl Drop for StreamCaptureGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            let _ = self.rt.bind_current_thread();
            unsafe {
                let mut partial: CuGraph = std::ptr::null_mut();
                let rc = (self.rt.api.cu_stream_end_capture)(self.stream, &mut partial);
                if rc == CUDA_SUCCESS && !partial.is_null() {
                    let _ = (self.rt.api.cu_graph_destroy)(partial);
                }
            }
        }
    }
}

pub struct CapturedGraph {
    rt: Arc<CudaRuntime>,
    graph: CuGraph,
    exec: CuGraphExec,
}

unsafe impl Send for CapturedGraph {}
unsafe impl Sync for CapturedGraph {}

impl CapturedGraph {
    pub fn capture<F>(
        rt: impl CudaRuntimeRef,
        stream: CuStream,
        mode: c_int,
        record_fn: F,
    ) -> Result<Self, CudaError>
    where
        F: FnOnce(CuStream) -> Result<(), CudaError>,
    {
        let rt = rt.into_runtime_arc();
        rt.bind_current_thread()?;
        unsafe {
            cu_ok((rt.api.cu_stream_begin_capture)(stream, mode))?;
            let mut cap_guard = StreamCaptureGuard {
                rt: &rt,
                stream,
                active: true,
            };
            let rec_res = record_fn(stream);
            cap_guard.active = false;
            drop(cap_guard);
            let mut graph: CuGraph = std::ptr::null_mut();
            let end_rc = (rt.api.cu_stream_end_capture)(stream, &mut graph);
            if let Err(err) = rec_res {
                if end_rc == CUDA_SUCCESS && !graph.is_null() {
                    let _ = (rt.api.cu_graph_destroy)(graph);
                }
                return Err(err);
            }
            cu_ok(end_rc)?;
            let mut exec: CuGraphExec = std::ptr::null_mut();
            let inst_rc = (rt.api.cu_graph_instantiate)(&mut exec, graph, 0);
            if inst_rc != CUDA_SUCCESS {
                let _ = (rt.api.cu_graph_destroy)(graph);
                return Err(CudaError::Driver(inst_rc));
            }
            Ok(Self { rt, graph, exec })
        }
    }

    pub fn capture_with_side_stream<F>(
        rt: impl CudaRuntimeRef,
        main_stream: CuStream,
        mode: c_int,
        record_fn: F,
    ) -> Result<Self, CudaError>
    where
        F: FnOnce(CuStream, &SideStreamForkJoin) -> Result<(), CudaError>,
    {
        let rt = rt.into_runtime_arc();
        let fj = SideStreamForkJoin::for_runtime_side_stream(Arc::clone(&rt))?;
        Self::capture(rt, main_stream, mode, |s| record_fn(s, &fj))
    }

    pub fn launch(&self, stream: CuStream) -> Result<(), CudaError> {
        unsafe { cu_ok((self.rt.api.cu_graph_launch)(self.exec, stream)) }
    }

    pub fn graph_handle(&self) -> CuGraph {
        self.graph
    }

    pub fn exec_handle(&self) -> CuGraphExec {
        self.exec
    }

    pub fn runtime(&self) -> &Arc<CudaRuntime> {
        &self.rt
    }
}

impl Drop for CapturedGraph {
    fn drop(&mut self) {
        let _ = self.rt.bind_current_thread();
        unsafe {
            let _ = (self.rt.api.cu_graph_exec_destroy)(self.exec);
            let _ = (self.rt.api.cu_graph_destroy)(self.graph);
        }
    }
}

pub struct SegmentedCudaGraph {
    segments: Vec<CapturedGraph>,
}

impl Default for SegmentedCudaGraph {
    fn default() -> Self {
        Self::new()
    }
}

impl SegmentedCudaGraph {
    pub fn new() -> Self {
        Self {
            segments: Vec::new(),
        }
    }

    pub fn push_segment(&mut self, segment: CapturedGraph) {
        self.segments.push(segment);
    }

    pub fn capture_segment<F>(
        &mut self,
        rt: impl CudaRuntimeRef,
        stream: CuStream,
        record_fn: F,
    ) -> Result<usize, CudaError>
    where
        F: FnOnce(CuStream) -> Result<(), CudaError>,
    {
        let seg =
            CapturedGraph::capture(rt, stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL, record_fn)?;
        let idx = self.segments.len();
        self.segments.push(seg);
        Ok(idx)
    }

    pub fn capture_segment_with_side_stream<F>(
        &mut self,
        rt: impl CudaRuntimeRef,
        stream: CuStream,
        record_fn: F,
    ) -> Result<usize, CudaError>
    where
        F: FnOnce(CuStream, &SideStreamForkJoin) -> Result<(), CudaError>,
    {
        let seg = CapturedGraph::capture_with_side_stream(
            rt,
            stream,
            CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            record_fn,
        )?;
        let idx = self.segments.len();
        self.segments.push(seg);
        Ok(idx)
    }

    pub fn launch_segment(&self, idx: usize, stream: CuStream) -> Result<(), CudaError> {
        let seg = self
            .segments
            .get(idx)
            .ok_or_else(|| CudaError::InvalidArg(format!("graph segment {idx} out of bounds")))?;
        seg.launch(stream)
    }

    pub fn launch_all(&self, stream: CuStream) -> Result<(), CudaError> {
        for seg in &self.segments {
            seg.launch(stream)?;
        }
        Ok(())
    }

    pub fn launch_all_with_between<F>(
        &self,
        stream: CuStream,
        mut between: F,
    ) -> Result<(), CudaError>
    where
        F: FnMut(usize, CuStream) -> Result<(), CudaError>,
    {
        for (idx, seg) in self.segments.iter().enumerate() {
            seg.launch(stream)?;
            between(idx, stream)?;
        }
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.segments.len()
    }

    pub fn is_empty(&self) -> bool {
        self.segments.is_empty()
    }
}

#[derive(Debug, Clone)]
pub struct TapRecord {
    pub layer: usize,
    pub label: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub bytes: Vec<u8>,
}

impl TapRecord {
    pub fn as_f32_vec(&self) -> Result<Vec<f32>, CudaError> {
        match self.dtype {
            DType::F32 => {
                if !self.bytes.len().is_multiple_of(4) {
                    return Err(CudaError::InvalidArg("f32 tap misaligned".to_string()));
                }
                Ok(self
                    .bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| f32::from_le_bytes(c))
                    .collect())
            }
            DType::Bf16 => {
                if !self.bytes.len().is_multiple_of(2) {
                    return Err(CudaError::InvalidArg("bf16 tap misaligned".to_string()));
                }
                Ok(self
                    .bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&c| {
                        let bits = u16::from_le_bytes(c);
                        f32::from_bits((bits as u32) << 16)
                    })
                    .collect())
            }
            other => Err(CudaError::Unsupported(format!(
                "as_f32_vec unsupported for {other:?}"
            ))),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct TapRequest<'a> {
    pub layer: usize,
    pub label: &'a str,
    pub dtype: DType,
    pub shape: &'a [usize],
    pub ptr: CuDevicePtr,
    pub byte_len: usize,
}

#[derive(Debug, Default)]
pub struct EagerDebugTap {
    enabled: bool,
    layer_filter: Option<Vec<usize>>,
    records: Vec<TapRecord>,
}

impl EagerDebugTap {
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            layer_filter: None,
            records: Vec::new(),
        }
    }

    pub fn enabled(layer_filter: Option<Vec<usize>>) -> Self {
        Self {
            enabled: true,
            layer_filter,
            records: Vec::new(),
        }
    }

    #[inline(always)]
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    pub fn records(&self) -> &[TapRecord] {
        &self.records
    }

    pub fn clear(&mut self) {
        self.records.clear();
    }

    #[inline(always)]
    pub fn tap_if_enabled(
        &mut self,
        rt: &CudaRuntime,
        stream: CuStream,
        req: TapRequest<'_>,
    ) -> Result<(), CudaError> {
        if !self.enabled {
            return Ok(());
        }
        self.tap_slow(rt, stream, req)
    }

    #[cold]
    fn tap_slow(
        &mut self,
        rt: &CudaRuntime,
        stream: CuStream,
        req: TapRequest<'_>,
    ) -> Result<(), CudaError> {
        if let Some(ref layers) = self.layer_filter
            && !layers.contains(&req.layer)
        {
            return Ok(());
        }
        rt.blocking_sync_stream(stream)?;
        let mut bytes = vec![0u8; req.byte_len];
        if req.byte_len > 0 {
            unsafe {
                cu_ok((rt.api.cu_memcpy_dtoh)(
                    bytes.as_mut_ptr() as *mut c_void,
                    req.ptr,
                    req.byte_len,
                ))?;
            }
        }
        self.records.push(TapRecord {
            layer: req.layer,
            label: req.label.to_string(),
            dtype: req.dtype,
            shape: req.shape.to_vec(),
            bytes,
        });
        Ok(())
    }
}
