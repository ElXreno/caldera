pub mod adapters;
pub mod arena_host;
pub mod dflash2;
pub mod graph;
pub mod io;
pub mod kv;
pub mod moe;
pub mod prefix_park;
pub mod profile;
pub mod readback;
pub mod spec;
pub mod vision;

use caldera_cuda::{CuDevicePtr, CuResult, CudaError};
use caldera_hal::DType;

pub const COARSE_VRAM_SLAB_BYTES: usize = 256 << 20;
pub const SUPERBLOCK_BYTES: usize = 16 << 20;
pub const KV_HEADROOM_SUPERBLOCKS: usize = 8;
pub const TENSOR_ALIGN: usize = 256;

#[derive(Debug, Clone, Copy)]
pub struct MatrixWeightPtr {
    pub ptr: CuDevicePtr,
    pub dtype: DType,
    pub cols: usize,
    pub rows: usize,
    pub paired: bool,
}

pub fn check_cu(r: CuResult) -> Result<(), CudaError> {
    if r == 0 {
        Ok(())
    } else {
        Err(CudaError::Driver(r))
    }
}

pub fn align_up(v: usize, align: usize) -> usize {
    let rem = v % align;
    if rem == 0 { v } else { v + (align - rem) }
}
