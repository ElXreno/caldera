pub mod direct_pool;
pub mod flatcake;
pub mod mmap;
pub mod parking;
pub mod shared_uring;
pub mod uring;
pub mod zfs_guard;

use std::path::PathBuf;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum IoError {
    #[error("os error: {0}")]
    Os(#[from] std::io::Error),
    #[error("short or failed cqe result: {0}")]
    Cqe(i32),
    #[error("invalid argument: {0}")]
    InvalidArg(String),
    #[error("destination buffer too small: required {required}, available {available}")]
    BufferTooSmall { required: usize, available: usize },
    #[error("unexpected eof during io_uring read")]
    UnexpectedEof,
    #[error("refused ZFS O_DIRECT / mmap conflict on {}", .0.display())]
    ZfsMmapConflict(PathBuf),
    #[error("invalid flatcake container: {0}")]
    InvalidFlatCake(String),
    #[error("invalid prefix parking bundle: {0}")]
    InvalidParkingBundle(String),
    #[error("external staging hook failed: {0}")]
    ExternalHook(String),
    #[error("duplicate flatcake key")]
    DuplicateKey,
    #[error("flatcake key not found")]
    KeyNotFound,
    #[error("checksum mismatch: expected {expected:#018x}, actual {actual:#018x}")]
    ChecksumMismatch { expected: u64, actual: u64 },
    #[error("fixed buffer index {0} is not registered")]
    BufferNotRegistered(u16),
    #[error("alignment error: {0}")]
    AlignmentError(String),
    #[error("hal error: {0}")]
    Hal(#[from] caldera_hal::HalError),
}

pub use direct_pool::{
    DEFAULT_DIRECT_POOL_WORKERS, DirectRawSpan, DirectReadHandle, DirectReadPool,
    MAX_DIRECT_POOL_WORKERS, SpanPostCallback,
};
pub use flatcake::{
    FLATCAKE_DEFAULT_EXTENT_ALIGN, FLATCAKE_MAGIC, FLATCAKE_MIN_EXTENT_ALIGN, FLATCAKE_VERSION,
    FlatCakeEntry, FlatCakeManifest, FlatCakeReader, FlatCakeWriter,
};
pub use mmap::{HOST_MMAP_ALIGN_BYTES, HostMmapBuffer, MmapBlob};
pub use parking::{
    DEFAULT_PARKING_DIR, MISTRAL5_GDP_CHECKPOINT_BYTES, MISTRAL5_GDP_LAYER_CONV_BYTES,
    MISTRAL5_GDP_LAYER_STATE_BYTES, MISTRAL5_GDP_LAYERS, MISTRAL5_SDSA_KV_EXTENT_BYTES,
    MISTRAL5_SDSA_LAYERS, MISTRAL5_SDSA_PAGE_BYTES, ParkedBlockRecord, PrefixParkPolicy,
    PrefixParkReader, PrefixParkWriter, park_bundle_path, park_gdp_extent_key, park_kv_extent_key,
    park_manifest_extent_key,
};
pub use shared_uring::{DEFAULT_SHARED_URING_STAGING_BYTES, SharedUringDiskFallback};
pub use uring::{
    BASALT_EXPERT_BLOB_BYTES, BASALT_EXPERT_BLOCKS_4K, BASALT_EXPERT_LAYER_BYTES,
    BASALT_EXPERTS_PER_LAYER, DEFAULT_QUEUE_DEPTH, DIRECT_IO_ALIGN, DIRECT_STREAM_SQE_BYTES,
    DUAL_STAGING_RING_BYTES, DirectChunkRead, DirectUringReader, MAX_BATCH_QD, MIN_BATCH_QD,
    ReadSpan, basalt_expert_disk_offset,
};
pub use zfs_guard::{
    DirectFile, FileIdentity, check_zfs_mmap_allowed, enforce_no_zfs_mmap_with_direct,
    is_file_mapped_in_proc_maps, is_file_mapped_in_self,
};
