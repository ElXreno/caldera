use crate::ModelError;
use crate::common::SUPERBLOCK_BYTES;
use caldera_cuda::{CudaError, CudaRuntime, TwoSidedSuperblockArena};
use caldera_io::{
    DirectUringReader, PrefixParkPolicy, PrefixParkReader, PrefixParkWriter, park_bundle_path,
};
use caldera_kv::{
    BlockHash, GdpCheckpointHandle, GdpCheckpointPool, KvError, KvPageHandle, PagedKvAllocator,
    PrefixDag,
};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy)]
pub struct PrefixBundleDims {
    pub page_bytes: usize,
    pub ckpt_bytes: usize,
}

pub struct RestoredPrefixBlock {
    pub kv_handles: Vec<KvPageHandle>,
    pub ckpt_handle: Option<GdpCheckpointHandle>,
}

pub fn alloc_kv_page_with_reclaim<F>(
    arena: &mut TwoSidedSuperblockArena,
    kv_allocator: &mut PagedKvAllocator,
    mut reclaim_sbs: F,
) -> Result<KvPageHandle, ModelError>
where
    F: FnMut(&mut TwoSidedSuperblockArena, usize) -> Result<usize, ModelError>,
{
    match kv_allocator.alloc_page(arena) {
        Ok(h) => Ok(h),
        Err(KvError::Cuda(CudaError::OutOfArena)) => {
            if reclaim_sbs(arena, 16)? == 0 {
                return Err(ModelError::Kv(KvError::Cuda(CudaError::OutOfArena)));
            }
            Ok(kv_allocator.alloc_page(arena)?)
        }
        Err(e) => Err(ModelError::Kv(e)),
    }
}

pub fn alloc_kv_pages_with_reclaim<F>(
    arena: &mut TwoSidedSuperblockArena,
    kv_allocator: &mut PagedKvAllocator,
    count: usize,
    mut reclaim_sbs: F,
) -> Result<Vec<KvPageHandle>, ModelError>
where
    F: FnMut(&mut TwoSidedSuperblockArena, usize) -> Result<usize, ModelError>,
{
    match kv_allocator.alloc_pages(arena, count) {
        Ok(hs) => Ok(hs),
        Err(KvError::Cuda(CudaError::OutOfArena)) => {
            let pages_per_sb = kv_allocator.pages_per_superblock().max(1);
            let need_sbs = count.div_ceil(pages_per_sb).max(16);
            if reclaim_sbs(arena, need_sbs)? == 0 {
                return Err(ModelError::Kv(KvError::Cuda(CudaError::OutOfArena)));
            }
            Ok(kv_allocator.alloc_pages(arena, count)?)
        }
        Err(e) => Err(ModelError::Kv(e)),
    }
}

pub fn alloc_gdp_slot_with_reclaim<F>(
    arena: &mut TwoSidedSuperblockArena,
    gdp_pool: &mut GdpCheckpointPool,
    ckpt_bytes: usize,
    hash: BlockHash,
    token_pos: usize,
    mut reclaim_sbs: F,
) -> Result<GdpCheckpointHandle, ModelError>
where
    F: FnMut(&mut TwoSidedSuperblockArena, usize) -> Result<usize, ModelError>,
{
    match gdp_pool.alloc_slot_or_grow(arena, hash, token_pos) {
        Ok(h) => Ok(h),
        Err(KvError::Cuda(CudaError::OutOfArena)) => {
            let need_sbs = ckpt_bytes.div_ceil(SUPERBLOCK_BYTES).max(2);
            if reclaim_sbs(arena, need_sbs)? == 0 {
                return Err(ModelError::Kv(KvError::Cuda(CudaError::OutOfArena)));
            }
            Ok(gdp_pool.alloc_slot_or_grow(arena, hash, token_pos)?)
        }
        Err(e) => Err(ModelError::Kv(e)),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn park_prefix_block_common(
    rt: &CudaRuntime,
    kv_allocator: &PagedKvAllocator,
    gdp_pool: &GdpCheckpointPool,
    dims: PrefixBundleDims,
    hash: BlockHash,
    parent_hash: BlockHash,
    token_count: usize,
    kv_pages: &[KvPageHandle],
    gdp_ckpt: Option<GdpCheckpointHandle>,
    park_dir: &Path,
    require_xfs: bool,
) -> Result<PathBuf, ModelError> {
    rt.bind_current_thread()?;
    rt.blocking_sync_compute()?;
    fs::create_dir_all(park_dir)?;
    let bundle_path = park_bundle_path(park_dir, &hash.0);
    if bundle_path.exists() {
        let _ = fs::remove_file(&bundle_path);
    }
    let mut ring = DirectUringReader::new(32, 8 << 20)
        .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
    let mut policy = PrefixParkPolicy::mistral5(require_xfs);
    policy.expected_kv_extent_bytes = Some(kv_pages.len() * dims.page_bytes);
    policy.expected_gdp_checkpoint_bytes = dims.ckpt_bytes.max(1);
    let mut writer = PrefixParkWriter::create(&bundle_path, policy)
        .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;

    let mut kv_buf = vec![0u8; kv_pages.len() * dims.page_bytes];
    for (idx, &h) in kv_pages.iter().enumerate() {
        let ptr = kv_allocator.page_ptr(h)?;
        let slice = &mut kv_buf[idx * dims.page_bytes..(idx + 1) * dims.page_bytes];
        rt.copy_dtoh_sync(slice, ptr)?;
    }

    let gdp_buf = if let Some(h) = gdp_ckpt {
        let ptr = gdp_pool.slot_ptr(h)?;
        let mut buf = vec![0u8; dims.ckpt_bytes];
        rt.copy_dtoh_sync(&mut buf, ptr)?;
        Some(buf)
    } else {
        None
    };

    writer
        .park_block(
            &mut ring,
            hash.0,
            parent_hash.0,
            token_count as u32,
            Some(&kv_buf),
            gdp_buf.as_deref(),
        )
        .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
    writer
        .finish(&mut ring)
        .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
    Ok(bundle_path)
}

#[allow(clippy::too_many_arguments)]
pub fn restore_prefix_block_common<F>(
    rt: &CudaRuntime,
    arena: &mut TwoSidedSuperblockArena,
    kv_allocator: &mut PagedKvAllocator,
    gdp_pool: &mut GdpCheckpointPool,
    prefix_dag: &mut PrefixDag,
    dims: PrefixBundleDims,
    bundle_path: &Path,
    hash: BlockHash,
    mut reclaim_sbs: F,
) -> Result<RestoredPrefixBlock, ModelError>
where
    F: FnMut(&mut TwoSidedSuperblockArena, usize) -> Result<usize, ModelError>,
{
    rt.bind_current_thread()?;
    let mut ring = DirectUringReader::new(32, 8 << 20)
        .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
    let reader = PrefixParkReader::open(bundle_path, &mut ring)
        .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
    let rec = reader
        .find_record(&hash.0)
        .copied()
        .ok_or(ModelError::Kv(KvError::MissingPrefixNode))?;

    let mut kv_handles = Vec::new();
    if rec.kv_bytes > 0 {
        let kv_bytes = reader
            .restore_kv(&mut ring, &hash.0)
            .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
        let n_pages = kv_bytes.len() / dims.page_bytes;
        kv_handles = alloc_kv_pages_with_reclaim(arena, kv_allocator, n_pages, &mut reclaim_sbs)?;
        for (idx, &h) in kv_handles.iter().enumerate() {
            let ptr = kv_allocator.page_ptr(h)?;
            let slice = &kv_bytes[idx * dims.page_bytes..(idx + 1) * dims.page_bytes];
            rt.copy_htod_async(ptr, slice, rt.compute_stream)?;
        }
    }

    let ckpt_handle = if rec.gdp_bytes > 0 {
        let gdp_bytes = reader
            .restore_gdp_checkpoint(&mut ring, &hash.0)
            .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
        if prefix_dag.get(hash).is_none() {
            prefix_dag.insert_sdsa(
                hash,
                BlockHash(rec.parent_hash),
                rec.token_count as usize,
                kv_handles.clone(),
                None,
            );
        }
        let h = alloc_gdp_slot_with_reclaim(
            arena,
            gdp_pool,
            dims.ckpt_bytes,
            hash,
            rec.token_count as usize,
            &mut reclaim_sbs,
        )?;
        let ptr = gdp_pool.slot_ptr(h)?;
        rt.copy_htod_async(ptr, &gdp_bytes, rt.compute_stream)?;
        if let Some(node) = prefix_dag.get_mut(hash) {
            node.gdp_checkpoint = Some(h);
        }
        Some(h)
    } else {
        None
    };

    rt.blocking_sync_compute()?;
    Ok(RestoredPrefixBlock {
        kv_handles,
        ckpt_handle,
    })
}
