#![forbid(unsafe_code)]

use caldera_cpu::{
    BELL_STATUS_PENDING, BellExpertTask, BellSourceLayout, SharedMoeBell, mxfp4_moe_expert_f32,
};
use caldera_cuda::{
    AsyncStagingBuf, CudaError, CudaRuntime, GpuBuffer, HostVmmExpertStore, KernelArg,
    KernelPackId, MappedBellBuffer, OwnedCuEvent, OwnedCuModule, OwnedCuStream, PinnedHostMmap,
    SharedDeviceRuntime, VRAM_BROKER_SLAB_BYTES, VramBroker, VramBrokerConfig, WarmGpuSlice,
    WarmRamBundle,
};
use caldera_hal::{EvictionTier, HardwareCaps, HostMemoryBroker, HostMemoryBrokerConfig};
use caldera_io::{DirectFile, DirectUringReader};
use std::fs;
use std::sync::Arc;
use std::time::{Duration, Instant};

const VIRTUAL_HEADERS_TEST_KERNEL_SRC: &str = r#"
#include <caldera/ptx_common.cuh>
#include <caldera/pdl.cuh>
#include <caldera/fp_cvt.cuh>
#include <caldera/reduce.cuh>
#include <caldera/tma_mbar.cuh>
#include <caldera/rope_math.cuh>

extern "C" __global__ void virtual_header_rope_reduce_kernel(
    const float* __restrict__ x,
    float* __restrict__ y,
    float* __restrict__ block_sum,
    i32 pos,
    u32 rotary_dim,
    float theta,
    u32 enable_pdl
) {
    __shared__ float s_warp[8];
    pdl_wait(enable_pdl);
    u32 tid = threadIdx.x;
    u16 bf = f32_to_bf16(x[tid]);
    float x_rt = bf16_to_f32(bf);
    u8 e4 = f32_to_fp8_e4m3(1.0f);
    float scale_one = fp8_e4m3_to_f32(e4);

    float s_val = 0.0f;
    float c_val = 1.0f;
    u32 pair = tid >> 1;
    rope_sincos(pos, pair, rotary_dim, theta, s_val, c_val);
    float a = x[pair * 2u];
    float b = x[pair * 2u + 1u];
    float r0 = 0.0f;
    float r1 = 0.0f;
    rope_rotate_pair(a, b, s_val, c_val, r0, r1);
    float out_v = ((tid & 1u) == 0u ? r0 : r1) * scale_one;
    y[tid] = out_v;

    float total = block_reduce_sum_256(x_rt, s_warp);
    if (tid == 0u) {
        block_sum[0] = total;
    }
    pdl_launch_dependents(enable_pdl);
}
"#;

#[test]
fn virtual_headers_owned_module_kernel_launch_and_zero_local_mem() {
    let Ok(rt) = CudaRuntime::new(0) else {
        return;
    };
    let cache_dir =
        std::env::temp_dir().join(format!("caldera_stage_b_vhdr_cache_{}", std::process::id()));
    let _ = fs::remove_dir_all(&cache_dir);

    let arch_opt = format!("--gpu-architecture={}", rt.info.arch_family());
    let module1 = OwnedCuModule::compile_and_load(
        &rt,
        "vhdr_test",
        VIRTUAL_HEADERS_TEST_KERNEL_SRC,
        &[&arch_opt],
        Some(&cache_dir),
    )
    .unwrap();
    assert!(!module1.cache_hit());

    let module2 = OwnedCuModule::compile_and_load(
        &rt,
        "vhdr_test",
        VIRTUAL_HEADERS_TEST_KERNEL_SRC,
        &[&arch_opt],
        Some(&cache_dir),
    )
    .unwrap();
    assert!(module2.cache_hit());

    let kernel = module2
        .get_function("virtual_header_rope_reduce_kernel")
        .unwrap();
    drop(module1);
    drop(module2);

    assert_eq!(kernel.local_size_bytes().unwrap(), 0);
    assert!(kernel.num_regs().unwrap() > 0);
    assert!(kernel.shared_size_bytes().unwrap() >= 32);
    assert_eq!(kernel.name(), "virtual_header_rope_reduce_kernel");

    let n = 256usize;
    let host_x: Vec<f32> = (0..n).map(|i| ((i as f32) - 64.0) * 0.0625).collect();
    let stream = OwnedCuStream::new_non_blocking(&rt).unwrap();
    let d_x = GpuBuffer::alloc(&rt, n * 4).unwrap();
    let d_y = GpuBuffer::alloc_zeroed(&rt, n * 4, stream.raw()).unwrap();
    let d_sum = GpuBuffer::alloc_zeroed(&rt, 4, stream.raw()).unwrap();

    d_x.copy_from_slice_async(0, &host_x, stream.raw()).unwrap();
    kernel
        .launch(
            stream.raw(),
            (1, 1, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(d_x.dev_ptr()),
                KernelArg::Ptr(d_y.dev_ptr()),
                KernelArg::Ptr(d_sum.dev_ptr()),
                KernelArg::I32(3),
                KernelArg::U32(256),
                KernelArg::F32(10000.0),
                KernelArg::U32(0),
            ],
        )
        .unwrap();
    stream.synchronize().unwrap();

    let mut got_y = vec![0.0f32; n];
    let mut got_sum = [0.0f32; 1];
    d_y.copy_to_slice_async(0, &mut got_y, stream.raw())
        .unwrap();
    d_sum
        .copy_to_slice_async(0, &mut got_sum, stream.raw())
        .unwrap();
    stream.synchronize().unwrap();

    let expected_sum: f32 = host_x.iter().sum();
    assert!((got_sum[0] - expected_sum).abs() < 1e-2);
    for pair in 0..(n / 2) {
        let inv_freq = 10000.0f32.powf(-((2 * pair) as f32) / 256.0);
        let angle = 3.0f32 * inv_freq;
        let (s, c) = angle.sin_cos();
        let a = host_x[2 * pair];
        let b = host_x[2 * pair + 1];
        let exp0 = a * c - b * s;
        let exp1 = a * s + b * c;
        assert!((got_y[2 * pair] - exp0).abs() < 1e-3);
        assert!((got_y[2 * pair + 1] - exp1).abs() < 1e-3);
    }

    let _ = fs::remove_dir_all(&cache_dir);
}

#[test]
fn async_staging_buf_sync_before_write_and_pinned_io_helpers() {
    let Ok(rt) = CudaRuntime::new(0) else {
        return;
    };
    let stream = OwnedCuStream::new_non_blocking(&rt).unwrap();
    let elems = 4096usize;
    let mut staging = AsyncStagingBuf::<u32>::new(&rt, elems).unwrap();
    assert_eq!(staging.len(), elems);
    assert_eq!(staging.byte_len(), elems * 4);
    assert!(!staging.is_in_use());

    let d_buf1 = GpuBuffer::alloc(&rt, elems * 4).unwrap();
    let d_buf2 = GpuBuffer::alloc(&rt, elems * 4).unwrap();

    {
        let w = staging.write_mut().unwrap();
        for (i, slot) in w.iter_mut().enumerate() {
            *slot = 0x1000_0000u32 + i as u32;
        }
    }
    staging
        .copy_htod_async(d_buf1.dev_ptr(), elems, stream.raw())
        .unwrap();
    assert!(staging.is_in_use());

    {
        let w2 = staging.write_mut().unwrap();
        for (i, slot) in w2.iter_mut().enumerate() {
            *slot = 0x2000_0000u32 + i as u32;
        }
    }
    assert!(!staging.is_in_use());
    staging
        .copy_htod_range_async(d_buf2.dev_ptr(), 512, 1024, stream.raw())
        .unwrap();

    let mut readback1 = vec![0u32; elems];
    d_buf1
        .copy_to_slice_async(0, &mut readback1, stream.raw())
        .unwrap();
    stream.synchronize().unwrap();
    for (i, &v) in readback1.iter().enumerate() {
        assert_eq!(v, 0x1000_0000u32 + i as u32);
    }

    let mut out_staging = AsyncStagingBuf::<u32>::new(&rt, 1024).unwrap();
    out_staging
        .copy_dtoh_async(d_buf2.dev_ptr(), 1024, stream.raw())
        .unwrap();
    assert!(out_staging.is_in_use());
    let out_slice = out_staging.read_slice().unwrap();
    for (i, &v) in out_slice.iter().enumerate() {
        assert_eq!(v, 0x2000_0000u32 + 512 + i as u32);
    }
    assert!(!out_staging.is_in_use());

    let file_path =
        std::env::temp_dir().join(format!("caldera_pinned_io_test_{}.bin", std::process::id()));
    let raw_data: Vec<u8> = (0..16384u32)
        .map(|i| ((i.wrapping_mul(43) ^ (i >> 3)) & 0xff) as u8)
        .collect();
    fs::write(&file_path, &raw_data).unwrap();
    let df = DirectFile::open_readonly(&file_path).unwrap();
    let mut ring = DirectUringReader::new(16, 64 * 1024).unwrap();

    let mut pinned = PinnedHostMmap::alloc_and_register(&rt, 16384, 0).unwrap();
    pinned.read_from_direct_file(&df, 0, 0, 8192).unwrap();
    assert_eq!(&pinned.as_bytes()[..8192], &raw_data[..8192]);
    let got_u = pinned
        .read_from_uring(&mut ring, &df, 8192, 8192, 8192)
        .unwrap();
    assert_eq!(got_u, 8192);
    assert_eq!(&pinned.as_bytes()[..16384], &raw_data[..16384]);

    let d_from_pinned = GpuBuffer::alloc(&rt, 16384).unwrap();
    rt.copy_htod_pinned_async(d_from_pinned.dev_ptr(), &pinned, 0, 16384, stream.raw())
        .unwrap();
    let mut pinned_back = PinnedHostMmap::alloc_and_register(&rt, 16384, 0).unwrap();
    rt.copy_dtoh_pinned_async(
        &mut pinned_back,
        0,
        d_from_pinned.dev_ptr(),
        16384,
        stream.raw(),
    )
    .unwrap();
    let ev = OwnedCuEvent::new_blocking(&rt).unwrap();
    ev.record(stream.raw()).unwrap();
    ev.synchronize().unwrap();
    assert!(ev.query_ready().unwrap());
    assert_eq!(&pinned_back.as_bytes()[..16384], &raw_data[..16384]);

    drop(df);
    let _ = fs::remove_file(&file_path);

    let mut bell_buf = MappedBellBuffer::allocate(&rt, 4096).unwrap();
    bell_buf.as_u32_mut()[0] = 77;
    bell_buf.zero_all();
    assert_eq!(bell_buf.read_u32_volatile(0), 0);
    bell_buf.write_u32_volatile(3, 0xCAFE_BABEu32);
    assert_eq!(bell_buf.read_u32_volatile(3), 0xCAFE_BABEu32);
    assert_ne!(bell_buf.control_block_addr(), 0);
}

#[test]
fn vram_broker_two_model_sub_ms_swap_transient_lease_and_warm_ram_bundle() {
    let Ok(rt) = CudaRuntime::new(0) else {
        return;
    };
    let (initial_free, _) = rt.free_vram().unwrap();
    if initial_free < 3 * VRAM_BROKER_SLAB_BYTES {
        return;
    }

    let broker = VramBroker::with_budget(&rt, 2 * VRAM_BROKER_SLAB_BYTES, 256 << 20).unwrap();
    let owner_a = broker.register_owner("model_a");
    let owner_b = broker.register_owner("model_b");

    let mut arena_a = broker
        .create_arena(owner_a, 2 * VRAM_BROKER_SLAB_BYTES)
        .unwrap();
    let mut arena_b = broker
        .create_arena(owner_b, 2 * VRAM_BROKER_SLAB_BYTES)
        .unwrap();

    assert!(arena_a.checked_slab_ptr(0).is_err());
    let a_s0 = arena_a.map_slab(0).unwrap();
    let a_s1 = arena_a.map_slab(1).unwrap();
    assert!(matches!(arena_b.map_slab(0), Err(CudaError::OutOfArena)));
    assert!(matches!(arena_a.map_slab(2), Err(CudaError::OutOfArena)));
    assert_eq!(
        arena_a.check_mapped_range(128 << 20, 256 << 20).unwrap(),
        a_s0 + (128 << 20)
    );

    let slice_bytes = 2 << 20;
    let pat_a0: Vec<u32> = (0..(slice_bytes / 4))
        .map(|i| 0xA000_0000u32 ^ (i as u32).wrapping_mul(17))
        .collect();
    let pat_a1: Vec<u32> = (0..(slice_bytes / 4))
        .map(|i| 0xA111_0000u32 ^ (i as u32).wrapping_mul(31))
        .collect();
    let pat_b0: Vec<u32> = (0..(slice_bytes / 4))
        .map(|i| 0xB000_0000u32 ^ (i as u32).wrapping_mul(53))
        .collect();
    let pat_b1: Vec<u32> = (0..(slice_bytes / 4))
        .map(|i| 0xB111_0000u32 ^ (i as u32).wrapping_mul(97))
        .collect();

    rt.copy_htod_slice_async(a_s0, &pat_a0, rt.copy_stream)
        .unwrap();
    rt.copy_htod_slice_async(a_s1, &pat_a1, rt.copy_stream)
        .unwrap();
    rt.blocking_sync_copy().unwrap();

    let warm_a = WarmRamBundle::new_immutable(&rt);
    let warm_b = WarmRamBundle::new_immutable(&rt);
    let slices_a = [
        WarmGpuSlice::new(a_s0, slice_bytes),
        WarmGpuSlice::new(a_s1, slice_bytes),
    ];
    let demote_a1 = warm_a
        .demote_gpu_slices_to_warm_ram(&slices_a, rt.copy_stream)
        .unwrap();
    assert_eq!(demote_a1.copied_bytes, 2 * slice_bytes);
    assert!(!demote_a1.skipped_immutable);

    let demote_a2 = warm_a
        .demote_gpu_slices_to_warm_ram(&slices_a, rt.copy_stream)
        .unwrap();
    assert_eq!(demote_a2.copied_bytes, 0);
    assert!(demote_a2.skipped_immutable);
    assert!(
        demote_a2.elapsed < Duration::from_millis(1),
        "repeat immutable demote took {:?}",
        demote_a2.elapsed
    );

    let under_sanitizer = std::fs::read_to_string("/proc/self/maps")
        .map(|m| m.contains("sanitizer"))
        .unwrap_or(false);

    let t_swap_ab = Instant::now();
    let swapped = broker
        .swap_slabs(&mut arena_a, &[0, 1], &mut arena_b, &[0, 1])
        .unwrap();
    let swap_ab_elapsed = t_swap_ab.elapsed();
    assert_eq!(swapped, 2);
    if !under_sanitizer {
        assert!(
            swap_ab_elapsed < Duration::from_millis(1),
            "2-slab VMM swap A->B exceeded 1 ms: {:?}",
            swap_ab_elapsed
        );
    }

    let snap_b = broker.snapshot();
    assert_eq!(snap_b.total_physical_slabs, 2);
    assert_eq!(snap_b.free_physical_slabs, 0);
    assert_eq!(snap_b.leased_slabs_for(owner_a), 0);
    assert_eq!(snap_b.leased_slabs_for(owner_b), 2);
    assert_eq!(snap_b.swap_count, 2);
    assert!(arena_a.checked_slab_ptr(0).is_err());

    let b_s0 = arena_b.checked_slab_ptr(0).unwrap();
    let b_s1 = arena_b.checked_slab_ptr(1).unwrap();
    rt.copy_htod_slice_async(b_s0, &pat_b0, rt.copy_stream)
        .unwrap();
    rt.copy_htod_slice_async(b_s1, &pat_b1, rt.copy_stream)
        .unwrap();
    rt.blocking_sync_copy().unwrap();

    let slices_b = [
        WarmGpuSlice::new(b_s0, slice_bytes),
        WarmGpuSlice::new(b_s1, slice_bytes),
    ];
    warm_b
        .demote_gpu_slices_to_warm_ram(&slices_b, rt.copy_stream)
        .unwrap();

    let t_swap_ba = Instant::now();
    broker
        .swap_slabs(&mut arena_b, &[0, 1], &mut arena_a, &[0, 1])
        .unwrap();
    let swap_ba_elapsed = t_swap_ba.elapsed();
    if !under_sanitizer {
        assert!(
            swap_ba_elapsed < Duration::from_millis(1),
            "2-slab VMM swap B->A exceeded 1 ms: {:?}",
            swap_ba_elapsed
        );
    }

    rt.memset_async(a_s0, 0, slice_bytes, rt.copy_stream)
        .unwrap();
    rt.memset_async(a_s1, 0, slice_bytes, rt.copy_stream)
        .unwrap();
    let restored_a = warm_a
        .promote_warm_ram_to_gpu(&slices_a, rt.copy_stream)
        .unwrap();
    assert_eq!(restored_a, 2 * slice_bytes);

    let mut verify_a0 = vec![0u32; pat_a0.len()];
    let mut verify_a1 = vec![0u32; pat_a1.len()];
    rt.copy_dtoh_sync(&mut verify_a0, a_s0).unwrap();
    rt.copy_dtoh_sync(&mut verify_a1, a_s1).unwrap();
    assert_eq!(verify_a0, pat_a0);
    assert_eq!(verify_a1, pat_a1);

    broker
        .swap_slabs(&mut arena_a, &[0, 1], &mut arena_b, &[0, 1])
        .unwrap();
    rt.memset_async(b_s0, 0, slice_bytes, rt.copy_stream)
        .unwrap();
    rt.memset_async(b_s1, 0, slice_bytes, rt.copy_stream)
        .unwrap();
    warm_b
        .promote_warm_ram_to_gpu(&slices_b, rt.copy_stream)
        .unwrap();
    let mut verify_b0 = vec![0u32; pat_b0.len()];
    let mut verify_b1 = vec![0u32; pat_b1.len()];
    rt.copy_dtoh_sync(&mut verify_b0, b_s0).unwrap();
    rt.copy_dtoh_sync(&mut verify_b1, b_s1).unwrap();
    assert_eq!(verify_b0, pat_b0);
    assert_eq!(verify_b1, pat_b1);

    let host_broker = HostMemoryBroker::new(HostMemoryBrokerConfig::manual());
    host_broker.register_client(EvictionTier::WarmRamStandby, "warm_a", warm_a.clone());
    assert!(warm_a.is_populated());
    assert!(host_broker.evict_for_pressure(slice_bytes) > 0);
    assert!(!warm_a.is_populated());

    arena_b.unmap_all().unwrap();
    assert_eq!(broker.snapshot().free_physical_slabs, 2);

    {
        let transient = broker.borrow_transient(2).unwrap();
        assert_eq!(transient.byte_len(), 2 * VRAM_BROKER_SLAB_BYTES);
        assert_eq!(broker.snapshot().transient_slabs, 2);
        assert_eq!(broker.snapshot().free_physical_slabs, 0);
        rt.copy_htod_slice_async(transient.dev_ptr(), &pat_a0[..1024], rt.copy_stream)
            .unwrap();
        rt.blocking_sync_copy().unwrap();
    }
    let after_drop = broker.snapshot();
    assert_eq!(after_drop.transient_slabs, 0);
    assert_eq!(after_drop.free_physical_slabs, 2);

    drop(arena_a);
    drop(arena_b);
    let reclaimed = broker.release_all_free_slabs().unwrap();
    assert_eq!(reclaimed, 2);
    let final_snap = broker.snapshot();
    assert_eq!(final_snap.total_physical_slabs, 0);
    assert_eq!(final_snap.free_physical_slabs, 0);
    assert_eq!(final_snap.reclaim_count, 2);
}

#[test]
fn host_vmm_expert_store_safe_bell_integration_and_lazy_shared_runtime_d3cold() {
    let Ok(rt) = CudaRuntime::new(0) else {
        return;
    };

    let lat = 64usize;
    let hid = 128usize;
    let row_up = (lat / 32) * 17;
    let row_dn = (hid / 32) * 17;
    let blob_bytes = hid * row_up + lat * row_dn;
    assert_eq!(blob_bytes, 8704);
    let chunk_bytes = 65536usize;

    let store = Arc::new(HostVmmExpertStore::new(&rt, 1, 4, blob_bytes, chunk_bytes).unwrap());
    let mut blob0 = vec![0u8; blob_bytes];
    for r in 0..hid {
        for b in 0..(lat / 32) {
            let base = r * row_up + b * 17;
            blob0[base] = 125;
            for i in 0..16 {
                blob0[base + 1 + i] = (((r + b + i) & 0x0f) | (((r * 3 + i) & 0x0f) << 4)) as u8;
            }
        }
    }
    let up_total = hid * row_up;
    for r in 0..lat {
        for b in 0..(hid / 32) {
            let base = up_total + r * row_dn + b * 17;
            blob0[base] = 124;
            for i in 0..16 {
                blob0[base + 1 + i] = (((r * 5 + b + i) & 0x0f) | (((b + i) & 0x0f) << 4)) as u8;
            }
        }
    }

    store.write_expert_bytes(0, 0, &blob0).unwrap();
    let lease = store.pin_chunk_lease(0).unwrap();
    assert_eq!(store.pin_count(0), 1);
    assert_eq!(&lease.as_slice()[..blob_bytes], &blob0[..]);
    assert_eq!(store.shrink_unpinned(chunk_bytes).unwrap(), 0);
    drop(lease);
    assert_eq!(store.pin_count(0), 0);

    let caps = HardwareCaps::detect();
    let shared_bell = SharedMoeBell::from_topology(&caps.cpu).unwrap();
    let mut ctrl_buf = MappedBellBuffer::allocate(&rt, 4096).unwrap();
    ctrl_buf.zero_all();
    let mut payload_buf = MappedBellBuffer::allocate(&rt, 16 * lat * 4).unwrap();
    payload_buf.zero_all();
    let region = ctrl_buf.as_bell_region(&payload_buf).unwrap();

    let layout = BellSourceLayout::new(1, 4, blob_bytes, chunk_bytes).with_region(region);
    let source_id = shared_bell.register_source(store.clone(), layout);

    let x: Vec<f32> = (0..lat).map(|i| ((i as f32) - 20.0) * 0.0625).collect();
    shared_bell.write_payload_f32(source_id, 0, &x).unwrap();
    let task = [BellExpertTask {
        expert_id: 0,
        batch_count: 1,
        lat_offset_elems: 0,
        out_offset_elems: lat as u32,
        weight: 1.0,
        flags: 0,
        status: BELL_STATUS_PENDING,
        reserved: 0,
    }];
    let sum = shared_bell
        .dispatch_and_wait(source_id, 0, lat as u32, hid as u32, 16.0, &task, 1)
        .unwrap();
    assert_eq!(sum.status, 0);
    assert_eq!(sum.executed_cpu, 1);
    assert_eq!(store.pin_count(0), 0);

    let mut got = vec![0.0f32; lat];
    shared_bell
        .read_payload_f32(source_id, lat, &mut got)
        .unwrap();
    let mut expected = vec![0.0f32; lat];
    mxfp4_moe_expert_f32(
        &blob0[..up_total],
        &blob0[up_total..],
        &x,
        &mut expected,
        lat,
        hid,
        16.0,
    )
    .unwrap();
    for i in 0..lat {
        assert!((got[i] - expected[i]).abs() < 1e-4);
    }

    shared_bell.unregister_source(source_id);
    drop(shared_bell);
    drop(ctrl_buf);
    drop(payload_buf);
    drop(store);
    drop(rt);

    let shared_rt = SharedDeviceRuntime::new(
        0,
        VramBrokerConfig {
            budget_bytes: Some(2 * VRAM_BROKER_SLAB_BYTES),
            headroom_bytes: 256 << 20,
            slab_bytes: VRAM_BROKER_SLAB_BYTES,
            enforce_live_headroom: false,
        },
        None,
    )
    .unwrap();
    assert!(shared_rt.is_context_retained());
    assert!(!shared_rt.is_kernel_library_loaded());
    assert!(!shared_rt.is_gemm_backend_loaded());
    assert!(!shared_rt.is_kernel_pack_loaded(KernelPackId::Qwen4));
    assert!(!shared_rt.is_kernel_pack_loaded(KernelPackId::Mistral5));

    let qwen_p1 = shared_rt.kernel_pack(KernelPackId::Qwen4).unwrap();
    let qwen_p2 = shared_rt.kernel_pack(KernelPackId::Qwen4).unwrap();
    assert!(Arc::ptr_eq(&qwen_p1, &qwen_p2));
    assert!(shared_rt.is_kernel_pack_loaded(KernelPackId::Qwen4));
    assert!(!shared_rt.is_kernel_pack_loaded(KernelPackId::Mistral5));
    assert!(!shared_rt.is_kernel_library_loaded());

    assert!(!shared_rt.release_if_idle().unwrap());
    drop(qwen_p1);
    drop(qwen_p2);

    let client_lease = shared_rt.acquire_client_lease().unwrap();
    assert!(!shared_rt.release_if_idle().unwrap());
    drop(client_lease);

    assert!(shared_rt.release_if_idle().unwrap());
    assert!(!shared_rt.is_context_retained());

    let aux_pack = shared_rt.kernel_pack(KernelPackId::Aux).unwrap();
    assert!(shared_rt.is_context_retained());
    let aux_fn = aux_pack
        .get_function("caldera_aux_pack_convert_bf16_to_f32")
        .unwrap();
    assert_eq!(aux_fn.local_size_bytes().unwrap(), 0);
    drop(aux_fn);
    drop(aux_pack);
    assert!(shared_rt.release_if_idle().unwrap());
    assert!(!shared_rt.is_context_retained());
}
