# Caldera Architecture and Core Invariants

## 1. Memory Architecture

### Two-Sided Superblock VRAM Arena (`256 MiB` VMM Slabs via `VramBroker`)
- `VramBroker` owns the global VRAM slab budget and physical `CuMemHandle` pool (`VRAM_BROKER_SLAB_BYTES = 256 MiB` in production; `BrokeredVmmArena` reserves per-model VA ranges via `cuMemAddressReserve` and maps physical slabs on demand).
- Allocation granularity is queried from `cuMemGetAllocationGranularity(MINIMUM)` and checked against `slab_bytes > 0` before any mapping.
- `TwoSidedSuperblockArena` grows resident weights and expert cache upward (`expert_hi`) from the low end and KV / state checkpoints downward (`kv_lo`) from the high end.
- **Hard invariant**: `expert_hi <= kv_lo` at all times, and every device pointer handed to a kernel or CUDA graph MUST lie inside a currently mapped slab. Multi-slab allocations (such as 31.65 MiB GDP checkpoints needing 2 superblocks) must map all required slabs before writing.
- **KV priority and atomic in-arena slab remapping (`BrokeredVmmArena::remap_slab`)**: when KV/checkpoint growth crosses into a slab that was unmapped by `nvml shrink` and `VramBroker::map_slab` returns `OutOfArena` (saturated budget or `enforce_live_headroom`), shared helper `caldera_models::common::arena_host::ensure_two_sided_kv_sbs_mapped` reclaims resident experts from the highest mapped donor slab `< dst_slab` and atomically remaps that physical handle via `BrokeredVmmArena::remap_slab(donor, dst)` (`cuMemUnmap` + `cuMemMap` with rollback on failure, zero `free_slabs` bounce, zero net VRAM allocation). Any future two-sided MoE/hybrid model MUST reuse this shared primitive instead of re-implementing VMM mapping locally.
- **Compact GPU budget parity (`HybridMoeGgufModel` and `DenseGqaModel`)**: on GPUs with `<= 9 GiB` VRAM, both models cap elastic VRAM arenas against `recommended_sm89_vram_budget_bytes(total_vram)` minus already-allocated fixed VRAM (including `seq_vram` and `ple_gpu_bytes` on `HybridMoeGgufModel`). An explicit caller budget (`max_vram_arena_bytes = Some(...)` / `kv_vram_budget_bytes = Some(...)`) overrides the automatic compact-GPU cap consistently across both models.
- Any VMM unmap (`shrink_vram_vmm`, `remap_slab`, or slab handoff) MUST:
  1. Flush pending verification routing and invalidate captured CUDA graphs.
  2. Synchronize `compute_stream`, `side_stream`, `copy_stream`, and `promo_stream`.
  3. Only then call `cuMemUnmap` and `cuMemRelease` (or return/remap the physical `CuMemHandle` in `VramBroker`).
- **Layering rule**: patch inside a single model file only when 100% certain the bug is model-specific and cannot manifest on other models; whenever unsure or reproducible across models (VMM, broker, KV/prefix, scheduler, driver, codec, server), fix it globally in the shared crate (`caldera-cuda`, `caldera-kv`, `caldera-models/src/common/`, `caldera-core`, `caldera-codec`, `caldera-server`).

### Fine-Grained `32 MiB` LFU `HostVmmExpertStore`
- Cold experts live in chunked anonymous `mmap` regions using `DEFAULT_FINE_HOST_CHUNK_BYTES = 32 MiB` (scaled down automatically for tiny models), marked `MADV_DONTDUMP | MADV_DONTFORK`, with `MADV_HUGEPAGE` gated by `/proc/buddyinfo` high-order page availability.
- Experts are never packed across a chunk boundary.
- Each chunk is registered with CUDA (`cuMemHostRegister(PORTABLE)`), tracks LFU access scores for victim selection, and transitions through `ChunkState::{Unmapped, Mapped, Evicting}` with an atomic `pin_count` (decremented via saturating CAS to prevent underflow).
- **Hard invariant**: eviction transitions victim chunks to `ChunkState::Evicting` before releasing locks, blocks new pins or regrows on `Evicting` chunks, synchronizes DMA via `blocking_sync_copy()` (plus `promo_stream`/`side_stream` as needed) BEFORE calling `cuMemHostUnregister`, and MUST NEVER call `munmap` if `cuMemHostUnregister` fails.

### Host Heap Allocator (`HostAllocator`) and OS-Backed `PrefixRam` (`MmapBlob`)
- `caldera-cli` installs `caldera_hal::HostAllocator` (`tikv-jemallocator`, prefixed `_rjem_malloc` so `libcuda.so`/`libnvidia-ml.so` C allocations stay isolated on system `glibc`) with `_rjem_malloc_conf = "narenas:8,dirty_decay_ms:1000,muzzy_decay_ms:0"`.
- **Hard invariant on `muzzy_decay_ms:0`**: never re-enable muzzy (`MADV_FREE`) decay under Linux cgroups; `MADV_FREE` pages stay charged to `cgroup memory.current` and `RssAnon` until kernel reclaim and trigger false `HostMemoryBroker` evictions. `MADV_DONTNEED` drops cgroup RSS immediately.
- **Hard invariant on evictable multi-MiB caches**: `V3PagedPrefixStore` (`PrefixRam`, Tier 0) stores KV pages (`V3RamPage`) and running-state checkpoints (`V3RamCkpt`) exclusively in `caldera_io::MmapBlob` (`MAP_PRIVATE | MAP_ANONYMOUS`, `MADV_DONTDUMP | MADV_DONTFORK | MADV_NOHUGEPAGE`, unmapped synchronously on `Drop`), matching `HostVmmExpertStore` and `HostMmapBuffer`. Never put multi-MiB evictable caches back into raw `Vec<u8>`: under glibc, freeing a single `< 32 MiB` buffer raises `M_MMAP_THRESHOLD` to `32 MiB` and pins tens of GiB of empty `64 MiB` arena sub-heaps in RSS, causing Tier 0 evictions to release `0 MiB` to the OS and forcing `HostExpertVmm` into disk fallback.
- `V3ParkWriter` streams headers, `MmapBlob` payloads, and incremental `blake3` checksums directly to atomic temp files, and startup scans / disk restores read directly into `MmapBlob` (or a `64 KiB` verification buffer) without allocating temporary `2-32 MiB` heap copies.
- `HostMemoryBroker` calls `caldera_hal::purge_host_allocator()` (`thread.tcache.flush` + `arena.4096.purge`) after Tier 0 / Tier 1 evictions and before escalating into Tier 2 (`HostExpertVmm`), crediting reclaimed RSS against pressure before touching `HostExpertVmm`. `ModelRegistryService` also purges on model `unload` and `demote`.

### `io_uring`, `SharedUringDiskFallback`, and `O_DIRECT` Storage
- `DirectUringReader` uses `IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN | IORING_SETUP_COOP_TASKRUN` on a single dedicated worker thread pinned inside `sched_getaffinity(0)`. Never use `IORING_SETUP_SQPOLL`.
- `SharedUringDiskFallback` runs one daemon-wide worker with a `16 MiB` registered staging slab (`DEFAULT_SHARED_URING_STAGING_BYTES`), submits batched zero-copy `QD=N` reads across up to `MAX_COALESCED_BATCH = 32` coalesced spans per turn (backed by `DirectReadPool` for parallel `O_DIRECT` expert fallback across `BasaltDiskFallback`, `Exl3DiskFallback`, and `GgufExpertDiskFallback`), and drops cached open file descriptors after `30 s` of inactivity (`IDLE_FILE_CACHE_DROP_MS = 30_000`) or on model release.
- Buffered metadata/weight loaders advise `POSIX_FADV_DONTNEED` (`caldera_hal::advise_file_dontneed`) so sequential weight reads do not bloat the kernel page cache.
- Never `mmap` a ZFS file opened with `O_DIRECT`.
- **Drop order invariant**: unregister fixed buffers (`IORING_UNREGISTER_BUFFERS`) and close the `io_uring` fd BEFORE calling `cuMemHostUnregister` or `munmap` on staging buffers. If `io_uring_enter` fails with in-flight SQEs, drain/cancel completions and poison the ring before returning `Err` so the kernel cannot DMA into freed host memory.

## 2. Stream Topology, Shared Primitives, and Kernel Pack Isolation

- `compute_stream`: primary forward pass (attention, mixers, dense/shared MLP, logits, sampling).
- `side_stream`: overlapped routed MoE execution forked/joined via `SideStreamForkJoin` (`cuEventRecord` + `cuStreamWaitEvent`). Never fork/join without explicit events.
- `copy_stream` / `promo_stream`: asynchronous H2D weight/expert promotion and staged vision/KV transfers.
- **No mid-step host syncs**: decode, draft, and verify loops run without per-layer `cuEventSynchronize`. Pinned staging buffers (`host_pinned`, `mtp_k0_pinned`, `logits_readback`) MUST track ownership with dedicated events/flags so the CPU never overwrites a pinned slice while an async H2D/D2H copy is still reading or writing it.
- **Thread binding**: every CUDA driver call on a thread that may not own the context (including `Drop` paths, background shrinkers, and Tokio worker tasks) MUST call `bind_current_thread()` (`cuCtxSetCurrent`) first.
- **Shared model layer (`crates/caldera-models/src/common/`)**:
  - `common/arena_host.rs`: shared two-sided VMM slab mapping/remapping (`ensure_two_sided_kv_sbs_mapped`), unified `BasaltDiskFallback`, `HostTokenEmbd` (`Pinned` and `DemandLru`), and `decide_host_load_tightness`.
  - `common/moe.rs`: shared async promotion polling/scheduling, `resolve_or_spawn_shared_bell`, `SharedBellRegistration` (`wait_done_checked`), `WarmShadowEvictor`, and `VramOwnerGuard`.
  - `common/profile.rs`: unified `ModelProfileDetail` (`ModelGpuPhaseBreakdown`, `ModelLayerTiming`, `ModelExpertLayerMap`, `ModelRooflineStats`) exposed generically via `ModelBackend::profile_detail` across `Mistral5`, `DeepSeekV4`, `MuseGlimmer`, and `Qwen4`.
  - `common/prefix_park.rs`: versioned running-state blob codec (`encode_parked_running_state`, `decode_parked_running_state`), `PagedKvLayerSpan`, staged pinned KV page export/import, and `validate_restore_page_counts`.
  - `common/vision/{mod.rs,mistral5.rs,qwen3_vl.rs}`: shared image preprocessing/caches (`VisionMediaCache`, `VisionEmbeddingCache`), Mistral-5 `VisionEncoder` (`open_on_demand` streaming), and `Qwen3VlVisionEncoder` (`open_on_demand` zero-idle-RAM mode); `Ds41VisionEncoder` mirrors the same `HostMmapBuffer` + `OnDemand` contract.
- **Kernel pack isolation (`KernelPackId`)**: `KernelPackRegistry` separates all 9 packs (`CoreDense`, `Mistral5`, `Qwen4`, `MuseGlimmer`, `Vision`, `Aux`, `Sm89`, `Sm89Moe`, `DeepSeekV4`). Ada (`sm_89`) dense and hybrid MoE kernels live exclusively in `Sm89` (`sm89_src.rs`) and `Sm89Moe` (`sm89_moe_src.rs`) with zero `#ifdef SM89` directives in SM120 sources.
- **N-slot continuous batching**: `CalderaEngine` and `ModelBackend` implementations (`DenseGqaModel`, `HybridMoeGgufModel`, `CpuDenseGqaBackend`, and native SM120 models) support configurable `--max-running 1..=8` with strict per-slot isolation (`seq_slot`-indexed KV pages, block tables, recurrent states, `pending_pos3`, and verify snapshots).
- **Deferred wide-prefill refill and 8-token verify window**: long prefill chunks defer H2D expert cache refill (`defer_wide_prefill_refill`) until the final chunk or `DeferredPrefillRefillGuard::drop` (acquiring `sleep_gate`, `gpu_scheduler`, `gate`, and `inner` in canonical order) to eliminate per-chunk H2D thrashing. During decode, 6-gram suffix lookup (`Ngram4Index::draft_min_match`, up to 7 draft tokens in an 8-token window) runs ahead of MTP with synchronized `MAX_VERIFY_REPLAY = 8` and `m <= 4` SMEM guards on `mxfp8_decode_gemv`.

## 3. CPU Affinity, `CpuComputePool`, and `SharedMoeBell`

- `HardwareCaps::detect()` intersects discovered P-core and E-core topology lists with the process affinity mask returned by `sched_getaffinity(0)`.
- `CpuComputePool` drives CPU-only dense GQA and CPU aux/MoE math across allowed CPUs, optionally capped by `CALDERA_CPU_THREADS` (`>= 1`). Under KVM/hypervisors (`is_hypervisor()` via CPUID leaf 1 ECX bit 31), worker epoch waits perform only a brief 2-iteration spin before entering `futex_wait` immediately instead of long `UMWAIT`/busy-spin loops that waste vCPU time slices.
- `SharedMoeBell` (the single CPU bell runtime shared across all models, spawning a local `Arc<SharedMoeBell>` when no daemon-wide bell is injected) and `DirectUringReader` MUST stay strictly inside the allowed CPU set (never migrating onto restricted cores when a systemd `CPUAffinity` mask is configured).
- `SharedBellActiveWindowGuard` uses an atomic reference count (not a single bit) so nested scopes do not prematurely deactivate the window.
- Every worker thread and coordinator dispatch holds a panic unwind guard that marks the epoch failed and wakes waiting threads, eliminating deadlocks on panic.
- On bare metal, waiting uses bounded `UMWAIT C0.2` (Intel) or `MWAITX` (AMD Zen 4) for `<= 20 us` before escalating to `futex_wait`. Never busy-spin indefinitely in idle pauses.

## 4. Prefix Parking Store (`v2/` and `v3/`)

- Prefix parking writes atomic temporary files (`<name>.{pid}.{seq}.tmp`), calls `sync_all()` on the file, renames atomically into place, and fsyncs the parent directory. `V3ParkWriter` streams headers, `MmapBlob` payloads, and BLAKE3 checksums directly to disk without temporary full-blob heap copies.
- Every `.kvp` page and state checkpoint validates exact byte length, coordinate/bounds invariants (for example non-negative `pending_pos3`), and BLAKE3 integrity on load; corrupted entries are evicted immediately rather than causing infinite retry loops.
- RAM pages (`V3RamPage`) and RAM checkpoints (`V3RamCkpt`) are backed by `caldera_io::MmapBlob` so LRU or `HostMemoryBroker` Tier 0 evictions return physical pages to the kernel immediately via `munmap`. RAM page LRU eviction MUST bump or pin the current sequence's page hashes before inserting new pages, and disk checkpoints are only committed once all referenced page files exist with matching refcounts.
- **Pre-`<think>` v3 checkpoint parking**: in addition to the post-decode tip, `park_extra_ckpt_v3` parks the aligned pre-`<think>` checkpoint sharing already-exported KV pages so follow-up turns after thought stripping still hit the prefix cache.
- **Headroom-driven quota and clean cancellation**: `enforce_vram_quota` evaluates live `vram_headroom_mib` rather than a hardcoded VRAM percentage. Clean request cancellation and preemption track slot ownership explicitly via `owned_slot = slot_lease.as_ref().map(|l| l.slot)` and disarm `DecodePhaseGuard` before dropping `slot_lease`, preserving live prefix slots and never clobbering a peer's slot after preemption.
- `park_dir = None` disables disk parking completely; there is no hidden default filesystem path.

## 5. Adaptive RAM, NVML VRAM, and System Sleep

- **NVML VRAM Guard (`NvmlVramWatcher`, `DaemonRuntime`, `vram_pressure.rs`)**:
  - `DaemonRuntime::active_vram_engine_count()` counts only VRAM-resident engines, excluding demoted warm-RAM peers.
  - `NvmlVramWatcher` dispatches actions round-robin across VRAM-resident engines, skipping demoted peers on both `Shrink` and `Regrow`, and directing each `Regrow` to a single target engine that reports `has_unmapped_elastic_vram()`.
  - `nvml_pending_shrink` (`NvmlPendingShrink`) packs `(epoch, pending_bytes)` into a single 64-bit atomic updated once per poll in `dispatch_nvml_vram_action`, so co-resident engines can atomically claim and refund within the same poll without double-shrinking while stale partial/error refunds from an earlier poll never resurrect `0` after `Regrow` or corrupt a newer `Shrink` target.
  - Unprotected idle slots are parked and reset only after an engine passes cooldown (`VRAM_SHRINK_COOLDOWN`) and backoff (`shrink_backoff_until`) checks and wins a nonzero atomic claim from `nvml_pending_shrink`.
  - Demoted models short-circuit `regrow_vram_bytes` to `Ok(0)` and report `has_unmapped_elastic_vram() == false`.
- **Adaptive RAM (`RamBudgetController` and `HostMemoryBroker`)**:
  - Reads `/proc/meminfo` (`MemAvailable`, `SwapFree`), cgroup v2 `memory.max`, `memory.current`, and `memory.stat` `inactive_file`, ZFS `/proc/spl/kstat/zfs/arcstats` (`size`, `data_size`), and kernel PSI `/proc/pressure/memory` (`some` `total` microseconds via `psi_some_total_us` with a `50 ms` minimum derivative window, falling back to `avg10` when `total` is unavailable).
  - `MemSnapshot::effective_cgroup_used_bytes()` subtracts reclaimable `inactive_file` from `memory.current`, and `zfs_arc_reclaimable_metadata_bytes()` adds reclaimable ZFS ARC metadata above a `2 GiB` baseline into `effective_available_bytes()` so filesystem cache scans and ZFS metadata do not cause false evictions.
  - Burst and PSI triggers are gated by `!burst_suppressed` (suppressing transient drops during own pool regrowth or a model load burst window).
  - Default host RAM pressure thresholds are `6 GiB` soft free, `11 GiB` regrow free, and `3 GiB` emergency free (`HostMemoryBrokerConfig`), keeping normal workstation headroom out of false eviction loops.
  - Real memory pressure triggers staged eviction across tiers (prefix RAM cache -> standby shadows -> cold 32 MiB LFU expert chunks).
  - **Aux VRAM idle lifecycle**: when any LLM is VRAM-resident, `AuxModelsHost` keeps weights in pinned host RAM and borrows a single transient `256 MiB` `VramBroker` slab per call; when no LLM is VRAM-resident (`no_slots_in_vram`), Aux caches GPU weights and evicts its VRAM cache after `idle_demote_secs` (120 s), tearing down GPU handles once `all_slots_cold`. Lock-free `AuxCachedMetrics` atomics report per-model VRAM/RAM/in-flight counters and feed `aux.vram_cache_bytes()` into `vram_weights_mib`.
  - **Proactive heavy-model peer unload**: before loading a heavy model whose estimated host RAM or minimum VRAM exceeds the heavy threshold, the model registry (`evict_peer_warm_ram_if_tight_with_avail`) proactively unloads LRU idle warm-RAM peers to cold when available RAM is below the safe headroom target.
- **Sleep Lifecycle**: `SleepMonitor` acquires a systemd-logind `delay` inhibitor (`Inhibit("sleep", ...)`), drains active GPU streams and parks state upon `PrepareForSleep(true)`, blocks new GPU work behind a suspend barrier, releases the inhibitor, and probes CUDA context health on `PrepareForSleep(false)`.

## 6. Server, Cancellation, and Embedded Web UI

- Every generation request carries an `Arc<AtomicBool>` cancel token checked at every prefill chunk and decode step, wired to SSE client disconnect (`tokio::select! { _ = tx.closed() }`), `POST /api/ui/requests/{id}/cancel`, and process `SIGTERM`.
- Blocking inference and model swap operations run inside `tokio::task::spawn_blocking` so Axum I/O and control endpoints stay responsive.
- **Loop breaker and abort accounting**: `LoopBreaker` predicts and bans the next cycle token, detects exact short periods (`p = 1..=64`), exits thinking via dialect-aware `StreamingToolParser::active_think_close_tag()`, and resets on every `RollbackAndInject`. Mid-stream and non-streaming `Abort` paths flush final `GenerationEvent::Metrics` so `cached_tokens` and telemetry counters stay exact.
- **Privacy and zero-overhead contract**:
  - `/v1/control/telemetry` and process logs are strictly metadata-only (request counts, timings, token counts, VRAM/RAM metrics, never prompt/thinking/output text).
  - UI and SSE telemetry snapshots (`get_ui_state`, `get_ui_events`) execute via `spawn_blocking` over non-blocking `CachedEngineUi` and `AuxCachedMetrics` snapshots with `biased;` SSE select and 900 ms sparkline deduplication across clients, so active prefill/decode never freezes the Web UI.
  - Control and Web UI telemetry expose `host_vmm_mapped_mib`, `host_vmm_total_mib`, `disk_fallback_reads`, `disk_fallback_ms`, `vram_broker.slab_mib`, and `host_memory_broker.last_ram_event` (`kind`, `reason`, `tier`, `bytes`, `avail_mib`, `timestamp_ms`) alongside VRAM broker and GPU scheduler snapshots.
  - The embedded Web UI (`crates/caldera-server/web/{index.html,app.css,app.js,monitor.js}`, embedded with `include_str!` and optional `--web-dir` override, zero external `http://`/`https://` URLs) serves live console metrics and an in-memory API request ring buffer (100 entries, 128 KiB per field cap) strictly under `/api/ui/*`.
  - Base64 image payloads are replaced by compact `[image: WxH fmt, size, blake3]` markers before entering the ring buffer.
  - Decode hot-path telemetry pushes use non-blocking `try_send` so UI lag never stalls inference.
