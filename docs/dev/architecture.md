# Caldera Architecture and Core Invariants

## 1. Memory Architecture

### Two-Sided Superblock VRAM Arena (`256 MiB` VMM Slabs via `VramBroker`)
- `VramBroker` owns the global VRAM slab budget and physical `CuMemHandle` pool (`VRAM_BROKER_SLAB_BYTES = 256 MiB` in production; `BrokeredVmmArena` reserves per-model VA ranges via `cuMemAddressReserve` and maps physical slabs on demand).
- Allocation granularity is queried from `cuMemGetAllocationGranularity(MINIMUM)` and checked against `slab_bytes > 0` before any mapping.
- `TwoSidedSuperblockArena` grows resident weights and expert cache upward (`expert_hi`) from the low end and KV / state checkpoints downward (`kv_lo`) from the high end.
- **Hard invariant**: `expert_hi <= kv_lo` at all times, and every device pointer handed to a kernel or CUDA graph MUST lie inside a currently mapped slab. Multi-slab allocations (such as 31.65 MiB GDP checkpoints needing 2 superblocks) must map all required slabs before writing.
- **KV priority and atomic in-arena slab remapping (`BrokeredVmmArena::remap_slab`)**: when KV/checkpoint growth crosses into a slab that was unmapped by `nvml shrink` and `VramBroker::map_slab` returns `OutOfArena` (saturated budget or `enforce_live_headroom`), shared helper `caldera_models::common::arena_host::ensure_two_sided_kv_sbs_mapped` reclaims resident experts from the highest mapped donor slab `< dst_slab` and atomically remaps that physical handle via `BrokeredVmmArena::remap_slab(donor, dst)` (`cuMemUnmap` + `cuMemMap` with rollback on failure, zero `free_slabs` bounce, zero net VRAM allocation). Any future two-sided MoE/hybrid model MUST reuse this shared primitive instead of re-implementing VMM mapping locally.
- Any VMM unmap (`shrink_vram_vmm`, `remap_slab`, or slab handoff) MUST:
  1. Flush pending verification routing and invalidate captured CUDA graphs.
  2. Synchronize `compute_stream`, `side_stream`, `copy_stream`, and `promo_stream`.
  3. Only then call `cuMemUnmap` and `cuMemRelease` (or return/remap the physical `CuMemHandle` in `VramBroker`).
- **Layering rule**: patch inside a single model file only when 100% certain the bug is model-specific and cannot manifest on other models; whenever unsure or reproducible across models (VMM, broker, KV/prefix, scheduler, driver, codec, server), fix it globally in the shared crate (`caldera-cuda`, `caldera-kv`, `caldera-models/src/common/`, `caldera-core`, `caldera-codec`, `caldera-server`).

### Chunked `128 MiB` Host Expert Store
- Cold experts live in chunked `128 MiB` anonymous `mmap` regions marked `MADV_DONTDUMP | MADV_DONTFORK`, with `MADV_HUGEPAGE` gated by `/proc/buddyinfo` high-order page availability.
- Experts are never packed across a `128 MiB` chunk boundary.
- Each chunk is registered with CUDA (`cuMemHostRegister(PORTABLE)`) and reference-counted with an atomic `pin_count` (decremented via saturating CAS to prevent underflow).
- **Hard invariant**: `shrink_unpinned` MUST synchronize all DMA streams (`copy_stream`, `promo_stream`, `side_stream`, or full context sync) BEFORE calling `cuMemHostUnregister`, and MUST NEVER call `munmap` if `cuMemHostUnregister` fails.

### `io_uring` and `O_DIRECT` Storage
- `DirectUringReader` uses `IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN | IORING_SETUP_COOP_TASKRUN` on a single dedicated worker thread pinned inside `sched_getaffinity(0)`. Never use `IORING_SETUP_SQPOLL`.
- Never `mmap` a ZFS file opened with `O_DIRECT`.
- **Drop order invariant**: unregister fixed buffers (`IORING_UNREGISTER_BUFFERS`) and close the `io_uring` fd BEFORE calling `cuMemHostUnregister` or `munmap` on staging buffers. If `io_uring_enter` fails with in-flight SQEs, drain/cancel completions and poison the ring before returning `Err` so the kernel cannot DMA into freed host memory.

## 2. Stream Topology and Synchronization

- `compute_stream`: primary forward pass (attention, mixers, dense/shared MLP, logits, sampling).
- `side_stream`: overlapped routed MoE execution forked/joined via `SideStreamForkJoin` (`cuEventRecord` + `cuStreamWaitEvent`). Never fork/join without explicit events.
- `copy_stream` / `promo_stream`: asynchronous H2D weight/expert promotion and staged vision/KV transfers.
- **No mid-step host syncs**: decode, draft, and verify loops run without per-layer `cuEventSynchronize`. Pinned staging buffers (`host_pinned`, `mtp_k0_pinned`, `logits_readback`) MUST track ownership with dedicated events/flags so the CPU never overwrites a pinned slice while an async H2D/D2H copy is still reading or writing it.
- **Thread binding**: every CUDA driver call on a thread that may not own the context (including `Drop` paths, background shrinkers, and Tokio worker tasks) MUST call `bind_current_thread()` (`cuCtxSetCurrent`) first.

## 3. CPU Affinity and `MoeBell`

- `HardwareCaps::detect()` intersects discovered P-core and E-core topology lists with the process affinity mask returned by `sched_getaffinity(0)`.
- `MoeBell` workers and `DirectUringReader` MUST stay strictly inside the allowed CPU set (never migrating onto restricted cores when a systemd `CPUAffinity` mask is configured).
- `ActiveWindowGuard` uses an atomic reference count (not a single bit) so nested scopes do not prematurely deactivate the window.
- Every worker thread and coordinator dispatch holds a panic unwind guard that marks the epoch failed and wakes waiting threads, eliminating deadlocks on panic.
- Waiting uses bounded `UMWAIT C0.2` (Intel) or `MWAITX` (AMD Zen 4) for `<= 20 us` before escalating to `futex_wait`. Never busy-spin in idle pauses.

## 4. Prefix Parking Store (`v2/` and `v3/`)

- Prefix parking writes atomic temporary files (`<name>.{pid}.{seq}.tmp`), calls `sync_all()` on the file, renames atomically into place, and fsyncs the parent directory.
- Every `.kvp` page and state checkpoint validates exact byte length and BLAKE3 integrity on load; corrupted entries are evicted immediately rather than causing infinite retry loops.
- RAM page LRU eviction MUST bump or pin the current sequence's page hashes before inserting new pages, and disk checkpoints are only committed once all referenced page files exist with matching refcounts.
- `park_dir = None` disables disk parking completely; there is no hidden default filesystem path.

## 5. Adaptive RAM, NVML VRAM, and System Sleep

- **NVML VRAM Guard**: tracks free VRAM against `vram_headroom_mib`. Subtracts only the actually added bytes on regrow, backs off exponentially when `released_bytes == 0` (no 300 ms spin loop), parks idle slots before VMM shrinking, and reports true released bytes (`0` when nothing was freed).
- **Adaptive RAM (`RamBudgetController`)**: reads `/proc/meminfo` (`MemAvailable`, `SwapFree`), `/proc/self/cgroup` (`memory.max`, `memory.current`), and kernel PSI `/proc/pressure/memory` via `poll(2)` (`some 30000 1000000`, 30 ms stall in 1 s).
  - Plain filesystem cache scans (`rg`, backups) do not trigger PSI stalls or collapse `MemAvailable` and therefore do not cause false evictions.
  - Real memory pressure (`MemAvailable < 12 GiB` sustained `>= 1 s`, `PSI some >= 3%`, rising swap usage, or `cgroup > 85%`) triggers staged eviction (prefix RAM cache -> standby shadows -> cold 128 MiB expert chunks in 512 MiB steps).
  - Regrowth requires `MemAvailable > 20 GiB` and `PSI some < 0.5%` sustained for `15 s` with self-delta accounting to prevent oscillation.
- **Sleep Lifecycle**: `SleepMonitor` acquires a systemd-logind `delay` inhibitor (`Inhibit("sleep", ...)`), drains active GPU streams and parks state upon `PrepareForSleep(true)`, blocks new GPU work behind a suspend barrier, releases the inhibitor, and probes CUDA context health on `PrepareForSleep(false)`.

## 6. Server, Cancellation, and Embedded Web UI

- Every generation request carries an `Arc<AtomicBool>` cancel token checked at every prefill chunk and decode step, wired to SSE client disconnect (`tokio::select! { _ = tx.closed() }`), `POST /api/ui/requests/{id}/cancel`, and process `SIGTERM`.
- Blocking inference and model swap operations run inside `tokio::task::spawn_blocking` so Axum I/O and control endpoints stay responsive.
- **Privacy and zero-overhead contract**:
  - `/v1/control/telemetry` and process logs are strictly metadata-only (request counts, timings, token counts, VRAM/RAM metrics, never prompt/thinking/output text).
  - The embedded Web UI (`crates/caldera-server/web/{index.html,app.css,app.js,monitor.js}`, embedded with `include_str!` and optional `--web-dir` override) serves live console metrics and an in-memory API request ring buffer (100 entries, 128 KiB per field cap) strictly under `/api/ui/*`.
  - Base64 image payloads are replaced by compact `[image: WxH fmt, size, blake3]` markers before entering the ring buffer.
  - Decode hot-path telemetry pushes use non-blocking `try_send` so UI lag never stalls inference.
