# caldera - Repo Guide

Pure-Rust single-process LLM inference engine targeting NVIDIA Blackwell SM120 (`sm_120a`/`sm_120f`), with isolated SM89 and CPU-only backends. Zero C++, CMake, CUTLASS, or external cuBLAS dependencies.

## Workspace Map (12 Crates)

- `caldera-hal`: `HardwareCaps` (respecting `sched_getaffinity(0)`), `HostAllocator` (`tikv-jemallocator` with `narenas:8,dirty_decay_ms:1000,muzzy_decay_ms:0`, prefixed `_rjem_malloc` isolating CUDA/NVML C allocations, and synchronous `purge_host_allocator`), `/proc/meminfo` + cgroup v2 `memory.max`/`memory.current` + kernel PSI `/proc/pressure/memory` adaptive RAM guard, NVML VRAM headroom watcher, logind `PrepareForSleep` delay inhibitor.
- `caldera-io`: E-core `io_uring` (`SINGLE_ISSUER | DEFER_TASKRUN | COOP_TASKRUN`, never `SQPOLL`), `O_DIRECT` reader, `HostMmapBuffer` and `MmapBlob` OS-backed buffers (`MADV_DONTDUMP | MADV_DONTFORK`), FlatCake prefix parking store. Never `mmap` an `O_DIRECT` ZFS file.
- `caldera-cuda`: dynamic `dlopen` (`libcuda.so.1`, `libnvrtc.so`), load-time NVRTC JIT across 9 lazy `KernelPackId` packs (`CoreDense`, `Mistral5`, `Qwen4`, `MuseGlimmer`, `Vision`, `Aux`, `Sm89`, `Sm89Moe`, `DeepSeekV4`) with `$XDG_CACHE_HOME/caldera/cubin` cache, primary `CUcontext` (`CU_CTX_SCHED_BLOCKING_SYNC`), `NvrtcGemmBackend` (FP8/BF16/MXFP4/NVFP4), segmented CUDA Graphs, `SideStreamForkJoin`, PDL (`griddepcontrol`), two-sided `256 MiB` VMM arena via `VramBroker`, fine-grained `32 MiB` LFU `HostVmmExpertStore` (`MADV_DONTDUMP | MADV_DONTFORK`, buddyinfo-gated THP). Zero `#ifdef SM89` inside SM120 kernels.
- `caldera-cpu`: pure-Rust `std::arch::x86_64` AVX2+FMA+AVX-VNNI / AVX-512 (BF16/F16/MXFP4 matmul and sparse down) cold-expert matvec and CPU backend (`CpuComputePool`, KVM-aware futex wait), unified `SharedMoeBell` pinned strictly inside allowed CPUs, `UMWAIT C0.2` / `MWAITX` with futex escalation.
- `caldera-formats`: zero-conversion `Safetensors`, single-file and multi-shard `GGUF`, `.basalt`, `.abl4`/`.abl2`, dense LoRA, and DeepSeek V4.1 `EXL3` / `Engram` readers with checked bounds/arithmetic. Never pack an expert across a `32 MiB` host chunk boundary.
- `caldera-kv`: `BLAKE3` Hybrid Prefix-DAG (Paged KV + state checkpoints) and Inclusive Decaying-LFU VRAM expert cache.
- `caldera-models`: `Mistral-5-Nano`, `Qwen4-35B-A3B` (STQ + Vision + DFlash-2), `MuseGlimmer-1.5-30B` (NVFP4 + Vision + DFlash-2), `DeepSeek-V4.1-Flash` (EXL3 + DSpark + Vision + Engram + CUDA graphs), `DenseGqa`, `HybridMoeGgufModel`, and `Aux` (embeddings + reranker) plus shared `common/` utilities (`HostTokenEmbd` pinned/demand-LRU, `BasaltDiskFallback`, `common/vision/{mod,mistral5,qwen3_vl}.rs` with on-demand encoders, and `common/profile.rs` `ModelProfileDetail`).
- `caldera-codec`: `tokenizers`, `minijinja`, `llguidance` (lazy trigger activation, grammar cache), `ChatCodec`, streaming tool/think parsers (`active_think_close_tag`), 8-token `Ngram4Index` suffix lookup, and cycle-predicting loop breaker.
- `caldera-core`: unified `DaemonRuntime`, priority-preemptive N-slot (`--max-running 1..=8`) continuous batching engine, v3 prefix parking store (including pre-`<think>` checkpoints), speculative cascade gate, NVML/RAM/sleep lifecycle, `Sampler`.
- `caldera-server`: OpenAI (`/v1/chat/completions`, `/v1/embeddings`), Anthropic (`/v1/messages`), Rerank (`/v1/rerank`, `/rerank`), metadata-only `/v1/control/*`, and embedded monitoring Web UI (`crates/caldera-server/web/`).
- `caldera-oracle`: layer-by-layer hidden-state and logit parity harness + `caldera bench --json`.
- `caldera-cli`: single binary (`caldera serve | bench | oracle | inspect`), multi-model `ModelRegistryService`, and `AuxModelsHost`.

## Detailed Guides (`docs/dev/`)

Read the relevant guide before editing kernels, adding architectures, or running verification:

- [docs/dev/architecture.md](docs/dev/architecture.md): memory lifecycle, VMM slabs, stream topology, `SharedMoeBell` and `Drop` invariants, adaptive RAM/PSI, Web UI privacy contract.
- [docs/dev/sm120-kernels.md](docs/dev/sm120-kernels.md): SM120 laptop roofline math, `local=0B` register-spill rules, PDL/WAR barriers, `cuobjdump` audit.
- [docs/dev/adding-a-model.md](docs/dev/adding-a-model.md): step-by-step playbook for bringing up a new model family cleanly with full perf and parity.
- [docs/dev/testing-and-verification.md](docs/dev/testing-and-verification.md): test tiers, CUDA 13.4 `compute-sanitizer` exact commands, `CALDERA_TEST_*` fixtures, `model_matrix.py`, adversarial checklist.

## Hard Rules

- **Fix shared infrastructure globally; patch a model only when 100% model-specific**: patch inside a model crate/directory only when you are 100% certain the bug is specific to that model architecture and cannot occur on other models. Whenever there is any doubt, or the bug affects or can recur on other models (VMM/slabs `BrokeredVmmArena`, memory brokers `VramBroker`/`HostMemoryBroker`, two-sided arena management `caldera-models/src/common/arena_host.rs`, KV/prefix parking, scheduler/driver, codec/server), fix it once in the shared layer and delegate from model files.
- **Keep `#![forbid(unsafe_code)]` on all 7 upper crates**: `caldera-formats`, `caldera-kv`, `caldera-codec`, `caldera-models`, `caldera-core`, `caldera-server`, `caldera-cli`. `unsafe` stays quarantined inside the 4 lower crates (`caldera-hal`, `caldera-io`, `caldera-cpu`, `caldera-cuda`).
- **Never store multi-MiB evictable caches in raw heap `Vec<u8>`**: evictable host RAM pools (`HostVmmExpertStore`, `V3PagedPrefixStore` `PrefixRam`, pinned weight slabs) MUST live in explicit `mmap`-backed buffers (`HostMmapBuffer` / `MmapBlob`) so eviction returns physical pages to the kernel and cgroup immediately via `munmap`/`MADV_DONTNEED`. Never rely on glibc `malloc` for multi-MiB cross-thread caches (its dynamic `M_MMAP_THRESHOLD` climbs to `32 MiB` and traps freed `64 MiB` sub-heaps in RSS); keep `HostAllocator` (`tikv-jemallocator` with `muzzy_decay_ms:0`) active in `caldera-cli` and stream large disk reads/writes without full-buffer temporary copies.
- **Zero silent error swallowing**: never match `Err(_)` on engine/CUDA/IO failures without logging the concrete error string (metadata only, no prompt/output text).
- **Zero code comments** in `.rs` and `.nix` files (`//`, `/*`, `#` outside Nix directives/shebangs).
- **Zero local paths or hostnames** in the repository: test fixtures come only from `CALDERA_TEST_*` environment variables (skip cleanly if unset).
- **Zero runtime tuning environment variables**: hardware self-configures via `HardwareCaps`; policy flags use `--kebab-case` or JSON config.
- **Zero external cuBLAS, C++, CMake, or CUTLASS**: all GPU math compiles through `libnvrtc`.
- **Gate GPU features by `GpuCaps`, never by raw `is_sm120()` or `cc_major == 12`**: query `rt.caps()` (`tc_sm80`, `fp8_tc`, `pdl`, `tma`, `l2_hints`, `mxfp_block_tc`) and `rt.pdl_arg(...)` in `caldera-cuda`, `caldera-models`, and `caldera-core`; `checks.x86_64-linux.hygiene` rejects raw SM120 checks outside `caldera-cuda` capability probing.
- **Zero mid-step host syncs and zero busy-spin**: `CU_CTX_SCHED_BLOCKING_SYNC`, `CU_EVENT_BLOCKING_SYNC | CU_EVENT_DISABLE_TIMING`, `UMWAIT C0.2`/`MWAITX <= 20 us` escalating to `futex`, never `SQPOLL`.
- **Step 0 roofline and release verification**: every new GPU or CPU kernel must hit its roofline floor, verify `local = 0B` (`CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES = 3`), and pass all 4 CUDA 13.4 `compute-sanitizer` tools (`memcheck`, `racecheck`, `initcheck`, `synccheck`) with 0 errors/hazards before merge. Always invoke `compute-sanitizer --tool racecheck` per test (`--exact <test>`) on multi-test oracle/model binaries so NVIDIA's `racecheck` shared-memory tracker frees host RAM between tests instead of accumulating tens of GiB in one process.
- **Public gates**:
  - `nix develop -c cargo fmt --all -- --check`
  - `nix develop -c cargo clippy --workspace --all-targets -- -D warnings`
  - `nix develop -c cargo test --release --workspace -- --test-threads=1`
  - `nix build .#checks.x86_64-linux.hygiene`
