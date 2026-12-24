# caldera - Repo Guide

## Architecture

Single-process pure-Rust LLM inference engine targeting Blackwell SM120 (RTX 5090 Laptop 24 GiB) with optional isolated SM89 fallback.

## Crate Ownership Boundaries (for parallel agents)

- `caldera-hal`: `<5 ms` `HardwareCaps`, `/proc/meminfo` & `zfs_2_4-arclru` (`alpha = 0`) RAM guard, NVML external VRAM headroom watcher, CPU affinity (`CPU 0` host + `8-23` E-cores on RTX 5090 Laptop), `WAITPKG` `UMWAIT C0.2` / `MWAITX`.
- `caldera-io`: dedicated E-core `io_uring` (`SINGLE_ISSUER | DEFER_TASKRUN | COOP_TASKRUN`, NEVER `SQPOLL`), `O_DIRECT`, dual-registered `256 MiB` staging ring, FlatCake XFS prefix parking. Never `mmap` a ZFS file opened with `O_DIRECT`.
- `caldera-cuda`: dynamic `dlopen` (`libcuda.so.1`, `libnvrtc.so`, `libcublasLt.so`), load-time `libnvrtc` JIT (`sm_120f`/`sm_120a`) with on-disk PTX/CUBIN cache (`$XDG_CACHE_HOME/caldera/ptx`), primary `CUcontext` (`CU_CTX_SCHED_BLOCKING_SYNC`), `QMMA.SF.16832.F32` full-rate FP8 (`scale = 0x7f7f7f7f`), native `m16n8k64.mxf4`, segmented CUDA Graphs + `SideStreamForkJoin` + PDL (`griddepcontrol`), two-sided superblock VRAM arena (`256 MiB` outer VMM slabs, `cuMemcpyDtoDAsync` boundary shift), chunked `128 MiB` `mmap` (`MADV_DONTDUMP | MADV_DONTFORK`, buddyinfo-gated `MADV_HUGEPAGE`) + `cuMemHostRegister(PORTABLE)` host store, `GemmBackend` trait (`CublasLtGemmBackend` in v0, `NvrtcTmaGemmBackend` in M0.4). Zero `#ifdef SM89` inside `sm_120a`/`sm_120f` kernels.
- `caldera-cpu`: pure Rust `std::arch::x86_64` AVX2 + FMA + AVX-VNNI cold-expert matvec on E-cores `8-23` (Q8_0 `W_up` + sparse col-major `W_down` skipping zero `relu2` columns), optional Zen 4 AVX-512 dispatch.
- `caldera-formats`: zero-conversion `Safetensors` + `GGUF` readers restricted to `BF16`, `FP8 (E4M3)`, `MXFP4 / NVFP4`, `Q8_0`, plus thin `.basalt` and `.abl4` readers. Never pack an expert across a `128 MiB` / `1 GiB` host chunk boundary.
- `caldera-kv`: `BLAKE3` Hybrid Prefix-DAG (Paged KV blocks + exact `Gated DeltaProduct` `S_t` checkpoints) and `Inclusive Decaying-LFU` VRAM expert cache (ranked profile seeding, `looks = 0` untouched immediate eviction, `half_life = 256`, `K_CLAIMS_PER_ROW = 128`, skip rejected speculative draft tokens, separate decode-only telemetry, 0 bytes D2H swap, async `copy_stream` H2D promotion).
- `caldera-models`: `Model` trait, Dense/GQA (Llama/Qwen) for Milestone 0.1, Mistral-5-Nano (`32x Gated DeltaProduct + 8x NoPE Sparse MQA + 512E MXFP4 + 3-token MTP + abl4`) for Milestone 0.2.
- `caldera-codec`: `tokenizers` + `minijinja` + `llguidance` (pinned to P-cores `0-7`, lazy trigger-tag activation), `ChatCodec` trait, flat `4-gram` hash table (`20 MiB`, `20 ns`), conservative AND-gate Loop Breaker.
- `caldera-core`: `Priority-Preemptive B=1` scheduler + optional background `B=2`, Cascade MoE Utility Gate (per-request reset, real baseline `d1`), hot-swap `abl4` / dense LoRA, eager-mode debug taps (`0.00%` prod overhead).
- `caldera-server`: strictly spec-compliant OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages`) SSE plus local `/v1/control/*` (metadata-only telemetry, never log private prompt/output text).
- `caldera-oracle`: layer-by-layer hidden-state and logit parity harness + `caldera bench --json`.
- `caldera-cli`: single binary (`caldera serve | bench | oracle | inspect`).

## Performance-First & Roofline Gates

Every new kernel, model path, or subsystem MUST be designed for target hardware speed on the first pass (no naive v1 placeholders merged to `main` for later perf sprints):

- **Step 0 roofline before coding**: compute exact byte traffic and FLOPs for the target op, pick the final memory layout, chunking, and stream topology up front, and inspect reference implementations when available (`basalt`, `llama-cpp`) to avoid already-solved traps.
- **Blocking microbench threshold**: every new GPU or AVX2/AVX-VNNI kernel MUST ship with a release microbench and hit its roofline floor before merge (`>= 65%` of `896 GB/s` GDDR7 for bandwidth-bound kernels, `>= 50%` of measured SM120 peak TFLOPS for compute-bound kernels, `local = 0B` spill). Below floor = verifier FAIL.
- **Zero mid-step host syncs**: decode, draft, and verify paths MUST NOT insert per-layer host-GPU roundtrip syncs (`cuEventSynchronize` inside the layer loop) when a single CUDA graph, device-side token/embedding chain, or mapped pinned doorbell ring can execute the step.
- **Default stream concurrency**: overlap independent branches (e.g. routed MoE on `side_stream` vs mixer/shared-expert on `compute_stream`, and layer `l+1` H2D on `copy_stream` vs layer `l` compute) from the initial implementation, verified hazard-free by `racecheck`.
- **Zero needless D2H on `compute_stream`**: never copy full intermediate activations back to host when only compact CPU-routed subsets are needed (0 bytes D2H when CPU tasks == 0).
- **Multilingual & real-traffic perf gate**: every decode/draft optimization MUST be validated on both EN and RU prompts (`ctx=1048576`, `kv=fp8`, `runtime abl4 projection`), 8K long-context prefill+decode, and concurrent `B=2` - never trust synthetic single-language micro-prompts alone.
- **Fast test loop**: keep `nix develop -c cargo test --workspace -- --test-threads=1` under ~65 s warm without weakening or skipping any assertion.

## Hard Rules

- Zero code comments in Rust and Nix files.
- Zero tuning environment variables: hardware self-configures via `HardwareCaps`; policy/quality flags are `--kebab-case`.
- Zero busy-spin: `CU_CTX_SCHED_BLOCKING_SYNC` + `CU_EVENT_BLOCKING_SYNC | CU_EVENT_DISABLE_TIMING` per token; `UMWAIT C0.2` (`<= 20 us` escalating to `futex`) only for active intra-layer CPU+GPU handoff; zero `SQPOLL`.
- Every new GPU kernel MUST pass CUDA 13.4 `compute-sanitizer --tool memcheck` (0 errors) AND `--tool racecheck` (0 hazards), `local = 0B`, and `caldera-oracle` parity before merge.
- No C++ / CMake / CUTLASS dependencies in this repo.
- Run tests in Nix devShell: `nix develop -c cargo test --workspace -- --test-threads=1`.
