# caldera

[![License: MITNC-1.1](https://img.shields.io/badge/License-MITNC--1.1-red.svg)](https://github.com/the-shop/mitnc/blob/v1.1/LICENSE)

Single-process pure-Rust LLM inference engine for NVIDIA Blackwell (`sm_120a`/`sm_120f`), Ada Lovelace (`sm_89`), and x86_64 AVX-512/AVX2 CPUs. Zero C++, CMake, CUTLASS, or external BLAS dependencies: all GPU kernels compile at load time through `libnvrtc` and cache to disk.

## Backends

- **NVIDIA Blackwell SM120 (`sm_120a` / `sm_120f`)**: native MXFP4/NVFP4/FP8 Tensor Core kernels, Programmatic Dependent Launch (PDL), segmented CUDA Graphs, overlapped `side_stream` MoE execution, and `256 MiB` VMM slab arenas.
- **NVIDIA Ada Lovelace SM89 (`sm_89`)**: strictly isolated kernel packs (`Sm89` dense + `Sm89Moe` hybrid MoE/GDN/QSA/PLE/MTP), vectorized FP4/Q4_K/Q5_K/Q6_K/Q8_0 matvec, split-K flash attention, compact `<= 9 GiB` VRAM budgeting, and RTD3 D3cold unload on idle.
- **CPU-only (`--backend cpu`)**: pure-Rust `std::arch::x86_64` AVX-512 (BF16/F16) and AVX2+FMA+AVX-VNNI kernels with `CpuComputePool` (`CALDERA_CPU_THREADS`), KVM-aware futex waiting, and zero `dlopen` of `libcuda` or `libnvrtc`.

## Supported Models and Formats

- **Native SM120 MoE and Hybrid Architectures (`.basalt`)**:
  - `Mistral-5-Nano`: MXFP4 MoE, Gated DeltaProduct (GDP), NoPE Sparse MQA (SDSA), 3-token MTP + 8-token suffix lookup, Pixtral Vision.
  - `Muse-Glimmer-1.5-30B`: NVFP4 MoE, NVFP4 global KV cache, FarKv spill, DFlash-2 + UBTree verification, Vision.
  - `Qwen4-35B-A3B`: STQ MoE, GDN/QSA hybrid layers, DFlash-2, Vision.
- **GGUF (Single-File and Multi-Shard) and Safetensors**:
  - `DenseGqa`: runs across SM120, SM89, and CPU backends with sliding-window attention, N-slot batching, and v3 prefix parking.
  - `HybridMoe`: multi-shard GGUF hybrid MoE (GDN/QSA/GQA/PLE/MTP + Vision) targeting SM89 and SM120.
  - `DeepSeek V4.1-Flash` foundation: checked `EXL3` and `Engram` readers in `caldera-formats` plus SM120 `KernelPackId::DeepSeekV4`.
- **Embeddings and Reranking (Aux Models)**:
  - GGUF embeddings (`/v1/embeddings`) and cross-encoder rerankers (`/v1/rerank`, `/rerank`) resident in host RAM.
  - Alongside an active LLM, Aux borrows a single transient `256 MiB` VRAM slab per call and returns it immediately; when no LLM is VRAM-resident, Aux caches GPU weights and releases them after `idle_demote_secs` (120 s) so idle VRAM returns to `0 MiB`. On CPU-only hosts, Aux runs on AVX-512/AVX2.

## Runtime Architecture

- **Multi-model daemon (`caldera serve --config <caldera.json>`)**: routes requests by model ID across `CoResidentVram`, `WarmRam` standby (fast demote/promote), and `Cold` states with shared `VramBroker` slabs and cross-model `GpuScheduler`.
- **N-slot continuous batching (`--max-running 1..=8`)**: priority-preemptive scheduling between interactive and background slots with strict per-slot isolation and clean cancellation on client disconnect, UI cancel, or `SIGTERM`.
- **Adaptive host RAM and VRAM management**:
  - `HostMemoryBroker` monitors `/proc/meminfo`, cgroup v2 `memory.current` minus `inactive_file`, kernel PSI (`/proc/pressure/memory`), and reclaimable ZFS ARC metadata, evicting tiers progressively (`PrefixRam`, `WarmRamStandby`, `32 MiB` LFU `HostVmmExpertStore`).
  - `SharedUringDiskFallback` serves cold-expert cache misses via batched `io_uring` `O_DIRECT` reads without `SQPOLL`.
  - `NvmlVramWatcher` guards live free VRAM headroom and coordinates shrink/regrow across co-resident engines; `SleepMonitor` integrates with systemd-logind `PrepareForSleep`.
- **Prefix caching and parking**: BLAKE3 Hybrid Prefix-DAG in RAM plus atomic v3 FlatCake disk parking (`--park-dir`), including pre-`<think>` checkpoints so follow-up turns after thought stripping keep prefix hits.
- **Decoding, grammar, and adapters**: runtime refusal projection (`--abl-proj`), dense LoRA (`--lora`), `llguidance` JSON schema and tool-call grammar masking, streaming tool/thinking parsers, and cycle-predicting loop breaker (`--loop-breaker`).
- **Safety boundaries**: `#![forbid(unsafe_code)]` on all 7 upper crates (`formats`, `kv`, `codec`, `models`, `core`, `server`, `cli`); `unsafe` is quarantined to 4 lower crates (`hal`, `io`, `cpu`, `cuda`) behind RAII handles.

## HTTP API and Embedded Web UI

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat/completions` | OpenAI-compatible chat completions (streaming, tools, vision, `reasoning_content`, JSON schema) |
| `POST /v1/messages` | Anthropic Messages API (streaming, thinking blocks, tool use, `stop_sequences`) |
| `POST /v1/embeddings` | OpenAI-compatible GGUF embeddings |
| `POST /v1/rerank`, `POST /rerank` | Cross-encoder document reranking |
| `GET /v1/models`, `GET /health` | Configured models and readiness check |
| `GET /v1/control/telemetry` | Strictly metadata-only runtime, VRAM, RAM, and scheduler telemetry |
| `POST /v1/control/models/{id}/{load,demote,unload}` | Explicit per-model lifecycle control |
| `POST /v1/control/idle-release` | Drain active work and release GPU context |
| `POST /v1/control/adapters/{abl4,lora}` | Hot-swap runtime adapters |
| `GET /`, `GET /api/ui/*` | Embedded real-time monitoring Web UI (zero external assets, optional `--web-dir` override, disable ring buffer with `--no-ui-monitor`) |

## Quick Start

Build with Nix:

```bash
nix build .#caldera
```

Inspect detected hardware and model metadata:

```bash
./result/bin/caldera inspect
./result/bin/caldera inspect /path/to/model.basalt
```

Run a multi-model server:

```bash
./result/bin/caldera serve --config caldera.json
```

Run a single model or CPU-only aux server:

```bash
./result/bin/caldera serve --model /path/to/model.basalt --port 8100
./result/bin/caldera serve --backend cpu --embed-model /path/to/embed.gguf --rerank-model /path/to/rerank.gguf --port 8096
```

Run throughput benchmarks or layer-by-layer parity checks:

```bash
./result/bin/caldera bench --model /path/to/model.basalt --prompt-len 128 --gen-len 64 --json
./result/bin/caldera oracle --model /path/to/model.basalt --sequential
```

Run workspace verification gates:

```bash
nix develop -c cargo fmt --all -- --check
nix develop -c cargo clippy --workspace --all-targets -- -D warnings
nix develop -c cargo test --release --workspace -- --test-threads=1
nix build --no-link .#checks.x86_64-linux.hygiene
```

## Developer Documentation

- [AGENTS.md](AGENTS.md): workspace map and non-negotiable engineering rules.
- [docs/dev/architecture.md](docs/dev/architecture.md): memory architecture, VMM slabs, stream topology, adaptive RAM/VRAM, and Web UI privacy contract.
- [docs/dev/sm120-kernels.md](docs/dev/sm120-kernels.md): SM120 roofline math, `LOCAL: 0B` spill rules, PDL/WAR barriers, and SM89 pack isolation.
- [docs/dev/adding-a-model.md](docs/dev/adding-a-model.md): playbook for bringing up a new model family with full parity.
- [docs/dev/testing-and-verification.md](docs/dev/testing-and-verification.md): test tiers, CUDA 13.4 `compute-sanitizer` commands, and `model_matrix.py`.

## License

Licensed under the [MIT + No Capture License (MITNC-1.1)](LICENSE) (`SPDX-License-Identifier: LicenseRef-MITNC-1.1`).
