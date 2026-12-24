# caldera

[![License: MITNC-1.1](https://img.shields.io/badge/License-MITNC--1.1-red.svg)](https://github.com/the-shop/mitnc/blob/v1.1/LICENSE)

Single-process pure-Rust CUDA inference engine targeting NVIDIA Blackwell SM120 (RTX 5090 Laptop 24 GiB) with zero C++, CMake, CUTLASS, or `libcublasLt` dependencies.

## Features

- **Model families**: Mistral-5-Nano (MXFP4 + Gated DeltaProduct + NoPE Sparse MQA + 3-token MTP + Pixtral Vision), Muse-Glimmer-1.5-30B (NVFP4 + NVFP4 global KV + FarKv spill + DFlash-2 + UBTree verify + Vision), Qwen4-35B-A3B (STQ + GDN/QSA + DFlash-2 + Vision).
- **Zero-idle-VRAM aux endpoints**: GGUF embeddings (`/v1/embeddings`) and reranker (`/v1/rerank`, `/rerank`) resident in pinned host RAM.
- **Multi-model registry daemon**: `caldera serve --config <caldera.json>` routes OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages`) requests by model id, drains in-flight requests, parks prefix state to XFS, swaps LLMs in-process, and unloads idle models for D3cold.
- **Runtime adapters and structured outputs**: hot-swap refusal projection (`--abl-proj`), dense LoRA (`--lora`), unordered JSON schema and combined tools+schema grammar masking via `llguidance`.

## Quick Start

```bash
nix build .#caldera
./result/bin/caldera serve --config caldera.json
```

## License

Licensed under the [MIT + No Capture License (MITNC-1.1)](LICENSE) (`SPDX-License-Identifier: LicenseRef-MITNC-1.1`).
