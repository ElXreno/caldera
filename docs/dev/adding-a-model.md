# Adding a New Model Architecture to Caldera

Target effort: ~1.5 hours for a new model family without editing core orchestration (`caldera-core`, `caldera-kv`, `caldera-io`, `caldera-server`), achieving full performance and parity on the first pass.

## Step 1: Inspect Weights and Metadata (`caldera inspect`)

1. Run `caldera inspect <model_path>` to dump:
   - Container format (`.basalt`, single-file or multi-shard `.gguf` opened transparently via `GgufFile::open`, or `.safetensors`), architecture name, tensor names, shapes, dtypes, and quantization block layout.
   - Layer topology: total layers, hybrid mixer intervals (full attention vs SWA vs linear/DeltaNet/GDN/GDP/MLA/QSA/HCA), MoE vs dense layers, shared experts, per-layer embeddings (PLE), drafter/MTP/DFlash-2 heads, and vision projector (`mmproj`) geometry.
   - Tokenizer vocabulary, special tokens, and chat/tool template structure.
2. Check if all tensor dtypes already exist in `caldera-formats` (`BF16`, `FP8`, `MXFP4`, `NVFP4`, `Q8_0`, `Q4_K`, `Q6_K`, `IQ4_XS`, `STQ`, etc.). Add checked format parsing only if a genuinely new quantization layout is present. Multi-shard GGUF files (`*-00001-of-0000N.gguf`) are discovered and indexed automatically by `GgufFile::open`.

## Step 2: Build the FP32 CPU Reference (`cpu_ref`) First

Before writing any GPU loader or kernel:
1. Implement a compact, readable FP32 CPU reference forward pass for 1-2 synthetic layers of the target architecture.
2. Verify every mathematical detail against the model specification: RMSNorm epsilon and weight offset (`1 + w` vs `w`), RoPE layout (interleaved vs split-half, partial RoPE dims, 2D/3D M-RoPE), QK-norm order, MoE router softmax/sigmoid + top-k renormalization, activation (`SiLU`/`GeLU`/`ReLU^2`), residual scaling, and logit soft-capping.
3. Confirm single-token and multi-token prefill match exact expectations on deterministic synthetic weights.

## Step 3: Reuse `common/`, Shared Kernel Packs, and CPU/Storage Pools

Do not copy-paste infrastructure from existing models:
- **Device & GEMM**: accept `&CudaRuntime` (or `Arc<CudaRuntime>`), shared `KernelLibrary` / `KernelPackRegistry`, and shared `NvrtcGemmBackend`. Never load a duplicate cubin module inside a model loader.
- **Architecture-isolated kernel packs**: keep SM120 (`sm_120a`/`sm_120f`) sources strictly free of `#ifdef SM89`. Use `KernelPackId::Sm89` (`Sm89Kernels`) and `KernelPackId::Sm89Moe` (`Sm89MoeKernels`) for Ada (`sm_89`) dense and hybrid MoE paths, and native SM120 packs (`CoreDense`, `Mistral5`, `Qwen4`, `MuseGlimmer`, `DeepSeekV4`) for Blackwell paths.
- **Memory & I/O**:
  - Use `TwoSidedSuperblockArena` / `BrokeredVmmArena` and `common/arena_host.rs::ensure_two_sided_kv_sbs_mapped` for VRAM KV-priority remapping.
  - Use `HostVmmExpertStore` (`32 MiB` LFU chunks with `ChunkState::Evicting` and `blocking_sync_copy()` sync before unregister) and `SharedUringDiskFallback` (batched `QD=N` reads + `POSIX_FADV_DONTNEED`) for cold experts.
  - Use `PinnedReadbackBuf` for logits and `RuntimeAdapterSlots` (`alloc_abl4_only` when dense LoRA is unused).
  - Respect compact `<= 9 GiB` GPU budgets (`recommended_sm89_vram_budget_bytes`) when no explicit arena cap is passed, while letting an explicit `max_vram_arena_bytes = Some(...)` override the automatic cap.
- **Prefix Parking**: use `common/prefix_park.rs` (`encode_parked_running_state`, `decode_parked_running_state`, `PagedKvLayerSpan`, `export_paged_kv_pages_staged`, `import_paged_kv_pages_staged`, `validate_restore_page_counts`). Always validate every deserialized coordinate/count (for example rejecting negative `pending_pos3` coordinates) before touching GPU state.
- **MoE & Async Promotion**: use `common/moe.rs` (`poll_and_sync_promotions_common`, `schedule_async_promotions_common`, `register_store_on_shared_bell_with_kind`, `side_stream_overlap_fork_join`, `VramOwnerGuard`, `WarmShadowEvictor`) with RAII pin/event guards.
- **Vision**: reuse `common/vision.rs::Qwen3VlVisionEncoder` (`image` crate decode + antialiased bicubic resize + pinned GPU ViT streaming + `VisionMediaCache` / `VisionEmbeddingCache`). Never hardcode patch/grid constants when metadata exists in the container.
- **Speculative Decoding**: reuse `common/dflash2` or `SpeculativeBackend` (`Chain` / `Tree`), passing stop tokens so speculative bursts never commit past EOS or grammar triggers. Snapshot both trunk and drafter/MTP state before verify and restore the snapshot on any error in verify, commit, or partial-accept replay.
- **CPU Backend**: wire CPU execution through `caldera_cpu::CpuComputePool` so worker counts honor `sched_getaffinity(0)` and `CALDERA_CPU_THREADS` (`>= 1`), and hypervisor/KVM guests automatically use short-spin futex waiting (`is_hypervisor()`).

## Step 4: Implement `ModelTopology` / `ModelBackend`

1. Describe the architecture declaratively:
   - `KvSlotSchema` (`SeparateKV`, `SharedKV`, `MlaLatent`, `CompressedLatent`, `SparseIndexer`, `DrafterKv`).
   - `RunningStateSchema` for recurrent/conv/ring state checkpoints.
   - `PosEncodingKind` (`Linear1D`, `MRoPE3D`, `RelativeTable`).
   - `ExpertLayoutTable` (`Uniform`, `PerLayer`, `PerExpert`).
2. Implement N-slot (`--max-running 1..=8`) per-slot isolation: every mutable per-sequence buffer and host tracker (`attn_pages`, `gpu_bt_pages`, recurrent/indexer states, `mrope_pos3`, `pending_pos3`, `banned_tokens`, `verify_snap`) MUST be indexed by `seq_slot` so concurrent multi-slot batches never cross-contaminate, and `release_gpu` / `reset_seq` MUST zero all per-slot host metadata (including `pending_pos3`).
3. Wire `PrefixParkable` (v3 prefix checkpoints + paged KV), `WarmRamStandby`, and `VramShrinkable` (returning true released bytes, short-circuiting `regrow_vram_bytes` to `Ok(0)` and `has_unmapped_elastic_vram()` to `false` when demoted) from day one.
4. Register the architecture in `PolicyConfig::default_for`, `caldera inspect`, and the model loader dispatch.

## Step 5: Configure `DialectProfile` (Chat, Thinking, Tools, Grammar)

1. Add a data-driven `DialectProfile` describing:
   - Message delimiters and role formatting (preserving exact JSON key order via `serde_json/preserve_order` so multi-turn KV prefix hits stay 100%).
   - Think tags (`<think>`/`</think>` or `[THINK]`/`[/THINK]`), reasoning effort mapping, and trigger behavior.
   - Tool call envelope syntax, argument encoding, and `llguidance` Lark grammar triggers (allowing thinking before forced `json_schema` or tool calls).
2. Add unit and `proptest` streaming parser tests covering literal closing tags inside JSON string arguments, byte-by-byte chunk splits, and aborted/truncated tool calls.

## Step 6: Verification Gates Before Merge

1. **Synthetic Differential Oracle**: `cpu_ref` vs GPU (`B=1`, `B=2..N` via `--max-running 1..=8`, `shrink_vram_vmm`, saturated-broker remap, demote/promote, rewind/CoW, speculative verify + error rollback, `temp=0` and `temp>0`) with zero token divergence, plus `sm_89` / `CpuBackend` (`CALDERA_CPU_THREADS`) parity where applicable.
2. **Kernel Audit**: `LOCAL: 0B` across all new kernels + CUDA 13.4 `compute-sanitizer` (`memcheck`, `racecheck`, `initcheck`, `synccheck`) with 0 errors/hazards.
3. **Fixture Contract**: put real-weight oracle tests behind `CALDERA_TEST_<MODEL>_*` env vars so `cargo test --workspace` skips cleanly when local weights are absent and zero local paths appear in the repo.
4. **End-to-End Matrix**: run `scripts/model_matrix.py` against the model config and verify all 12 scenarios pass (`temp=0.7 >= 0.65 * greedy`, `temp=0.01 >= 0.85 * greedy`, `B=2 > 1.2x B=1`, vision latency & grounding accuracy, disconnect cancel `< 1.5 s`, 0 `nvml shrink exhausted`).
