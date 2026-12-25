# Adding a New Model Architecture to Caldera

Target effort: ~1.5 hours for a new model family without editing core orchestration (`caldera-core`, `caldera-kv`, `caldera-io`, `caldera-server`), achieving full performance and parity on the first pass.

## Step 1: Inspect Weights and Metadata (`caldera inspect`)

1. Run `caldera inspect <model_path>` to dump:
   - Container format (`.basalt`, `.gguf`, `.safetensors`), architecture name, tensor names, shapes, dtypes, and quantization block layout.
   - Layer topology: total layers, hybrid mixer intervals (full attention vs SWA vs linear/DeltaNet/GDP/MLA/HCA), MoE vs dense layers, shared experts, drafter/MTP/DFlash-2 heads, vision projector (`mmproj`) geometry.
   - Tokenizer vocabulary, special tokens, and chat/tool template structure.
2. Check if all tensor dtypes already exist in `caldera-formats` (`BF16`, `FP8`, `MXFP4`, `NVFP4`, `Q8_0`, `STQ`, etc.). Add checked format parsing only if a genuinely new quantization layout is present.

## Step 2: Build the FP32 CPU Reference (`cpu_ref`) First

Before writing any GPU loader or kernel:
1. Implement a compact, readable FP32 CPU reference forward pass for 1-2 synthetic layers of the target architecture.
2. Verify every mathematical detail against the model specification: RMSNorm epsilon and weight offset (`1 + w` vs `w`), RoPE layout (interleaved vs split-half, partial RoPE dims, 2D/3D M-RoPE), QK-norm order, MoE router softmax/sigmoid + top-k renormalization, activation (`SiLU`/`GeLU`/`ReLU^2`), residual scaling, and logit soft-capping.
3. Confirm single-token and multi-token prefill match exact expectations on deterministic synthetic weights.

## Step 3: Reuse `common/` and Shared Kernel Packs

Do not copy-paste infrastructure from existing models:
- **Device & GEMM**: accept `&CudaRuntime` (or `Arc<CudaRuntime>`), shared `KernelLibrary` / `KernelPackRegistry`, and shared `NvrtcGemmBackend`. Never load a duplicate cubin module inside a model loader.
- **Memory & I/O**: use `TwoSidedSuperblockArena` (or `BrokeredVmmArena`), `HostVmmExpertStore`, `DirectUringReader`, `PinnedReadback` for logits, and `RuntimeAdapterSlots` (`alloc_abl4_only` when dense LoRA is unused).
- **MoE & Async Promotion**: use `caldera_models::common::moe` (`poll_and_sync_promotions_common`, `schedule_async_promotions_common`, `side_stream_overlap_fork_join`) with RAII pin/event guards.
- **Vision**: reuse `common/vision.rs` (`image` crate decode + antialiased bicubic resize + pinned double-buffered GPU ViT streaming inside borrowed scratch/arena memory). Never hardcode patch/grid constants when metadata exists in the container.
- **Speculative Decoding**: reuse `common/dflash2` or `SpeculativeBackend` (`Chain` / `Tree`), passing stop tokens so speculative bursts never commit past EOS or grammar triggers.

## Step 4: Implement `ModelTopology` / `ModelBackend`

1. Describe the architecture declaratively:
   - `KvSlotSchema` (`SeparateKV`, `SharedKV`, `MlaLatent`, `CompressedLatent`, `SparseIndexer`, `DrafterKv`).
   - `RunningStateSchema` for recurrent/conv/ring state checkpoints.
   - `PosEncodingKind` (`Linear1D`, `MRoPE3D`, `RelativeTable`).
   - `ExpertLayoutTable` (`Uniform`, `PerLayer`, `PerExpert`).
2. Implement the core primitives cleanly with per-slot isolation (every mutable per-sequence buffer, including `mrope_pos3`, `banned_tokens`, and `verify_backup`, MUST be indexed by `seq_slot` so `B=2` never cross-contaminates).
3. Wire `PrefixParkable` (v2/v3 prefix checkpoints + paged KV) and `VramShrinkable` (returning true released bytes, never a fabricated nonzero number) from day one.
4. Register the architecture in `PolicyConfig::default_for`, `caldera inspect`, and the model loader dispatch.

## Step 5: Configure `DialectProfile` (Chat, Thinking, Tools, Grammar)

1. Add a data-driven `DialectProfile` describing:
   - Message delimiters and role formatting (preserving exact JSON key order via `serde_json/preserve_order` so multi-turn KV prefix hits stay 100%).
   - Think tags (`<think>`/`</think>` or `[THINK]`/`[/THINK]`), reasoning effort mapping, and trigger behavior.
   - Tool call envelope syntax, argument encoding, and `llguidance` Lark grammar triggers (allowing thinking before forced `json_schema` or tool calls).
2. Add unit and `proptest` streaming parser tests covering literal closing tags inside JSON string arguments, byte-by-byte chunk splits, and aborted/truncated tool calls.

## Step 6: Verification Gates Before Merge

1. **Synthetic Differential Oracle**: `cpu_ref` vs GPU (`B=1`, `B=2`, `shrink_vram_vmm`, rewind/CoW, speculative verify, `temp=0` and `temp>0`) with zero token divergence.
2. **Kernel Audit**: `local = 0B` across all new kernels + CUDA 13.4 `compute-sanitizer` (`memcheck`, `racecheck`, `initcheck`, `synccheck`) with 0 errors/hazards.
3. **Fixture Contract**: put real-weight oracle tests behind `CALDERA_TEST_<MODEL>_*` env vars so `cargo test --workspace` skips cleanly when local weights are absent and zero local paths appear in the repo.
4. **End-to-End Matrix**: run `scripts/model_matrix.py` against the model config and verify all 12 scenarios pass (`temp=0.7 >= 0.85 * greedy`, `B=2 > 1.2x B=1`, vision latency & grounding accuracy, disconnect cancel `< 1.5 s`, 0 `nvml shrink exhausted`).
