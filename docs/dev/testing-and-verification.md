# Testing and Verification Guide

## 1. Test Tiers

### Tier 1: Fast Deterministic Gate (No Weights, No GPU Required for Core Crates)
```bash
nix develop -c cargo fmt --all -- --check
nix develop -c cargo clippy --workspace --all-targets -- -D warnings
nix develop -c cargo test --release --workspace --lib -- --test-threads=1
nix build .#checks.x86_64-linux.hygiene
```
Includes unit tests, `caldera-formats` malformed-input and multi-shard GGUF tests, `proptest` state-machine fuzzing (`Arena`, `VMM`, `KV`, `GDP`, `PrefixStore`, `Parser`/`Grammar`, `Registry`/`SleepGate`), `HostVmmExpertStore` `ChunkState::Evicting` / LFU tests, `RamBudgetController` instantaneous PSI / `inactive_file` / ZFS ARC metadata / `!burst_suppressed` tests, `vram_pressure` poll-epoch refund & cooldown tests, `CpuComputePool` (`CALDERA_CPU_THREADS` / `is_hypervisor()`) tests, and `MoeBell` worker-panic unwind tests.

### Tier 2: Full Workspace Integration & Differential Oracle (Synthetic Weights on GPU & CPU)
```bash
nix develop -c cargo test --release --workspace -- --test-threads=1
```
Key integration suites across the workspace:
- `caldera-cuda`:
  - `gpu_parity`, `mistral5_gpu_parity`, `nvfp4_dflash_parity`, `qwen4_stq_parity`, `deepseek_v4_parity`, `stage_b_foundation`, `mistral5_microbench`
  - `sm89_parity`: Ada `KernelPackId::Sm89` dense attention, quantized GEMV/GEMM, and `LOCAL: 0B` checks
  - `sm89_moe_parity`: Ada `KernelPackId::Sm89Moe` GDN, QSA, Hyper-Connections, PLE, NextN MTP, and MoE kernel parity
- `caldera-models`:
  - `dense_gqa_parity`: `DenseGqaModel` prefill/decode/graph, sliding window, V3 prefix park, N-slot (`B=1..N`), shrink/regrow, and warm-RAM standby parity
  - `sm89_hybrid_moe_parity`: `HybridMoeGgufModel` multi-shard GGUF, GDN/QSA/GQA/PLE/MTP, multimodal M-RoPE, V3 parking, and verify rollback parity
  - `auxmodels_parity`: embedding and reranking aux models (GPU and CPU AVX-512/NEON/scalar paths)
  - `cpu_backend_parity`: `CpuDenseGqaBackend` and `CpuComputePool` parity (honors `CALDERA_CPU_THREADS` for deterministic thread caps)
  - `vision_parity`: `Qwen3VlVisionEncoder` and non-square vision grounding parity
  - `mistral5_oracle`, `muse_glimmer_oracle`, `qwen4_oracle`: SM120 synthetic differential oracles (`B=1`, `B=2`, `shrink_vram_vmm`, rewind/CoW, speculative verify, `use_vhead` vs exact `lm_head`)
- `caldera-cli` & `caldera-server`:
  - `cpu_backend_e2e`, `e2e_gpu`, `mistral5_e2e`, `integration`

To bound CPU thread count during deterministic CPU parity runs or inside small VMs:
```bash
CALDERA_CPU_THREADS=4 nix develop -c cargo test --release -p caldera-models --test cpu_backend_parity -- --test-threads=1
```

### Tier 3: All 4 CUDA 13.4 `compute-sanitizer` Tools
Always place `--` BEFORE the test binary path (`-- "$TEST_BIN" --test-threads=1 ...`) so `compute-sanitizer` forwards all Rust test flags to the binary rather than parsing them itself (never place `--` after `$TEST_BIN`, or libtest treats `--` as a test name filter).

```bash
TEST_BIN=$(nix develop -c cargo test --release -p caldera-models --test mistral5_oracle --no-run --message-format=json \
  | jq -r 'select(.executable != null) | .executable' | tail -n1)

for tool in memcheck initcheck synccheck; do
  nix develop -c compute-sanitizer --tool "$tool" --error-exitcode 1 -- \
    "$TEST_BIN" --test-threads=1
done

for t in $("$TEST_BIN" --list | awk '/: test$/ {sub(/:$/, "", $1); print $1}'); do
  [ "$t" = "synthetic_mistral5_mtp_1m_context_over_12k" ] && continue
  nix develop -c compute-sanitizer --tool racecheck --error-exitcode 1 -- \
    "$TEST_BIN" --exact "$t" --test-threads=1
done
```
- **Why `--skip synthetic_mistral5_mtp_1m_context_over_12k`?** Under `racecheck` instrumentation, simulating a 1M context table expands shadow memory beyond 80 GiB host RAM; the regular release test exercises it outside `racecheck`.
- **Always run `racecheck` per test (`--exact <test_name>`) on multi-test oracle/model binaries** (`mistral5_oracle`, `muse_glimmer_oracle`, `qwen4_*`, `deepseek_v4_*`): NVIDIA `racecheck` buffers shared-memory tracking state across all tests in one process and can spike host RAM (`> 50-80 GiB`) or freeze the host when run monotonically across a whole test binary. Running each test in its own `compute-sanitizer --tool racecheck` process frees the tracker between tests.
- **Saturated-broker KV slab crossing tests**: never test `VramShrinkable` only against an under-subscribed `VramBroker`. Always include a regression test that shrinks at least one slab, saturates the broker (`free_physical_slabs == 0`, e.g., holding a `TransientVramLease`), and grows KV across the unmapped slab boundary so `BrokeredVmmArena::remap_slab` and `ensure_two_sided_kv_sbs_mapped` are exercised end-to-end under both release tests and `initcheck`/`memcheck`.
- **For `qwen4_oracle`**: pass `--force-blocking-launches` to `compute-sanitizer` so concurrent stream launches are checked deterministically:
  ```bash
  nix develop -c compute-sanitizer --tool racecheck --force-blocking-launches --error-exitcode 1 -- \
    "$QWEN4_BIN" --test-threads=1
  ```
- **Triaging `CUDA_ERROR_ILLEGAL_ADDRESS` (`Driver(700)`)**: rerun the single failing test with `-- "$TEST_BIN" --exact <test_name>` under `memcheck` so the stack trace points to the exact offending kernel launch rather than a sticky poisoned context from an earlier test.
- **Verify `LOCAL: 0B` across all packs**: every compiled cubin in all 9 packs (`CoreDense`, `Mistral5`, `Qwen4`, `MuseGlimmer`, `Vision`, `Aux`, `Sm89`, `Sm89Moe`, `DeepSeekV4`) must report `0` bytes of local memory (`CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES = 3` in runtime checks and `LOCAL: 0` in `cuobjdump --dump-resource-usage`).

### Tier 4: Real-Weight Matrix (`scripts/model_matrix.py`) and `scripts/perf_gate.py`
Test fixtures are supplied strictly via environment variables (zero hardcoded paths in the repo):

| Env Var | Purpose |
|---|---|
| `CALDERA_TEST_MISTRAL5_MODEL` | Path to Mistral-5 `.basalt` |
| `CALDERA_TEST_MISTRAL5_ABL` | Path to Mistral-5 `.abl4` sidecar |
| `CALDERA_TEST_MISTRAL5_REF` | Reference model dir for vision/oracle parity |
| `CALDERA_TEST_QWEN4_MODEL` | Path to Qwen4 `.basalt` |
| `CALDERA_TEST_QWEN4_ABL` | Path to Qwen4 `.abl2` sidecar |
| `CALDERA_TEST_GLIMMER_MODEL` | Path to MuseGlimmer `.basalt` |
| `CALDERA_TEST_GLIMMER_ABL` | Path to MuseGlimmer abliteration safetensors |
| `CALDERA_TEST_EMBED_MODEL` | Path to GGUF embedding model |
| `CALDERA_TEST_RERANK_MODEL` | Path to GGUF reranker model |
| `CALDERA_TEST_CPU_MODEL` | Path to lightweight GGUF DenseGqa model for CPU/SM89 tests |
| `CALDERA_CPU_THREADS` | Optional positive integer cap on `CpuComputePool` worker threads |

Run the unified 12-scenario matrix against any serve config:
```bash
nix develop -c python3 scripts/model_matrix.py \
  --config /path/to/caldera.json \
  --port 18090 \
  --baseline /path/to/baseline.json
```
Or against an already running server (`--url http://127.0.0.1:18090`), or in CPU-only mode (`--backend cpu`).

## 2. Steady-State Measurement Rules

- **VRAM leak checks**: always run at least 2 warm-up requests before snapshotting `vram_free_mib` so lazy CUDA graph captures, scratch buffers, and kernel caches settle into steady state. Compare steady-state request N vs N+5 (`delta == 0`).
- **Sampling parity gate**: `temp=0.01, top_p=0.95` decode speed MUST stay `>= 0.85 * greedy_tok_s` and `temp=0.7, top_p=0.95` MUST stay `>= 0.65 * greedy_tok_s` (catches pageable logits copies, mutex contention, or slow CPU samplers; tree-speculative models fall back to linear DFlash-2 at higher temperature).
- **Zero silent degradation**: a run fails immediately if logs contain `nvml shrink exhausted`, any `CUDA_ERROR_*`, unhandled 5xx responses, or cross-slot token corruption under multi-slot batching (`--max-running 2..=8`).

## 3. Adversarial Verifier Checklist

Before declaring any stage complete, an independent verifier audits the diff and command outputs:
1. `nix build .#checks.x86_64-linux.hygiene` passes: zero local filesystem paths, zero hostnames/usernames, zero comments in `.rs` and `flake.nix`, zero forbidden external BLAS references, zero external `http://`/`https://` URLs in `crates/caldera-server/web/`, and zero disallowed Unicode typography across source, tests, scripts, and docs.
2. `#![forbid(unsafe_code)]` remains intact on all 7 upper crates (`caldera-formats`, `caldera-kv`, `caldera-codec`, `caldera-models`, `caldera-core`, `caldera-server`, `caldera-cli`), and `0` `#ifdef SM89` directives appear in SM120 kernel sources.
3. No weakened test assertions, no skipped safety checks, no fake `released_bytes`, no stale `nvml_pending_shrink` refund across poll boundaries, no eager slot parking during shrink cooldown/backoff, no unguarded mid-loop async GPU error exits, and no silent error swallowing (`Err(_)` without logging or rollback).
4. Shared-layer hygiene: model-local fixes are allowed only when 100% proven model-specific and non-reproducible on other models; if uncertain or cross-model (VMM, broker, KV/prefix, scheduler, driver, codec, server), the fix MUST live globally in the shared crate/module (e.g., `BrokeredVmmArena::remap_slab`, `common/arena_host.rs`, `common/prefix_park.rs`, `common/moe.rs`, `common/vision.rs`).
5. All 4 `compute-sanitizer` tools (`memcheck`, `racecheck`, `initcheck`, `synccheck`) passed with 0 errors/hazards on the final commit's binaries (not stale pre-edit binaries), and `LOCAL: 0B` holds across all kernel packs including `Sm89` and `Sm89Moe`.
6. `model_matrix.py` passed all 12 scenarios on real weights with baseline comparison recorded.
