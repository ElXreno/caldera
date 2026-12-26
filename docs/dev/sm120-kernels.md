# Blackwell SM120 Kernel Engineering Guide

## 1. Target Hardware Profile (SM120 Laptop / GB203)

Always design SM120 kernels around actual laptop SM120 hardware limits rather than desktop GB202 figures:

- Architecture: `sm_120a` / `sm_120f` (GB203, 82 SMs, 24 GiB GDDR7).
- Memory bandwidth: `896 GB/s` peak GDDR7 (`>= 65%` = `~582 GB/s` blocking floor for memory-bound decode GEMV/KV kernels).
- Power envelope: `~200 W` sustained TDP (thermal/power throttling matters on long compute-bound prefills).
- Tensor Core MMA instructions:
  - FP8 full-rate: `QMMA.SF.16832.F32` (with unit scale `0x7f7f7f7f` when unscaled).
  - Native block-scaled FP4: `mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0` (and NVFP4 `scale_vec::4X` with `ue4m3`).
- Shared memory per SM: up to `100 KiB` dynamic SMEM when opted in via `cuFuncSetAttribute(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, bytes)`.

## 2. Step 0 Roofline Analysis (Before Writing Any Kernel)

Before coding a kernel, compute and record:

1. **Exact byte traffic** (`B_weights + B_kv + B_act_read + B_act_write`) per token or per batch chunk.
2. **Exact FLOPs** (`2 * M * N * K` for GEMM/GEMV, `4 * seq_q * seq_k * n_heads * head_dim` for attention).
3. **Arithmetic intensity** (`FLOPs / Bytes`) vs SM120 ridge point to classify memory-bound vs compute-bound.
4. **Blocking floor**:
   - Memory-bound kernels: `>= 65%` of `896 GB/s` GDDR7.
   - Compute-bound kernels: `>= 50%` of measured SM120 peak TFLOPS at target TDP.
5. **Memory layout and stream overlap**: choose coalesced `128-bit` (`float4`/`uint4`) vectorized layouts and `side_stream`/`copy_stream` overlap up front. Never merge a naive scalar placeholder intending to optimize later.

## 3. Zero Register Spill (`LOCAL: 0B`) Checklist

Every kernel in `caldera-cuda` across ALL 9 kernel packs (`CoreDense`, `Mistral5`, `Qwen4`, `MuseGlimmer`, `Vision`, `Aux`, `Sm89`, `Sm89Moe`, `DeepSeekV4`) MUST compile with `0` bytes of local memory spill (`LOCAL: 0B`).

- **Correct CUDA driver attribute**: query `CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES = 3` (NOT `2`, which is `CONST_SIZE_BYTES`!).
- **Inspect with `cuobjdump`**:
  ```bash
  cuobjdump --dump-resource-usage path/to/kernel.cubin
  ```
  Verify `LOCAL` / `SPILL` is `0` for every entry point across every pack.
- **Avoid dynamic indexing of register arrays**: every local array indexed inside a loop must use `#pragma unroll` with compile-time constant trip counts. If NVRTC cannot statically resolve an index, it spills the entire array to slow local memory.
- **Avoid passing registers by reference to helpers**: use ternary expressions `(a < b ? a : b)` or `fminf`/`fmaxf` instead of `min`/`max` templates taking `const T&`, which can force address-taking and local-memory spills in NVRTC.
- **Cap register pressure cleanly**: bound tile dimensions or use `__launch_bounds__(THREADS, MIN_BLOCKS)` deliberately; never blindly force `__launch_bounds__` if it induces spills.

## 4. Shared Memory, Barriers, and Warp Safety

- **Dynamic SMEM opt-in**: whenever a kernel requests `> 48 KiB` dynamic shared memory, call `set_func_max_dynamic_smem(func, smem_bytes)` before launch or `cuLaunchKernel` returns `CUDA_ERROR_INVALID_VALUE`.
- **WAR (Write-After-Read) barriers**: any shared memory tile reused across loop iterations MUST have a `__syncthreads()` after all threads finish reading the tile and BEFORE any thread overwrites it in the next iteration (otherwise `compute-sanitizer --tool racecheck` reports WAR hazards).
- **No divergent `__syncthreads()`**: never place `__syncthreads()` or warp-wide `__shfl_*_sync(0xffffffff, ...)` inside branches that can diverge across threads in a block/warp (caught by `compute-sanitizer --tool synccheck`).
- **Initialized reads**: always zero-initialize padding lanes, unused KV/MTP layer tables (e.g., `layer_seq`), and reduction accumulators before kernels read them (caught by `compute-sanitizer --tool initcheck`).

## 5. Programmatic Dependent Launch (PDL) Rules

- Kernels participating in SM120 PDL (`griddepcontrol.launch_dependents` / `griddepcontrol.wait`) MUST emit `pdl_launch_dependents()` on EVERY exit path, including early `if (idx >= n) return;` bounds checks. Missing it on an early-return path can stall or serialize dependent launches.
- Never emit `pdl_launch_dependents()` before a kernel finishes producing the output slice read by its dependent grid.

## 6. Path Parity and `KernelPackId::{Sm89, Sm89Moe}` Strict Isolation

- **`M <= 16` vs `M > 16` parity**: whenever a GEMM/GEMV or attention op dispatches to separate decode (`M <= 16`) and prefill (`M > 16`) kernels, unit tests MUST compare both paths on identical inputs (e.g., `M = 1, 2, 4, 16, 17, 32`) against an FP32 CPU reference.
- **Strict SM120 vs SM89 isolation (`0` `#ifdef SM89` in SM120 sources)**:
  - `sm_120a`/`sm_120f` kernel sources (`cuda_src.rs`, `mistral5_src.rs`, `nvfp4_src.rs`, `qwen4_stq_src.rs`, `dflash2_src.rs`, `farkv_src.rs`, `sm120_prefill_src.rs`, `deepseek_v4_src.rs`) stay pure Blackwell with `0` `#ifdef SM89` guards.
  - Ada (`sm_89`) kernels live strictly in isolated kernel packs registered under `KernelPackId::Sm89` (`sm89_src.rs` / `sm89.rs`, dense GQA, split-K flash attention, quantized GEMV/GEMM) and `KernelPackId::Sm89Moe` (`sm89_moe_src.rs` / `sm89_moe.rs`, GDN, QSA, Hyper-Connections, PLE, NextN MTP, MoE routed/shared ops).
  - Both `Sm89` and `Sm89Moe` packs obey the same `LOCAL: 0B`, racecheck/initcheck/synccheck, and FP32 parity invariants as SM120 packs, and compile via `KernelPackRegistry` only when loaded.
- **NVRTC cache hygiene**: cache keys MUST hash the NVRTC version, compute capability target, compile flags, kernel source, and every included virtual header (`caldera/*.cuh`). Fallback PTX outputs MUST be saved with `.ptx` extension (never `.cubin`), written atomically via `.tmp` + `sync_all()` + rename, and invalidated + recompiled if `cuModuleLoadData` rejects a stale cached binary.
