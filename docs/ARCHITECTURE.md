# Hypercube GPU Core — Architecture Specification (v8.0)

## 1. Bindings Contract (Group 0)

All compute shaders compiled by `KernelCompiler` share the Group 0 layout:

| Binding | Identifier | Address Space | WGSL Type | Role |
| :---: | :--- | :--- | :--- | :--- |
| **0** | `main_pipe` | `storage, read_write` | `array<f32>` | Standard per-chunk field storage (all standard faces, slots, and components). |
| **1** | `sync_pipe` / `reduction_partials` / `reduction_results` | `storage, read_write` | `array<atomic<i32>>` or `array<f32>` | Atomic faces in `Simulation` mode; per-workgroup partial sums or CAS results in `Reduction` mode. |
| **3** | `control_pipe` | `storage, read_write` | `array<f32>` or `array<atomic<i32>>` | Shared global variables (`@global`, workflow `reduce` target globals). Mixed `f32`/`atomic_f32` globals use atomic load/store automatically. |
| **4** | `uniforms` | `uniform` | `Uniforms` | Constant-cache `vec4`-packed metadata (grid dims, strides, `t`, `tick`, params, parity slot offsets, topology roles). |

## 2. Memory & Hybrid Storage (`MasterBuffer` / `MemoryLayout`)

- **VRAM-First**: No full-grid CPU mirror (`HostMemory`) is allocated during pure GPU simulation, seeding, rendering, or direct face I/O (`writeFace` / `readFace`).
- **Hybrid Storage (`packed` | `sharded` | `auto`)**:
  - `packed`: Single `GPUBuffer` holding all chunks sequentially.
  - `sharded`: 1 `GPUBuffer` per chunk; selected automatically under `storageMode: 'auto'` when `standardByteLength` exceeds `min(maxBufferSize, maxStorageBufferBindingSize)`.
- **Direct Streaming I/O**: `writeFace` uploads chunk-by-chunk via `writeFaceSlice`; `readFace` reads chunk-by-chunk through a 1-chunk staging buffer (`strideFace * 4` bytes) under a `try/finally`-guarded lock.
- **L1/L2 Alignment**: Rows are 16-float aligned (`strideRow`); 3D power-of-2 slices add anti-aliasing row padding (`sliceSize`) to avoid cache set conflicts across `z ± 1`.
- **Typed Faces**: `scalar`/`f32`, `f16x2` (`pack2x16float`, 2 fields per 32-bit word), `f16x4`, `u32`, `i32`, `vec2`/`vec3`/`vec4`/`vector`/`tensor`/`tensor3D`, `atomic_i32`/`atomic_u32`/`atomic_f32`.

## 3. Execution & Parity (`UniformRing` / `ComputeGraph`)

- **Multi-Parity Ring**: `UniformRing` computes `parityPeriod = lcm(numSlots)` across all faces (supports single-slot, ping-pong `2`, and triple-buffered `3` simultaneously). Frame `p` encodes slot pointers for `tick % parityPeriod === p`.
- **Single Execution Plan**: `ComputeGraph` compiles one `CompiledPass[][]` table per parity slot (`clear_global`, `compute`, `sync`, `reduce_gpu`, `reduce_cpu`) reused by both batched (`N` ticks in 1 `GPUCommandEncoder`) and per-tick (`uniforms.t`/`tick` or CPU readback) execution via `UniformRing.syncTickFrame`.
- **Workflow Validation at Construction**: `DataContract.validateWorkflow()` rejects `frequency > 1` on `compute` steps when ping-pong faces exist and on `sync` steps when `ghosts > 0` or ping-pong is active, preventing slot desynchronization and stale ghost cells.
- **Workgroup Sizing & Per-Entry-Point Bindings**: Default 2D workgroups are capped at `16×16` (`256` threads) and 3D at `8×8×4` (`256` threads). `KernelCompiler` parses each entry point's declared `@workgroup_size(...)` (CSP-safe arithmetic parser, validated against `device.limits`) so dispatch counts always match shader declarations, and scopes `usesGlobals`/`usesAtomics` to each entry point's reachable call graph to match WebGPU `layout: 'auto'`.
- **Built-In Verification (`SimulationVerifier`)**: `engine.verify()` checks NaN/Inf/divergence with exact `explodedAtTick`, conserved quantity drift, and optional 2-resolution convergence via `samplePoints()`.

## 4. Boundary Conditions & Halo Exchange

- **Single Source of Truth**: `resolveBoundarySide(boundaries, faceName, side)` and `resolveBoundaryRule(side, component)` in `src/topology/VirtualGrid.ts` define all boundary semantics for both:
  - **Axial GPU Halo Sync (`ghosts > 0`)**: `GpuBoundarySynchronizer` runs strictly disjoint stages (`X -> Y -> Z`) so physical corners and mixed BCs (e.g. `wall` X + `periodic` Y) and per-face `periodic` overrides resolve without read-write or write-write GPU data races.
  - **Zero-Ghost Inline Accessors (`ghosts === 0`)**: `WgslInlineBoundaryBlock` emits branchless/compact `read_bc_<face>(ix, iy[, iz])` directly in the compute shader.
- **`wall` vs `neumann`**: `wall` applies antisymmetric reflection (`factor = -1`, intended for no-slip velocity); zero-flux scalar fields (density, pressure) must use `neumann 0` or `symmetry` (`factor = +1`).

## 5. Same-GPU Deterministic 2-Pass Reduction (`Reduction`)

- **Pass 1**: Default sum kernels (`Reduction.buildDefaultSumKernel`) run 1D `@workgroup_size(256, 1, 1)` with 8 coalesced elements per thread (`dispatch: { mode: 'flat1d', elementsPerThread: 8 }`, no magic comment protocol), writing per-workgroup partial sums into `reduction_partials`.
- **Pass 2 (In-Loop `targetGlobal`)**: `FINALIZE_REDUCE_WGSL` (`@workgroup_size(256)` fixed-order SRAM binary tree, zero atomics) writes directly into `gpuGlobalBuffer` inside the same batched `GPUCommandEncoder` (zero GPU→CPU→GPU round-trip).
- **On-Demand Host Readback (`sumField`)**: Maps `partials` once and sums in IEEE-754 `Float64Array` on CPU.
- **Determinism Scope**: Reproducible bit-for-bit across runs on the same GPU/driver; cross-vendor GPU bit-exactness is not guaranteed due to driver FMA/rounding differences.
