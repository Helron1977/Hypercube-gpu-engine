# Changelog

## [8.0.0-core] - 2026-12-14
### Architecture & Performance
- **VRAM-First Hybrid Storage (`MasterBuffer` / `MemoryLayout`)**: Lazy `HostMemory` mirror, auto-selected `packed` / `sharded` (1 `GPUBuffer` per chunk) storage, direct chunk-streamed `writeFace` / `readFace` (1-chunk staging buffer, `try/finally`-protected staging lock).
- **Hardware Constant-Cache `UniformRing`**: `var<uniform>` `vec4`-packed ABI with multi-parity ring (`lcm(numSlots)` supporting single-slot, ping-pong, and triple-buffered faces).
- **Unified `ComputeGraph`**: Single compiled `CompiledPass[][]` execution path shared between multi-tick batching (1 `GPUCommandEncoder`) and per-tick execution (`syncTickFrame`), with constructor-time `DataContract.validateWorkflow()` guards rejecting invalid `frequency` on ping-pong `compute` and `sync` stages.
- **Typed Faces**: Native `f16x2` / `f16x4` (`pack2x16float`), `u32`, `i32`, `vec2`/`vec3`/`vec4`, and `atomic_f32` CAS support + IEEE-754 `Float16Codec`.
- **Single-Source Boundary Rules**: `resolveBoundarySide` / `resolveBoundaryRule` shared between axial `X -> Y -> Z` GPU halo exchange (`ghosts > 0`, per-face `periodic` + mixed corners, zero data-race disjoint stages) and zero-ghost inline `read_bc_*` (`ghosts === 0`), supporting both scalar and multi-component (`read_bc_<face>(..., d)`) faces.
- **Deterministic 2-Pass GPU Reduction**: 1D `@workgroup_size(256, 1, 1)` coalesced Pass 1 (8 elements/thread, typed `ReductionDispatchOptions`) + `@workgroup_size(256)` deterministic SRAM binary tree Pass 2 writing directly into `gpuGlobalBuffer` in-batch, plus bit-exact f64 CPU finalization for `sumField()`.
- **Workgroup & Compiler Polish**: Per-pipeline `@workgroup_size` extraction and device-limit validation (eliminating silent Z/2D under-dispatch when shaders override `HYPERCUBE_WG_*`); default 2D workgroups capped at `16x16` (256 threads) matching raw WGSL bandwidth; exact WGSL line/column remapping with structured `wgslDiagnostics`; `engine.use()` hot-reload invalidation; `engine.readGlobal()`, `engine.samplePoints()`, `engine.canBatch`; complete removal of legacy v7 aliases.
- **MCP Server (`mcp/mcp_server.ts`, `mcp/SessionManager.ts`)**: Added `hypercube_write_face` (Base64 / JSON `values[]` with length & size bounds), `hypercube_init` + auto-run of `@rule init` on `hypercube_spawn` (keeping batching active), `hypercube_read_global`, `hypercube_sample` (direct 4 B/point VRAM read), `hypercube_verify` (NaN/Inf/divergence + exact explosion tick, conserved quantity drift, optional 2-resolution convergence), `hypercube_sweep` (up to 128 parametric runs returning compact scalars only), stats-only default `hypercube_read_face` (`includeData: false`, `region`, `stride`, `maxBytes` cap), `tick`/`batched`/`storageMode` in `hypercube_info`, and line-remapped WGSL diagnostics on spawn failure.

### Verification
- 36 headless unit/directive/stress/MCP suites (177 tests) + 30 native Dawn WebGPU tests (`tests/gpu/golden_gpu_vs_cpu.test.ts` [13 GPU-vs-CPU golden tests] + 17 E2E tests in `tests/directives/EndToEndSimulation.test.ts`) + automated headless Chrome WebGPU smoke test (`npm run test:browser` → `scripts/test_browser.mjs`: Golden 1, 2, `f16x2` RNE 101 steps `maxErr=0.0` with `shader-f16=false`, and 3D `sharded 2×2×2`).

## [7.0.0-core] - 2026-04-03
### Architectural Refactor
Physics-agnostic GPU compute core. Pruned legacy physics implementations and audit suites.

### Changed
- Version alignment: v7.0.0-core.
- Verification: Unit test suite narrowed to 40 core files.
- Standards: Added governance files (CONTRIBUTING, SECURITY).

### Removed
- Legacy WGSL kernels (physics solvers).
- Browser-based render tests.
- Physical audit metrics.
- Obsolete roadmaps.

## [6.0.7] - 2026-04-01
### Added
- Extended WGSL error reporting in `HypercubeGPUContext`.
- Multi-engine support for shared VRAM allocation.

### Fixed
- Ghost cell topological mapping in `HaloExchangePass`.
- Node.js environment check in `getCompilationInfo`.

## [6.0.6] - 2026-04-01
### Changed
- Refactored `PhysicalParams` to `SimulationParams`.
- Parameter mapping: Replaced global `let` with `get_params()` struct method.

### Added
- Regression test for v6 features.

## [6.0.5] - 2026-03-31
### Added
- `GpuEngine.executeTransient()` for one-shot dispatch.
- `GpuEngine.injectData()` for active parity slot injection.
- Automated parameter aliasing in WGSL header generator.
- Support for custom compute entry points.

### Fixed
- GpuEngine constructor guards.

## [6.0.4] - 2026-03-31
### Fixed
- Uniform binding: Migrated to `storage, read` for alignment compatibility.
- Test runner timeout and IP binding.
- Atomic/Global buffer size alignment (16-byte minimum).

## [6.0.3] - 2026-03-31
### Fixed
- package.json typings path correction.

## [6.0.2] - 2026-03-31
### Fixed
- NPM build sequence for declaration emission.

## [6.0.1] - 2026-03-31
### Added
- `SharedMasterBuffer` for memory sub-allocation.
- `linkSimulation()` for multi-engine memory sharing.
- Aligned offset support (256-byte) in `GpuDispatcher`.

### Fixed
- MasterBuffer labeling for backward compatibility.

## [6.0.0] - 2026-03-31
### Core Release
Establishment of VRAM shared memory protocols.

### Added
- Manifest-based global variable readback via Binding 3.
- Temporal parity enforcement across all engine macros.
- Technical dashboard with KaTeX support.

### Changed
- WGSL accessor macro nomenclature standardization.
- Component-major stride management for multi-component faces.

## [5.0.3] - 2026-03-29
### Added
- Proxy support for engine parameters.
- Automatic lattice dimensionality detection in `DataContract`.
- Test suite stability fixes.

## [5.0.2] - 2026-03-28
### Header Refactor
Systematic update of the WGSL generation engine.

### Changed
- GpuDispatcher header generator rewrite.
- Plane-stride support for multi-component faces.
- 3D Workgroup alignment (8,8,4).
- Kernel standardization for layout-agnostic execution.

## [5.0.1] - 2026-03-28
### Fixed
- Temporal decoupling in static kernels.
- Row stride alignment for ghost cell configurations.
- Grid indexing verification suite.

## [5.0.0] - 2026-03-28
### Standalone Core Migration
Separation of the GPU Compute Core from the monolithic repository.

### Added
- Generic typing for Simulation parameters and Faces.
- WGSL Macro engine for automated face accessors.
- Native 3D lattice logic and macros.
- Declarative simulation builder API.
- JSON Schema for manifest validation.
- Parity rotation support for modulo 3 (triple buffering).
- Ghost cell filter helper (`getInnerFaceData`).
- Engine initialization promise (`ready()`).

### Changed
- NPM package scoping.
- Face buffer capacity increased to 64 slots.
- Memory layout shift (roles at offset 80).

### Fixed
- Uniform slot collision guards.
- Core macro standardization.
- Uniforms struct unification.
- Component count byte-alignment.
- D3Q27 lattice stability.

## [4.7.0] - 2026-03-20
- Baseline LBM D2Q9 execution.
- Verified Taylor-Green Vortex (TGV) verification.
- Initial MasterBuffer implementation.
