# Hypercube GPU Core (v8.0) — Documentation Index

- **[Architecture Specification](./ARCHITECTURE.md)** — Group 0 bindings, `MasterBuffer` (`packed`/`sharded`), `UniformRing` multi-parity ABI, `ComputeGraph` execution plans, axial `X -> Y -> Z` halo exchange, and 2-pass 256-thread GPU reduction.
- **[Kernel Implementation Guide](./guides/kernel-implementation.md)** — WGSL directives (`@grid`, `@chunks`, `@ghosts`, `@face`, `@global`, `@param`, `@boundary`, `@tile`, `@rule`), generated accessors (`read_*`, `write_*`, `read_bc_*`, `get_params()`), and TypeScript host orchestration (`GpuCoreFactory.build`, `initialize`, `step`, `readFace`, `readGlobal`, `samplePoints`, `sumField`, `verify`).
- **[HTML Technical Reference](./index.html)** — Standalone single-page reference of v8.0 APIs, bindings, and boundary rules.

## Core Modules (`src/`)
- **`core/`**: `GpuCoreFactory`, `GpuEngine`, `ComputeGraph`, `GpuDispatcher`, `GpuIoSubsystem`, `GpuRenderer`, `GpuSeeder`, `SimulationVerifier`.
- **`memory/`**: `MasterBuffer`, `MemoryLayout` (`LogicalPartitionMapper`), `Float16Codec`.
- **`binding/`**: `UniformLayout`, `UniformRing`.
- **`compiler/`**: `DirectiveScanner`, `KernelCompiler`, `PipelineCache`.
- **`topology/`**: `VirtualGrid` (`resolveBoundarySide`, `resolveBoundaryRule`), `GpuBoundarySynchronizer`.
- **`mechanics/`**: `Reduction`.
- **`infrastructure/`**: `DataContract`, `ParityManager`, `types`, `wgsl/WgslBlocks`.
- **`gpu/`**: `HypercubeGPUContext`.
