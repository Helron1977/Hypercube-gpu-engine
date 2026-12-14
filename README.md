# Hypercube GPU Core (v8.0)

Deterministic WebGPU compute framework for structured-grid numerical simulations in the browser and native Node/Dawn.

## Architecture
- **Directive & Manifest Driven**: Declare grids, chunks, ghost cells, faces (`f32`, `f16x2`, `f16x4`, `u32`, `i32`, `vec2/3/4`, `atomic_*`), globals, boundary conditions, and compute workflows directly in WGSL headers or JSON descriptors.
- **VRAM-First Hybrid Storage (`packed` / `sharded`)**: Zero full-grid CPU host mirror on pure GPU execution or direct per-face I/O (`writeFace` / `readFace` stream chunk-by-chunk with a 1-chunk staging buffer). Automatic sharding per chunk when exceeding single-buffer GPU limits.
- **Unified `ComputeGraph` & Multi-Parity `UniformRing`**: Pre-compiled parity plans (`tick % period`) replay batched steps in a single `GPUCommandEncoder`, including 2-pass deterministic GPU-only reductions (`@workgroup_size(256)` SRAM tree) directly into `gpuGlobalBuffer`.
- **Single-Source Boundary Rules**: `resolveBoundarySide` / `resolveBoundaryRule` shared between axial `X -> Y -> Z` GPU halo exchange (`ghosts > 0`) and zero-ghost inline `read_bc_*` accessors (`ghosts === 0`), with per-face overrides.
- **Exact WGSL Line Remapping**: Compiler header injection preserves user WGSL line/column diagnostics.

## Boundary Roles

| Role | Mathematical Rule | Intended Use |
| :--- | :--- | :--- |
| `wall` | Antisymmetric mirror: `ghost = -inner + 2 * value` (default `factor = -1`) | No-slip velocity components. **Do not use for zero-flux scalars (density/pressure)** — use `neumann 0` or `symmetry` instead. |
| `neumann` | Normal gradient: `ghost = edge + dist * value` (`value = 0` → zero-flux copy) | Scalar fields (density, pressure, concentration) with insulated/zero-flux borders. |
| `symmetry` | Symmetric mirror: `ghost = +inner` (`factor = +1`) | Reflective symmetry planes for scalar or tangential components. |
| `dirichlet` / `inflow` / `moving_wall` | Fixed value: `ghost = value` | Prescribed boundary values. |
| `periodic` | Toroidal wrap across opposite domain boundaries | Periodic domains (global or per-face). |
| `outflow` / `clamped` | Edge copy: `ghost = edge` | Open outflow / clamped borders. |
| `absorbing` | Damped edge: `ghost = factor * edge + value` (default `factor = 0`) | Absorbing / sponge borders. |

## Core API

```typescript
import { GpuCoreFactory } from 'hypercube-gpu-core';

const engine = await GpuCoreFactory.build('Heat2D', wgslSource);
await engine.writeFace('u', initialData);
await engine.step(64);
const field = await engine.readFace('u');
const total = await engine.sumField('u');
engine.destroy();
```

## Tooling
- `npm run build`: Vite library bundle + TypeScript declarations (`tsconfig.build.json`).
- `npm test`: Full headless Vitest suite (unit, directives, stress).
- `npm run test:golden`: Dedicated Golden GPU vs CPU reference suite (`tests/gpu/golden_gpu_vs_cpu.test.ts` — 2D halo, 2D inline, 3D 7-pt, `f16x2`, 3D > 2 GB sharded).
- `npm run test:gpu`: Full native Dawn WebGPU E2E + Golden certification suite (requires real GPU).
- `npm run build:mcp`: esbuild production bundle for the MCP server (`dist/mcp_bundle.min.js`).

## Verified Hardware Reference (RTX 2080, Dawn Native)
- **2D 5-pt `f32` `2048²` (`ghosts=0`)**: `0.123 ms/step` (`272 GB/s`, matching raw WGSL `0.132 ms`).
- **2D 5-pt `f16x2` `2048²`**: `0.129 ms/step` (`521 GB/s` f32-equivalent).
- **3D 7-pt `f32` `128³` (`ghosts=0`)**: `0.083 ms/step` (`203 GB/s`, vs raw WGSL `0.097 ms`).
- **3D > 2 GB auto-sharded (`512³`, 2 ping-pong `f32` faces = `2.32 GB` > `maxBufferSize=2.15 GB`, `8 × 276 MiB` chunks, `ghosts=1`)**: `20.38 ms/step` (`113.7 GB/s`), `sumField` exact (`relErr = 0`), `hasHostMirror = false`.
- **In-loop 2-pass GPU reduction (`2048²`)**: `0.112 ms/step` (`1D 256` threads + `256`-thread deterministic finalize).

## Documentation
- [Architecture Specification](./docs/ARCHITECTURE.md)
- [Kernel Implementation Guide](./docs/guides/kernel-implementation.md)
- [HTML Technical Reference](./docs/index.html)
