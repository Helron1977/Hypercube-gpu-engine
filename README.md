# Hypercube GPU Core (v8.0)

Structured-grid WebGPU compute framework for numerical simulations in the browser (Chrome WebGPU) and native Node/Dawn.

## Architecture
- **Directive & Manifest Driven**: Declare grids, chunks, ghost cells, faces (`f32`, `f16x2`, `f16x4`, `u32`, `i32`, `vec2/3/4`, `atomic_*`), globals, boundary conditions, and compute workflows directly in WGSL headers or JSON descriptors.
- **VRAM-First Hybrid Storage (`packed` / `sharded`)**: Zero full-grid CPU host mirror on pure GPU execution or direct per-face I/O (`writeFace` / `readFace` stream chunk-by-chunk with a 1-chunk staging buffer). Automatic sharding per chunk when exceeding single-buffer GPU limits (`storageMode: 'auto'`; grids `> 2 GB` primarily target native Node/Dawn rather than memory-constrained browser tabs).
- **Unified `ComputeGraph` & Multi-Parity `UniformRing`**: Pre-compiled parity plans (`tick % period`) replay batched steps in a single `GPUCommandEncoder`, including 2-pass same-GPU deterministic reductions (`@workgroup_size(256)` fixed-order SRAM tree, no atomics) directly into `gpuGlobalBuffer`.
- **Single-Source Boundary Rules**: `resolveBoundarySide` / `resolveBoundaryRule` shared between axial `X -> Y -> Z` GPU halo exchange (`ghosts > 0`) and zero-ghost inline `read_bc_*` accessors (`ghosts === 0`), with per-face overrides.
- **Exact WGSL Line Remapping**: Compiler header injection preserves user WGSL line/column diagnostics.

## Boundary Roles (Multi-Ghost Semantics, layer distance `d = 1..ghosts`)

| Role | Mathematical Rule (for ghost distance `d >= 1`) | Intended Use |
| :--- | :--- | :--- |
| `wall` | Antisymmetric mirror: `ghost(d) = -inner(d - 1) + 2 * value` (default `factor = -1`) | No-slip velocity components. **Do not use for zero-flux scalars (density/pressure)** — use `neumann 0` or `symmetry` instead. |
| `neumann` | Linear normal gradient: `ghost(d) = edge + d * value` (`value = 0` → zero-flux copy for all `d`) | Scalar fields (density, pressure, concentration) with insulated/zero-flux borders. |
| `symmetry` | Symmetric mirror: `ghost(d) = +inner(d - 1)` (`factor = +1`) | Reflective symmetry planes for scalar or tangential components. |
| `dirichlet` / `inflow` / `moving_wall` | Constant fixed value: `ghost(d) = value` for all `d` | Prescribed boundary values. |
| `periodic` | Toroidal wrap across opposite domain boundaries | Periodic domains (global or per-face). |
| `outflow` / `clamped` | Zero-order edge copy: `ghost(d) = edge` for all `d` | Open outflow / clamped borders. |
| `absorbing` | Constant damped edge: `ghost(d) = factor * edge + value` for all `d` (default `factor = 0`; note: for `ghosts >= 2`, layer `d = 2` repeats layer `d = 1`, not a progressive sponge ramp). | Simple damped borders (for graded sponge layers, apply damping inside the compute kernel). |

> **Corner Resolution Convention (`ghosts > 0`)**: Halo exchange runs sequentially `X -> Y -> Z`. When non-commuting biased rules meet at a corner (e.g. `dirichlet` / `neumann != 0` / `absorbing`), the corner receives the `Y` rule applied to the row already populated by `X` (and in 3D, `Z` applied to the plane populated by `X -> Y`).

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
- `npm run test:golden`: Dedicated Golden GPU vs CPU reference suite (`tests/gpu/golden_gpu_vs_cpu.test.ts` — 9 tests: odd-step 2D halo sharded, 2D inline, 3D 7-pt, `f16x2`, 3D > 2 GB halo across 8 chunk seams + 3D periodic wrap, random float reduce, `wall`/`neumann`/`symmetry`/`absorbing` + `ghosts=2` + uneven chunks, 9-pt diagonal `wall × periodic`, and 144 M-cell `wgY > 1` 1D reduction).
- `npm run test:gpu`: Full native Dawn WebGPU E2E + Golden certification suite (26 GPU tests, requires real GPU).
- `tests/gpu/browser_smoke.html`: Standalone browser WebGPU smoke test loading `/dist/hypercube-gpu-core.js` (Golden 1, Golden 2, `f16x2` with `shader-f16=false`, and 3D `sharded 2×2×2`).
- `npm run build:mcp`: esbuild production bundle for the MCP server (`dist/mcp_bundle.min.js`).

## Verified Hardware Measurements (Single Reference GPU: NVIDIA RTX 2080, 448 GB/s peak)
- **2D 5-pt `f32` `2048²` (`ghosts=0`)**: `0.123 ms/step` — `272 GB/s` actual VRAM traffic (vs `0.132 ms` hand-written raw WGSL).
- **2D 5-pt `f16x2` `2048²` (2 packed fields, explicit IEEE-754 RNE pre-rounding + WGSL core `pack2x16float`, no `shader-f16` required)**: `0.136 ms/step` — **`247 GB/s` actual VRAM traffic** (`495 GB/s` uncompressed `f32`-equivalent). Explicit RNE eliminates driver RTZ drift (`0.0` measured error vs CPU RNE after 100 coupled steps, down from `0.028` / 5 % bias without RNE).
- **3D 7-pt `f32` `128³` (`ghosts=0`)**: `0.083 ms/step` — `203 GB/s` actual VRAM traffic (vs `0.097 ms` naive raw WGSL).
- **3D > 2 GB capacity mode (auto-sharded, `storageMode: 'auto'`, primarily targeting native Node/Dawn)**:
  - **512³ × 2 ping-pong `f32` faces (`2.32 GB` allocated > `maxBufferSize=2.15 GB`, `8 × 276 MiB` chunks)**:
    - 1-pt baseline (`ghosts=0`, no stencil, no halo, `2.15 GB/step` R+W): **`5.83 ms/step`** (`368 GB/s`, 82 % of peak).
    - 7-pt stencil (`ghosts=1`) without halo sync (`compute7ptOnly`): **`~8–9.6 ms/step`**.
    - 7-pt stencil (`ghosts=1`) + 3D halo (`wg.z`-parallelized 256-thread halo): **`9.74 ms/step`** (**`220 GB/s`** useful traffic, 49 % of peak; isolated `syncAll = 2.19 ms/step`, ~`22 %` of step time; `×1.67` vs the `ghosts=0` 1-pt baseline).
  - **19-component 3D BGK-like memory benchmark on `256³` (`2.96 GB` allocated, `2.55 GB/step` R+W, `8 × 370 MiB` chunks, `ghosts=1`; collision-only bandwidth benchmark, no streaming validation, no mono-chunk baseline since `2.96 GB > maxBufferSize`)**: **`14.97 ms/step`** (**`170 GB/s`**, `1.12 Gcells/s`; full 19-component halo `syncAll = 4.29 ms/step`, `29 %` of step time, `hasHostMirror = false`). Note: selective per-component halo sync (e.g. 5 outgoing LBM populations per face instead of all 19) is not yet implemented.
- **In-loop 2-pass GPU reduction (`2048²`)**: `0.112 ms/step` (`1D 256` threads + `256`-thread fixed-order finalize).
- **Determinism scope**: Bit-exact across repeated runs on the **same GPU/driver** (fixed tree reduction order, no atomics). Cross-GPU bit-exactness is not guaranteed (FMA contraction and rounding may differ across drivers/vendors).
- **Browser verification**: Verified in Chrome WebGPU (`vendor=nvidia, arch=turing`, `maxBufferSize=2147.5 MB`, `shader-f16=false`): Golden 1 (`maxAbsErr=1.19e-7`), Golden 2 (`maxAbsErr=5.96e-8`), `f16x2` (`maxErr=3.42e-3`), and 3D `sharded 2×2×2` (`maxAbsErr=2.38e-7`, `hasHostMirror=false`), 0 console errors. Not yet verified on Intel/AMD/Apple GPUs; browser smoke test is currently standalone (`tests/gpu/browser_smoke.html`, not yet wired into automated Playwright CI).

## Documentation
- [Architecture Specification](./docs/ARCHITECTURE.md)
- [Kernel Implementation Guide](./docs/guides/kernel-implementation.md)
- [HTML Technical Reference](./docs/index.html)
