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
- `npm run typecheck`: Strict TypeScript check across the entire workspace (`src/`, `mcp/`, `tests/`).
- `npm test`: Full headless Vitest suite (unit, directives, stress, MCP).
- `npm run test:golden`: Dedicated Golden GPU vs CPU reference suite (`tests/gpu/golden_gpu_vs_cpu.test.ts` — 16 tests: odd-step 2D halo sharded, 2D inline, 3D 7-pt, `f16x2` RNE over 101 steps, 3D > 2 GB halo across 8 chunk seams + 3D periodic wrap, random float reduce, `wall`/`neumann`/`symmetry`/`absorbing` + `ghosts=2` + uneven chunks, 9-pt diagonal `wall × periodic`, 144 M-cell `wgY > 1` 1D reduction, 3D `32³` sharded `maxDispatchZ=1` halo grid-stride loop, physically validated 3D LBM D3Q19 pull-streaming + BGK, 3D custom `@workgroup_size(8, 8, 1)` per-pipeline dispatch + `@rule init` + `samplePoints` + `readGlobal`, `verify`/`sweep` CFL stability + conservation + 2-resolution convergence, 3D workgroup shape bit-exact equivalence [`8×8×4`, `16×4×4`, `32×4×2`, `32×4×1`], 3D `ghosts=2` uneven `2×2×2` `maxDispatchZ=2` multi-wg grid-stride halo sync [packed & sharded], and Gray-Scott `256²` 1500-step sweep transient detection + secant elasticity ranking).
- `npm run test:gpu`: Full native Dawn WebGPU E2E + Golden + GPU audit certification suite (38 GPU tests, requires real GPU).
- `npm run test:browser`: Automated headless Chrome WebGPU smoke test (`scripts/test_browser.mjs` → `tests/gpu/browser_smoke.html` loading `/dist/hypercube-gpu-core.js`: Golden 1, Golden 2, `f16x2` RNE 101 steps with `shader-f16=false`, and 3D `sharded 2×2×2`).
- `npm run build:mcp`: esbuild production bundle for the MCP server (`dist/mcp_bundle.min.mjs`).
- **Node.js / Native Dawn prerequisite**: `npm i webgpu` is required on the host to run headless GPU simulations, `npm run test:gpu`, or the MCP server (`node dist/mcp_bundle.min.mjs`) outside a browser.

## Verified Hardware Measurements (Single Reference GPU: NVIDIA RTX 2080, 448 GB/s peak)
- **2D 5-pt `f32` `2048²` (`ghosts=0`)**: `0.123 ms/step` — `272 GB/s` actual VRAM traffic (vs `0.132 ms` hand-written raw WGSL).
- **2D 5-pt `f16x2` `2048²` (2 packed fields, explicit IEEE-754 RNE pre-rounding + WGSL core `pack2x16float`, no `shader-f16` required)**: `0.136 ms/step` — **`247 GB/s` actual VRAM traffic** (`495 GB/s` uncompressed `f32`-equivalent). Explicit RNE eliminates driver RTZ drift (`0.0` measured error vs CPU RNE after 100 coupled steps, down from `0.028` / 5 % bias without RNE).
- **3D 7-pt `f32` `128³` (`ghosts=0`)**: `0.083 ms/step` — `203 GB/s` actual VRAM traffic (vs `0.097 ms` naive raw WGSL).
- **3D > 2 GB capacity mode (`512³` × 2 ping-pong `f32` faces = `2.32 GB` allocated > `maxBufferSize=2.15 GB`, auto-sharded into `8 × 276 MiB` chunks, primarily targeting native Node/Dawn)**:
  - 1-pt baseline (`ghosts=0`, no stencil, no halo, `2.15 GB/step` R+W): **`5.83 ms/step`** (`368 GB/s`, 82 % of peak).
  - 7-pt stencil (`ghosts=1`) without halo sync (`compute7ptOnly`): **`~8–9.6 ms/step`**.
  - 7-pt stencil (`ghosts=1`) + 3D halo (`wg.z`-parallelized 256-thread halo): **`9.74 ms/step`** (**`220 GB/s`** useful traffic, 49 % of peak; isolated `syncAll = 2.19 ms/step` ≈ `22 %` of step time; `×1.67` vs the `ghosts=0` 1-pt baseline).
- **3D > 2 GB real solver — LBM D3Q19 (`256³` × 19 ping-pong `f32` populations = `2.96 GB` allocated > `maxBufferSize=2.15 GB`, auto-sharded `2×2×2`, `ghosts=1`, no mono-chunk baseline possible)**:
  - Exact pull-streaming + BGK kernel validated in Golden 11 (`2.55 GB/step` R+W, mass conservation `relErr <= 1.2e-7` verified on `256³`, `hasHostMirror=false`, X-coalesced 3D default workgroup `32×4×2` tuned on RTX 2080 Turing — overridable via `config.workgroupSize` or per-shader `@workgroup_size(...)` for AMD/Apple/Intel GPUs): **`14.35 ms/step`** (**`1.17 GLUPS`**, **`178 GB/s`** useful traffic, 40 % of peak; compute `~10.1 ms` + isolated `syncAll = 4.22 ms/step` ≈ `29 %` synchronizing all 19 components — selective 5-component face sync is not yet implemented; down from `18.5 ms/step` / `0.91 GLUPS` with `8×8×4` due to 4× warp cache-line splits along stride-1 `X`).
- **In-loop 2-pass GPU reduction (`2048²`)**: `0.112 ms/step` (`1D 256` threads + `256`-thread fixed-order finalize).
- **Determinism scope**: Bit-exact across repeated runs on the **same GPU/driver** (fixed tree reduction order, no atomics). Cross-GPU bit-exactness is not guaranteed (FMA contraction and rounding may differ across drivers/vendors).
- **Browser verification**: Automated via `npm run test:browser` in headless Chrome WebGPU (`vendor=nvidia, arch=turing`, `maxBufferSize=2147.5 MB`, `shader-f16=false`): Golden 1 (`maxAbsErr=1.19e-7`), Golden 2 (`maxAbsErr=5.96e-8`), `f16x2` RNE 101 steps (`maxErr=0.0`), and 3D `sharded 2×2×2` (`maxAbsErr=2.38e-7`, `hasHostMirror=false`), 0 console errors. Not yet verified on Intel/AMD/Apple GPUs.

## Documentation
- [Architecture Specification](./docs/ARCHITECTURE.md)
- [Kernel Implementation Guide](./docs/guides/kernel-implementation.md)
- [HTML Technical Reference](./docs/index.html)
