# Hypercube GPU Core (v8.0)

Structured-grid WebGPU compute framework for numerical simulations in the browser (Chrome WebGPU) and native Node/Dawn.

## Architecture
- **Directive & Manifest Driven**: Declare grids, chunks, ghost cells, faces (`f32`, `f16x2`, `f16x4`, `u32`, `i32`, `vec2/3/4`, `atomic_*`), globals, boundary conditions, and compute workflows directly in WGSL headers or JSON descriptors.
- **VRAM-First Hybrid Storage (`packed` / `sharded`)**: Zero full-grid CPU host mirror on pure GPU execution or direct per-face I/O (`writeFace` / `readFace` stream chunk-by-chunk with a 1-chunk staging buffer). Automatic sharding per chunk when exceeding single-buffer GPU limits (`storageMode: 'auto'`; grids `> 2 GB` primarily target native Node/Dawn rather than memory-constrained browser tabs).
- **Unified `ComputeGraph` & Multi-Parity `UniformRing`**: Pre-compiled parity plans (`tick % period`) replay batched steps in a single `GPUCommandEncoder`, including 2-pass same-GPU deterministic reductions (`@workgroup_size(256)` fixed-order SRAM tree, no atomics) directly into `gpuGlobalBuffer`.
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
- `npm run test:golden`: Dedicated Golden GPU vs CPU reference suite (`tests/gpu/golden_gpu_vs_cpu.test.ts` — odd-step 2D halo sharded, 2D inline, 3D 7-pt, `f16x2`, 3D > 2 GB halo across 8 chunk seams, random float reduce, `wall`/`neumann`/`symmetry`/`absorbing` + `ghosts=2` + uneven chunks).
- `npm run test:gpu`: Full native Dawn WebGPU E2E + Golden certification suite (requires real GPU).
- `tests/gpu/browser_smoke.html`: Standalone browser WebGPU smoke test loading `/dist/hypercube-gpu-core.js` (Golden 1 & Golden 2).
- `npm run build:mcp`: esbuild production bundle for the MCP server (`dist/mcp_bundle.min.js`).

## Verified Hardware Measurements (Single Reference GPU: NVIDIA RTX 2080, 448 GB/s peak)
- **2D 5-pt `f32` `2048²` (`ghosts=0`)**: `0.123 ms/step` — `272 GB/s` actual VRAM traffic (vs `0.132 ms` hand-written raw WGSL).
- **2D 5-pt `f16x2` `2048²` (2 packed fields)**: `0.129 ms/step` — **`260 GB/s` actual VRAM traffic** (`520 GB/s` uncompressed `f32`-equivalent).
- **3D 7-pt `f32` `128³` (`ghosts=0`)**: `0.083 ms/step` — `203 GB/s` actual VRAM traffic (vs `0.097 ms` naive raw WGSL).
- **3D > 2 GB auto-sharded (`512³`, 2 ping-pong `f32` faces = `2.32 GB` allocated > `maxBufferSize=2.15 GB`, `8 × 276 MiB` chunks, `ghosts=1`)**: `20.38 ms/step` — **`105 GB/s` useful traffic** across both R+W faces (`2.15 GB/step`, ~`53 GB/s` per face, ~`24 %` of peak; ~`3.4×` overhead vs theoretical bandwidth ceiling due to 48 inter-chunk halo tasks + 8 chunk dispatches). Primarily targets native Node/Dawn.
- **In-loop 2-pass GPU reduction (`2048²`)**: `0.112 ms/step` (`1D 256` threads + `256`-thread fixed-order finalize).
- **Determinism scope**: Bit-exact across repeated runs on the **same GPU/driver** (fixed tree reduction order, no atomics). Cross-GPU bit-exactness is not guaranteed (FMA contraction and rounding may differ across drivers/vendors).
- **Browser verification**: Smoke-tested in Chrome WebGPU (`vendor=nvidia, arch=turing`, `maxBufferSize=2147.5 MB`): Golden 1 (`maxAbsErr=1.19e-7`, `relSumErr=6.96e-8`, `hasHostMirror=false`) and Golden 2 (`maxAbsErr=5.96e-8`, `relTotalErr=1.94e-8`), 0 console errors. Not yet verified on Intel/AMD/Apple GPUs.

## Documentation
- [Architecture Specification](./docs/ARCHITECTURE.md)
- [Kernel Implementation Guide](./docs/guides/kernel-implementation.md)
- [HTML Technical Reference](./docs/index.html)
