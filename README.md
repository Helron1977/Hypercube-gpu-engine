# Hypercube GPU Core (v8.0)

Structured-grid WebGPU compute engine and [Model Context Protocol (MCP)](https://modelcontextprotocol.io) server for 2D/3D numerical simulations in the browser (Chrome WebGPU) and native Node.js/Dawn.

Write directive-driven WGSL compute kernels (`// @grid`, `// @face`, `// @param`, `// @boundary`, `// @rule`) and execute them either programmatically from TypeScript or interactively from an AI agent via MCP — with built-in stability/regime verification, parametric sensitivity sweeps, time-series recording, an interactive MCP App viewer, and standalone WebGPU HTML export.

---

## Quick Start (TypeScript Core API)

```typescript
import { GpuCoreFactory } from 'hypercube-gpu-core';

const wgsl = `
// @grid 512x512
// @ghosts 0
// @boundary all periodic
// @face u scalar pingpong
// @param alpha 0.2
// @rule step fn main

@compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
    let x = i32(id.x);
    let y = i32(id.y);
    let c = read_u(id.x, id.y);
    let lap = read_bc_u(x - 1, y) + read_bc_u(x + 1, y)
            + read_bc_u(x, y - 1) + read_bc_u(x, y + 1) - 4.0 * c;
    write_u(id.x, id.y, c + get_params().alpha * lap);
}
`;

const engine = await GpuCoreFactory.build('Heat2D', wgsl, {
    storageMode: 'auto', // 'auto' | 'packed' | 'sharded'
    // workgroupSize: { x: 16, y: 16, z: 1 } // optional override for AMD/Apple/Intel GPUs
});
await engine.writeFace('u', initialFloat32Array);
await engine.step(64);
const total = await engine.sumField('u');
const check = await engine.verify({ face: 'u', steps: 32, conservationTol: 1e-5 });
engine.destroy();
```

---

## MCP Server & Interactive Viewer

Hypercube ships a production-bundled MCP server (`dist/mcp_bundle.min.mjs`) over process-isolated stdio (native C++ Dawn logs are routed to `stderr`, while JSON-RPC frames travel exclusively over dedicated `fd 3 -> stdout`).

### Setup (npx — Recommended, Node.js ≥ 20 + GPU)

No clone required once published on npm (`webgpu` native Dawn bindings install automatically via `optionalDependencies`):

- **Claude Desktop / Cursor / Antigravity** (`mcpServers`):
```json
{
  "mcpServers": {
    "hypercube": {
      "command": "npx",
      "args": ["-y", "hypercube-gpu-core"]
    }
  }
}
```

- **Claude Code CLI**:
```bash
claude mcp add hypercube -- npx -y hypercube-gpu-core
```

- **Codex CLI** (`~/.codex/config.toml`):
```toml
[mcp_servers.hypercube]
command = "npx"
args = ["-y", "hypercube-gpu-core"]
```

### Setup (From Source)

```bash
npm install
npm install webgpu     # native Dawn WebGPU bindings required outside a browser
npm run build
npm run build:mcp      # produces dist/mcp_bundle.min.mjs (with embedded viewer UI)
```

```json
{
  "mcpServers": {
    "hypercube": {
      "command": "node",
      "args": ["/absolute/path/to/hypercube-v7-core/dist/mcp_bundle.min.mjs"]
    }
  }
}
```

### MCP Tools

| Tool | Role |
| :--- | :--- |
| `hypercube_spawn` / `hypercube_destroy` / `hypercube_list` / `hypercube_info` | Create, inspect, and dispose GPU simulation sessions from directive WGSL (`@rule init` auto-runs on spawn). |
| `hypercube_init` / `hypercube_step` | Re-initialize via named rule or advance `1..100,000` steps (anti-TDR chunked submit + wall-clock timeout guard). |
| `hypercube_write_face` / `hypercube_read_face` | Upload `f32` (`values[]` or Base64) and inspect face statistics (`includeData: false` by default; `region`/`stride`/`maxBytes` caps). |
| `hypercube_read_global` / `hypercube_sample` | Read GPU `@global` variables (e.g. force integrals) or sample up to 64 `(x, y, z)` coordinates directly in VRAM. |
| `hypercube_verify` | Check stability (`NaN`/`Inf`/`maxAbs` with exact `explodedAtTick`), conservation drift, 2-resolution convergence, and 4-state regime classification (`steady`, `periodic`, `stationary`, `transient` using 2-pass fluctuation std dev and lag-autocorrelation coherence). |
| `hypercube_sweep` | Run Cartesian grids or explicit parameter lists (<= 128 runs) with full state restoration, automatic ceteris-paribus secant elasticities, optional user-assumed `paramUncertainties` (with extrapolation warnings), and tail-window `regimeSummary`. |
| `hypercube_record` | Record a scalar time series (`sample`, `global`, `sum`, or `faceAvg`, <= 256 points) in a single call and return period, frequency, amplitude, cycles observed, and lag autocorrelation. |
| `hypercube_render` | Open/update the embedded MCP App interactive viewer (`ui://hypercube/viewer.html`: live canvas, colormaps, 3D `sliceZ`, mouse probe, `@param` sliders, Play/Step/Reset/Verify). |
| `hypercube_export_html` | Export a self-contained standalone WebGPU HTML page (embeds `dist/hypercube-gpu-core.umd.cjs` when `outputPath` is provided). |
| `hypercube_help` | Built-in reference for `wgsl`, `directives`, `boundaries`, `accessors`, `verify`, `sweep`, and `protocol` (scientific validation rules for agents). |

> **Scope note**: Hypercube executes WGSL numerical kernels and reports numerical diagnostics (`stable`, drift, elasticities, oscillation period). Physical modeling validity, boundary condition realism, and interpretation of simplified models remain the caller's responsibility (`hypercube_help('protocol')`).

---

## Architecture
- **Directive & Manifest Driven**: Declare grids, chunks, ghost cells, faces (`f32`, `f16x2`, `f16x4`, `u32`, `i32`, `vec2/3/4`, `comp=N`, `atomic_*`), globals, boundary conditions, and compute workflows directly in WGSL headers or JSON descriptors.
- **VRAM-First Hybrid Storage (`packed` / `sharded`)**: Zero full-grid CPU host mirror on pure GPU execution or direct per-face I/O (`writeFace` / `readFace` stream chunk-by-chunk with a 1-chunk staging buffer). Automatic sharding per chunk when exceeding single-buffer GPU limits (`storageMode: 'auto'`; grids `> 2 GB` primarily target native Node/Dawn rather than memory-constrained browser tabs).
- **Unified `ComputeGraph` & Multi-Parity `UniformRing`**: Pre-compiled parity plans (`tick % period`) replay batched steps in a single `GPUCommandEncoder`, including 2-pass deterministic GPU reductions (`@workgroup_size(256)` fixed-order SRAM tree + TwoSum-compensated GPU finalize, no atomics; `sumField()` reads back a single 16-byte result).
- **Single-Source Boundary Rules**: `resolveBoundarySide` / `resolveBoundaryRule` shared between axial `X -> Y -> Z` GPU halo exchange (`ghosts > 0`) and zero-ghost inline `read_bc_*` accessors (`ghosts === 0`), with per-face overrides.
- **Exact WGSL Line Remapping**: Compiler header injection preserves user WGSL line/column diagnostics and validates per-entry-point `@workgroup_size` against device limits.

---

## Boundary Roles (Multi-Ghost Semantics, layer distance `d = 1..ghosts`)

| Role | Mathematical Rule (for ghost distance `d >= 1`) | Intended Use |
| :--- | :--- | :--- |
| `wall` | Antisymmetric mirror: `ghost(d) = -inner(d - 1) + 2 * value` (default `factor = -1`) | No-slip velocity components. **Do not use for zero-flux scalars (density/pressure)** — use `neumann 0` or `symmetry` instead. |
| `neumann` | Linear normal gradient: `ghost(d) = edge + d * value` (`value = 0` → zero-flux copy for all `d`) | Scalar fields (density, pressure, concentration) with insulated/zero-flux borders. |
| `symmetry` | Symmetric mirror: `ghost(d) = +inner(d - 1)` (`factor = +1`) | Reflective symmetry planes for scalar or tangential components. |
| `dirichlet` / `inflow` / `moving_wall` | Constant fixed value: `ghost(d) = value` for all `d` | Prescribed boundary values. |
| `periodic` | Toroidal wrap across opposite domain boundaries | Periodic domains (global or per-face). |
| `outflow` / `clamped` | Zero-order edge copy: `ghost(d) = edge` for all `d` | Open outflow / clamped borders. |
| `absorbing` | Constant damped edge: `ghost(d) = factor * edge + value` for all `d` (default `factor = 0`; for `ghosts >= 2`, layer `d = 2` repeats layer `d = 1`). | Simple damped borders (for graded sponge layers, apply damping inside the compute kernel). |

> **Corner Resolution Convention (`ghosts > 0`)**: Halo exchange runs sequentially `X -> Y -> Z`. When non-commuting biased rules meet at a corner (e.g. `dirichlet` / `neumann != 0` / `absorbing`), the corner receives the `Y` rule applied to the row already populated by `X` (and in 3D, `Z` applied to the plane populated by `X -> Y`).

---

## Verified Hardware Measurements (Single Reference GPU: NVIDIA RTX 2080, 448 GB/s peak)

| Workload | Grid / Mode | VRAM | Time / step | Actual VRAM Traffic | Notes |
| :--- | :--- | ---: | ---: | :--- | :--- |
| 2D 5-pt `f32` (`ghosts=0`) | `2048²` | 32 MiB | `0.123 ms` | `272 GB/s` | vs `0.132 ms` hand-written raw WGSL |
| 2D 5-pt `f16x2` RNE (`ghosts=0`) | `2048² × 2` | 32 MiB | `0.136 ms` | `247 GB/s` | `495 GB/s` eq. `f32`; explicit IEEE-754 RNE (`0.0` err at 100 steps, no `shader-f16`) |
| 3D 7-pt `f32` (`ghosts=0`) | `128³` | 16 MiB | `0.083 ms` | `203 GB/s` | vs `0.097 ms` naive raw WGSL |
| 3D 1-pt baseline (`ghosts=0`, sharded) | `512³`, `2×2×2` | `2.32 GB` | `5.83 ms` | `368 GB/s` (82 % peak) | `> maxBufferSize=2.15 GB`, native Node/Dawn |
| 3D 7-pt + halo (`ghosts=1`, sharded) | `512³`, `2×2×2` | `2.32 GB` | `9.74 ms` | `220 GB/s` (49 % peak) | `syncAll = 2.19 ms` (`~22 %`); `compute7ptOnly ~ 8–9.6 ms` |
| 3D LBM D3Q19 pull+BGK (`ghosts=1`, sharded) | `256³ × 19`, `2×2×2` | `2.96 GB` | `14.35 ms` | `178 GB/s` (`1.17 GLUPS`) | Golden 11 validated; `32×4×2` Turing default (`config.workgroupSize` overridable); `syncAll = 4.22 ms` (all 19 comp) |
| 2-pass GPU reduction (batched, `67.1M` cells) | `8192²` | `256 MiB` | `0.860 ms` | `312 GB/s` | `1.12×` vs raw 2-pass WGSL (`0.963 ms` / `279 GB/s`) |
| `sumField()` readback (2-pass GPU, 16B copy) | `8192²` | `256 MiB` | `1.146 ms` | `234 GB/s` | `0.95×` vs raw 2-pass WGSL + readback (`1.089 ms` / `246 GB/s`); TwoSum compensated (`< 1e-6` on `144M` cells) |

- **Determinism scope**: Bit-exact across repeated runs on the **same GPU/driver** (fixed tree reduction order, no atomics). Cross-GPU bit-exactness is not guaranteed (FMA contraction and rounding may differ across drivers/vendors).
- **Hardware coverage**: Measurements and default 3D workgroup (`32×4×2`) were tuned and verified on NVIDIA Turing (RTX 2080). Use `config.workgroupSize` or per-shader `@workgroup_size(...)` to tune for AMD/Apple/Intel GPUs.
- **Browser verification**: Automated via `npm run test:browser` in headless Chrome WebGPU (`vendor=nvidia, arch=turing`, `maxBufferSize=2147.5 MB`, `shader-f16=false`): Golden 1 (`maxAbsErr=1.19e-7`), Golden 2 (`maxAbsErr=5.96e-8`), `f16x2` RNE 101 steps (`maxErr=0.0`), and 3D `sharded 2×2×2` (`maxAbsErr=2.38e-7`, `hasHostMirror=false`), 0 console errors. Not yet verified on Intel/AMD/Apple GPUs.

---

## Tooling & Test Suites
- `npm run build`: Vite library bundle (`dist/hypercube-gpu-core.js`, `dist/hypercube-gpu-core.umd.cjs`) + TypeScript declarations (`tsconfig.build.json`).
- `npm run build:mcp`: esbuild production bundle for the MCP server + embedded MCP App viewer (`dist/mcp_bundle.min.mjs`).
- `npm run typecheck`: Strict TypeScript check across `src/`, `mcp/`, `scripts/`, and `tests/`.
- `npm test`: Full headless Vitest suite (40 suites / 211 tests: unit, directives, stress, MCP).
- `npm run test:golden`: Dedicated Golden GPU vs CPU reference suite (`tests/gpu/golden_gpu_vs_cpu.test.ts` — 16 tests: 2D/3D stencils, `f16x2` RNE 101 steps, 3D `> 2 GB` sharded seams, 144M-cell `wgY > 1` reduction, 3D LBM D3Q19, 3D workgroup shape bit-exact equivalence, 3D `ghosts=2` uneven `maxDispatchZ=2` multi-wg grid-stride halo, `verify`/`sweep` CFL & Gray-Scott 1500-step transient acceptance).
- `npm run test:gpu`: Full native Dawn WebGPU certification suite (38 GPU tests: 16 Golden + 5 GPU/MCP stdio audit + 17 E2E).
- `npm run test:browser`: Automated headless Chrome WebGPU smoke test (`scripts/test_browser.mjs`).
- `npm run bench`: Native WebGPU kernel and 2-pass reduction benchmark (`scripts/benchmark.ts`).

---

## Documentation
- [Architecture Specification](./docs/ARCHITECTURE.md)
- [Kernel Implementation Guide](./docs/guides/kernel-implementation.md)
- [HTML Technical Reference](./docs/index.html)
- [Changelog](./CHANGELOG.md)
