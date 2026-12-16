# Kernel Implementation Guide (v8.0)

## 1. Sovereign WGSL Directives

Declare grid topology, faces, parameters, boundary conditions, and rules at the top of a WGSL kernel:

```wgsl
// @grid 512x512
// @chunks 1x1
// @ghosts 0
// @boundary left dirichlet 1.0
// @boundary right dirichlet 0.0
// @boundary top periodic
// @boundary bottom periodic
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
```

### Supported Directives

| Directive | Syntax | Notes |
| :--- | :--- | :--- |
| `@grid` | `// @grid 512x512` or `// @grid 128x128x128` | Sets logical dimensions (`nz > 1` enables 3D mode). |
| `@chunks` | `// @chunks 2x2` or `// @chunks 2x2x2` | Domain decomposition into sub-chunks. |
| `@ghosts` | `// @ghosts 0` / `// @ghosts 1` | Halo thickness (`0` enables zero-pass inline `read_bc_*`). |
| `@face` | `// @face <name> <type> [pingpong] [triple] [sync] [slots=N] [comp=N]` | Types: `scalar`, `f32`, `f16x2`, `f16x4`, `u32`, `i32`, `vec2`, `vec3`, `vec4`, `tensor`, `tensor3D`, `atomic_i32`, `atomic_f32`. `slots` in `1..4`. |
| `@global` | `// @global <name> f32\|i32\|atomic_f32\|atomic_i32 [count]` | Shared global storage (`control_pipe`, binding 3). Atomic globals auto-clear at the start of each step; non-atomic globals persist. |
| `@param` | `// @param <name> <default> [min, max, step]` | Exposed via `get_params().<name>` and `engine.params.<name>`. |
| `@boundary` | `// @boundary [face] <side\|all> <role> [value]` | Roles: `wall` (`-1` mirror), `neumann`, `symmetry` (`+1` mirror), `dirichlet`, `periodic`, `outflow`, `clamped`, `absorbing`, `inflow`, `moving_wall`. |
| `@tile` | `// @tile <face> <radius>` | Generates workgroup SRAM tile loader (`load_tile_<face>()` / `read_tile_<face>()`). |
| `@rule` | `// @rule <name> fn <entryPoint>` | Declares a compute rule entry point. |
| `@colormap` | `// @colormap default\|heatmap\|binary\|grayscale` | Rasterizer palette selection. |

> **Important (`wall` vs `neumann`)**: `wall` performs antisymmetric reflection (`ghost = -inner`, suitable for no-slip velocity). For zero-flux scalar fields (density, pressure), declare `neumann 0` or `symmetry`.

## 2. Generated WGSL Accessors

- **Standard / Ping-Pong / Triple-Buffer**:
  - `read_<face>(x, y[, z])` / `write_<face>(x, y[, z], val)`
  - Explicit slot aliases: `read_<face>_Now`, `write_<face>_Next`, `read_<face>_Old` (3-slot), `read_<face>_T0..T2`
- **Multi-Component / Packed**:
  - `vec2` / `vec4`: `read_vec_<face>(...)`, `write_vec_<face>(..., v)` or component index `read_<face>(x, y, d)`
  - `f16x2` (`vec2<f32>`), `f16x4` (`vec4<f32>`): automatic `pack2x16float` / `unpack2x16float`
  - `u32` / `i32`: automatic `bitcast`
  - Contiguous 4-wide scalar loads: `read4_<face>(...)` / `write4_<face>(..., vec4<f32>)`
- **Boundary-Safe Reads**:
  - `read_bc_<face>(ix: i32, iy: i32[, iz: i32][, d: u32])` — reads ghost cells when `ghosts > 0`, or applies the boundary rule inline when `ghosts === 0` (mono-chunk), for scalar, packed (`f16x2`/`f16x4`), integer (`u32`/`i32`), and multi-component faces.
- **Atomics & Globals**:
  - `atomicAdd_<face>(x, y[, z], val)`
  - `read_global_<name>(idx)`, `write_global_<name>(idx, val)`, `atomicAdd_global_<name>(idx, val)`
- **Parameters**:
  - `get_params().<paramName>`

## 3. Host Orchestration (TypeScript)

```typescript
import { GpuCoreFactory } from 'hypercube-gpu-core';

const engine = await GpuCoreFactory.build('Heat2D', wgslSource, {
    storageMode: 'auto', // 'auto' | 'packed' | 'sharded'
    params: { alpha: 0.2 },
    workgroupSize: { x: 16, y: 16, z: 1 } // optional override for HYPERCUBE_WG_X/Y/Z
});

// Direct VRAM upload (zero full-grid CPU HostMemory allocation)
await engine.writeFace('u', initialFloat32Array);

// Batched execution (64 steps in 1 GPUCommandEncoder)
await engine.step(64);

// Update parameter live
engine.params.alpha = 0.15;
await engine.step(32);

// Direct chunk-streamed readback, point probe, globals, sum, and built-in verifier
const field = await engine.readFace('u');
const samples = await engine.samplePoints('u', [{ x: 0, y: 0 }, { x: 64, y: 64 }]);
const total = await engine.sumField('u');
const check = await engine.verify({ face: 'u', steps: 32, conservationTol: 1e-5, steadyStateTol: 1e-4 });

// Hot-reload kernel source
await engine.use({ step: updatedWgslSource });

engine.destroy();
```

### Verification Caveats (`verify` / `sweep`)
- **Steady-state, periodic, stationary, and transient regimes**: `engine.verify(...)` reports `steadyState` (`regime: 'steady' | 'periodic' | 'stationary' | 'transient'`, `windowRelL2Delta`, `horizonRelL2Delta`, `fluctStdDrift`, `probeStdDrift`, `meanCrossings`, `maxAutocorrPeak`, `growingFluctuations`) from existing stability check snapshots. Pointwise invariance (`<= steadyStateTol`, default `1e-4`, without growing fluctuations) yields `steady`. Second-order fluctuation stationarity (`>= 6` checkpoints, `>= 4` mean crossings, non-monotonicity, `growingFluctuations === false`, stable spatial & probe std `<= periodicTol`) yields `periodic` when lag-autocorrelation coherence `maxAutocorrPeak >= 0.5`, or `stationary` for broadband/white-noise regimes without periodic coherence.
- **`clamp(...)` masks numerical divergence**: clamping state variables inside a WGSL kernel (`clamp(x, lo, hi)`) bounds `maxAbs` and hides CFL blow-up or numerical instability from `verify`. Validate numerical stability without artificial clamping, or increment an `@global` saturation counter whenever values hit clamp bounds.
- **Secant elasticities, regime flags, and parameter uncertainty in `sweep`**: `hypercube_sweep` computes ceteris-paribus **secant** log/arc elasticities over the tested interval (`sensitivity[].elasticityType === 'secant'`). On strongly nonlinear responses, secant elasticity depends on the chosen interval; `regimeSummary` checks a tail window (`10%` of steps, up to `256`) and flags transient runs. User-supplied `paramUncertainties` ($\delta p / p$, marked `uncertaintySource: 'user_assumption'`) weight ranking by $|\varepsilon_p| \cdot (\delta p / p)$ and emit `extrapolatesBeyondTestedRange: true` + `uncertaintyWarning` whenever $\delta p / p$ exceeds the tested half-span.

## 4. Workflow Graph & In-Loop GPU Reduction

When using a manifest descriptor with `workflow`:
- `compute`: runs a named rule (`frequency > 1` is rejected at construction if ping-pong faces are present).
- `sync`: runs axial GPU halo exchange (`frequency > 1` is rejected at construction when `ghosts > 0` or ping-pong is active).
- `reduce`: deterministic 2-pass GPU-only reduction directly into `targetGlobal` (stays batched in 1 `GPUCommandEncoder`, zero CPU round-trip; supports `frequency > 1` and explicit `dispatchMode: 'flat1d' | 'grid'`).
