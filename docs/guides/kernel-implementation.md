# Technical Specification: Kernel Implementation (v7.0.0-core)

Documentation for the mapping of numerical solvers to the Hypercube GPU compute architecture.

## 1. Technical Definitions
- **Face**: Data layer in VRAM. Valid types: `scalar`, `field`, `vector`, `population`, `mask`.
- **Temporal Parity (Ping-Pong)**: Double-buffering isolation. Read access targets the active slot ("Now"), write access targets the inactive slot ("Next"). Required for neighborhood-dependent stencils.
- **Ghost Cells**: Memory overlap (halo) between contiguous chunks to resolve cross-boundary stencils without race conditions.
- **DataContract**: Memory layout definition generated from the engine manifest.

## 2. Resource Declaration (Manifest)
The manifest defines the linkage between the numerical scheme and the hardware allocation.

### 2.1 Face Specifications
| Type | Components | Stencil Support | Usage |
| :--- | :--- | :--- | :--- |
| **`field`** | 1 (f32) | Yes | Continuous synchronized fields. |
| **`mask`** | 1 (f32) | Yes (Read-only) | Static boundary or obstacle data. |
| **`scalar`** | 1 (f32) | No | Non-synchronized scalar variables. |
| **`vector`** | 3 (f32) | Yes | 3-component physical vectors (u, v, w). |
| **`population`**| N (f32) | Yes | Multi-state distributions (D2Q9/D3Q27). Plane-major storage. |
| **`atomic_*`** | 1 (u32/f32)| No | Thread-safe accumulators (Binding 2). |

### 2.2 Numerical Scheme Configuration
Example manifest for a diffusion solver:
```json
{
  "name": "HeatEngine",
  "engine": {
    "name": "DiffusionV1",
    "faces": [
      { "name": "temp",   "type": "field", "isPingPong": true },
      { "name": "source", "type": "mask",  "isReadOnly": true }
    ],
    "rules": [
      { "type": "step_diffusion", "source": "", "entryPoint": "main" }
    ],
    "requirements": { "ghostCells": 1 }
  },
  "config": {
    "dimensions": { "nx": 256, "ny": 256, "nz": 1 },
    "params": { "k": 0.1, "dt": 0.01 }
  }
}
```

## 3. WebGPU Header Virtualization
The `GpuDispatcher` injects a dynamic WGSL header containing memory mappings and temporal accessors.

- **Stride Mapping**: Automated conversion of `(x, y)` coordinates to flat indices via `strideRow` and `strideFace`.
- **Boundary Compensation**: Automated offset management for `ghostCells`.
- **Parity Switching**: Dynamic redirection of `Now/Next` access based on the simulation parity clock.
- **Semantic Aliasing**: Injection of the `SimulationParams` struct for named parameter access (Binding 1).

### 3.1 Data Access Macros (Stencil)
| Macro | Slot Target | Operation |
| :--- | :--- | :--- |
| **`read_temp_Now(x, y)`** | Active Slot | Current state retrieval. |
| **`read_temp_Now(x+1, y)`**| Active Slot | East neighbor (stencil) access. |
| **`write_temp_Next(x, y, v)`**| Inactive Slot | State update (ping-pong write). |

## 4. Kernel implementation (WGSL)
Implementation of a discrete 2D diffusion operator using center-difference stencils.

```wgsl
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let y = id.y;
    
    if (x < uniforms.nx && y < uniforms.ny) {
        let p = get_params(); // Semantic aliasing (v7)
        let t_now = read_temp_Now(x, y);
        let s_now = read_source_Now(x, y);

        // Cardinal stencil summation
        let l = read_temp_Now(x + 1, y) + 
                read_temp_Now(x - 1, y) + 
                read_temp_Now(x, y + 1) + 
                read_temp_Now(x, y - 1) - (4.0 * t_now);

        var t_next = t_now + (p.k * p.dt * l);

        // Boundary constraint mapping
        if (s_now > 0.0) {
            t_next = s_now;
        }

        write_temp_Next(x, y, t_next);
    }
}
```

## 5. Implementation Constraints
- **Asynchronous Dispatch**: `engine.step()` and `engine.executeTransient()` are asynchronous. Sequential dispatches requiring state isolation must be awaited to prevent uniform staging buffer collisions.
- **Semantic Alignment**: The `SimulationParams` struct reflects the `config.params` object established at initialization. Dynamic parameter updates must maintain the declared layout.
- **Compilation Cycle**: `createSimulation()` allocates memory; `engine.use()` triggers JIT compilation of WebGPU pipelines.

## 6. Host-Side Orchestration (TypeScript)
```typescript
import { HypercubeGPUContext, createSimulation } from 'hypercube-gpu-core';

const context = new HypercubeGPUContext();
await context.initialize();

const engine = await createSimulation(manifest, context);
engine.use('step_diffusion', kernelSource);

async function loop() {
  await engine.step(100);
  engine.params.k = 0.15; // Dynamic parameter update
  requestAnimationFrame(loop);
}
simulate();
```
