# Hypercube GPU Core: Documentation Index

WebGPU compute framework for field-based numerical simulation. Includes shared memory management, automated shader header generation, and manifest-based resource validation.

## Documentation Hub
Technical specifications and API documentation:
- [**Documentation Index (index.html)**](./index.html)

## Basic Implementation (Quickstart)

```typescript
import { createSimulation, SimulationBuilder } from 'hypercube-gpu-core';

// 1. Simulation descriptor initialization
const manifest = new SimulationBuilder('My Simulation')
  .withDimensions(512, 256)
  .addFace('field_A', 'scalar', true)
  .addRule('compute', kernelSource)
  .build();

const engine = await createSimulation(manifest);

// 2. Kernel registration
engine.use({ 'collision': lbmSource });

// 3. Simulation step execution
async function loop() {
  await engine.step(1); 
  const data = await engine.io.readFace('field_A');
  requestAnimationFrame(loop);
}
```

## Kernel Template Convention
Hypercube kernels are **Templates** managed by the Dynamic ABI. To ensure hardware portability and multi-chunk compatibility, you **must not** hardcode workgroup sizes.

Use the system constants:
```wgsl
@compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, HYPERCUBE_WG_Z)
fn main(...) { ... }
```
The framework automatically injects these values at pipeline creation based on GPU limits and grid topology. Hardcoding numeric values will trigger an `AuditError`.

## Core Components
- **MasterBuffer**: Deterministic VRAM partitioning for Standard and Atomic data.
- **GpuDispatcher**: WGSL macro injection and CAS loop generation for atomic floats.
- **UniformLayout**: Host-device synchronization schema.

## Framework Attributes
- **Memory Layout**: Deterministic VRAM partitioning via `MasterBuffer`.
- **Standards Compliance**: WebGPU 1.0 specification adherence.
- **Resource Validation**: Manifest-based contract enforcement via `DataContract`.

## Contribution
Refer to the **Technical Guides** to add new Mother-Models or extend the core dispatcher.

---
© 2026 Hypercube Labs — Technical Specification v7.0.0-core
