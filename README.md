# hypercube-gpu-core (v7.0.0-core)

WebGPU Compute Core for field-based numerical methods. Implements shared memory layout and automated shader header generation.

## Technical Specifications
- **MasterBuffer**: Host-mirrored VRAM partitioning for state synchronization.
- **Batched Orchestration**: Unified command encoding for multi-rule compute passes.
- **Shared Memory Model**: Asynchronous uniform updates and multiple binding layouts.
- **Global Manifest (v7)**: Direct access to global simulation parameters via Binding 3.
- **WGSL Macro System**: Automated generation of temporal accessors (`Now`, `Next`, `Old`).
- **Transient Dispatch**: One-shot compute execution (`executeTransient`).
- **Dynamic Injection**: Mid-simulation data manipulation via state buffer.

## Verification
1. Install: `npm install`
2. Test Suite: `npm run test`
3. DX Hub: `npm run dev` (Local documentation server)

## Multi-Engine Configuration

```typescript
import { createSimulation, linkSimulation, SharedMasterBuffer } from 'hypercube-gpu-core';

// Shared physical memory allocation (1GB)
const shared = new SharedMasterBuffer(1024 * 1024 * 1024);

// Engine linking to shared buffer
const engineA = await linkSimulation(manifestA, shared);
const engineB = await linkSimulation(manifestB, shared);
```

## Documentation Registry
| Module | Reference |
| :--- | :--- |
| **Architecture** | [Technical Specifications](./docs/ARCHITECTURE.md) |
| **Principles** | [Development Protocols](./docs/CORE_PRINCIPLES.md) |
| **API Guide** | [Documentation Index](./docs/index.html) |
| **ADR** | [Decision Records](./docs/adr/README.md) |
| **Guidelines** | [Code Standards](./agents/README.md) |

## License
MIT — Hypercube GPU Core (Helron/Hypercube)
