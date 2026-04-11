# Hypercube GPU Core (v7.2)

Deterministic WebGPU compute framework for field-based numerical methods.

## Architecture
- **Manifest-Driven**: Simulation defined via JSON descriptor (dimensions, chunks, topology, contracts).
- **4-Pipe Standard**: Rigid binding protocol (Main, Sync, Topology, Control).
- **MasterBuffer**: Segmented VRAM (Standard f32 / Atomic i32 / Global f32) with footprint optimization.
- **GpuDispatcher**: Automated WGSL header generation and CAS-loop atomic emulation.
- **WGSL Validation**: Systematic syntax and binding audit before pipeline creation.
- **Kernel Extensibility**: Support for custom kernel injection or registry-based usage.
- **LogicalPartitionMapper**: Host-side spatial indexing for multi-chunk buffers.

## Core API

```typescript
import { GpuCoreFactory, HypercubeGPUContext } from 'hypercube-gpu-core';

const context = new HypercubeGPUContext();
await context.initialize();

const factory = new GpuCoreFactory();
const engine = await factory.build(config, descriptor, context);

await engine.use({ "PhysicRule": shaderSource });
await engine.step(1);
const data = await engine.io.readFace("field_name");
```

## Tooling
- `npm run test`: Vitest unit suite (174 tests).
- `npm run build:mcp`: esbuild production bundling for MCP server.
- `npm run start:mcp`: node dist/mcp_bundle.min.js.

## Structure
- `src/core`: Engine orchestration and dispatch logic.
- `src/gpu`: WebGPU context abstraction and resource management.
- `src/memory`: MasterBuffer allocation and pointer mapping.
- `src/compiler`: WGSL generation and pipeline orchestration.

## Documentation
- [Interactive Technical Specification](./docs/index.html)
