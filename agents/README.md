# Technical Integration: AI Agent Protocols (v8.0)

All contributions to Hypercube GPU Core must follow the documentation hierarchy below:

## Reference Hierarchy
1. **[Architecture Specification](../docs/ARCHITECTURE.md)** — Group 0 bindings, `MasterBuffer` (`packed`/`sharded`), `UniformRing` multi-parity ABI, `ComputeGraph`, axial `X -> Y -> Z` halo exchange, and 2-pass GPU reduction.
2. **[Kernel Implementation Guide](../docs/guides/kernel-implementation.md)** — Sovereign WGSL directives, generated accessors (`read_*`, `write_*`, `read_bc_*`, `get_params()`), and host orchestration.
3. **[HTML Technical Reference](../docs/index.html)** — Standalone v8.0 specification summary.
4. **[Manifest JSON Schema](../schemas/hypercube.schema.json)** — Declarative configuration and workflow contract.
