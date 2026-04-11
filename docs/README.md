# Hypercube GPU Core: Technical Documentation Index

## API Reference
- [Interactive Technical Specification](./index.html)

## Development Guides
- [Kernel Implementation Guide](./guides/kernel-implementation.md)

## Core Components
- **GpuEngine**: Execution orchestration and rule dispatch.
- **GpuIoSubsystem**: Unified asynchronous I/O and field statistics.
- **GpuStorage**: VRAM lifecycle and Hardware/Mock abstraction.
- **LogicalPartitionMapper**: Deterministic spatial layout resolution.

## Constraints
- **Uniform Alignment**: Strict 256-byte boundaries.
- **Stride Length**: Minimum 16-float parity for atomic segments.
- **Thread Topology**: Workgroup size must follow `HYPERCUBE_WG_*` dynamic templates.
