# Contributing to Hypercube GPU Core

## Scientific Protocol
All contributions must adhere to the **Scientific Protocol** defined in [CORE_PRINCIPLES.md](./docs/CORE_PRINCIPLES.md). 

1. **Rigor & Accuracy**: Every logic change must be mathematically verified.
2. **Methodological Focus**: Prioritize process and results over intent.
3. **Conciseness**: Eliminate redundant terminology in comments and documentation.

## Development Workflow
1. **Fork the repository**.
2. **Create a feature branch** (`feat/your-feature` or `fix/your-fix`).
3. **Implement Atomic Validation**: No feature is accepted without a corresponding unit test in `tests/unit/`.
4. **Verify Integrity**: Run `npm run test` to ensure 100% pass rate.
5. **Submit a Pull Request**: Provide a technical summary of the changes and the verification methodology.

## Technical Standards
- **TypeScript**: Use strict typing and follow existing patterns.
- **WGSL**: Ensure all kernels are layout-agnostic and use the generated macros.
- **Documentation**: Update `ARCHITECTURE.md` or the ADR registry if the core logic is modified.

---
*Hypercube Framework Node — Determinism First*
