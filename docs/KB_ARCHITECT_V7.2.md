# ARCHITECTURAL KNOWLEDGE BASE (V7.2)

## 1. COMPONENT MAP & RESPONSIBILITIES

| Component | Responsibility | Current Status |
| :--- | :--- | :--- |
| `GpuEngine` | Core orchestration and parameters. | Stable (Orchestration only). |
| `GpuIoSubsystem` | Host/Device I/O and spatial mapping. | **CRITICAL**: Handle `vGrid.chunks` empty check in `validateChunk`. |
| `WgslHeaderGenerator` | Code generation for shaders. | **CRITICAL**: `globals.some` failing (type mismatch) and `layout` undefined. |
| `LogicalPartitionMapper` | Memory view mapping. | **REGRESSION**: Parity with `rawBuffer` lost. |
| `UniformStagingManager` | Staging buffer management. | **BUG**: Incorrect size initialization (256 vs 512). |
| `GpuStorage` | Physical buffer ownership (Pipes). | Defined in Spec V7.2. |

## 2. CRITICAL REGRESSION ANALYSIS (22+46 FAILURES)

### 2.1 Type Mismatch in WgslHeaderGenerator
- **Symptom**: `TypeError: globals.some is not a function`.
- **Diagnosis**: `globals` is likely passed as an object instead of an array, or is undefined.
- **Location**: `src/dispatchers/WgslHeaderGenerator.ts:50`.

### 2.2 Uninitialized vGrid in GpuIoSubsystem
- **Symptom**: `TypeError: Cannot read properties of undefined (reading 'find')`.
- **Diagnosis**: `this.vGrid` or `this.vGrid.chunks` is not initialized before calling `readInnerFace` (delegates to `validateChunk`).
- **Location**: `src/GpuIoSubsystem.ts:38`.

### 2.3 Layout Context Missing
- **Symptom**: `TypeError: Cannot read properties of undefined (reading 'structWGSL')`.
- **Diagnosis**: `layout` object passed to `getHeader` is undefined.
- **Location**: `src/dispatchers/WgslHeaderGenerator.ts:60`.

## 3. TDD ROADMAP (PRIORITY ORDER)

1.  **Fix WgslHeaderGenerator Types**: Ensure `globals` and `faces` are robustly handled even if empty/missing. Ensure `layout` is required or has a fallback.
2.  **Fix GpuEngine Initialization**: Ensure `vGrid` is populated during constructor or engine init before any data access.
3.  **Fix UniformStagingManager Sizing**: Align footprint calculation with the expected 512 minimum.
4.  **Fix LogicalPartitionMapper Parity**: Verify offset calculations against `rawBuffer` alignment rules.

## 4. DESIGN CONSTRAINTS (REF: ARCHITECT_SPEC_V7.2.md)
- Allocation and offsets must go through `MemoryLayout`.
- GPU Buffers are isolated by Pipes (0=Main, 1=Sync, 2=Exchange, 3=Control, 4=Uniforms).
- Strict bit-perfect parity required with legacy V6 where applicable.
