import { WgslBlock } from './WgslComposer';
import { BoundarySide } from '../types';

/**
 * Compile-time geometry specialization metadata for zero-overhead stride/boundary folding.
 */
export interface CompileGeometrySpec {
    strideRow: number;
    sliceSize: number;
    strideFace: number;
    ghosts: number;
    nx?: number;
    ny?: number;
    nz?: number;
    isMonoChunk?: boolean;
    boundaries?: Record<string, BoundarySide | undefined>;
}

const isPow2 = (n: number): boolean => n > 0 && (n & (n - 1)) === 0;
const f32Lit = (n: number): string => (Number.isInteger(n) ? `${n}.0` : String(n));
const faceSlotExpr = (idx: number): string => `uniforms.faces[${idx >> 2}u][${idx & 3}u]`;

/**
 * Standard data interface for WGSL face and global mappings.
 */
export interface ShaderResourceMapping {
    name: string;
    type: string;
    pointerOffset: number;
    numSlots: number;
    numComponents?: number;
    count?: number; // for globals
}

/**
 * Hardware workgroup sizing, boundary IDs, and optional compile-time geometry constants.
 */
export class WgslConstantsBlock implements WgslBlock {
    readonly id = 'constants';
    readonly code: string;

    constructor(x: number = 8, y: number = 8, z: number = 1, geometry?: CompileGeometrySpec) {
        const lines = [
            `const HYPERCUBE_WG_X: u32 = ${x}u;`,
            `const HYPERCUBE_WG_Y: u32 = ${y}u;`,
            `const HYPERCUBE_WG_Z: u32 = ${z}u;`,
            `const BOUNDARY_JOINT: u32 = 0u;`,
            `const BOUNDARY_CONTINUITY: u32 = 1u;`,
            `const BOUNDARY_PERIODIC: u32 = 1u;`,
            `const BOUNDARY_WALL: u32 = 2u;`,
            `const BOUNDARY_INFLOW: u32 = 3u;`,
            `const BOUNDARY_OUTFLOW: u32 = 4u;`,
            `const BOUNDARY_SYMMETRY: u32 = 5u;`,
            `const BOUNDARY_ABSORBING: u32 = 6u;`,
            `const BOUNDARY_CLAMPED: u32 = 7u;`,
            `const BOUNDARY_DIRICHLET: u32 = 8u;`,
            `const BOUNDARY_NEUMANN: u32 = 9u;`,
            `const BOUNDARY_MOVING_WALL: u32 = 10u;`
        ];

        if (geometry) {
            lines.push(`const HYPERCUBE_GHOSTS: u32 = ${geometry.ghosts}u;`);
            lines.push(`const HYPERCUBE_STRIDE_ROW: u32 = ${geometry.strideRow}u;`);
            lines.push(`const HYPERCUBE_SLICE_SIZE: u32 = ${geometry.sliceSize}u;`);
            lines.push(`const HYPERCUBE_STRIDE_FACE: u32 = ${geometry.strideFace}u;`);
            if (geometry.isMonoChunk && geometry.nx && geometry.ny) {
                lines.push(`const HYPERCUBE_NX: u32 = ${geometry.nx}u;`);
                lines.push(`const HYPERCUBE_NY: u32 = ${geometry.ny}u;`);
                lines.push(`const HYPERCUBE_NZ: u32 = ${geometry.nz || 1}u;`);
            }
        }

        this.code = lines.join('\n');
    }
}

/**
 * Managed resource bindings for Group 0.
 */
export class WgslUniformBlock implements WgslBlock {
    readonly id = 'uniform_struct';
    readonly code: string;

    constructor(layout: any) {
        this.code = layout.structWGSL;
    }
}

/**
 * Managed resource bindings for Group 0.
 */
export class WgslResourceBlock implements WgslBlock {
    readonly id = 'resources';
    private lines: string[] = [];

    constructor(usesAtomics: boolean, usesGlobals: boolean, usesStandard: boolean = true, globalAtomic: boolean = false) {
        if (usesStandard) {
            this.add(0, 0, 'storage, read_write', 'array<f32>', 'main_pipe');
        }
        this.add(0, 4, 'uniform', 'Uniforms', 'uniforms');

        if (usesAtomics) {
            this.add(0, 1, 'storage, read_write', 'array<atomic<i32>>', 'sync_pipe');
        }

        if (usesGlobals) {
            const type = globalAtomic ? 'array<atomic<i32>>' : 'array<f32>';
            this.add(0, 3, 'storage, read_write', type, 'control_pipe');
        }
    }

    private add(g: number, b: number, s: string, t: string, name: string) {
        this.lines.push(`@group(${g}) @binding(${b}) var<${s}> ${name}: ${t};`);
    }

    get code(): string { return this.lines.join('\n'); }
}

/**
 * Code generation for field accessors (macros).
 */
export class WgslAccessorBlock implements WgslBlock {
    readonly id = 'accessors';
    readonly code: string;

    constructor(faces: ShaderResourceMapping[], is3D: boolean, hasGeometry: boolean = false) {
        const sig = is3D ? `x: u32, y: u32, z: u32` : `x: u32, y: u32`;
        const indexCall = is3D ? `getIndex3D(x, y, z)` : `getIndex(x, y)`;
        const sfExpr = hasGeometry ? 'HYPERCUBE_STRIDE_FACE' : 'uniforms.strideFace';
        const lines: string[] = [];
        faces.forEach(f => {
            const isAtomic = f.type?.startsWith('atomic');
            const comp = f.numComponents || 1;

            const isF16x2 = f.type === 'f16' || f.type === 'f16x2';
            const isF16x4 = f.type === 'f16x4';
            const isU32 = f.type === 'u32';
            const isI32 = f.type === 'i32';

            const emitTypedAccessors = (fnSuffix: string, ptrReadExpr: string, ptrWriteExpr: string) => {
                const fullR = `${ptrReadExpr} * ${sfExpr} + ${indexCall}`;
                const fullW = `${ptrWriteExpr} * ${sfExpr} + ${indexCall}`;

                if (isAtomic) {
                    lines.push(`fn read_${f.name}${fnSuffix}(${sig}) -> f32 { return bitcast<f32>(atomicLoad(&sync_pipe[${fullR}])); }`);
                    if (f.type === 'atomic_f32') {
                        lines.push(`fn atomicAdd_${f.name}${fnSuffix}(${sig}, val: f32) { _hypercube_atomicAddF32(${fullR}, val); }`);
                    } else {
                        lines.push(`fn atomicAdd_${f.name}${fnSuffix}(${sig}, val: f32) { atomicAdd(&sync_pipe[${fullR}], i32(val)); }`);
                    }
                } else if (isF16x2) {
                    lines.push(`fn read_${f.name}${fnSuffix}(${sig}) -> vec2<f32> { return unpack2x16float(bitcast<u32>(main_pipe[${fullR}])); }`);
                    lines.push(`fn write_${f.name}${fnSuffix}(${sig}, val: vec2<f32>) { main_pipe[${fullW}] = bitcast<f32>(pack2x16float(val)); }`);
                } else if (isF16x4) {
                    const r0 = `${ptrReadExpr} * ${sfExpr} + ${indexCall}`;
                    const r1 = `(${ptrReadExpr} + 1u) * ${sfExpr} + ${indexCall}`;
                    const w0 = `${ptrWriteExpr} * ${sfExpr} + ${indexCall}`;
                    const w1 = `(${ptrWriteExpr} + 1u) * ${sfExpr} + ${indexCall}`;
                    lines.push(`fn read_${f.name}${fnSuffix}(${sig}) -> vec4<f32> { let lo = unpack2x16float(bitcast<u32>(main_pipe[${r0}])); let hi = unpack2x16float(bitcast<u32>(main_pipe[${r1}])); return vec4<f32>(lo.x, lo.y, hi.x, hi.y); }`);
                    lines.push(`fn write_${f.name}${fnSuffix}(${sig}, val: vec4<f32>) { main_pipe[${w0}] = bitcast<f32>(pack2x16float(val.xy)); main_pipe[${w1}] = bitcast<f32>(pack2x16float(val.zw)); }`);
                } else if (isU32) {
                    lines.push(`fn read_${f.name}${fnSuffix}(${sig}) -> u32 { return bitcast<u32>(main_pipe[${fullR}]); }`);
                    lines.push(`fn write_${f.name}${fnSuffix}(${sig}, val: u32) { main_pipe[${fullW}] = bitcast<f32>(val); }`);
                } else if (isI32) {
                    lines.push(`fn read_${f.name}${fnSuffix}(${sig}) -> i32 { return bitcast<i32>(main_pipe[${fullR}]); }`);
                    lines.push(`fn write_${f.name}${fnSuffix}(${sig}, val: i32) { main_pipe[${fullW}] = bitcast<f32>(val); }`);
                } else if (comp > 1) {
                    const offsetR = `(${ptrReadExpr} + d) * ${sfExpr} + ${indexCall}`;
                    const offsetW = `(${ptrWriteExpr} + d) * ${sfExpr} + ${indexCall}`;
                    lines.push(`fn read_${f.name}${fnSuffix}(${sig}, d: u32) -> f32 { return main_pipe[${offsetR}]; }`);
                    lines.push(`fn write_${f.name}${fnSuffix}(${sig}, d: u32, val: f32) { main_pipe[${offsetW}] = val; }`);
                } else {
                    lines.push(`fn read_${f.name}${fnSuffix}(${sig}) -> f32 { return main_pipe[${fullR}]; }`);
                    lines.push(`fn write_${f.name}${fnSuffix}(${sig}, val: f32) { main_pipe[${fullW}] = val; }`);
                }
            };

            // 1. Static Accessors (Suffix-based)
            for (let sIdx = 0; sIdx < f.numSlots; sIdx++) {
                const availableSuffixes = [`T${sIdx}`];

                // Compatibility Layer for V7
                if (f.numSlots === 2) {
                    if (sIdx === 0) availableSuffixes.push('Now');
                    if (sIdx === 1) availableSuffixes.push('Next');
                } else if (f.numSlots === 3) {
                    if (sIdx === 0) availableSuffixes.push('Now');
                    if (sIdx === 1) availableSuffixes.push('Next');
                    if (sIdx === 2) availableSuffixes.push('Old');
                }

                availableSuffixes.forEach(s => {
                    const ptrIdx = faceSlotExpr(f.pointerOffset + sIdx);
                    emitTypedAccessors(`_${s}`, ptrIdx, ptrIdx);
                });
            }

            // 3. Unified API (Suffix-less, CPU-driven parity)
            const ptrRead = faceSlotExpr(f.pointerOffset);
            const ptrWrite = faceSlotExpr(f.pointerOffset + (f.numSlots > 1 ? 1 : 0));
            emitTypedAccessors('', ptrRead, ptrWrite);

            // 4. Vector convenience accessors for vec2 / vec4 faces (matches f16x2/f16x4 ergonomics)
            if (!isAtomic && !isF16x2 && !isF16x4 && !isU32 && !isI32 && (comp === 2 || comp === 4)) {
                const vType = comp === 2 ? 'vec2<f32>' : 'vec4<f32>';
                const rArgs = Array.from({ length: comp }, (_, c) => `main_pipe[(${ptrRead} + ${c}u) * ${sfExpr} + idx]`).join(', ');
                const wStmts = ['x', 'y', 'z', 'w'].slice(0, comp)
                    .map((sw, c) => `main_pipe[(${ptrWrite} + ${c}u) * ${sfExpr} + idx] = val.${sw};`)
                    .join(' ');
                lines.push(`fn read_vec_${f.name}(${sig}) -> ${vType} { let idx = ${indexCall}; return ${vType}(${rArgs}); }`);
                lines.push(`fn write_vec_${f.name}(${sig}, val: ${vType}) { let idx = ${indexCall}; ${wStmts} }`);
            }
        });
        this.code = lines.join('\n');
    }
}

/**
 * Emulation helpers for f32 atomics.
 */
export class WgslAtomicBlock implements WgslBlock {
    readonly id = 'atomics';
    readonly code: string;

    constructor(hasF32AtomicsField: boolean, hasF32AtomicsGlobal: boolean) {
        let h = '';
        if (hasF32AtomicsField) {
            h += `fn _hypercube_atomicAddF32(idx: u32, val: f32) {
    var old_val = atomicLoad(&sync_pipe[idx]);
    loop {
        let new_val = bitcast<i32>(bitcast<f32>(old_val) + val);
        let res = atomicCompareExchangeWeak(&sync_pipe[idx], old_val, new_val);
        if (res.exchanged) { break; }
        old_val = res.old_value;
    }
}\n\n`;
        }
        if (hasF32AtomicsGlobal) {
            h += `fn _hypercube_atomicAddF32_global(idx: u32, val: f32) {
    var old_val = atomicLoad(&control_pipe[idx]);
    loop {
        let new_val = bitcast<i32>(bitcast<f32>(old_val) + val);
        let res = atomicCompareExchangeWeak(&control_pipe[idx], old_val, new_val);
        if (res.exchanged) { break; }
        old_val = res.old_value;
    }
}\n`;
        }
        this.code = h.trim();
    }
}

/**
 * Global workspace macros.
 */
export class WgslGlobalBlock implements WgslBlock {
    readonly id = 'globals_macros';
    readonly code: string;

    constructor(globals: ShaderResourceMapping[]) {
        let byteOffset = 0;
        const lines: string[] = [];

        globals.forEach(g => {
            const idx = byteOffset / 4;
            const isAtomic = g.type.startsWith('atomic');
            const isAtomicF32 = g.type === 'atomic_f32';

            if (isAtomic) {
                lines.push(`fn read_global_${g.name}(d: u32) -> f32 { return bitcast<f32>(atomicLoad(&control_pipe[${idx}u + d])); }`);
                if (isAtomicF32) {
                    lines.push(`fn atomicAdd_global_${g.name}(d: u32, val: f32) { _hypercube_atomicAddF32_global(${idx}u + d, val); }`);
                } else {
                    lines.push(`fn atomicAdd_global_${g.name}(d: u32, val: f32) { atomicAdd(&control_pipe[${idx}u + d], i32(val)); }`);
                }
            } else {
                lines.push(`fn read_global_${g.name}(d: u32) -> f32 { return control_pipe[${idx}u + d]; }`);
                lines.push(`fn write_global_${g.name}(d: u32, val: f32) { control_pipe[${idx}u + d] = val; }`);
            }
            byteOffset += (g.count || 1) * 4;
        });
        this.code = lines.join('\n');
    }
}

/**
 * Specialized block for Reduction mechanics with workgroup SRAM tree reduction.
 */
export class WgslReductionBlock implements WgslBlock {
    readonly id = 'reduction';
    readonly code: string;

    constructor(wgThreads: number = 64) {
        const size = Math.max(1, wgThreads);
        // Compute largest power of 2 <= size for tree reduction stride
        let initStride = 1;
        while ((initStride << 1) <= size) initStride <<= 1;
        const startStride = initStride === size ? (size >> 1) : initStride;

        this.code = `
@group(0) @binding(1) var<storage, read_write> reduction_results: array<atomic<i32>>;
var<workgroup> _hc_reduce_sram: array<f32, ${size}>;

fn atomicAdd_reduction(idx: u32, val: f32, scale: f32) {
    atomicAdd(&reduction_results[idx], i32(val * scale));
}

fn workgroupReduceAdd(idx: u32, lid: u32, val: f32, scale: f32) {
    _hc_reduce_sram[lid] = val;
    workgroupBarrier();
    var stride = ${startStride}u;
    loop {
        if (stride == 0u) { break; }
        if (lid < stride && (lid + stride) < ${size}u) {
            _hc_reduce_sram[lid] = _hc_reduce_sram[lid] + _hc_reduce_sram[lid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (lid == 0u) {
        atomicAdd(&reduction_results[idx], i32(_hc_reduce_sram[0u] * scale));
    }
}
`;
    }
}

/**
 * Vectorized 4-wide (vec4<f32>) contiguous X-row accessors for scalar standard faces.
 */
export class WgslVec4AccessorBlock implements WgslBlock {
    readonly id = 'vec4_accessors';
    readonly code: string;

    constructor(faces: ShaderResourceMapping[], is3D: boolean, hasGeometry: boolean = false) {
        const sig = is3D ? `x: u32, y: u32, z: u32` : `x: u32, y: u32`;
        const indexCall = is3D ? `getIndex3D(x, y, z)` : `getIndex(x, y)`;
        const sfExpr = hasGeometry ? 'HYPERCUBE_STRIDE_FACE' : 'uniforms.strideFace';
        const lines: string[] = [];

        for (const f of faces) {
            if (f.type?.startsWith('atomic') || (f.numComponents || 1) > 1) continue;
            const ptrRead = faceSlotExpr(f.pointerOffset);
            const ptrWrite = faceSlotExpr(f.pointerOffset + (f.numSlots > 1 ? 1 : 0));

            lines.push(
`fn read4_${f.name}(${sig}) -> vec4<f32> {
    let base = ${ptrRead} * ${sfExpr} + ${indexCall};
    return vec4<f32>(main_pipe[base], main_pipe[base + 1u], main_pipe[base + 2u], main_pipe[base + 3u]);
}
fn write4_${f.name}(${sig}, val: vec4<f32>) {
    let base = ${ptrWrite} * ${sfExpr} + ${indexCall};
    main_pipe[base] = val.x;
    main_pipe[base + 1u] = val.y;
    main_pipe[base + 2u] = val.z;
    main_pipe[base + 3u] = val.w;
}`
            );
        }

        this.code = lines.join('\n');
    }
}

/**
 * Zero-barrier inline boundary-safe accessors (read_bc_<face>).
 * In mono-chunk mode with ghosts === 0, evaluates periodic/physical BCs inline (0 separate passes).
 * In ghost-padded / multi-chunk mode (ghosts > 0), reads directly from the synchronized ghost shell.
 */
export class WgslInlineBoundaryBlock implements WgslBlock {
    readonly id = 'inline_boundaries';
    readonly code: string;

    constructor(faces: ShaderResourceMapping[], is3D: boolean, geometry?: CompileGeometrySpec) {
        const hasGeometry = !!geometry;
        const sfExpr = hasGeometry ? 'HYPERCUBE_STRIDE_FACE' : 'uniforms.strideFace';
        const srExpr = hasGeometry ? 'HYPERCUBE_STRIDE_ROW' : 'uniforms.strideRow';
        const ssExpr = hasGeometry ? 'HYPERCUBE_SLICE_SIZE' : 'uniforms.sliceSize';
        const gExpr = hasGeometry ? 'HYPERCUBE_GHOSTS' : 'uniforms.ghosts';
        const lines: string[] = [];

        const useInlineZeroGhost = !!(geometry && geometry.isMonoChunk && geometry.ghosts === 0 && geometry.nx && geometry.ny);
        const bounds = geometry?.boundaries || {};

        const sideFor = (name: string): BoundarySide => bounds[name] || bounds.all || { role: 'wall' };
        const sideVal = (s: BoundarySide): number => {
            if (s.value === undefined) return 0;
            return Array.isArray(s.value) ? (s.value[0] ?? 0) : s.value;
        };

        const emitAxisBc = (
            coordIn: string,
            coordOut: string,
            extent: number,
            negSide: BoundarySide,
            posSide: BoundarySide
        ): string[] => {
            const stmts: string[] = [];
            const negRole = negSide.role || 'wall';
            const posRole = posSide.role || 'wall';
            const negVal = sideVal(negSide);
            const posVal = sideVal(posSide);
            const wrapExpr = isPow2(extent)
                ? `i32(u32(${coordIn}) & ${extent - 1}u)`
                : `(((${coordIn}) % ${extent}) + ${extent}) % ${extent}`;

            // Negative boundary (coord < 0)
            switch (negRole) {
                case 'dirichlet':
                case 'inflow':
                case 'moving_wall':
                    stmts.push(`    if (${coordIn} < 0) { return ${f32Lit(negVal)}; }`);
                    break;
                case 'periodic':
                    stmts.push(`    if (${coordIn} < 0) { ${coordOut} = ${wrapExpr}; }`);
                    break;
                case 'outflow':
                case 'clamped':
                    stmts.push(`    if (${coordIn} < 0) { ${coordOut} = 0; }`);
                    break;
                case 'neumann':
                    stmts.push(`    if (${coordIn} < 0) { ${coordOut} = 0; bias = bias + f32(-${coordIn}) * ${f32Lit(negVal)}; }`);
                    break;
                case 'symmetry': {
                    const fac = negSide.factor ?? 1.0;
                    stmts.push(`    if (${coordIn} < 0) { ${coordOut} = min(${extent - 1}, -1 - ${coordIn});${fac !== 1.0 ? ` factor = factor * ${f32Lit(fac)};` : ''} }`);
                    break;
                }
                case 'absorbing': {
                    const fac = negSide.factor ?? 0.0;
                    stmts.push(`    if (${coordIn} < 0) { ${coordOut} = 0; factor = factor * ${f32Lit(fac)}; bias = bias + ${f32Lit(negVal)}; }`);
                    break;
                }
                case 'wall':
                default: {
                    const fac = negSide.factor ?? -1.0;
                    stmts.push(`    if (${coordIn} < 0) { ${coordOut} = min(${extent - 1}, -1 - ${coordIn}); factor = factor * ${f32Lit(fac)}; bias = bias + ${f32Lit(2 * negVal)}; }`);
                    break;
                }
            }

            // Positive boundary (coord >= extent)
            switch (posRole) {
                case 'dirichlet':
                case 'inflow':
                case 'moving_wall':
                    stmts.push(`    if (${coordIn} >= ${extent}) { return ${f32Lit(posVal)}; }`);
                    break;
                case 'periodic':
                    stmts.push(`    if (${coordIn} >= ${extent}) { ${coordOut} = ${wrapExpr}; }`);
                    break;
                case 'outflow':
                case 'clamped':
                    stmts.push(`    if (${coordIn} >= ${extent}) { ${coordOut} = ${extent - 1}; }`);
                    break;
                case 'neumann':
                    stmts.push(`    if (${coordIn} >= ${extent}) { ${coordOut} = ${extent - 1}; bias = bias + f32(${coordIn} - ${extent - 1}) * ${f32Lit(posVal)}; }`);
                    break;
                case 'symmetry': {
                    const fac = posSide.factor ?? 1.0;
                    stmts.push(`    if (${coordIn} >= ${extent}) { ${coordOut} = max(0, ${2 * extent - 1} - ${coordIn});${fac !== 1.0 ? ` factor = factor * ${f32Lit(fac)};` : ''} }`);
                    break;
                }
                case 'absorbing': {
                    const fac = posSide.factor ?? 0.0;
                    stmts.push(`    if (${coordIn} >= ${extent}) { ${coordOut} = ${extent - 1}; factor = factor * ${f32Lit(fac)}; bias = bias + ${f32Lit(posVal)}; }`);
                    break;
                }
                case 'wall':
                default: {
                    const fac = posSide.factor ?? -1.0;
                    stmts.push(`    if (${coordIn} >= ${extent}) { ${coordOut} = max(0, ${2 * extent - 1} - ${coordIn}); factor = factor * ${f32Lit(fac)}; bias = bias + ${f32Lit(2 * posVal)}; }`);
                    break;
                }
            }

            return stmts;
        };

        for (const f of faces) {
            if (f.type?.startsWith('atomic')) continue;
            const isF16x2 = f.type === 'f16' || f.type === 'f16x2';
            const isF16x4 = f.type === 'f16x4';
            const isU32 = f.type === 'u32';
            const isI32 = f.type === 'i32';
            if (!isF16x2 && !isF16x4 && (f.numComponents || 1) > 1) continue;

            const ptrRead = faceSlotExpr(f.pointerOffset);
            const retType = isF16x2 ? 'vec2<f32>' : isF16x4 ? 'vec4<f32>' : isU32 ? 'u32' : isI32 ? 'i32' : 'f32';

            const decodeCell = (cellExpr: string, affine: boolean): string => {
                const raw0 = `main_pipe[${ptrRead} * ${sfExpr} + ${cellExpr}]`;
                if (isF16x2) {
                    const u = `unpack2x16float(bitcast<u32>(${raw0}))`;
                    return affine ? `${u} * factor + vec2<f32>(bias)` : u;
                }
                if (isF16x4) {
                    const raw1 = `main_pipe[(${ptrRead} + 1u) * ${sfExpr} + ${cellExpr}]`;
                    const lo = `unpack2x16float(bitcast<u32>(${raw0}))`;
                    const hi = `unpack2x16float(bitcast<u32>(${raw1}))`;
                    const v4 = `vec4<f32>((${lo}).x, (${lo}).y, (${hi}).x, (${hi}).y)`;
                    return affine ? `${v4} * factor + vec4<f32>(bias)` : v4;
                }
                if (isU32) return `bitcast<u32>(${raw0})`;
                if (isI32) return `bitcast<i32>(${raw0})`;
                return affine ? `${raw0} * factor + bias` : raw0;
            };

            if (!useInlineZeroGhost) {
                if (is3D) {
                    lines.push(
`fn read_bc_${f.name}(ix: i32, iy: i32, iz: i32) -> ${retType} {
    let g = i32(${gExpr});
    let off = u32(iz + g) * ${ssExpr} + u32(iy + g) * ${srExpr} + u32(ix + g);
    return ${decodeCell('off', false)};
}`
                    );
                } else {
                    lines.push(
`fn read_bc_${f.name}(ix: i32, iy: i32) -> ${retType} {
    let g = i32(${gExpr});
    let off = u32(iy + g) * ${srExpr} + u32(ix + g);
    return ${decodeCell('off', false)};
}`
                    );
                }
                continue;
            }

            const nx = geometry!.nx!;
            const ny = geometry!.ny!;
            const nz = geometry!.nz || 1;
            const left = sideFor('left');
            const right = sideFor('right');
            const top = sideFor('top');
            const bottom = sideFor('bottom');
            const front = sideFor('front');
            const back = sideFor('back');

            const allPeriodic2D = left.role === 'periodic' && right.role === 'periodic' && top.role === 'periodic' && bottom.role === 'periodic';
            const allPeriodic3D = allPeriodic2D && front.role === 'periodic' && back.role === 'periodic';

            if (!is3D && allPeriodic2D) {
                const wx = isPow2(nx) ? `u32(ix) & ${nx - 1}u` : `u32(((ix % ${nx}) + ${nx}) % ${nx})`;
                const wy = isPow2(ny) ? `u32(iy) & ${ny - 1}u` : `u32(((iy % ${ny}) + ${ny}) % ${ny})`;
                lines.push(
`fn read_bc_${f.name}(ix: i32, iy: i32) -> ${retType} {
    let rx = ${wx};
    let ry = ${wy};
    let off = ry * ${srExpr} + rx;
    return ${decodeCell('off', false)};
}`
                );
            } else if (is3D && allPeriodic3D) {
                const wx = isPow2(nx) ? `u32(ix) & ${nx - 1}u` : `u32(((ix % ${nx}) + ${nx}) % ${nx})`;
                const wy = isPow2(ny) ? `u32(iy) & ${ny - 1}u` : `u32(((iy % ${ny}) + ${ny}) % ${ny})`;
                const wz = isPow2(nz) ? `u32(iz) & ${nz - 1}u` : `u32(((iz % ${nz}) + ${nz}) % ${nz})`;
                lines.push(
`fn read_bc_${f.name}(ix: i32, iy: i32, iz: i32) -> ${retType} {
    let rx = ${wx};
    let ry = ${wy};
    let rz = ${wz};
    let off = rz * ${ssExpr} + ry * ${srExpr} + rx;
    return ${decodeCell('off', false)};
}`
                );
            } else if (!is3D) {
                const body = [
                    `    var rx = ix;`,
                    `    var ry = iy;`,
                    `    var factor = 1.0;`,
                    `    var bias = 0.0;`,
                    ...emitAxisBc('ix', 'rx', nx, left, right),
                    ...emitAxisBc('iy', 'ry', ny, top, bottom),
                    `    let off = u32(ry) * ${srExpr} + u32(rx);`,
                    `    return ${decodeCell('off', true)};`
                ].join('\n');
                lines.push(`fn read_bc_${f.name}(ix: i32, iy: i32) -> ${retType} {\n${body}\n}`);
            } else {
                const body = [
                    `    var rx = ix;`,
                    `    var ry = iy;`,
                    `    var rz = iz;`,
                    `    var factor = 1.0;`,
                    `    var bias = 0.0;`,
                    ...emitAxisBc('ix', 'rx', nx, left, right),
                    ...emitAxisBc('iy', 'ry', ny, top, bottom),
                    ...emitAxisBc('iz', 'rz', nz, front, back),
                    `    let off = u32(rz) * ${ssExpr} + u32(ry) * ${srExpr} + u32(rx);`,
                    `    return ${decodeCell('off', true)};`
                ].join('\n');
                lines.push(`fn read_bc_${f.name}(ix: i32, iy: i32, iz: i32) -> ${retType} {\n${body}\n}`);
            }
        }

        this.code = lines.join('\n\n');
    }
}

export interface TileSpec {
    face: string;
    halo: number;
    pointerOffset: number;
    numComponents?: number;
}

export const MAX_WORKGROUP_SRAM_BYTES = 16384;

/**
 * Workgroup SRAM tiling block (var<workgroup>) for 2D and 3D stencil kernels.
 * Supports scalar (f32), vec2<f32>, and vec4<f32> SoA faces with compile-time SRAM budget check.
 */
export class WgslTileBlock implements WgslBlock {
    readonly id = 'workgroup_tiles';
    readonly code: string;

    constructor(
        tiles: TileSpec[],
        wgX: number = 8,
        wgY: number = 8,
        wgZ: number = 1,
        is3D: boolean = false,
        geometry?: CompileGeometrySpec
    ) {
        const blocks: string[] = [];
        let totalSramBytes = 0;
        const hasGeometry = !!geometry;
        const sfExpr = hasGeometry ? 'HYPERCUBE_STRIDE_FACE' : 'uniforms.strideFace';
        const srExpr = hasGeometry ? 'HYPERCUBE_STRIDE_ROW' : 'uniforms.strideRow';
        const ssExpr = hasGeometry ? 'HYPERCUBE_SLICE_SIZE' : 'uniforms.sliceSize';
        const gExpr = hasGeometry ? 'HYPERCUBE_GHOSTS' : 'uniforms.ghosts';
        const bounds = geometry?.boundaries || {};
        const isZeroGhostPeriodic = !!(
            geometry && geometry.isMonoChunk && geometry.ghosts === 0 && geometry.nx && geometry.ny &&
            (bounds.all?.role === 'periodic' || (bounds.left?.role === 'periodic' && bounds.right?.role === 'periodic' && bounds.top?.role === 'periodic' && bounds.bottom?.role === 'periodic'))
        );

        for (const t of tiles) {
            const f = t.face;
            const h = t.halo;
            const comp = t.numComponents || 1;
            if (comp !== 1 && comp !== 2 && comp !== 4) continue;

            const elemType = comp === 1 ? 'f32' : comp === 2 ? 'vec2<f32>' : 'vec4<f32>';
            const elemBytes = comp * 4;
            const tileW = wgX + h * 2;
            const tileH = wgY + h * 2;
            const tileD = is3D ? wgZ + h * 2 : 1;
            const tileSlice = tileW * tileH;
            const totalElems = tileSlice * tileD;
            const threadsPerWg = wgX * wgY * (is3D ? wgZ : 1);

            totalSramBytes += totalElems * elemBytes;
            if (totalSramBytes > MAX_WORKGROUP_SRAM_BYTES) {
                throw new Error(
                    `[KernelCompiler] Workgroup SRAM budget exceeded: @tile declarations require ${totalSramBytes} bytes (max WebGPU guarantee: ${MAX_WORKGROUP_SRAM_BYTES} bytes). Reduce workgroup_size or halo.`
                );
            }

            const loadExpr = comp === 1
                ? `main_pipe[baseSlot * sf + cellOff]`
                : comp === 2
                    ? `vec2<f32>(main_pipe[baseSlot * sf + cellOff], main_pipe[(baseSlot + 1u) * sf + cellOff])`
                    : `vec4<f32>(main_pipe[baseSlot * sf + cellOff], main_pipe[(baseSlot + 1u) * sf + cellOff], main_pipe[(baseSlot + 2u) * sf + cellOff], main_pipe[(baseSlot + 3u) * sf + cellOff])`;

            if (is3D) {
                const nx = geometry?.nx || 0;
                const ny = geometry?.ny || 0;
                const nz = geometry?.nz || 0;
                const pxExpr = isZeroGhostPeriodic && isPow2(nx) ? `u32(wgOriginX + tx) & ${nx - 1}u` : `u32(clamp(wgOriginX + tx + g, 0, pNx - 1))`;
                const pyExpr = isZeroGhostPeriodic && isPow2(ny) ? `u32(wgOriginY + ty) & ${ny - 1}u` : `u32(clamp(wgOriginY + ty + g, 0, pNy - 1))`;
                const pzExpr = isZeroGhostPeriodic && isPow2(nz) ? `u32(wgOriginZ + tz) & ${nz - 1}u` : `u32(clamp(wgOriginZ + tz + g, 0, pNz - 1))`;
                blocks.push(
`const HYPERCUBE_TILE_HALO_${f}: u32 = ${h}u;
const HYPERCUBE_TILE_W_${f}: u32 = ${tileW}u;
const HYPERCUBE_TILE_H_${f}: u32 = ${tileH}u;
const HYPERCUBE_TILE_D_${f}: u32 = ${tileD}u;
var<workgroup> _hc_tile_${f}: array<${elemType}, ${totalElems}>;

fn load_tile_${f}(lid: vec3<u32>, gid: vec3<u32>) {
    let wgOriginX = i32(gid.x) - i32(lid.x) - ${h};
    let wgOriginY = i32(gid.y) - i32(lid.y) - ${h};
    let wgOriginZ = i32(gid.z) - i32(lid.z) - ${h};
    let tid = lid.z * ${wgX * wgY}u + lid.y * ${wgX}u + lid.x;
    let g = i32(${gExpr});
    let pNx = i32(uniforms.nx) + 2 * g;
    let pNy = i32(uniforms.ny) + 2 * g;
    let pNz = i32(uniforms.nz) + 2 * g;
    let baseSlot = ${faceSlotExpr(t.pointerOffset)};
    let sf = ${sfExpr};
    for (var idx = tid; idx < ${totalElems}u; idx = idx + ${threadsPerWg}u) {
        let tz = i32(idx / ${tileSlice}u);
        let rem = idx % ${tileSlice}u;
        let ty = i32(rem / ${tileW}u);
        let tx = i32(rem % ${tileW}u);
        let px = ${pxExpr};
        let py = ${pyExpr};
        let pz = ${pzExpr};
        let cellOff = pz * ${ssExpr} + py * ${srExpr} + px;
        _hc_tile_${f}[idx] = ${loadExpr};
    }
    workgroupBarrier();
}

fn read_tile_${f}(lid: vec3<u32>, dx: i32, dy: i32, dz: i32) -> ${elemType} {
    let tx = u32(i32(lid.x) + ${h} + dx);
    let ty = u32(i32(lid.y) + ${h} + dy);
    let tz = u32(i32(lid.z) + ${h} + dz);
    return _hc_tile_${f}[tz * ${tileSlice}u + ty * ${tileW}u + tx];
}`
                );
            } else {
                const nx = geometry?.nx || 0;
                const ny = geometry?.ny || 0;
                const pxExpr = isZeroGhostPeriodic && isPow2(nx) ? `u32(wgOriginX + tx) & ${nx - 1}u` : `u32(clamp(wgOriginX + tx + g, 0, pNx - 1))`;
                const pyExpr = isZeroGhostPeriodic && isPow2(ny) ? `u32(wgOriginY + ty) & ${ny - 1}u` : `u32(clamp(wgOriginY + ty + g, 0, pNy - 1))`;
                blocks.push(
`const HYPERCUBE_TILE_HALO_${f}: u32 = ${h}u;
const HYPERCUBE_TILE_W_${f}: u32 = ${tileW}u;
const HYPERCUBE_TILE_H_${f}: u32 = ${tileH}u;
var<workgroup> _hc_tile_${f}: array<${elemType}, ${totalElems}>;

fn load_tile_${f}(lid: vec2<u32>, gid: vec2<u32>) {
    let wgOriginX = i32(gid.x) - i32(lid.x) - ${h};
    let wgOriginY = i32(gid.y) - i32(lid.y) - ${h};
    let tid = lid.y * ${wgX}u + lid.x;
    let g = i32(${gExpr});
    let pNx = i32(uniforms.nx) + 2 * g;
    let pNy = i32(uniforms.ny) + 2 * g;
    let baseSlot = ${faceSlotExpr(t.pointerOffset)};
    let sf = ${sfExpr};
    for (var idx = tid; idx < ${totalElems}u; idx = idx + ${threadsPerWg}u) {
        let tx = i32(idx % ${tileW}u);
        let ty = i32(idx / ${tileW}u);
        let px = ${pxExpr};
        let py = ${pyExpr};
        let cellOff = py * ${srExpr} + px;
        _hc_tile_${f}[idx] = ${loadExpr};
    }
    workgroupBarrier();
}

fn read_tile_${f}(lid: vec2<u32>, dx: i32, dy: i32) -> ${elemType} {
    let tx = u32(i32(lid.x) + ${h} + dx);
    let ty = u32(i32(lid.y) + ${h} + dy);
    return _hc_tile_${f}[ty * ${tileW}u + tx];
}`
                );
            }
        }

        this.code = blocks.join('\n\n');
    }
}


