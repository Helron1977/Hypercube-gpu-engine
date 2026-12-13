import { WgslBlock } from './WgslComposer';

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
 * Hardware workgroup sizing constants.
 */
export class WgslConstantsBlock implements WgslBlock {
    readonly id = 'constants';
    readonly code: string;

    constructor(x: number = 8, y: number = 8, z: number = 1) {
        this.code =
            `const HYPERCUBE_WG_X: u32 = ${x}u;\n` +
            `const HYPERCUBE_WG_Y: u32 = ${y}u;\n` +
            `const HYPERCUBE_WG_Z: u32 = ${z}u;\n` +
            `const BOUNDARY_JOINT: u32 = 0u;\n` +
            `const BOUNDARY_CONTINUITY: u32 = 1u;\n` +
            `const BOUNDARY_PERIODIC: u32 = 1u;\n` +
            `const BOUNDARY_WALL: u32 = 2u;\n` +
            `const BOUNDARY_INFLOW: u32 = 3u;\n` +
            `const BOUNDARY_OUTFLOW: u32 = 4u;\n` +
            `const BOUNDARY_SYMMETRY: u32 = 5u;\n` +
            `const BOUNDARY_ABSORBING: u32 = 6u;\n` +
            `const BOUNDARY_CLAMPED: u32 = 7u;\n` +
            `const BOUNDARY_DIRICHLET: u32 = 8u;\n` +
            `const BOUNDARY_NEUMANN: u32 = 9u;\n` +
            `const BOUNDARY_MOVING_WALL: u32 = 10u;`;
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
        this.add(0, 4, 'storage, read', 'Uniforms', 'uniforms');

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

    constructor(faces: ShaderResourceMapping[], is3D: boolean) {
        const sig = is3D ? `x: u32, y: u32, z: u32` : `x: u32, y: u32`;
        const indexCall = is3D ? `getIndex3D(x, y, z)` : `getIndex(x, y)`;
        const lines: string[] = [];
        faces.forEach(f => {
            const isAtomic = f.type?.startsWith('atomic');
            const comp = f.numComponents || 1;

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
                    const ptrIdx = `uniforms.faces[${f.pointerOffset + sIdx}u]`;
                    const fullPtr = `${ptrIdx} * uniforms.strideFace + ${indexCall}`;

                    if (isAtomic) {
                        lines.push(`fn read_${f.name}_${s}(${sig}) -> f32 { return bitcast<f32>(atomicLoad(&sync_pipe[${fullPtr}])); }`);
                        if (f.type === 'atomic_f32') {
                            lines.push(`fn atomicAdd_${f.name}_${s}(${sig}, val: f32) { _hypercube_atomicAddF32(${fullPtr}, val); }`);
                        } else {
                            lines.push(`fn atomicAdd_${f.name}_${s}(${sig}, val: f32) { atomicAdd(&sync_pipe[${fullPtr}], i32(val)); }`);
                        }
                    } else if (comp > 1) {
                        const offset = `(${ptrIdx} + d) * uniforms.strideFace + ${indexCall}`;
                        lines.push(`fn read_${f.name}_${s}(${sig}, d: u32) -> f32 { return main_pipe[${offset}]; }`);
                        lines.push(`fn write_${f.name}_${s}(${sig}, d: u32, val: f32) { main_pipe[${offset}] = val; }`);
                    } else {
                        lines.push(`fn read_${f.name}_${s}(${sig}) -> f32 { return main_pipe[${fullPtr}]; }`);
                        lines.push(`fn write_${f.name}_${s}(${sig}, val: f32) { main_pipe[${fullPtr}] = val; }`);
                    }
                });
            }

            // 3. Unified API (Suffix-less, CPU-driven parity)
            const ptrRead = `uniforms.faces[${f.pointerOffset}u]`;
            const writeOffset = (f.numSlots > 1) ? '1u' : '0u';
            const ptrWrite = `uniforms.faces[${f.pointerOffset}u + ${writeOffset}]`;

            const fullPtrRead = `${ptrRead} * uniforms.strideFace + ${indexCall}`;
            const fullPtrWrite = `${ptrWrite} * uniforms.strideFace + ${indexCall}`;

            if (isAtomic) {
                lines.push(`fn read_${f.name}(${sig}) -> f32 { return bitcast<f32>(atomicLoad(&sync_pipe[${fullPtrRead}])); }`);
                if (f.type === 'atomic_f32') {
                    lines.push(`fn atomicAdd_${f.name}(${sig}, val: f32) { _hypercube_atomicAddF32(${fullPtrRead}, val); }`);
                } else {
                    lines.push(`fn atomicAdd_${f.name}(${sig}, val: f32) { atomicAdd(&sync_pipe[${fullPtrRead}], i32(val)); }`);
                }
            } else if (comp > 1) {
                const offsetR = `(${ptrRead} + d) * uniforms.strideFace + ${indexCall}`;
                const offsetW = `(${ptrWrite} + d) * uniforms.strideFace + ${indexCall}`;
                lines.push(`fn read_${f.name}(${sig}, d: u32) -> f32 { return main_pipe[${offsetR}]; }`);
                lines.push(`fn write_${f.name}(${sig}, d: u32, val: f32) { main_pipe[${offsetW}] = val; }`);
            } else {
                lines.push(`fn read_${f.name}(${sig}) -> f32 { return main_pipe[${fullPtrRead}]; }`);
                lines.push(`fn write_${f.name}(${sig}, val: f32) { main_pipe[${fullPtrWrite}] = val; }`);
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
 * Specialized block for Reduction mechanics.
 */
export class WgslReductionBlock implements WgslBlock {
    readonly id = 'reduction';
    readonly code = `
@group(0) @binding(1) var<storage, read_write> reduction_results: array<atomic<i32>>;

fn atomicAdd_reduction(idx: u32, val: f32, scale: f32) {
    atomicAdd(&reduction_results[idx], i32(val * scale));
}
    `;
}

/**
 * Vectorized 4-wide (vec4<f32>) contiguous X-row accessors for scalar standard faces.
 */
export class WgslVec4AccessorBlock implements WgslBlock {
    readonly id = 'vec4_accessors';
    readonly code: string;

    constructor(faces: ShaderResourceMapping[], is3D: boolean) {
        const sig = is3D ? `x: u32, y: u32, z: u32` : `x: u32, y: u32`;
        const indexCall = is3D ? `getIndex3D(x, y, z)` : `getIndex(x, y)`;
        const lines: string[] = [];

        for (const f of faces) {
            if (f.type?.startsWith('atomic') || (f.numComponents || 1) > 1) continue;
            const ptrRead = `uniforms.faces[${f.pointerOffset}u]`;
            const writeOffset = f.numSlots > 1 ? '1u' : '0u';
            const ptrWrite = `uniforms.faces[${f.pointerOffset}u + ${writeOffset}]`;

            lines.push(
`fn read4_${f.name}(${sig}) -> vec4<f32> {
    let base = ${ptrRead} * uniforms.strideFace + ${indexCall};
    return vec4<f32>(main_pipe[base], main_pipe[base + 1u], main_pipe[base + 2u], main_pipe[base + 3u]);
}
fn write4_${f.name}(${sig}, val: vec4<f32>) {
    let base = ${ptrWrite} * uniforms.strideFace + ${indexCall};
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
        is3D: boolean = false
    ) {
        const blocks: string[] = [];
        let totalSramBytes = 0;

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
    let g = i32(uniforms.ghosts);
    let pNx = i32(uniforms.nx) + 2 * g;
    let pNy = i32(uniforms.ny) + 2 * g;
    let pNz = i32(uniforms.nz) + 2 * g;
    let baseSlot = uniforms.faces[${t.pointerOffset}u];
    let sf = uniforms.strideFace;
    for (var idx = tid; idx < ${totalElems}u; idx = idx + ${threadsPerWg}u) {
        let tz = i32(idx / ${tileSlice}u);
        let rem = idx % ${tileSlice}u;
        let ty = i32(rem / ${tileW}u);
        let tx = i32(rem % ${tileW}u);
        let px = clamp(wgOriginX + tx + g, 0, pNx - 1);
        let py = clamp(wgOriginY + ty + g, 0, pNy - 1);
        let pz = clamp(wgOriginZ + tz + g, 0, pNz - 1);
        let cellOff = u32(pz) * uniforms.sliceSize + u32(py) * uniforms.strideRow + u32(px);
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
                blocks.push(
`const HYPERCUBE_TILE_HALO_${f}: u32 = ${h}u;
const HYPERCUBE_TILE_W_${f}: u32 = ${tileW}u;
const HYPERCUBE_TILE_H_${f}: u32 = ${tileH}u;
var<workgroup> _hc_tile_${f}: array<${elemType}, ${totalElems}>;

fn load_tile_${f}(lid: vec2<u32>, gid: vec2<u32>) {
    let wgOriginX = i32(gid.x) - i32(lid.x) - ${h};
    let wgOriginY = i32(gid.y) - i32(lid.y) - ${h};
    let tid = lid.y * ${wgX}u + lid.x;
    let g = i32(uniforms.ghosts);
    let pNx = i32(uniforms.nx) + 2 * g;
    let pNy = i32(uniforms.ny) + 2 * g;
    let baseSlot = uniforms.faces[${t.pointerOffset}u];
    let sf = uniforms.strideFace;
    for (var idx = tid; idx < ${totalElems}u; idx = idx + ${threadsPerWg}u) {
        let tx = i32(idx % ${tileW}u);
        let ty = i32(idx / ${tileW}u);
        let px = clamp(wgOriginX + tx + g, 0, pNx - 1);
        let py = clamp(wgOriginY + ty + g, 0, pNy - 1);
        let cellOff = u32(py) * uniforms.strideRow + u32(px);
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


