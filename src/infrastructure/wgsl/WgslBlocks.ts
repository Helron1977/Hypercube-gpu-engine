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
        this.code = `override HYPERCUBE_WG_X: u32 = ${x}u;\n` +
            `override HYPERCUBE_WG_Y: u32 = ${y}u;\n` +
            `override HYPERCUBE_WG_Z: u32 = ${z}u;`;
    }
}

/**
 * Managed resource bindings for Group 0.
 */
export class WgslResourceBlock implements WgslBlock {
    readonly id = 'resources';
    private lines: string[] = [];

    constructor(usesAtomics: boolean, usesGlobals: boolean, globalAtomic: boolean = false) {
        this.add(0, 0, 'storage, read_write', 'array<f32>', 'main_pipe');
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

    constructor(faces: ShaderResourceMapping[], is3D: boolean) {
        const sig = is3D ? `x: u32, y: u32, z: u32` : `x: u32, y: u32`;
        const indexCall = is3D ? `getIndex3D(x, y, z)` : `getIndex(x, y)`;
        const lines: string[] = [];
        const suffixes = ['Now', 'Next', 'Old', 'Base'];

        faces.forEach(f => {
            const isAtomic = f.type?.startsWith('atomic');
            const comp = f.numComponents || 1;

            for (let sIdx = 0; sIdx < f.numSlots; sIdx++) {
                const s = suffixes[sIdx];
                const ptrIdx = `uniforms.faces[${f.pointerOffset + sIdx}u]`;
                const fullPtr = `${ptrIdx} * uniforms.strideFace + ${indexCall}`;

                if (isAtomic) {
                    lines.push(`fn read_${f.name}_${s}(${sig}) -> f32 { return bitcast<f32>(atomicLoad(&sync_pipe[${fullPtr}])); }`);
                    lines.push(`fn atomicAdd_${f.name}_${s}(${sig}, val: f32) { atomicAdd(&sync_pipe[${fullPtr}], i32(val)); }`);
                } else if (comp > 1) {
                    const offset = `(${ptrIdx} + d) * uniforms.strideFace + ${indexCall}`;
                    lines.push(`fn read_${f.name}_${s}(${sig}, d: u32) -> f32 { return main_pipe[${offset}]; }`);
                    lines.push(`fn write_${f.name}_${s}(${sig}, d: u32, val: f32) { main_pipe[${offset}] = val; }`);
                } else {
                    lines.push(`fn read_${f.name}_${s}(${sig}) -> f32 { return main_pipe[${fullPtr}]; }`);
                    lines.push(`fn write_${f.name}_${s}(${sig}, val: f32) { main_pipe[${fullPtr}] = val; }`);
                }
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

