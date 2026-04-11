import { WgslBlock } from './WgslComposer';

/**
 * COMPILER: WgslBlocks
 * Collection of structured code blocks for the WGSL compiler factory.
 */

export interface ShaderResourceMapping {
    name: string;
    type: string;
    pointerOffset: number;
    numSlots: number;
    numComponents?: number;
    count?: number;
}

export class WgslConstantsBlock implements WgslBlock {
    readonly id = 'constants';
    readonly code: string;

    constructor(x: number = 8, y: number = 8, z: number = 1) {
        this.code = `// --- DYNAMIC WORKGROUP SCALING ---\n` +
            `override HYPERCUBE_WG_X: u32 = 8u;\n` +
            `override HYPERCUBE_WG_Y: u32 = 8u;\n` +
            `override HYPERCUBE_WG_Z: u32 = 1u;`;
    }
}

export class WgslResourceBlock implements WgslBlock {
    readonly id = 'resources';
    private bindings: string[] = [];

    constructor(usesAtomics: boolean, usesGlobals: boolean, globalAtomic: boolean = false) {
        this.add(0, 0, 'storage, read_write', 'array<f32>', 'data');
        this.add(0, 4, 'storage, read', 'Uniforms', 'uniforms');

        if (usesAtomics) {
            this.add(0, 1, 'storage, read_write', 'array<atomic<i32>>', 'dataAtomic');
        }

        if (usesGlobals) {
            const type = globalAtomic ? 'array<atomic<i32>>' : 'array<f32>';
            this.add(0, 3, 'storage, read_write', type, 'globals');
        }
    }

    private add(group: number, binding: number, storage: string, type: string, name: string) {
        this.bindings.push(`@group(${group}) @binding(${binding}) var<${storage}> ${name}: ${type};`);
    }

    get code(): string {
        return this.bindings.join('\n');
    }
}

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
            const suffixes = ['Now', 'Next', 'Old', 'Base'];

            for (let sIdx = 0; sIdx < f.numSlots; sIdx++) {
                const suffix = suffixes[sIdx];
                const ptrIdx = `uniforms.faces[${f.pointerOffset + sIdx}u]`;
                const fullPtr = `${ptrIdx} * uniforms.strideFace + ${indexCall}`;

                if (isAtomic) {
                    lines.push(`fn read_${f.name}_${suffix}(${sig}) -> f32 { return bitcast<f32>(atomicLoad(&dataAtomic[${fullPtr}])); }`);
                    lines.push(`fn atomicAdd_${f.name}_${suffix}(${sig}, val: f32) { atomicAdd(&dataAtomic[${fullPtr}], i32(val)); }`);
                } else if (comp > 1) {
                    const offset = `(${ptrIdx} + d) * uniforms.strideFace + ${indexCall}`;
                    lines.push(`fn read_${f.name}_${suffix}(${sig}, d: u32) -> f32 { return data[${offset}]; }`);
                    lines.push(`fn write_${f.name}_${suffix}(${sig}, d: u32, val: f32) { data[${offset}] = val; }`);
                } else {
                    lines.push(`fn read_${f.name}_${suffix}(${sig}) -> f32 { return data[${fullPtr}]; }`);
                    lines.push(`fn write_${f.name}_${suffix}(${sig}, val: f32) { data[${fullPtr}] = val; }`);
                }
            }
        });
        this.code = lines.join('\n');
    }
}

export class WgslAtomicBlock implements WgslBlock {
    readonly id = 'atomic_emulation';
    readonly code: string;

    constructor(hasAtomicF32Field: boolean, hasAtomicF32Global: boolean) {
        this.code = (hasAtomicF32Field || hasAtomicF32Global) ? `// Atomic F32 emulation logic here...` : ``;
    }
}

export class WgslGlobalBlock implements WgslBlock {
    readonly id = 'global_accessors';
    readonly code: string;

    constructor(globals: ShaderResourceMapping[]) {
        let byteOffset = 0;
        const lines: string[] = [];

        globals.forEach(g => {
            const idx = byteOffset / 4;
            const isAtomic = g.type.startsWith('atomic');
            const count = g.count || 1;

            if (isAtomic) {
                lines.push(`fn read_global_${g.name}(d: u32) -> f32 { return bitcast<f32>(atomicLoad(&globals[${idx}u + d])); }`);
                lines.push(`fn atomicAdd_global_${g.name}(d: u32, val: f32) { atomicAdd(&globals[${idx}u + d], i32(val)); }`);
            } else {
                lines.push(`fn read_global_${g.name}(d: u32) -> f32 { return globals[${idx}u + d]; }`);
                lines.push(`fn write_global_${g.name}(d: u32, val: f32) { globals[${idx}u + d] = val; }`);
            }
            byteOffset += count * 4;
        });
        this.code = lines.join('\n');
    }
}
