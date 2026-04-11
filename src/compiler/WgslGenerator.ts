import { FaceMapping, GlobalMapping } from '../infrastructure/DataContract';
import { ShaderResourceMapping } from '../infrastructure/wgsl/WgslBlocks';
import { WgslComposer } from '../infrastructure/wgsl/WgslComposer';
import { WgslConstantsBlock, WgslResourceBlock, WgslAccessorBlock, WgslAtomicBlock, WgslGlobalBlock } from '../infrastructure/wgsl/WgslBlocks';
import { WgslAudit } from '../infrastructure/wgsl/WgslAudit';

// Using dispatcher location temporarily until Phase 3 (Binding) is complete
import { UniformLayout } from '../binding/UniformLayout';

/**
 * COMPILER: WgslGenerator
 * Generator for WGSL kernel headers based on simulation descriptors.
 * Refactored as a standalone tool in the 'Compiler' factory.
 */

export interface WgslHeaderResult {
    code: string;
    usesAtomics: boolean;
    usesGlobals: boolean;
    toString(): string;
}

export class WgslGenerator {

    public static detectRequirements(kernelSource: string): { usesAtomics: boolean, usesGlobals: boolean } {
        const isDiscovery = kernelSource === "";
        const globRegex = /\b(?!global_invocation_id)\w*global\w*\b|globals\[|atomicAdd_global/;
        const atomRegex = /\batomic(?!Add_global)\w*\b|dataAtomic/;

        return {
            usesGlobals: isDiscovery || globRegex.test(kernelSource),
            usesAtomics: isDiscovery || atomRegex.test(kernelSource)
        };
    }

    public static getHeader(
        mode: string,
        faces: FaceMapping[] = [],
        layout: UniformLayout,
        globals: GlobalMapping[] = [],
        usesAtomicsManual?: boolean,
        usesGlobalsManual?: boolean,
        paramNames: string[] = [],
        workgroupSize: { x: number, y: number, z: number } = { x: 8, y: 8, z: 1 },
        is3DManual?: boolean,
        debug: boolean = false
    ): WgslHeaderResult {
        const composer = new WgslComposer();

        // Ensure inputs are arrays
        const safeFaces = Array.isArray(faces) ? faces : [];
        const safeGlobals = Array.isArray(globals) ? globals : [];

        const is3D = is3DManual ?? (mode.toLowerCase().includes('3d') ||
            safeFaces.some(f => f.type === 'tensor3D' || f.numComponents === 27 || /^[uvw].*z$/i.test(f.name)));

        const usesAtomics = usesAtomicsManual ?? safeFaces.some(f => f.type?.startsWith('atomic'));
        const usesGlobals = usesGlobalsManual ?? (safeGlobals.length > 0 && mode !== 'Reduction');
        const hasAtomicsInGlobals = safeGlobals.some(g => g.type?.startsWith('atomic'));

        const hasAtomicF32Field = safeFaces.some(f => f.type === 'atomic_f32') && usesAtomics;
        const hasAtomicF32Global = safeGlobals.some(g => g.type === 'atomic_f32') && usesGlobals;

        // Constants and resources
        composer.add(new WgslConstantsBlock(workgroupSize.x, workgroupSize.y, workgroupSize.z));
        composer.add(new WgslResourceBlock(usesAtomics, usesGlobals, hasAtomicsInGlobals));

        // Uniforms Struct (Dynamic)
        composer.add({ id: 'structs', code: layout.structWGSL });

        // Emulation
        composer.add(new WgslAtomicBlock(hasAtomicF32Field, hasAtomicF32Global));

        // Parameters (Dynamic)
        if (paramNames.length > 0) {
            composer.add(this.getParamsBlock(paramNames, layout));
        }

        // Indexing
        composer.add(this.getIndexingBlock());

        // Accessors
        const faceMappings: ShaderResourceMapping[] = safeFaces.map(f => ({
            name: f.name,
            type: f.type || 'f32',
            pointerOffset: f.pointerOffset,
            numSlots: f.numSlots,
            numComponents: f.numComponents
        }));
        composer.add(new WgslAccessorBlock(faceMappings, is3D));

        // Globals
        if (safeGlobals.length > 0 && usesGlobals) {
            const globalMappings: ShaderResourceMapping[] = safeGlobals.map(g => ({
                name: g.name,
                type: g.type,
                pointerOffset: 0,
                numSlots: 1,
                count: g.count
            }));
            composer.add(new WgslGlobalBlock(globalMappings));
        }

        const code = composer.render();
        if (debug) {
            const audit = WgslAudit.audit(code);
            if (!audit.valid) {
                throw new Error(`[WGSL Header Error] ${audit.errors.join('\n')}`);
            }
        }

        return {
            code,
            usesAtomics,
            usesGlobals,
            toString() { return this.code; }
        };
    }

    private static getParamsBlock(names: string[], layout: UniformLayout): { id: string, code: string } {
        let h = `struct SimulationParams {\n`;
        const count = layout.PARAMS_COUNT;
        names.slice(0, count).forEach(name => { if (name) h += `    ${name}: f32,\n`; });
        h += `};\n\nfn get_params() -> SimulationParams {\n    return SimulationParams(\n`;
        const m = [];
        for (let i = 0; i < Math.min(names.length, count); i++) {
            if (names[i]) m.push(`        uniforms.params[${i}u]`);
        }
        if (m.length > 0) {
            h += m.join(',\n') + '\n    );\n}';
        } else {
            h += `    );\n}`;
        }
        return { id: 'params', code: h };
    }

    private static getIndexingBlock(): { id: string, code: string } {
        const dimensions = `fn getPhysicalNx() -> u32 { return uniforms.nx + uniforms.ghosts * 2u; }
fn getPhysicalNy() -> u32 { return uniforms.ny + uniforms.ghosts * 2u; }`;

        const index2D = `fn getIndex(x: u32, y: u32) -> u32 {
    return (y + uniforms.ghosts) * uniforms.strideRow + (x + uniforms.ghosts);
}`;
        const index3D = `fn getIndex3D(x: u32, y: u32, z: u32) -> u32 {
    return (z + uniforms.ghosts) * (uniforms.strideRow * uniforms.physicalNy) + (y + uniforms.ghosts) * uniforms.strideRow + (x + uniforms.ghosts);
}`;
        return { id: 'indexing', code: dimensions + '\n\n' + index2D + '\n\n' + index3D };
    }
}
