import { FaceMapping, GlobalMapping } from '../infrastructure/DataContract';
import { UniformLayout } from '../binding/UniformLayout';
import { WgslComposer } from '../infrastructure/wgsl/WgslComposer';
import { WgslConstantsBlock, WgslUniformBlock, WgslResourceBlock, WgslAccessorBlock, WgslAtomicBlock, WgslGlobalBlock, ShaderResourceMapping, WgslReductionBlock } from '../infrastructure/wgsl/WgslBlocks';
import { WgslAudit } from '../infrastructure/wgsl/WgslAudit';
import { WorkgroupSize, PipelineMetadata } from '../core/interfaces/ICommon';

import { DirectiveScanner } from './DirectiveScanner';

/**
 * COMPILER: KernelCompiler [V9 SOVEREIGN]
 * Unified engine for shader assembly and validation.
 * Optimized for Sovereign V7.2 architecture.
 */
export class KernelCompiler {
    private readonly scanner: DirectiveScanner;

    constructor() {
        this.scanner = new DirectiveScanner();
    }


    /**
     * UNIFIED COMPILATION ENGINE [V9]
     * The single source of truth for all shader generation.
     */
    public compile(
        id: string,
        source: string,
        faces: FaceMapping[],
        layout: UniformLayout,
        globals: GlobalMapping[] = [],
        paramNames: string[] = [],
        workgroupSize: WorkgroupSize = { x: 8, y: 8, z: 1 },
        is3D: boolean = false,
        debug: boolean = false,
        mode: 'Simulation' | 'Reduction' = 'Simulation',
        entryPoint: string = 'main'
    ): any {

        const report = this.scanner.scan(source);
        const composer = new WgslComposer();

        // 1. HEADER ASSEMBLY
        composer.add(new WgslConstantsBlock(workgroupSize.x, workgroupSize.y, workgroupSize.z));
        composer.add({ id: 'structs', code: layout.structWGSL });

        const usesAtomics = mode === 'Reduction'
            ? false
            : (report.usesAtomics || faces.some(f => f.type?.startsWith('atomic')));
        const usesGlobals = report.usesGlobals || (globals.length > 0 && globals.some(g => source.includes(`_${g.name}`)));
        const hasAtomicsInGlobals = globals.some(g => g.type?.startsWith('atomic'));
        composer.add(new WgslResourceBlock(usesAtomics, usesGlobals, true, hasAtomicsInGlobals));

        const hasF32AtomicsField = usesAtomics && faces.some(f => f.type === 'atomic_f32');
        const hasF32AtomicsGlobal = usesGlobals && globals.some(g => g.type === 'atomic_f32');
        if (hasF32AtomicsField || hasF32AtomicsGlobal) {
            composer.add(new WgslAtomicBlock(hasF32AtomicsField, hasF32AtomicsGlobal));
        }

        composer.add(this.getIndexingBlock());
        if (paramNames.length > 0) composer.add(this.getParamsBlock(paramNames, layout));

        // FACE MAPPING (Pass metadata to WgslAccessorBlock)
        const resourceMappings: ShaderResourceMapping[] = faces.map(f => {
            // SECURITY SCAN: Check if the source code explicitly uses parity accessors
            const usesParity = source.includes(`_${f.name}_Now`) || source.includes(`_${f.name}_Next`);
            const needsRotation = (f as any).isPingPong || (f as any).requiresSync || (f as any).numSlots > 1 || usesParity;

            const m = {
                name: f.name,
                type: f.type || 'f32',
                pointerOffset: f.pointerOffset,
                numSlots: needsRotation ? 2 : 1,
                numComponents: (f as any).numComponents || 1
            };
            if (debug) {
                console.log(`[KernelCompiler V9] MAP FACE: ${m.name}, Slots: ${m.numSlots} (Auto-detected Parity: ${usesParity})`);
            }
            return m;
        });
        composer.add(new WgslAccessorBlock(resourceMappings, is3D));

        if (usesGlobals && globals.length > 0) {
            const globalMappings: ShaderResourceMapping[] = globals.map(g => ({
                name: g.name,
                type: g.type,
                pointerOffset: 0,
                numSlots: 1,
                count: g.count
            }));
            composer.add(new WgslGlobalBlock(globalMappings));
        }

        if (mode === 'Reduction') composer.add(new WgslReductionBlock());

        const headerCode = composer.render();

        // 2. ROBUST RENAMING
        // We use split/join for absolute replacement of the function declaration
        const targetDecl = `fn ${entryPoint}(`;
        let renamedSource = source;
        if (source.includes(targetDecl)) {
            renamedSource = source.split(targetDecl).join('fn hypercube_main(');
        } else {
            // Fallback for cases with extra spaces
            renamedSource = source.replace(new RegExp(`fn\\s+${entryPoint}\\s*\\(`, 'g'), 'fn hypercube_main(');
        }

        const fullCode = headerCode + renamedSource;

        if (debug || id.includes('Identity')) {
            console.log(`\n--- [KernelCompiler V10 SOURCE REVEAL: ${id}] ---\n${fullCode}\n--- END SOURCE ---\n`);
        }

        const audit = WgslAudit.audit(fullCode);
        if (!audit.valid) {
            console.error(`[KernelCompiler V9] Audit Failed for ${id}:`, audit.errors);
            throw new Error(`WGSL Audit Failed: ${audit.errors.join(', ')}`);
        }

        return {
            id,
            code: fullCode,
            source: fullCode,
            effectiveEntryPoint: 'hypercube_main',
            compute: { entryPoint: 'hypercube_main' },
            layout,
            audit,
            faceMappings: resourceMappings,
            report: report as any,
            metadata: {
                usesAtomics,
                usesGlobals,
                entryPoint: 'hypercube_main'
            }
        };
    }

    private getParamsBlock(names: string[], layout: UniformLayout): { id: string, code: string } {
        const count = layout.PARAMS_COUNT;
        let h = `struct SimulationParams {\n`;
        names.slice(0, count).forEach(name => { if (name) h += `    ${name}: f32,\n`; });
        h += `};\n\nfn get_params() -> SimulationParams {\n    return SimulationParams(\n`;
        const m = [];
        for (let i = 0; i < Math.min(names.length, count); i++) {
            if (names[i]) m.push(`        uniforms.params[${i}u]`);
        }
        h += m.join(',\n') + '\n    );\n}';
        return { id: 'params', code: h };
    }

    private getIndexingBlock(): { id: string, code: string } {
        return {
            id: 'indexing',
            code: `fn getPhysicalNx() -> u32 { return uniforms.nx + uniforms.ghosts * 2u; }
fn getPhysicalNy() -> u32 { return uniforms.ny + uniforms.ghosts * 2u; }
fn getIndex(x: u32, y: u32) -> u32 {
    return (y + uniforms.ghosts) * uniforms.strideRow + (x + uniforms.ghosts);
}
fn getIndex3D(x: u32, y: u32, z: u32) -> u32 {
    return (z + uniforms.ghosts) * (uniforms.strideRow * uniforms.physicalNy) + (y + uniforms.ghosts) * uniforms.strideRow + (x + uniforms.ghosts);
}`
        };
    }
}
