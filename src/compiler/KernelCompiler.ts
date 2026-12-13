import { FaceMapping, GlobalMapping } from '../infrastructure/DataContract';
import { UniformLayout } from '../binding/UniformLayout';
import { WgslComposer } from '../infrastructure/wgsl/WgslComposer';
import {
    WgslConstantsBlock,
    WgslResourceBlock,
    WgslAccessorBlock,
    WgslAtomicBlock,
    WgslGlobalBlock,
    ShaderResourceMapping,
    WgslReductionBlock,
    WgslVec4AccessorBlock,
    WgslInlineBoundaryBlock,
    WgslTileBlock,
    CompileGeometrySpec
} from '../infrastructure/wgsl/WgslBlocks';
export type { CompileGeometrySpec };
import { WorkgroupSize } from '../core/interfaces/ICommon';
import { DirectiveScanner } from './DirectiveScanner';

export interface FastAuditResult {
    valid: boolean;
    errors: string[];
    warnings: string[];
}

/**
 * COMPILER: KernelCompiler
 * Zero-dependency shader assembler with fast built-in structural validation,
 * on-demand vec4 accessors, and workgroup SRAM tiling helpers.
 */
export class KernelCompiler {
    private readonly scanner: DirectiveScanner;

    constructor() {
        this.scanner = new DirectiveScanner();
    }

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
        entryPoint: string = 'main',
        geometry?: CompileGeometrySpec
    ): any {
        const report = this.scanner.scan(source);
        const composer = new WgslComposer();
        const hasGeometry = !!geometry;

        // 1. HEADER ASSEMBLY
        composer.add(new WgslConstantsBlock(workgroupSize.x, workgroupSize.y, workgroupSize.z, geometry));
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

        composer.add(this.getIndexingBlock(hasGeometry));
        if (paramNames.length > 0) composer.add(this.getParamsBlock(paramNames, layout));

        const resourceMappings: ShaderResourceMapping[] = faces.map(f => {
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
                console.log(`[KernelCompiler] MAP FACE: ${m.name}, Slots: ${m.numSlots}`);
            }
            return m;
        });
        composer.add(new WgslAccessorBlock(resourceMappings, is3D, hasGeometry));

        // P3: On-demand vectorized vec4<f32> accessors
        const vec4Faces = resourceMappings.filter(
            m => source.includes(`read4_${m.name}`) || source.includes(`write4_${m.name}`)
        );
        if (vec4Faces.length > 0) {
            composer.add(new WgslVec4AccessorBlock(vec4Faces, is3D, hasGeometry));
        }

        // On-demand zero-barrier inline boundary accessors (read_bc_<face>)
        const inlineBcFaces = resourceMappings.filter(
            m => source.includes(`read_bc_${m.name}`)
        );
        if (inlineBcFaces.length > 0) {
            composer.add(new WgslInlineBoundaryBlock(inlineBcFaces, is3D, geometry));
        }

        // P3: Workgroup SRAM tiling block (2D & 3D stencils, scalar / vec2 / vec4 via @tile)
        if (report.directives.tiles.length > 0) {
            const tileSpecs: { face: string; halo: number; pointerOffset: number; numComponents: number }[] = [];
            for (const tile of report.directives.tiles) {
                const mapping = resourceMappings.find(m => m.name === tile.face);
                const comp = mapping?.numComponents || 1;
                if (mapping && !mapping.type.startsWith('atomic') && (comp === 1 || comp === 2 || comp === 4)) {
                    tileSpecs.push({ face: tile.face, halo: tile.halo, pointerOffset: mapping.pointerOffset, numComponents: comp });
                }
            }
            if (tileSpecs.length > 0) {
                composer.add(new WgslTileBlock(tileSpecs, workgroupSize.x, workgroupSize.y, workgroupSize.z, is3D, geometry));
            }
        }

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

        if (mode === 'Reduction') {
            const wgThreads = workgroupSize.x * workgroupSize.y * (is3D ? workgroupSize.z : 1);
            composer.add(new WgslReductionBlock(wgThreads));
        }

        const headerCode = composer.render();

        // 2. ENTRY POINT RENAMING + LEGACY UNIFORM ARRAY LOWERING (var<uniform> vec4 compatibility)
        const targetDecl = `fn ${entryPoint}(`;
        let renamedSource = source;
        if (source.includes(targetDecl)) {
            renamedSource = source.split(targetDecl).join('fn hypercube_main(');
        } else {
            renamedSource = source.replace(new RegExp(`fn\\s+${entryPoint}\\s*\\(`, 'g'), 'fn hypercube_main(');
        }

        // Transparently lower legacy uniforms.params[i] / uniforms.faces[i] (not already 2D indexed) to vec4 helpers
        renamedSource = renamedSource
            .replace(/\buniforms\.params\[([^\]]+)\](?!\[)/g, '_hc_param($1)')
            .replace(/\buniforms\.faces\[([^\]]+)\](?!\[)/g, '_hc_face($1)');

        const fullCode = headerCode + renamedSource;
        const headerLineCount = headerCode.split('\n').length - 1;

        if (debug) {
            console.log(`\n--- [KernelCompiler SOURCE: ${id}] ---\n${fullCode}\n--- END SOURCE ---\n`);
        }

        // P6: Fast zero-dependency structural audit (bindings + duplicate functions)
        const audit = this.fastAudit(fullCode);
        if (!audit.valid) {
            throw new Error(`WGSL Audit Failed: ${audit.errors.join(', ')}`);
        }

        return {
            id,
            code: fullCode,
            source: fullCode,
            headerLineCount,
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

    /**
     * Lightweight, zero-dependency structural validator for bindings and function declarations.
     */
    private fastAudit(code: string): FastAuditResult {
        const errors: string[] = [];
        const warnings: string[] = [];

        const stripped = code
            .replace(/\/\*[\s\S]*?\*\//g, '')
            .replace(/\/\/[^\n]*/g, '');

        if (!/\bstruct\s+Uniforms\b/.test(stripped)) {
            errors.push("Missing 'Uniforms' struct definition.");
        }

        // Check @group(G) @binding(B) collisions
        const bindingRegex = /@group\s*\(\s*(\d+)\s*\)\s*@binding\s*\(\s*(\d+)\s*\)\s*var(?:<[^>]+>)?\s+([a-zA-Z_]\w*)/g;
        const seenBindings = new Set<string>();
        let bMatch: RegExpExecArray | null;
        while ((bMatch = bindingRegex.exec(stripped)) !== null) {
            const key = `${bMatch[1]}_${bMatch[2]}`;
            if (seenBindings.has(key)) {
                errors.push(`Binding collision at group(${bMatch[1]}) binding(${bMatch[2]}) for '${bMatch[3]}'.`);
            }
            seenBindings.add(key);
        }

        // Check duplicate function declarations
        const fnRegex = /\bfn\s+([a-zA-Z_]\w*)\s*\(/g;
        const seenFns = new Set<string>();
        let fMatch: RegExpExecArray | null;
        while ((fMatch = fnRegex.exec(stripped)) !== null) {
            const fnName = fMatch[1];
            if (seenFns.has(fnName)) {
                errors.push(`Duplicate function declaration: '${fnName}'.`);
            }
            seenFns.add(fnName);
        }

        return { valid: errors.length === 0, errors, warnings };
    }

    private getParamsBlock(names: string[], layout: UniformLayout): { id: string, code: string } {
        const count = layout.PARAMS_COUNT;
        let h = `struct SimulationParams {\n`;
        names.slice(0, count).forEach(name => { if (name) h += `    ${name}: f32,\n`; });
        h += `};\n\nfn get_params() -> SimulationParams {\n    return SimulationParams(\n`;
        const m = [];
        for (let i = 0; i < Math.min(names.length, count); i++) {
            if (names[i]) m.push(`        uniforms.params[${i >> 2}u][${i & 3}u]`);
        }
        h += m.join(',\n') + '\n    );\n}';
        return { id: 'params', code: h };
    }

    private getIndexingBlock(hasGeometry: boolean = false): { id: string, code: string } {
        const g = hasGeometry ? 'HYPERCUBE_GHOSTS' : 'uniforms.ghosts';
        const sr = hasGeometry ? 'HYPERCUBE_STRIDE_ROW' : 'uniforms.strideRow';
        const ss = hasGeometry ? 'HYPERCUBE_SLICE_SIZE' : 'uniforms.sliceSize';
        return {
            id: 'indexing',
            code: `fn _hc_param(i: u32) -> f32 { return uniforms.params[i >> 2u][i & 3u]; }
fn _hc_face(i: u32) -> u32 { return uniforms.faces[i >> 2u][i & 3u]; }
fn getPhysicalNx() -> u32 { return uniforms.nx + ${g} * 2u; }
fn getPhysicalNy() -> u32 { return uniforms.ny + ${g} * 2u; }
fn getIndex(x: u32, y: u32) -> u32 {
    return (y + ${g}) * ${sr} + (x + ${g});
}
fn getIndex3D(x: u32, y: u32, z: u32) -> u32 {
    return (z + ${g}) * ${ss} + (y + ${g}) * ${sr} + (x + ${g});
}`
        };
    }
}
