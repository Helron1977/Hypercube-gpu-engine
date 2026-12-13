import { FaceMapping, GlobalMapping } from '../infrastructure/DataContract';
import { UniformLayout } from '../binding/UniformLayout';
import {
    WgslComposer, WgslConstantsBlock, WgslResourceBlock, WgslAccessorBlock,
    WgslAtomicBlock, WgslGlobalBlock, ShaderResourceMapping, WgslReductionBlock,
    WgslVec4AccessorBlock, WgslInlineBoundaryBlock, WgslTileBlock, CompileGeometrySpec
} from '../infrastructure/wgsl/WgslBlocks';
import { WorkgroupSize } from '../infrastructure/types';
import { DirectiveScanner } from './DirectiveScanner';

export type { CompileGeometrySpec };
export interface FastAuditResult { valid: boolean; errors: string[]; warnings: string[]; }

export class KernelCompiler {
    private readonly scanner = new DirectiveScanner();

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
        const hasGeom = !!geometry;

        composer.add(new WgslConstantsBlock(workgroupSize.x, workgroupSize.y, workgroupSize.z, geometry));
        composer.add({ id: 'structs', code: layout.structWGSL });

        const usesAtomics = mode !== 'Reduction' && (report.usesAtomics || faces.some(f => f.type?.startsWith('atomic')));
        const usesGlobals = report.usesGlobals || (globals.length > 0 && globals.some(g => report.usedGlobals.has(g.name)));
        const hasAtomicsGlobal = globals.some(g => g.type?.startsWith('atomic'));
        composer.add(new WgslResourceBlock(usesAtomics, usesGlobals, true, hasAtomicsGlobal));

        const hasF32Field = usesAtomics && faces.some(f => f.type === 'atomic_f32');
        const hasF32Global = usesGlobals && globals.some(g => g.type === 'atomic_f32');
        if (hasF32Field || hasF32Global) composer.add(new WgslAtomicBlock(hasF32Field, hasF32Global));

        const g = hasGeom ? 'HYPERCUBE_GHOSTS' : 'uniforms.ghosts';
        const sr = hasGeom ? 'HYPERCUBE_STRIDE_ROW' : 'uniforms.strideRow';
        const ss = hasGeom ? 'HYPERCUBE_SLICE_SIZE' : 'uniforms.sliceSize';
        composer.add({
            id: 'indexing',
            code: `fn _hc_param(i: u32) -> f32 { return uniforms.params[i >> 2u][i & 3u]; }
fn _hc_face(i: u32) -> u32 { return uniforms.faces[i >> 2u][i & 3u]; }
fn getPhysicalNx() -> u32 { return uniforms.nx + ${g} * 2u; }
fn getPhysicalNy() -> u32 { return uniforms.ny + ${g} * 2u; }
fn getIndex(x: u32, y: u32) -> u32 { return (y + ${g}) * ${sr} + (x + ${g}); }
fn getIndex3D(x: u32, y: u32, z: u32) -> u32 { return (z + ${g}) * ${ss} + (y + ${g}) * ${sr} + (x + ${g}); }`
        });

        if (paramNames.length > 0) {
            const active = paramNames.slice(0, layout.PARAMS_COUNT);
            const fields = active.filter(Boolean).map(n => `    ${n}: f32,`).join('\n');
            const vals = active.map((n, i) => n ? `        uniforms.params[${i >> 2}u][${i & 3}u]` : null).filter(Boolean).join(',\n');
            composer.add({ id: 'params', code: `struct SimulationParams {\n${fields}\n};\nfn get_params() -> SimulationParams {\n    return SimulationParams(\n${vals}\n    );\n}` });
        }

        const mappings: ShaderResourceMapping[] = faces.map(f => {
            const declaredSlots = f.numSlots || 0;
            const needsRot = f.isPingPong || f.requiresSync || declaredSlots > 1 || report.usedParityFaces.has(f.name);
            const numSlots = Math.max(declaredSlots, needsRot ? 2 : 1);
            return { name: f.name, type: f.type || 'f32', pointerOffset: f.pointerOffset, numSlots, numComponents: f.numComponents || 1 };
        });
        composer.add(new WgslAccessorBlock(mappings, is3D, hasGeom));

        const vec4Faces = mappings.filter(m => report.usedVec4Faces.has(m.name));
        if (vec4Faces.length > 0) composer.add(new WgslVec4AccessorBlock(vec4Faces, is3D, hasGeom));

        const bcFaces = mappings.filter(m => report.usedInlineBcFaces.has(m.name));
        if (bcFaces.length > 0) composer.add(new WgslInlineBoundaryBlock(bcFaces, is3D, geometry));

        if (report.directives.tiles.length > 0) {
            const tileSpecs = report.directives.tiles.flatMap(tile => {
                const m = mappings.find(x => x.name === tile.face);
                const comp = m?.numComponents || 1;
                return (m && !m.type.startsWith('atomic') && (comp === 1 || comp === 2 || comp === 4))
                    ? [{ face: tile.face, halo: tile.halo, pointerOffset: m.pointerOffset, numComponents: comp }] : [];
            });
            if (tileSpecs.length > 0) composer.add(new WgslTileBlock(tileSpecs, workgroupSize.x, workgroupSize.y, workgroupSize.z, is3D, geometry));
        }

        if (usesGlobals && globals.length > 0) {
            composer.add(new WgslGlobalBlock(globals.map(gl => ({ name: gl.name, type: gl.type, pointerOffset: 0, numSlots: 1, count: gl.count }))));
        }
        if (mode === 'Reduction') {
            const strippedSrc = source.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/[^\n]*/g, '');
            const deterministicPartials = /\bworkgroupReduceSlot\b/.test(strippedSrc);
            composer.add(new WgslReductionBlock(workgroupSize.x * workgroupSize.y * (is3D ? workgroupSize.z : 1), deterministicPartials));
        }

        const header = composer.render();
        const target = `fn ${entryPoint}(`;
        let renamed = source.includes(target)
            ? source.split(target).join('fn hypercube_main(')
            : source.replace(new RegExp(`fn\\s+${entryPoint}\\s*\\(`, 'g'), 'fn hypercube_main(');

        renamed = renamed
            .replace(/\buniforms\.params\[([^\]]+)\](?!\[)/g, '_hc_param($1)')
            .replace(/\buniforms\.faces\[([^\]]+)\](?!\[)/g, '_hc_face($1)');

        const fullCode = header + '\n' + renamed;
        const headerLineCount = header.split('\n').length;
        if (debug) console.log(`\n--- [KernelCompiler SOURCE: ${id}] ---\n${fullCode}\n--- END SOURCE ---\n`);

        const audit = this.fastAudit(fullCode);
        if (!audit.valid) throw new Error(`WGSL Audit Failed: ${audit.errors.join(', ')}`);

        return {
            id, code: fullCode, source: fullCode, headerLineCount,
            effectiveEntryPoint: 'hypercube_main', compute: { entryPoint: 'hypercube_main' },
            layout, audit, faceMappings: mappings, report,
            metadata: { usesAtomics, usesGlobals, entryPoint: 'hypercube_main' }
        };
    }

    private fastAudit(code: string): FastAuditResult {
        const errors: string[] = [];
        const stripped = code.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/[^\n]*/g, '');
        if (!/\bstruct\s+Uniforms\b/.test(stripped)) errors.push("Missing 'Uniforms' struct definition.");

        const seenBind = new Set<string>();
        for (const m of stripped.matchAll(/@group\s*\(\s*(\d+)\s*\)\s*@binding\s*\(\s*(\d+)\s*\)\s*var(?:<[^>]+>)?\s+([a-zA-Z_]\w*)/g)) {
            const k = `${m[1]}_${m[2]}`;
            if (seenBind.has(k)) errors.push(`Binding collision at group(${m[1]}) binding(${m[2]}) for '${m[3]}'.`);
            seenBind.add(k);
        }

        const seenFn = new Set<string>();
        for (const m of stripped.matchAll(/\bfn\s+([a-zA-Z_]\w*)\s*\(/g)) {
            if (seenFn.has(m[1])) errors.push(`Duplicate function declaration: '${m[1]}'.`);
            seenFn.add(m[1]);
        }
        return { valid: errors.length === 0, errors, warnings: [] };
    }
}
