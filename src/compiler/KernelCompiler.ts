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
        const resolvedWg = this.parseDeclaredWorkgroupSize(source, entryPoint, workgroupSize, id);
        const composer = new WgslComposer();
        const hasGeom = !!geometry;

        composer.add(new WgslConstantsBlock(workgroupSize.x, workgroupSize.y, workgroupSize.z, geometry));
        composer.add({ id: 'structs', code: layout.structWGSL });

        const emitAtomics = mode !== 'Reduction' && (report.usesAtomics || faces.some(f => f.type?.startsWith('atomic')));
        const emitGlobals = report.usesGlobals || (globals.length > 0 && globals.some(g => report.usedGlobals.has(g.name)));
        const hasAtomicsGlobal = globals.some(g => g.type?.startsWith('atomic'));
        composer.add(new WgslResourceBlock(emitAtomics, emitGlobals, true, hasAtomicsGlobal));

        // WebGPU layout:'auto' only includes bindings statically reachable from the active entry point.
        // Scope bind-group metadata (usesAtomics / usesGlobals) to entryPoint's reachable call graph.
        const reachable = this.extractReachableCode(source, entryPoint);
        const reachableReport = reachable !== null ? this.scanner.scan(reachable) : report;
        const usesGlobals = reachableReport.usesGlobals || (globals.length > 0 && globals.some(g => reachableReport.usedGlobals.has(g.name)));
        const usesAtomics = mode !== 'Reduction' && (
            reachableReport.usesAtomics ||
            faces.some(f => f.type?.startsWith('atomic') && reachableReport.usedFaces.has(f.name))
        );

        const hasF32Field = emitAtomics && faces.some(f => f.type === 'atomic_f32');
        const hasF32Global = emitGlobals && globals.some(g => g.type === 'atomic_f32');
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
            if (tileSpecs.length > 0) composer.add(new WgslTileBlock(tileSpecs, resolvedWg.x, resolvedWg.y, resolvedWg.z, is3D, geometry));
        }

        if (emitGlobals && globals.length > 0) {
            composer.add(new WgslGlobalBlock(globals.map(gl => ({ name: gl.name, type: gl.type, pointerOffset: 0, numSlots: 1, count: gl.count }))));
        }
        if (mode === 'Reduction') {
            const strippedSrc = source.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/[^\n]*/g, '');
            const deterministicPartials = /\bworkgroupReduceSlot\b/.test(strippedSrc);
            composer.add(new WgslReductionBlock(resolvedWg.x * resolvedWg.y * resolvedWg.z, deterministicPartials));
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
            metadata: { usesAtomics, usesGlobals, entryPoint: 'hypercube_main', workgroupSize: resolvedWg }
        };
    }

    private extractReachableCode(source: string, entryPoint: string): string | null {
        const stripped = source.replace(/\/\*[\s\S]*?\*\//g, ' ').replace(/\/\/[^\n]*/g, ' ');
        const fns = new Map<string, string>();
        const fnHeaderRe = /\bfn\s+([a-zA-Z_]\w*)\s*\(/g;
        let m: RegExpExecArray | null;
        while ((m = fnHeaderRe.exec(stripped)) !== null) {
            const name = m[1];
            const openBrace = stripped.indexOf('{', m.index);
            if (openBrace === -1) continue;
            let depth = 0, i = openBrace;
            for (; i < stripped.length; i++) {
                if (stripped[i] === '{') depth++;
                else if (stripped[i] === '}') { depth--; if (depth === 0) break; }
            }
            if (depth === 0) {
                fns.set(name, stripped.slice(openBrace, i + 1));
                fnHeaderRe.lastIndex = i + 1;
            }
        }
        if (!fns.has(entryPoint)) return null;

        const visited = new Set<string>();
        const queue: string[] = [entryPoint];
        const parts: string[] = [];
        while (queue.length > 0) {
            const cur = queue.shift()!;
            if (visited.has(cur)) continue;
            visited.add(cur);
            const body = fns.get(cur);
            if (!body) continue;
            parts.push(body);
            for (const idMatch of body.matchAll(/\b([a-zA-Z_]\w*)\s*\(/g)) {
                const callee = idMatch[1];
                if (fns.has(callee) && !visited.has(callee)) queue.push(callee);
            }
        }
        return parts.join('\n');
    }

    private parseDeclaredWorkgroupSize(source: string, entryPoint: string, fallback: WorkgroupSize, id: string): WorkgroupSize {
        const stripped = source.replace(/\/\*[\s\S]*?\*\//g, ' ').replace(/\/\/[^\n]*/g, ' ');
        const constants = new Map<string, number>([
            ['HYPERCUBE_WG_X', fallback.x],
            ['HYPERCUBE_WG_Y', fallback.y],
            ['HYPERCUBE_WG_Z', fallback.z]
        ]);
        for (const m of stripped.matchAll(/\bconst\s+([a-zA-Z_]\w*)(?:\s*:\s*[a-zA-Z0-9_<>]+)?\s*=\s*([^;]+);/g)) {
            const val = this.evalConstInt(m[2], constants);
            if (val !== null) constants.set(m[1], val);
        }

        const fnMatch = new RegExp(`\\bfn\\s+${entryPoint}\\s*\\(`).exec(stripped);
        if (!fnMatch) return { ...fallback };

        // Scan attributes immediately preceding `fn <entryPoint>(` (stop at previous `;` or `}`)
        const before = stripped.slice(0, fnMatch.index);
        const boundary = Math.max(before.lastIndexOf(';'), before.lastIndexOf('}'));
        const attrRegion = before.slice(boundary + 1);
        const wgMatch = attrRegion.match(/@workgroup_size\s*\(([^)]+)\)/);
        if (!wgMatch) return { ...fallback };

        const args = wgMatch[1].split(',').map(s => s.trim()).filter(Boolean);
        if (args.length < 1 || args.length > 3) {
            throw new Error(`[KernelCompiler] rule '${id}': invalid @workgroup_size(${wgMatch[1]}).`);
        }
        const dims = [1, 1, 1];
        for (let i = 0; i < args.length; i++) {
            const v = this.evalConstInt(args[i], constants);
            if (v === null || !Number.isInteger(v) || v < 1) {
                throw new Error(`[KernelCompiler] rule '${id}': cannot resolve positive integer @workgroup_size component '${args[i]}'.`);
            }
            dims[i] = v;
        }
        return { x: dims[0], y: dims[1], z: dims[2] };
    }

    private evalConstInt(expr: string, constants: Map<string, number>): number | null {
        const cleaned = expr
            .trim()
            .replace(/\b0x([0-9a-fA-F]+)[ui]?\b/g, (_, hex) => String(parseInt(hex, 16)))
            .replace(/\b(\d+)[ui]\b/g, '$1')
            .replace(/\b([a-zA-Z_]\w*)\b/g, (tok) => constants.has(tok) ? String(constants.get(tok)) : tok);
        if (!/^[\d\s+\-*/()]+$/.test(cleaned)) return null;

        const tokens = cleaned.match(/\d+|[+\-*/()]/g);
        if (!tokens || tokens.length === 0) return null;
        let pos = 0;

        const parseExpr = (): number | null => {
            let left = parseTerm();
            if (left === null) return null;
            while (pos < tokens.length && (tokens[pos] === '+' || tokens[pos] === '-')) {
                const op = tokens[pos++];
                const right = parseTerm();
                if (right === null) return null;
                left = op === '+' ? left + right : left - right;
            }
            return left;
        };

        const parseTerm = (): number | null => {
            let left = parseFactor();
            if (left === null) return null;
            while (pos < tokens.length && (tokens[pos] === '*' || tokens[pos] === '/')) {
                const op = tokens[pos++];
                const right = parseFactor();
                if (right === null) return null;
                if (op === '/') {
                    if (right === 0) return null;
                    left = Math.trunc(left / right);
                } else {
                    left = left * right;
                }
            }
            return left;
        };

        const parseFactor = (): number | null => {
            if (pos >= tokens.length) return null;
            const tok = tokens[pos];
            if (tok === '+' || tok === '-') {
                pos++;
                const inner = parseFactor();
                return inner === null ? null : (tok === '-' ? -inner : inner);
            }
            if (tok === '(') {
                pos++;
                const inner = parseExpr();
                if (inner === null || tokens[pos] !== ')') return null;
                pos++;
                return inner;
            }
            if (/^\d+$/.test(tok)) {
                pos++;
                return parseInt(tok, 10);
            }
            return null;
        };

        const result = parseExpr();
        if (result === null || pos !== tokens.length || !Number.isFinite(result)) return null;
        return Math.trunc(result);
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
