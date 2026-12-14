import { PipelineMetadata, WorkgroupSize } from '../infrastructure/types';
import { KernelCompiler, CompileGeometrySpec } from './KernelCompiler';
import { FaceMapping, GlobalMapping } from '../infrastructure/DataContract';
import { UniformLayout } from '../binding/UniformLayout';

function hashStr(str: string): number {
    let h = 0;
    for (let i = 0; i < str.length; i++) h = (((h << 5) - h) + str.charCodeAt(i)) | 0;
    return h;
}

function structuralHash(wgsl: string): number {
    const sig = wgsl.replace(/\/\*[\s\S]*?\*\//gm, '').replace(/([^\\:]|^)\/\/.*$/gm, '$1').replace(/\s+/g, ' ').trim();
    return hashStr(sig);
}

export class PipelineCache {
    private pipelines: Map<string, PipelineMetadata> = new Map();
    private pending: Map<string, Promise<PipelineMetadata>> = new Map();
    private currentDevice?: GPUDevice;
    private readonly compiler = new KernelCompiler();

    private buildGeomKey(g?: CompileGeometrySpec): string {
        if (!g) return '';
        const bKey = g.isMonoChunk && g.ghosts === 0 && g.boundaries ? JSON.stringify(g.boundaries) : '';
        return `_g${g.ghosts}_${g.strideRow}_${g.sliceSize}_${g.strideFace}_${g.nx || 0}x${g.ny || 0}x${g.nz || 0}_${g.isMonoChunk ? 1 : 0}_${bKey}`;
    }

    public getPipelineSync(ruleName: string, source: string, wg: WorkgroupSize, mode: string, entryPoint: string, is3D: boolean = false, geometry?: CompileGeometrySpec): PipelineMetadata | undefined {
        const key = `${ruleName}_${hashStr(source)}_${wg.x}-${wg.y}-${wg.z}_${is3D ? '3d' : '2d'}_${mode}_${entryPoint}${this.buildGeomKey(geometry)}`;
        return this.pipelines.get(key);
    }

    public async getPipeline(
        device: GPUDevice, ruleName: string, source: string, faces: FaceMapping[], layout: UniformLayout,
        globals: GlobalMapping[], paramNames: string[] = [], wg: WorkgroupSize = { x: 8, y: 8, z: 1 },
        is3D: boolean = false, mode: 'Simulation' | 'Reduction' = 'Simulation', entryPoint: string = 'main', geometry?: CompileGeometrySpec
    ): Promise<PipelineMetadata> {
        if (this.currentDevice !== device) { this.currentDevice = device; this.clear(); }

        const wgKey = `${wg.x}-${wg.y}-${wg.z}`;
        const inputKey = `${ruleName}_${hashStr(source)}_${wgKey}_${is3D ? '3d' : '2d'}_${mode}_${entryPoint}${this.buildGeomKey(geometry)}`;
        const fast = this.pipelines.get(inputKey);
        if (fast) return fast;

        const res = this.compiler.compile(ruleName, source, faces, layout, globals, paramNames, wg, is3D, false, mode, entryPoint, geometry);
        const resolvedWg: WorkgroupSize = res.metadata.workgroupSize || wg;
        if (device?.limits) {
            const L = device.limits;
            const maxX = L.maxComputeWorkgroupSizeX || 256;
            const maxY = L.maxComputeWorkgroupSizeY || 256;
            const maxZ = L.maxComputeWorkgroupSizeZ || 64;
            const maxInv = L.maxComputeInvocationsPerWorkgroup || 256;
            const inv = resolvedWg.x * resolvedWg.y * resolvedWg.z;
            if (resolvedWg.x > maxX || resolvedWg.y > maxY || resolvedWg.z > maxZ || inv > maxInv) {
                throw new Error(
                    `[Hypercube WGSL Error] rule '${ruleName}': @workgroup_size(${resolvedWg.x}, ${resolvedWg.y}, ${resolvedWg.z}) (${inv} invocations) exceeds device limits (max ${maxX}x${maxY}x${maxZ}, ${maxInv} invocations).`
                );
            }
        }
        const cacheKey = `${ruleName}_${structuralHash(res.code)}_${wgKey}_${is3D ? '3d' : '2d'}_${mode}_${entryPoint}`;
        const cached = this.pipelines.get(cacheKey);
        if (cached) { this.pipelines.set(inputKey, cached); return cached; }
        const inflight = this.pending.get(cacheKey);
        if (inflight) return inflight;

        const userLines = source.split('\n');
        const promise = (async () => {
            const mod = device.createShaderModule({ code: res.code, label: `shader_${ruleName}` });
            if (typeof (mod as any).getCompilationInfo === 'function') {
                const info = await (mod as any).getCompilationInfo();
                const errs = (info?.messages || []).filter((m: any) => m.type === 'error');
                if (errs.length > 0) {
                    const off = res.headerLineCount || 0;
                    const diagnostics = errs.map((m: any) => {
                        const line = Math.max(1, (m.lineNum || 1) - off);
                        const column = m.linePos || 1;
                        const sourceLine = userLines[line - 1];
                        return { rule: ruleName, line, column, message: m.message, sourceLine };
                    });
                    const err: any = new Error(diagnostics.map((d: any) => `[Hypercube WGSL Error] rule '${d.rule}' line ${d.line}:${d.column} — ${d.message}${d.sourceLine !== undefined ? `\n  > ${d.sourceLine}` : ''}`).join('\n'));
                    err.wgslDiagnostics = diagnostics;
                    throw err;
                }
            }

            const desc: GPUComputePipelineDescriptor = {
                compute: { module: mod, entryPoint: res.compute.entryPoint },
                layout: 'auto',
                label: `pipeline_${ruleName}_${res.compute.entryPoint}`
            };
            let p: GPUComputePipeline;
            try {
                p = typeof device.createComputePipeline === 'function'
                    ? device.createComputePipeline(desc)
                    : await device.createComputePipelineAsync(desc);
            } catch (e: any) {
                const off = res.headerLineCount || 0;
                const rawMsg = e?.message || String(e);
                const remapped = rawMsg.replace(/:(\d+):(\d+)/g, (_full: string, ln: string, col: string) => `:${Math.max(1, parseInt(ln, 10) - off)}:${col}`);
                throw new Error(`[Hypercube WGSL Error] rule '${ruleName}' — ${remapped}`);
            }

            const meta: PipelineMetadata = { pipeline: p, type: ruleName, usesAtomics: res.metadata.usesAtomics, usesGlobals: res.metadata.usesGlobals, entryPoint, workgroupSize: resolvedWg };
            this.pipelines.set(cacheKey, meta);
            this.pipelines.set(inputKey, meta);
            return meta;
        })();

        this.pending.set(cacheKey, promise);
        try { return await promise; } finally { this.pending.delete(cacheKey); }
    }

    public clear(): void { this.pipelines.clear(); this.pending.clear(); }
}
