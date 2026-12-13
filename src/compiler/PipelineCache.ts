import { PipelineMetadata, WorkgroupSize } from '../core/interfaces/ICommon';
import { IPipelineCache } from '../core/interfaces/ICompiler';
import { WgslHasher } from '../gpu/WgslHasher';
import { KernelCompiler, CompileGeometrySpec } from './KernelCompiler';
import { FaceMapping, GlobalMapping } from '../infrastructure/DataContract';
import { IUniformLayout } from '../core/interfaces/IBinding';

/**
 * COMPILER: PipelineCache
 * Compute pipeline cache with structural hashing.
 * Now integrated with KernelCompiler [V8].
 */
export class PipelineCache implements IPipelineCache {
    private pipelines: Map<string, PipelineMetadata> = new Map();
    private pending: Map<string, Promise<PipelineMetadata>> = new Map();
    private currentDevice?: GPUDevice;
    private readonly compiler: KernelCompiler;

    constructor() {
        this.compiler = new KernelCompiler();
    }

    private buildGeomKey(geometry?: CompileGeometrySpec): string {
        if (!geometry) return '';
        const bKey = geometry.isMonoChunk && geometry.ghosts === 0 && geometry.boundaries
            ? JSON.stringify(geometry.boundaries)
            : '';
        return `_g${geometry.ghosts}_${geometry.strideRow}_${geometry.sliceSize}_${geometry.strideFace}_${geometry.nx || 0}x${geometry.ny || 0}x${geometry.nz || 0}_${geometry.isMonoChunk ? 1 : 0}_${bKey}`;
    }

    /**
     * Synchronous check for hot-path optimization.
     */
    public getPipelineSync(
        ruleName: string,
        source: string,
        workgroupSize: WorkgroupSize,
        mode: string,
        entryPoint: string,
        is3D: boolean = false,
        geometry?: CompileGeometrySpec
    ): PipelineMetadata | undefined {
        const wgKey = `${workgroupSize.x}-${workgroupSize.y}-${workgroupSize.z}`;
        const inputKey = `${ruleName}_${WgslHasher.computeHash(source)}_${wgKey}_${is3D ? '3d' : '2d'}_${mode}_${entryPoint}${this.buildGeomKey(geometry)}`;
        return this.pipelines.get(inputKey);
    }

    /**
     * Retrieves or creates a compute pipeline for the given WGSL source.
     */
    public async getPipeline(
        device: GPUDevice,
        ruleName: string,
        source: string,
        faces: FaceMapping[],
        layout: IUniformLayout,
        globals: GlobalMapping[],
        paramNames: string[] = [],
        workgroupSize: WorkgroupSize = { x: 8, y: 8, z: 1 },
        is3D: boolean = false,
        mode: 'Simulation' | 'Reduction' = 'Simulation',
        entryPoint: string = 'main',
        geometry?: CompileGeometrySpec
    ): Promise<PipelineMetadata> {

        if (this.currentDevice !== device) {
            this.currentDevice = device;
            this.clear();
        }

        // 0. Fast-path cache lookup (avoid full compilation if source and config are identical)
        const wgKey = `${workgroupSize.x}-${workgroupSize.y}-${workgroupSize.z}`;
        const geomKey = this.buildGeomKey(geometry);
        const inputKey = `${ruleName}_${WgslHasher.computeHash(source)}_${wgKey}_${is3D ? '3d' : '2d'}_${mode}_${entryPoint}${geomKey}`;
        const fastCached = this.pipelines.get(inputKey);
        if (fastCached) return fastCached;
        const compilationResult = this.compiler.compile(
            ruleName, source, faces, layout as any, globals,
            paramNames, workgroupSize, is3D, false, mode, entryPoint, geometry
        );

        // 2. Structural Caching
        const structuralSignature = WgslHasher.getStructuralSignature(compilationResult.code);
        const hash = WgslHasher.computeHash(structuralSignature);

        const cacheKey = `${ruleName}_${hash}_${wgKey}_${is3D ? '3d' : '2d'}_${mode}_${entryPoint}`;

        let cached = this.pipelines.get(cacheKey);
        if (cached) {
            this.pipelines.set(inputKey, cached);
            return cached;
        }

        let inflight = this.pending.get(cacheKey);
        if (inflight) return inflight;

        const compilationPromise = (async () => {
            const shaderModule = device.createShaderModule({
                code: compilationResult.code,
                label: `shader_${ruleName}`
            });

            // Remap WebGPU WGSL compilation errors back to the user's source line numbers
            if (typeof (shaderModule as any).getCompilationInfo === 'function') {
                const info = await (shaderModule as any).getCompilationInfo();
                const errors = (info?.messages || []).filter((m: any) => m.type === 'error');
                if (errors.length > 0) {
                    const offset = compilationResult.headerLineCount || 0;
                    const formatted = errors.map((m: any) => {
                        const userLine = Math.max(1, (m.lineNum || 1) - offset);
                        return `[Hypercube WGSL Error] rule '${ruleName}' line ${userLine}:${m.linePos || 1} — ${m.message}`;
                    }).join('\n');
                    throw new Error(formatted);
                }
            }

            const p = (typeof device.createComputePipeline === 'function')
                ? device.createComputePipeline({
                    compute: { module: shaderModule, entryPoint: compilationResult.compute.entryPoint },
                    layout: 'auto',
                    label: `pipeline_${ruleName}_${compilationResult.compute.entryPoint}`
                })
                : await device.createComputePipelineAsync({
                    compute: { module: shaderModule, entryPoint: compilationResult.compute.entryPoint },
                    layout: 'auto',
                    label: `pipeline_${ruleName}_${compilationResult.compute.entryPoint}`
                });

            const metadata: PipelineMetadata = {
                pipeline: p,
                type: ruleName,
                usesAtomics: compilationResult.metadata.usesAtomics,
                usesGlobals: compilationResult.metadata.usesGlobals,
                entryPoint
            };

            this.pipelines.set(cacheKey, metadata);
            this.pipelines.set(inputKey, metadata);
            return metadata;
        })();

        this.pending.set(cacheKey, compilationPromise);
        try {
            return await compilationPromise;
        } finally {
            this.pending.delete(cacheKey);
        }
    }

    public clear(): void {
        this.pipelines.clear();
        this.pending.clear();
    }
}
