import { PipelineMetadata, WorkgroupSize } from '../core/interfaces/ICommon';
import { IPipelineCache } from '../core/interfaces/ICompiler';
import { WgslHasher } from '../gpu/WgslHasher';
import { KernelCompiler } from './KernelCompiler';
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

    /**
     * Synchronous check for hot-path optimization.
     */
    public getPipelineSync(
        ruleName: string,
        source: string,
        workgroupSize: WorkgroupSize,
        mode: string,
        entryPoint: string,
        is3D: boolean = false
    ): PipelineMetadata | undefined {
        const wgKey = `${workgroupSize.x}-${workgroupSize.y}-${workgroupSize.z}`;
        const inputKey = `${ruleName}_${WgslHasher.computeHash(source)}_${wgKey}_${is3D ? '3d' : '2d'}_${mode}_${entryPoint}`;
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
        entryPoint: string = 'main'
    ): Promise<PipelineMetadata> {

        if (this.currentDevice !== device) {
            this.currentDevice = device;
            this.clear();
        }

        // 0. Fast-path cache lookup (avoid full compilation if source and config are identical)
        const wgKey = `${workgroupSize.x}-${workgroupSize.y}-${workgroupSize.z}`;
        const inputKey = `${ruleName}_${WgslHasher.computeHash(source)}_${wgKey}_${is3D ? '3d' : '2d'}_${mode}_${entryPoint}`;
        const fastCached = this.pipelines.get(inputKey);
        if (fastCached) return fastCached;
        const isDev = device.label === 'native_node_device' || (device as any).isNative;
        const compilationResult = this.compiler.compile(
            ruleName, source, faces, layout as any, globals,
            paramNames, workgroupSize, is3D, isDev, mode, entryPoint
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
            const isDevGlobal = device.label === 'native_node_device' || (device as any).isNative;
            if (isDevGlobal) {
                console.log(`[PipelineCache V8] Compiling ${ruleName} (Mode: ${mode})`);
            }
            const shaderModule = device.createShaderModule({
                code: compilationResult.code,
                label: `shader_${ruleName}`
            });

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
