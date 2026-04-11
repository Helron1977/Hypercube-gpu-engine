import { WgslHeaderResult, PipelineMetadata, WorkgroupSize } from '../core/interfaces/ICommon';
import { IPipelineCache } from '../core/interfaces/ICompiler';
import { GpuErrorMapper } from '../gpu/GpuErrorMapper';
import { WgslHasher } from '../gpu/WgslHasher';


/**
 * Compute pipeline cache with structural hashing.
 */
export class PipelineCache implements IPipelineCache {
    private pipelines: Map<string, PipelineMetadata> = new Map();
    private currentDevice?: GPUDevice;

    constructor() { }

    /**
     * Retrieves or creates a compute pipeline for the given WGSL source.
     */
    public async getPipeline(
        device: GPUDevice,
        ruleType: string,
        source: string,
        getWgslHeader: (type: string, source: string, usesAtomics?: boolean, usesGlobals?: boolean) => WgslHeaderResult,
        entryPoint: string = 'main',
        usesAtomics?: boolean,
        usesGlobals?: boolean,
        workgroupSize?: WorkgroupSize
    ): Promise<PipelineMetadata> {

        if (this.currentDevice !== device) {
            this.currentDevice = device;
            this.clear();
        }

        const headerResult = getWgslHeader(ruleType, source, usesAtomics, usesGlobals);

        const structuralSignature = WgslHasher.getStructuralSignature(headerResult.code + "\n" + source);
        const hash = WgslHasher.computeHash(structuralSignature);

        const wgKey = workgroupSize ? `${workgroupSize.x}-${workgroupSize.y}-${workgroupSize.z}` : 'default';
        const cacheKey = `${ruleType}_${hash}_${entryPoint}_${wgKey}`;

        let cached = this.pipelines.get(cacheKey);
        if (cached) return cached;

        const combinedSource = headerResult.code + "\n" + source;

        const shaderModule = device.createShaderModule({
            code: combinedSource,
            label: `shader_${ruleType}`
        });

        const constants: Record<string, number> = {};
        if (workgroupSize) {
            constants['HYPERCUBE_WG_X'] = workgroupSize.x;
            constants['HYPERCUBE_WG_Y'] = workgroupSize.y;
            constants['HYPERCUBE_WG_Z'] = workgroupSize.z;
        }

        if (typeof shaderModule.getCompilationInfo === 'function') {
            const info = await shaderModule.getCompilationInfo();
            if (info.messages.some(m => m.type === 'error')) {
                const diagnostic = GpuErrorMapper.formatShaderError(ruleType, combinedSource, info);
                throw new Error(diagnostic);
            }
        }

        const p = await device.createComputePipelineAsync({
            compute: {
                module: shaderModule,
                entryPoint: entryPoint,
                constants
            },
            layout: 'auto',
            label: `pipeline_${ruleType}`
        });

        const metadata: PipelineMetadata = {
            pipeline: p,
            usesAtomics: headerResult.usesAtomics,
            usesGlobals: headerResult.usesGlobals
        };

        this.pipelines.set(cacheKey, metadata);
        return metadata;
    }

    public clear(): void {
        this.pipelines.clear();
    }
}
