import { IVirtualGrid } from '../topology/GridAbstractions';
import { MasterBuffer } from '../memory/MasterBuffer';
import { ParityManager } from '../infrastructure/ParityManager';
import { IGpuContext } from '../gpu/IGpuContext';
import { PipelineMetadata, WgslHeaderResult, WorkgroupSize } from './interfaces/ICommon';
import { IPipelineCache } from './interfaces/ICompiler';
import { IHaloExchange, IReduction } from './interfaces/IMechanics';
import { IPhysicalMapper } from './interfaces/IPhysicalMapper';

// NEW DOMAIN IMPLEMENTATIONS
import { HaloExchange } from '../mechanics/HaloExchange';
import { Reduction } from '../mechanics/Reduction';
import { PipelineCache } from '../compiler/PipelineCache';
import { WgslGenerator } from '../compiler/WgslGenerator';

// LEGACY DISPATCHERS (KEEP FOR FALLBACK)
// import { UniformStagingManager } from './UniformStagingManager';
// import { HaloExchangePass } from './HaloExchangePass';
// import { ReductionPass } from './ReductionPass';
// import { PipelineCache as LegacyPipelineCache } from './PipelineCache';
// import { WgslHeaderGenerator } from './WgslHeaderGenerator';

import { DataContract } from '../infrastructure/DataContract';

/**
 * Orchestrator for compute pipelines, resource binding, and simulation steps.
 * Handles the synchronization between host-staged uniforms and device-local buffers
 * across multi-chunk virtual topologies.
 */
export class GpuDispatcher {
    /** Hardware-specific heuristics for workgroup sizing. */
    private static readonly WORKGROUP_STRATEGY = {
        SAFE: { x: 8, y: 8, z: 1 },
        DESKTOP_2D: 32,
        MOBILE_2D: 16,
        DESKTOP_3D_Z: 16,
        MOBILE_3D_Z: 4
    };

    public device: GPUDevice;

    private pipelineCache: IPipelineCache;
    private haloExchange: IHaloExchange = new HaloExchange();
    private reductionPass: IReduction = new Reduction();
    private lastKernelsHash: string = "";

    /** Flag to clear the global workspace if atomic operations are involved. */
    private needsGlobalClear: boolean = false;

    /** Optimized hardware workgroup dimensions for the current GPU limits. */
    private workgroupSize: WorkgroupSize = { ...GpuDispatcher.WORKGROUP_STRATEGY.SAFE };

    private debug: boolean = false;

    constructor(
        private vGrid: IVirtualGrid,
        private buffer: MasterBuffer,
        public readonly mapper: IPhysicalMapper,
        private parityManager: ParityManager,
        contextOrDevice: IGpuContext | GPUDevice
    ) {
        const isContext = (contextOrDevice as any).device !== undefined;
        if (isContext) {
            const context = contextOrDevice as IGpuContext;
            this.device = context.device;
            this.debug = context.debug || false;
        } else {
            this.device = contextOrDevice as GPUDevice;
        }

        if (!this.device) throw new Error("GPUDevice required");

        this.pipelineCache = new PipelineCache();
        this.calculateWorkgroupLimits();
    }

    /**
     * Returns the list of semantic parameter names defined in the current simulation.
     */
    public getRequiredParamNames(): string[] {
        return this.mapper.getRequiredParamNames();
    }

    private get dataContract(): DataContract {
        return this.vGrid.dataContract;
    }

    /**
     * Executes a atomic simulation cycle.
     * Sequences: uniform staging, global memory clearing (if required), 
     * kernel dispatch per rule, and multi-chunk halo exchange.
     * @param t Simulation time coordinate.
     * @param kernels WGSL kernel repository.
     * @param overrides Transient parameter overrides.
     * @param encoder Optional command encoder for external pass injection.
     */
    public async dispatch(
        t: number = 0,
        kernels: Record<string, string>,
        overrides?: Record<string, number>,
        encoder?: GPUCommandEncoder
    ): Promise<GPUCommandEncoder> {
        const commandEncoder = encoder || this.device.createCommandEncoder({ label: 'dispatch_encoder' });

        const rules = await this.prepareEnvironment(t, kernels, overrides);
        this.handleGlobalBufferClear(commandEncoder);
        await this.executeComputeChain(commandEncoder, kernels, rules);
        await this.executeHaloExchange(kernels, commandEncoder);

        if (!encoder) this.device.queue.submit([commandEncoder.finish()]);
        return commandEncoder;
    }

    /**
     * Executes a global reduction pass.
     * Synchronizes intermediate results from GPU storage to host-mapped staging.
     */
    public async reduce(name: string, source: string, results: number = 1, scale: number = 1e9): Promise<number[]> {
        return this.reductionPass.reduce(
            this.device, this.vGrid, this.buffer, this.parityManager,
            this.pipelineCache, this.mapper.staging, this.getWgslHeader.bind(this),
            source, results, scale, this.workgroupSize
        );
    }

    /**
     * Executes a one-off kernel on the current buffer state.
     */
    public async dispatchOneShot(source: string, name: string, overrides?: Record<string, number>): Promise<void> {
        await this.prepareEnvironment(0, { [name]: source }, overrides);
        const pipeline = await this.getPipeline(name, source, 'main', true, true);
        const encoder = this.device.createCommandEncoder({ label: `oneshot_${name}` });

        this.recordPassExecution(encoder, pipeline, 0); // Offset 0 for one-shot single rules

        this.device.queue.submit([encoder.finish()]);
    }

    /**
     * Resolves workgroup dimensions based on device limits and grid topology.
     * Prioritizes occupancy based on maxComputeInvocationsPerWorkgroup.
     */
    private calculateWorkgroupLimits(): void {
        const limits = this.device.limits;
        const maxInvocs = limits.maxComputeInvocationsPerWorkgroup || 256;
        const is3D = this.dataContract.requirements.is3D;
        const strat = GpuDispatcher.WORKGROUP_STRATEGY;

        if (is3D) {
            this.workgroupSize = { 
                x: strat.SAFE.x, 
                y: strat.SAFE.y, 
                z: (maxInvocs >= 1024) ? strat.DESKTOP_3D_Z : strat.MOBILE_3D_Z 
            };
        } else {
            const optimal = (maxInvocs >= 1024 && limits.maxComputeWorkgroupSizeX >= strat.DESKTOP_2D) 
                ? strat.DESKTOP_2D 
                : strat.MOBILE_2D;
            this.workgroupSize = { x: optimal, y: optimal, z: 1 };
        }
    }

    /**
     * Primes the staging buffer and invalidates caches if kernels have changed.
     */
    private lastActiveRules: PipelineMetadata[] = [];

    private async prepareEnvironment(t: number, kernels: Record<string, string>, overrides?: Record<string, number>): Promise<PipelineMetadata[]> {
        const currentHash = Object.entries(kernels)
            .map(([k, v]) => `${k}:${this.normalizeWgsl(v)}`)
            .join('|');
            
        const kernelsChanged = currentHash !== this.lastKernelsHash;
        
        const faceMappings = this.dataContract.getFaceMappings();
        const rules = this.dataContract.rules;
        
        // DELEGATION: Mapper handles the physical synchronization
        this.mapper.sync(t, rules, faceMappings, overrides);

        if (kernelsChanged) {
            this.invalidateActiveMetadata();
            this.lastKernelsHash = currentHash;
            this.lastActiveRules = await this.prepareKernels(kernels);
        }
        
        this.mapper.setRules(this.lastActiveRules);
        
        return this.lastActiveRules;
    }

    private handleGlobalBufferClear(encoder: GPUCommandEncoder): void {
        if (this.needsGlobalClear && this.buffer.gpuGlobalBuffer) {
            encoder.clearBuffer(this.buffer.gpuGlobalBuffer);
        }
    }

    /**
     * Loops through registered rules and dispatches compute passes across all chunks.
     */
    private async executeComputeChain(encoder: GPUCommandEncoder, kernels: Record<string, string>, rules: PipelineMetadata[]): Promise<void> {
        for (let rIdx = 0; rIdx < rules.length; rIdx++) {
            const rule = rules[rIdx];
            this.recordPassExecution(encoder, rule, rIdx);
        }
    }

    /**
     * Records a compute pass for a specific pipeline across all virtual chunks.
     */
    private recordPassExecution(encoder: GPUCommandEncoder, pipeline: PipelineMetadata, ruleIndex: number): void {
        const pass = encoder.beginComputePass({ label: `pass_${pipeline.pipeline.label || 'unnamed'}` });
        pass.setPipeline(pipeline.pipeline);

        for (const vChunk of this.vGrid.chunks) {
            // THE BRIDGE: Resolve physical resource using the conceptual chunk
            const bindGroup = this.mapper.resolve(vChunk, ruleIndex);

            pass.setBindGroup(0, bindGroup);
            const dim = vChunk.localDimensions;
            pass.dispatchWorkgroups(
                Math.ceil(dim.nx / this.workgroupSize.x),
                Math.ceil(dim.ny / this.workgroupSize.y),
                Math.ceil((dim.nz || 1) / this.workgroupSize.z)
            );
        }
        pass.end();
    }

    private async executeHaloExchange(kernels: Record<string, string>, encoder: GPUCommandEncoder): Promise<void> {
        if (this.vGrid.chunks.length > 1 && kernels['HaloExchange']) {
            await this.haloExchange.execute(
                this.device, this.vGrid, this.buffer, this.mapper.getUniformBuffer()!, this.mapper.getMetadata(),
                this.pipelineCache, this.getWgslHeader.bind(this),
                kernels, encoder, this.workgroupSize
            );
        }
    }


    /**
     * Pre-compiles kernels into the pipeline cache.
     */
    /**
     * Normalizes WGSL code for stable hashing (ignoring whitespace and comments).
     */
    private normalizeWgsl(code: string): string {
        if (typeof code !== 'string') return '';
        return code
            .replace(/\/\/.*$/gm, '')           // Line comments
            .replace(/\/\*[\s\S]*?\*\//g, '')    // Block comments
            .replace(/\s+/g, ' ')               // Collapse whitespace
            .trim();
    }

    public async prepareKernels(kernels: Record<string, string>): Promise<PipelineMetadata[]> {
        const rules = this.dataContract.rules;
        
        const promises = Object.entries(kernels).map(async ([type, src]) => {
            const rule = rules.find(r => r.type === type);
            if (rule) {
                return this.getPipeline(rule.type, src, rule.entryPoint || 'main', rule.usesAtomics, rule.usesGlobals);
            } else if (type === 'HaloExchange') {
                return this.getPipeline(type, src, 'main', false, false);
            } else {
                return this.getPipeline(type, src);
            }
        });

        return Promise.all(promises);
    }

    /**
     * Resolves a WGSL pipeline, automatically generating headers if required.
     */
    public async getPipeline(type: string, source: string, entryPoint: string = 'main', usesAtomics?: boolean, usesGlobals?: boolean): Promise<PipelineMetadata> {
        return this.pipelineCache.getPipeline(
            this.device, type, source, (t: string, s: string, ua?: boolean, ug?: boolean) => this.getWgslHeader(t, s, ua, ug),
            entryPoint, usesAtomics, usesGlobals, this.workgroupSize
        );
    }

    /**
     * Generates a WGSL header specialized for the current engine state.
     */
    public getWgslHeader(ruleType: string, source: string = "", usesAtomics?: boolean, usesGlobals?: boolean): WgslHeaderResult {
        const faces = this.dataContract.getFaceMappings();
        const globals = this.dataContract.getGlobalMappings();
        const layout = this.mapper.getLayout();
        const params = this.mapper.getRequiredParamNames();

        const reqs = source ? WgslGenerator.detectRequirements(source) : { usesAtomics: false, usesGlobals: false };

        return WgslGenerator.getHeader(ruleType, faces, layout, globals,
            usesAtomics !== undefined ? usesAtomics : (reqs.usesAtomics ? true : undefined),
            usesGlobals !== undefined ? usesGlobals : (reqs.usesGlobals ? true : undefined),
            params,
            this.workgroupSize,
            this.dataContract.requirements.is3D,
            this.debug
        );
    }

    public precomputeDispatchFlags(): void {
        const globals = this.dataContract.getGlobalMappings();
        this.needsGlobalClear = globals.length > 0 && globals.some(g => g.type.startsWith('atomic'));
    }

    /**
     * Clears internal caches via the mapper.
     */
    public invalidateActiveMetadata(): void {
        this.mapper.invalidate();
    }

    public destroy(): void {
        this.mapper.invalidate();
        this.reductionPass.destroy();
        this.haloExchange.destroy();
        this.pipelineCache.clear();
    }
}
