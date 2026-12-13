import { IVirtualGrid } from '../topology/GridAbstractions';
import { MasterBuffer } from '../memory/MasterBuffer';
import { ParityManager } from '../infrastructure/ParityManager';
import { HypercubeParams } from '../infrastructure/types';
import { IGpuContext } from '../gpu/IGpuContext';
import { PipelineMetadata, WorkgroupSize } from './interfaces/ICommon';
import { IPipelineCache } from './interfaces/ICompiler';
import { IReduction } from './interfaces/IMechanics';
import { IPhysicalMapper } from './interfaces/IPhysicalMapper';

import { Reduction } from '../mechanics/Reduction';
import { PipelineCache } from '../compiler/PipelineCache';
import { CompileGeometrySpec } from '../infrastructure/wgsl/WgslBlocks';
import { GpuBoundarySynchronizer } from '../topology/GpuBoundarySynchronizer';
import { DataContract } from '../infrastructure/DataContract';
import { ShapeSubsystem } from './ShapeSubsystem';
import { GpuRenderer } from './GpuRenderer';
import { GpuSeeder } from './GpuSeeder';

/**
 * Orchestrator for compute pipelines, resource binding, and simulation steps.
 * Delegates presentation to GpuRenderer and field seeding to GpuSeeder.
 */
export class GpuDispatcher {
    public readonly dataContract: DataContract;
    public readonly shapes: ShapeSubsystem;
    public readonly renderer: GpuRenderer;
    public readonly seeder: GpuSeeder;

    public device: GPUDevice;
    private context: IGpuContext;
    private debug: boolean = false;

    private pipelineCache: IPipelineCache;
    public readonly reductionPass: IReduction = new Reduction();
    public readonly boundarySync: GpuBoundarySynchronizer;

    private pipelineRegistry: Map<string, PipelineMetadata> = new Map();
    private workgroupSize: WorkgroupSize = { x: 8, y: 8, z: 1 };
    private needsGlobalClear: boolean = false;
    public ghostsDirty: boolean = true;

    constructor(
        private vGrid: IVirtualGrid,
        private buffer: MasterBuffer,
        public readonly mapper: IPhysicalMapper,
        private parityManager: ParityManager,
        contextOrDevice: IGpuContext | GPUDevice
    ) {
        this.dataContract = vGrid.dataContract;
        const isContext = (contextOrDevice as any).device !== undefined;
        if (isContext) {
            this.context = contextOrDevice as IGpuContext;
            this.device = this.context.device;
            this.debug = this.context.debug || false;
        } else {
            this.device = contextOrDevice as GPUDevice;
            this.context = { device: this.device, isInitialized: true } as any;
        }

        this.shapes = new ShapeSubsystem(this.device, this.context);
        this.renderer = new GpuRenderer(this.device, this.vGrid, this.buffer, this.parityManager, this.debug);
        this.seeder = new GpuSeeder(this.device, this.vGrid, this.buffer, this.shapes);
        this.pipelineCache = new PipelineCache();
        this.boundarySync = new GpuBoundarySynchronizer({ device: this.device, isInitialized: true } as any);
        this.calculateWorkgroupLimits();

        if (this.mapper && typeof this.mapper.invalidate === 'function') {
            this.invalidateActiveMetadata();
        }
    }

    public getRequiredParamNames(): string[] {
        return this.mapper.getRequiredParamNames();
    }

    public async dispatch(
        t: number = 0,
        kernels: Record<string, string>,
        overrides?: HypercubeParams,
        encoder?: GPUCommandEncoder,
        ruleIndex?: number,
        paritySlot: number = 0
    ): Promise<GPUCommandEncoder> {
        const commandEncoder = encoder || this.device.createCommandEncoder({ label: 'dispatch_encoder' });
        if (this.vGrid.chunks.length === 0) return commandEncoder;

        const rules = await this.prepareEnvironment(t, kernels, overrides, !!encoder);

        const hasGhosts = (this.dataContract.requirements.ghosts || 0) > 0;
        if (!encoder && hasGhosts && this.ghostsDirty) {
            this.boundarySync.syncAll(this.vGrid, this.buffer, this.parityManager, 'read', commandEncoder);
            this.ghostsDirty = false;
        }

        this.handleGlobalBufferClear(commandEncoder);
        await this.executeComputeChain(commandEncoder, rules, ruleIndex, paritySlot);

        if (!encoder && hasGhosts) {
            this.boundarySync.syncAll(this.vGrid, this.buffer, this.parityManager, 'write', commandEncoder);
        }

        if (!encoder) this.device.queue.submit([commandEncoder.finish()]);
        return commandEncoder;
    }

    public getParityPeriod(): number {
        return typeof this.mapper.getParityPeriod === 'function' ? this.mapper.getParityPeriod() : 1;
    }

    /**
     * Primes pipelines and synchronizes the full multi-parity uniform ring once
     * so N ticks can be recorded into a single CommandEncoder.
     */
    public async prepareBatchEnvironment(t: number, kernels: Record<string, string>, overrides?: HypercubeParams): Promise<PipelineMetadata[]> {
        const faceMappings = this.dataContract.getFaceMappings();
        const contractRules = this.dataContract.rules;

        if (typeof this.mapper.syncParityRing === 'function') {
            this.mapper.syncParityRing(t, contractRules, faceMappings, overrides);
        } else {
            this.mapper.sync(t, contractRules, faceMappings, overrides);
        }

        return this.prepareEnvironment(t, kernels, overrides, true);
    }

    public async reduce(name: string, source: string, results: number = 1, scale: number = 1e9): Promise<number[]> {
        return this.reductionPass.reduce(
            this.device, this.vGrid, this.buffer, this.parityManager,
            this.pipelineCache, this.mapper.staging,
            source, results, scale, this.workgroupSize
        );
    }

    public async dispatchOneShot(source: string, name: string, overrides?: HypercubeParams): Promise<void> {
        await this.prepareEnvironment(0, { [name]: source }, overrides);
        const pipeline = await this.getPipeline(name, source);
        const encoder = this.device.createCommandEncoder({ label: `oneshot_${name}` });

        this.recordPassExecution(encoder, pipeline, 0);
        this.device.queue.submit([encoder.finish()]);
    }

    private calculateWorkgroupLimits(): void {
        const is3D = !!this.dataContract.requirements.is3D;

        if (!this.device?.limits) {
            this.workgroupSize = is3D ? { x: 4, y: 4, z: 4 } : { x: 8, y: 8, z: 1 };
            return;
        }

        const limits = this.device.limits;
        const maxInvocations = limits.maxComputeInvocationsPerWorkgroup || 256;
        const maxX = limits.maxComputeWorkgroupSizeX || 16;
        const maxY = limits.maxComputeWorkgroupSizeY || 16;
        const maxZ = limits.maxComputeWorkgroupSizeZ || 1;

        if (is3D) {
            const z = Math.min(4, maxZ);
            let xy = maxInvocations >= 256 && z <= 4 ? 8 : 4;
            xy = Math.min(xy, maxX, maxY);
            while (xy > 1 && xy * xy * z > maxInvocations) {
                xy = Math.floor(xy / 2);
            }
            this.workgroupSize = { x: xy, y: xy, z };
            return;
        }

        let size = 8;
        if (maxInvocations >= 1024) size = 32;
        else if (maxInvocations >= 256) size = 16;

        size = Math.min(size, maxX, maxY);
        this.workgroupSize = { x: size, y: size, z: 1 };
    }

    public async prepareEnvironment(t: number, kernels: Record<string, string>, overrides?: HypercubeParams, skipSync: boolean = false): Promise<PipelineMetadata[]> {
        const faceMappings = this.dataContract.getFaceMappings();
        const contractRules = this.dataContract.rules;

        if (!skipSync) {
            this.mapper.sync(t, contractRules, faceMappings, overrides);
        }

        const activePipelines: (PipelineMetadata | null)[] = [];
        for (let i = 0; i < contractRules.length; i++) {
            const ruleDef = contractRules[i];
            const source = kernels[ruleDef.type];

            if (source) {
                let pipeline = this.pipelineRegistry.get(ruleDef.type);
                if (!pipeline) {
                    const entryPoint = ruleDef.entryPoint || 'main';
                    pipeline = this.pipelineCache.getPipelineSync(
                        ruleDef.type, source, this.workgroupSize, 'Simulation', entryPoint, this.dataContract.requirements.is3D, this.buildGeometrySpec()
                    );

                    if (!pipeline) {
                        pipeline = await this.getPipeline(ruleDef.type, source);
                    }
                    this.pipelineRegistry.set(ruleDef.type, pipeline!);
                }
                activePipelines.push(pipeline!);
            } else {
                const existing = this.pipelineRegistry.get(ruleDef.type);
                activePipelines.push(existing || null);
            }
        }

        this.mapper.setRules(activePipelines as PipelineMetadata[]);
        return activePipelines as PipelineMetadata[];
    }

    private handleGlobalBufferClear(encoder: GPUCommandEncoder): void {
        if (this.needsGlobalClear && this.buffer.gpuGlobalBuffer) {
            encoder.clearBuffer(this.buffer.gpuGlobalBuffer);
        }
    }

    private async executeComputeChain(encoder: GPUCommandEncoder, _activeRules: PipelineMetadata[], ruleIndexOverride?: number, paritySlot: number = 0): Promise<void> {
        if (ruleIndexOverride !== undefined) {
            const targetRuleDef = this.dataContract.rules[ruleIndexOverride];
            if (!targetRuleDef) return;

            const pipeline = this.pipelineRegistry.get(targetRuleDef.type);
            if (pipeline) {
                this.recordPassExecution(encoder, pipeline, ruleIndexOverride, paritySlot);
            }
        } else {
            const contractRules = this.dataContract.rules;
            for (let i = 0; i < contractRules.length; i++) {
                const ruleDef = contractRules[i];
                const pipeline = this.pipelineRegistry.get(ruleDef.type);
                if (pipeline) {
                    this.recordPassExecution(encoder, pipeline, i, paritySlot);
                }
            }
        }
    }

    private recordPassExecution(encoder: GPUCommandEncoder, pipeline: PipelineMetadata, ruleIndex: number, paritySlot: number = 0): void {
        const label = `pass_${pipeline.pipeline.label || 'unnamed'}`;
        const pass = encoder.beginComputePass({ label });
        pass.setPipeline(pipeline.pipeline);

        for (const vChunk of this.vGrid.chunks) {
            const bindGroup = this.mapper.resolve(vChunk, ruleIndex, paritySlot);
            pass.setBindGroup(0, bindGroup);

            const dim = vChunk.localDimensions;
            const wgX = Math.ceil(dim.nx / this.workgroupSize.x);
            const wgY = Math.ceil(dim.ny / this.workgroupSize.y);
            const wgZ = Math.ceil((dim.nz || 1) / this.workgroupSize.z);

            pass.dispatchWorkgroups(wgX, wgY, wgZ);
        }
        pass.end();
    }

    public async prepareKernels(kernels: Record<string, string>): Promise<PipelineMetadata[]> {
        const promises = Object.entries(kernels).map(async ([type, src]) => this.getPipeline(type, src));
        return Promise.all(promises);
    }

    public buildGeometrySpec(): CompileGeometrySpec | undefined {
        const layout = this.buffer?.layout;
        const dims = this.vGrid?.dimensions;
        if (!layout || !dims) return undefined;
        const isMonoChunk = this.vGrid.chunks.length === 1;
        return {
            strideRow: layout.strideRow,
            sliceSize: layout.sliceSize,
            strideFace: layout.strideFace,
            ghosts: this.dataContract.ghostCells,
            nx: isMonoChunk ? dims.nx : undefined,
            ny: isMonoChunk ? dims.ny : undefined,
            nz: isMonoChunk ? (dims.nz || 1) : undefined,
            isMonoChunk,
            boundaries: (this.vGrid.config?.boundaries || {}) as any
        };
    }

    public getPipelineSync(ruleName: string, source: string, mode: 'Simulation' | 'Reduction' = 'Simulation', entryPoint: string = 'main'): PipelineMetadata | undefined {
        return this.pipelineCache.getPipelineSync(ruleName, source, this.workgroupSize, mode, entryPoint, this.dataContract.requirements.is3D, this.buildGeometrySpec());
    }

    public async getPipeline(
        ruleName: string,
        source: string,
        mode: 'Simulation' | 'Reduction' = 'Simulation'
    ): Promise<PipelineMetadata> {
        const faces = this.dataContract.getFaceMappings();
        const globals = this.dataContract.getGlobalMappings();
        const layout = this.mapper.getLayout() || { structWGSL: '' };
        const params = this.mapper.getRequiredParamNames() || [];

        const rules = this.dataContract.rules;
        const rule = rules.find(r => r.type === ruleName);
        const entryPoint = rule?.entryPoint || 'main';

        return this.pipelineCache.getPipeline(
            this.device,
            ruleName,
            source,
            faces,
            layout as any,
            globals,
            params,
            this.workgroupSize,
            this.dataContract.requirements.is3D,
            mode,
            entryPoint,
            this.buildGeometrySpec()
        );
    }

    public precomputeDispatchFlags(): void {
        const globals = this.dataContract.getGlobalMappings();
        this.needsGlobalClear = globals.length > 0 && globals.some(g => g.type.startsWith('atomic'));
    }

    public invalidateActiveMetadata(): void {
        this.mapper.invalidate();
    }

    public setColorLut(rgba256: Uint8Array): void {
        this.renderer.setColorLut(rgba256);
    }

    public async rasterize(faceName: string, encoder?: GPUCommandEncoder, options?: { sliceZ?: number; component?: number }): Promise<void> {
        return this.renderer.rasterize(faceName, encoder, options);
    }

    public async render(canvas: HTMLCanvasElement, encoder?: GPUCommandEncoder): Promise<void> {
        return this.renderer.render(canvas, encoder);
    }

    public async seed(faceName: string, x: number, y: number, radius: number, value: number, z: number = 0): Promise<void> {
        await this.seeder.seed(faceName, x, y, radius, value, z);
        this.ghostsDirty = true;
    }

    public async rasterizeShapes(faceName: string): Promise<void> {
        await this.seeder.rasterizeShapes(faceName);
        this.ghostsDirty = true;
    }

    public destroy(): void {
        this.mapper.invalidate();
        this.reductionPass.destroy();
        this.boundarySync.destroy();
        this.renderer.destroy();
        this.seeder.destroy();
        this.shapes.destroy();
        this.pipelineCache.clear();
        this.pipelineRegistry.clear();
    }
}
