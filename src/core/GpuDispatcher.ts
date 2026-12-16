import { IVirtualGrid } from '../topology/VirtualGrid';
import { MasterBuffer } from '../memory/MasterBuffer';
import { ParityManager } from '../infrastructure/ParityManager';
import { HypercubeParams, IGpuContext, PipelineMetadata, ReductionDispatchOptions, WorkgroupSize } from '../infrastructure/types';
import { UniformRing } from '../binding/UniformRing';
import { Reduction, CompiledGpuReducePass } from '../mechanics/Reduction';
import { PipelineCache } from '../compiler/PipelineCache';
import { CompileGeometrySpec } from '../infrastructure/wgsl/WgslBlocks';
import { GpuBoundarySynchronizer } from '../topology/GpuBoundarySynchronizer';
import { DataContract } from '../infrastructure/DataContract';
import { GpuRenderer } from './GpuRenderer';
import { GpuSeeder, ShapeSubsystem } from './GpuSeeder';

export class GpuDispatcher {
    public readonly dataContract: DataContract;
    public readonly shapes: ShapeSubsystem;
    public readonly renderer: GpuRenderer;
    public readonly seeder: GpuSeeder;
    public readonly reductionPass: Reduction = new Reduction();
    public readonly boundarySync: GpuBoundarySynchronizer;

    public device: GPUDevice;
    private context: IGpuContext;
    private debug: boolean = false;
    private pipelineCache: PipelineCache = new PipelineCache();
    private pipelineRegistry: Map<string, PipelineMetadata> = new Map();
    public workgroupSize: WorkgroupSize = { x: 8, y: 8, z: 1 };
    public needsGlobalClear: boolean = false;
    public ghostsDirty: boolean = true;
    public generation: number = 0;

    constructor(
        private vGrid: IVirtualGrid,
        private buffer: MasterBuffer,
        public readonly uniforms: UniformRing,
        private parityManager: ParityManager,
        contextOrDevice: IGpuContext | GPUDevice
    ) {
        this.dataContract = vGrid.dataContract;
        if ((contextOrDevice as any).device !== undefined) {
            this.context = contextOrDevice as IGpuContext;
            this.device = this.context.device;
            this.debug = !!this.context.debug;
        } else {
            this.device = contextOrDevice as GPUDevice;
            this.context = { device: this.device, isInitialized: true } as any;
        }

        this.shapes = new ShapeSubsystem(this.device);
        this.renderer = new GpuRenderer(this.device, this.vGrid, this.buffer, this.parityManager);
        this.seeder = new GpuSeeder(this.device, this.vGrid, this.buffer, this.shapes);
        this.boundarySync = new GpuBoundarySynchronizer({ device: this.device, isInitialized: true } as any);
        this.calculateWorkgroupLimits();

        if (this.uniforms && typeof this.uniforms.invalidate === 'function') {
            this.invalidateActiveMetadata();
        }
    }

    public getRequiredParamNames(): string[] { return this.uniforms.getRequiredParamNames(); }
    public getParityPeriod(): number { return typeof this.uniforms.getParityPeriod === 'function' ? this.uniforms.getParityPeriod() : 1; }

    public async dispatch(t: number = 0, kernels: Record<string, string>, overrides?: HypercubeParams, encoder?: GPUCommandEncoder, ruleIndex?: number, paritySlot: number = 0): Promise<GPUCommandEncoder> {
        const enc = encoder || this.device.createCommandEncoder({ label: 'dispatch_encoder' });
        if (this.vGrid.chunks.length === 0) return enc;

        const rules = await this.prepareEnvironment(t, kernels, overrides, !!encoder);
        const hasGhosts = (this.dataContract.requirements.ghosts || 0) > 0;
        if (!encoder && hasGhosts && this.ghostsDirty) {
            this.boundarySync.syncAll(this.vGrid, this.buffer, this.parityManager, 'read', enc);
            this.ghostsDirty = false;
        }

        if (this.needsGlobalClear && this.buffer.gpuGlobalBuffer) {
            for (const g of this.dataContract.getGlobalMappings()) {
                if (g.type.startsWith('atomic')) {
                    enc.clearBuffer(this.buffer.gpuGlobalBuffer, g.byteOffset, g.count * 4);
                }
            }
        }
        await this.executeComputeChain(enc, rules, ruleIndex, paritySlot);

        if (!encoder && hasGhosts) this.boundarySync.syncAll(this.vGrid, this.buffer, this.parityManager, 'write', enc);
        if (!encoder) this.device.queue.submit([enc.finish()]);
        return enc;
    }

    public async prepareBatchEnvironment(t: number, kernels: Record<string, string>, overrides?: HypercubeParams): Promise<PipelineMetadata[]> {
        const faces = this.dataContract.getFaceMappings();
        const rules = this.dataContract.rules;
        if (typeof this.uniforms.syncParityRing === 'function') this.uniforms.syncParityRing(t, rules, faces, overrides);
        else this.uniforms.sync(t, rules, faces, overrides);
        return this.prepareEnvironment(t, kernels, overrides, true);
    }

    public async reduce(_name: string, source: string, results: number = 1, dispatch?: ReductionDispatchOptions): Promise<number[]> {
        return this.reductionPass.reduce(
            this.device, this.vGrid, this.buffer, this.parityManager,
            this.pipelineCache, this.uniforms, source, results, this.workgroupSize, dispatch
        );
    }

    public async prepareGpuReduce(source: string, targetGlobalName: string, dispatch?: ReductionDispatchOptions): Promise<CompiledGpuReducePass> {
        return this.reductionPass.prepareGpuReduce(
            this.device, this.vGrid, this.buffer,
            this.pipelineCache, this.uniforms, source, targetGlobalName, this.workgroupSize, dispatch
        );
    }

    public async dispatchOneShot(source: string, name: string, overrides?: HypercubeParams): Promise<void> {
        const faces = this.dataContract.getFaceMappings();
        const rules = this.dataContract.rules.length > 0 ? this.dataContract.rules : [{ type: name }];
        this.uniforms.sync(this.parityManager.currentTick, rules, faces, overrides);
        const pipeline = await this.getPipeline(name, source);
        const enc = this.device.createCommandEncoder({ label: `oneshot_${name}` });
        const pass = enc.beginComputePass({ label: `oneshot_pass_${name}` });
        pass.setPipeline(pipeline.pipeline);
        const metaList = this.uniforms.getMetadata();
        const uBuf = this.uniforms.getUniformBuffer()!;
        const uStride = this.uniforms.getBytesPerChunkAligned();
        const layout = pipeline.pipeline.getBindGroupLayout(0);
        for (const vChunk of this.vGrid.chunks) {
            const meta = metaList[vChunk.uid];
            const entries: GPUBindGroupEntry[] = [
                { binding: 4, resource: { buffer: uBuf, offset: meta.uniformOffset, size: uStride } }
            ];
            if (meta.dataSize > 0 && this.buffer.gpuBuffer) {
                const slice = this.buffer.getChunkBuffer(vChunk.uid);
                entries.push({ binding: 0, resource: { buffer: slice.buffer, offset: slice.offset, size: slice.size } });
            }
            if (pipeline.usesAtomics && this.buffer.gpuAtomicBuffer && meta.atomicDataSize > 0) {
                entries.push({ binding: 1, resource: { buffer: this.buffer.gpuAtomicBuffer, offset: this.buffer.atomicOffset + meta.atomicDataOffset, size: meta.atomicDataSize } });
            }
            if (pipeline.usesGlobals && this.buffer.gpuGlobalBuffer && this.buffer.globalBufferSize > 0) {
                entries.push({ binding: 3, resource: { buffer: this.buffer.gpuGlobalBuffer, offset: this.buffer.globalOffset, size: this.buffer.globalBufferSize } });
            }
            pass.setBindGroup(0, this.device.createBindGroup({ layout, entries }));
            const d = vChunk.localDimensions;
            const wg = pipeline.workgroupSize || this.workgroupSize;
            pass.dispatchWorkgroups(Math.ceil(d.nx / wg.x), Math.ceil(d.ny / wg.y), Math.ceil((d.nz || 1) / wg.z));
        }
        pass.end();
        this.device.queue.submit([enc.finish()]);
        this.ghostsDirty = true;
    }

    private calculateWorkgroupLimits(): void {
        const is3D = !!this.dataContract.requirements.is3D;
        const override = this.vGrid.config?.workgroupSize;
        const L = this.device?.limits;
        const maxInv = L?.maxComputeInvocationsPerWorkgroup || 256;
        const maxX = L?.maxComputeWorkgroupSizeX || 256;
        const maxY = L?.maxComputeWorkgroupSizeY || 256;
        const maxZ = L?.maxComputeWorkgroupSizeZ || (is3D ? 64 : 1);

        if (override) {
            const x = Math.trunc(override.x ?? (is3D ? 32 : 16));
            const y = Math.trunc(override.y ?? (is3D ? 4 : 16));
            const z = Math.trunc(override.z ?? (is3D ? 2 : 1));
            if (!Number.isInteger(x) || !Number.isInteger(y) || !Number.isInteger(z) || x < 1 || y < 1 || z < 1) {
                throw new Error(`[GpuDispatcher] Invalid config.workgroupSize (${x}, ${y}, ${z}): all components must be positive integers.`);
            }
            if (L && (x > maxX || y > maxY || z > maxZ || x * y * z > maxInv)) {
                throw new Error(`[GpuDispatcher] config.workgroupSize(${x}, ${y}, ${z}) (${x * y * z} invocations) exceeds device limits (max ${maxX}x${maxY}x${maxZ}, ${maxInv} invocations).`);
            }
            this.workgroupSize = { x, y, z };
            return;
        }

        if (!L) {
            this.workgroupSize = is3D ? { x: 4, y: 4, z: 4 } : { x: 8, y: 8, z: 1 };
            return;
        }
        if (is3D) {
            // Prefer 32-wide X warps for stride-1 SoA memory coalescing (avoids 4x cache-line splits of 8x8x4)
            if (maxInv >= 256 && maxX >= 32 && maxY >= 4 && maxZ >= 2) {
                this.workgroupSize = { x: 32, y: 4, z: 2 };
                return;
            }
            let z = Math.min(2, maxZ);
            let x = Math.min(maxInv >= 64 ? 16 : 8, maxX);
            let y = Math.min(4, maxY);
            while (y > 1 && x * y * z > maxInv) y = Math.floor(y / 2);
            while (x > 1 && x * y * z > maxInv) x = Math.floor(x / 2);
            while (z > 1 && x * y * z > maxInv) z = Math.floor(z / 2);
            this.workgroupSize = { x, y, z };
            return;
        }
        let s = Math.min(maxInv >= 256 ? 16 : 8, maxX, maxY);
        while (s > 1 && s * s > maxInv) s = Math.floor(s / 2);
        this.workgroupSize = { x: s, y: s, z: 1 };
    }

    public async prepareEnvironment(t: number, kernels: Record<string, string>, overrides?: HypercubeParams, skipSync: boolean = false): Promise<PipelineMetadata[]> {
        const faces = this.dataContract.getFaceMappings();
        const rules = this.dataContract.rules;
        if (!skipSync) this.uniforms.sync(t, rules, faces, overrides);

        const active: (PipelineMetadata | null)[] = [];
        for (const ruleDef of rules) {
            const src = kernels[ruleDef.type];
            if (src) {
                let p = this.pipelineRegistry.get(ruleDef.type);
                if (!p) {
                    p = this.pipelineCache.getPipelineSync(ruleDef.type, src, this.workgroupSize, 'Simulation', ruleDef.entryPoint || 'main', this.dataContract.requirements.is3D, this.buildGeometrySpec())
                        || await this.getPipeline(ruleDef.type, src);
                    this.pipelineRegistry.set(ruleDef.type, p);
                }
                active.push(p);
            } else {
                active.push(this.pipelineRegistry.get(ruleDef.type) || null);
            }
        }
        this.uniforms.setRules(active as PipelineMetadata[]);
        return active as PipelineMetadata[];
    }

    private async executeComputeChain(encoder: GPUCommandEncoder, _active: PipelineMetadata[], ruleIdx?: number, paritySlot: number = 0): Promise<void> {
        if (ruleIdx !== undefined) {
            const def = this.dataContract.rules[ruleIdx];
            const p = def && this.pipelineRegistry.get(def.type);
            if (p) this.recordPassExecution(encoder, p, ruleIdx, paritySlot);
            return;
        }
        const rules = this.dataContract.rules;
        for (let i = 0; i < rules.length; i++) {
            const p = this.pipelineRegistry.get(rules[i].type);
            if (p) this.recordPassExecution(encoder, p, i, paritySlot);
        }
    }

    private recordPassExecution(encoder: GPUCommandEncoder, pipeline: PipelineMetadata, ruleIndex: number, paritySlot: number = 0): void {
        const pass = encoder.beginComputePass({ label: `pass_${pipeline.pipeline.label || 'unnamed'}` });
        pass.setPipeline(pipeline.pipeline);
        const wg = pipeline.workgroupSize || this.workgroupSize;
        for (const vChunk of this.vGrid.chunks) {
            pass.setBindGroup(0, this.uniforms.resolve(vChunk, ruleIndex, paritySlot));
            const d = vChunk.localDimensions;
            pass.dispatchWorkgroups(Math.ceil(d.nx / wg.x), Math.ceil(d.ny / wg.y), Math.ceil((d.nz || 1) / wg.z));
        }
        pass.end();
    }

    public async prepareKernels(kernels: Record<string, string>): Promise<PipelineMetadata[]> {
        return Promise.all(Object.entries(kernels).map(([type, src]) => this.getPipeline(type, src)));
    }

    public buildGeometrySpec(): CompileGeometrySpec | undefined {
        const layout = this.buffer?.layout, dims = this.vGrid?.dimensions;
        if (!layout || !dims) return undefined;
        const isMonoChunk = this.vGrid.chunks.length === 1;
        return {
            strideRow: layout.strideRow, sliceSize: layout.sliceSize, strideFace: layout.strideFace,
            ghosts: this.dataContract.ghostCells,
            nx: isMonoChunk ? dims.nx : undefined, ny: isMonoChunk ? dims.ny : undefined, nz: isMonoChunk ? (dims.nz || 1) : undefined,
            isMonoChunk, boundaries: this.vGrid.config?.boundaries || {}
        };
    }

    public getPipelineSync(ruleName: string, source: string, mode: 'Simulation' | 'Reduction' = 'Simulation', entryPoint: string = 'main'): PipelineMetadata | undefined {
        return this.pipelineCache.getPipelineSync(ruleName, source, this.workgroupSize, mode, entryPoint, this.dataContract.requirements.is3D, this.buildGeometrySpec());
    }

    public async getPipeline(ruleName: string, source: string, mode: 'Simulation' | 'Reduction' = 'Simulation'): Promise<PipelineMetadata> {
        const rule = this.dataContract.rules.find(r => r.type === ruleName);
        return this.pipelineCache.getPipeline(
            this.device, ruleName, source, this.dataContract.getFaceMappings(),
            (this.uniforms.getLayout() || { structWGSL: '' }) as any, this.dataContract.getGlobalMappings(),
            this.uniforms.getRequiredParamNames() || [], this.workgroupSize,
            this.dataContract.requirements.is3D, mode, rule?.entryPoint || 'main', this.buildGeometrySpec()
        );
    }

    public precomputeDispatchFlags(): void {
        const globals = this.dataContract.getGlobalMappings();
        this.needsGlobalClear = globals.length > 0 && globals.some(g => g.type.startsWith('atomic'));
    }

    public invalidateActiveMetadata(): void {
        this.pipelineRegistry.clear();
        this.uniforms.invalidate();
        this.generation++;
    }

    public setColorLut(rgba256: Uint8Array): void { this.renderer.setColorLut(rgba256); }
    public async rasterize(faceName: string, encoder?: GPUCommandEncoder, options?: { sliceZ?: number; component?: number }): Promise<void> { return this.renderer.rasterize(faceName, encoder, options); }
    public async render(canvas: HTMLCanvasElement, encoder?: GPUCommandEncoder): Promise<void> { return this.renderer.render(canvas, encoder); }
    public async seed(faceName: string, x: number, y: number, radius: number, value: number, z: number = 0): Promise<void> { await this.seeder.seed(faceName, x, y, radius, value, z); this.ghostsDirty = true; }
    public async rasterizeShapes(faceName: string): Promise<void> { await this.seeder.rasterizeShapes(faceName); this.ghostsDirty = true; }

    public destroy(): void {
        this.uniforms.destroy();
        this.reductionPass.destroy();
        this.boundarySync.destroy();
        this.renderer.destroy();
        this.seeder.destroy();
        this.shapes.destroy();
        this.pipelineCache.clear();
        this.pipelineRegistry.clear();
    }
}
