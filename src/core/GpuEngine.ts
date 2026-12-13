import { IVirtualGrid } from '../topology/GridAbstractions';
import { HypercubeParams } from '../infrastructure/types';
import { MasterBuffer } from '../memory/MasterBuffer';
import { GpuDispatcher } from './GpuDispatcher';
import { ParityManager } from '../infrastructure/ParityManager';
import { IGpuContext } from '../gpu/IGpuContext';
import { SimulationModel } from './SimulationModel';
import { GpuIoSubsystem } from './GpuIoSubsystem';
import { GpuParamSubsystem } from './GpuParamSubsystem';
import { WorkflowManager } from './WorkflowManager';
import { ShapeSubsystem } from './ShapeSubsystem';

/**
 * GpuEngine
 * Primary orchestrator for the Hypercube simulation.
 * Handles kernel compilation and dispatch coordination.
 */
export class GpuEngine<TParams extends HypercubeParams = any, TFaces = any> {

    private registeredKernels: Record<string, string> = {};
    private compilationPending: Promise<void> | null = null;
    private auditLock: Promise<void> = Promise.resolve();

    public readonly io: GpuIoSubsystem;
    public readonly paramManager: GpuParamSubsystem<TParams>;
    public readonly workflow: WorkflowManager;
    public readonly shapes: ShapeSubsystem;
    public readonly params: TParams & { set: (name: keyof TParams, value: number) => TParams };

    /**
     * Compilation report and inferred directives from the latest build.
     */
    public sourceReport?: any;

    constructor(
        public readonly vGrid: IVirtualGrid<TParams>,
        public readonly buffer: MasterBuffer,
        public readonly dispatcher: GpuDispatcher,
        public readonly parityManager: ParityManager,
        private readonly context: IGpuContext
    ) {
        if (!context || !context.isInitialized) {
            throw new Error("[GpuEngine] GPU Context must be initialized.");
        }

        this.io = new GpuIoSubsystem(this.vGrid, this.buffer, this.dispatcher, this.parityManager);
        this.paramManager = new GpuParamSubsystem<TParams>(this.vGrid.dataContract, this.dispatcher, this.vGrid.config?.params || {});
        this.workflow = new WorkflowManager(this.context, this.vGrid, this.buffer, this.dispatcher, this.parityManager);
        this.shapes = this.dispatcher.shapes;

        this.params = this.paramManager.proxy;
    }

    /**
     * @deprecated Use engine.paramManager.semanticModel
     */
    public get model(): SimulationModel {
        return this.paramManager.semanticModel;
    }

    public get isMock(): boolean {
        return this.context.isMock;
    }

    public async use(kernels: Record<string, string>): Promise<void> {
        this.registeredKernels = { ...this.registeredKernels, ...kernels };
        this.dispatcher.invalidateActiveMetadata();

        this.compilationPending = this.executeWithAudit(async () => {
            await this.dispatcher.prepareKernels(this.registeredKernels);
            this.dispatcher.precomputeDispatchFlags();
        });

        await this.compilationPending;
    }

    public async step(paramsOrCount: TParams | number = 1, kernels?: Record<string, string>): Promise<void> {
        if (this.compilationPending) {
            await this.compilationPending;
        }

        await this.executeWithAudit(async () => {
            let activeKernels = kernels || this.registeredKernels;
            if (Object.keys(activeKernels).length === 0) {
                // Directive Fallback: If no kernels registered, try to use 'main' if available
                if (this.registeredKernels['main']) {
                    activeKernels = { 'main': this.registeredKernels['main'] };
                } else {
                    throw new Error("GpuEngine: No kernels registered.");
                }
            }

            const baseValues = this.paramManager.getValues();

            if (typeof paramsOrCount === 'number') {
                await this.workflow.executeBatch(paramsOrCount, activeKernels, baseValues);
            } else {
                const mergedParams = { ...baseValues, ...paramsOrCount } as TParams;
                await this.workflow.executeBatch(1, activeKernels, mergedParams);
            }
        });
    }

    /**
     * Executes a specific rule once (e.g. for seeding or reset) without advancing the simulation tick.
     */
    public async initialize(ruleName: string = 'init'): Promise<void> {
        if (this.compilationPending) {
            await this.compilationPending;
        }

        const source = this.registeredKernels[ruleName];
        if (!source) {
            console.warn(`[GpuEngine] No initialization rule found for name: ${ruleName}`);
            return;
        }

        await this.executeWithAudit(async () => {
            // Execute directly via dispatcher to bypass workflow frequency/tick logic
            const rules = this.vGrid.dataContract.rules;
            const ruleIndex = rules.findIndex(r => r.type === ruleName);

            await this.dispatcher.dispatch(this.parityManager.currentTick, { [ruleName]: source }, this.paramManager.getValues(), undefined, ruleIndex);
            this.parityManager.increment();
        });
    }

    public async executeTransient(name: string, source: string, overrides?: HypercubeParams): Promise<void> {
        if (this.compilationPending) {
            await this.compilationPending;
        }

        await this.executeWithAudit(async () => {
            await this.dispatcher.dispatchOneShot(source, name, overrides);
        });
    }

    public setColorLut(rgba256: Uint8Array): void {
        this.dispatcher.setColorLut(rgba256);
    }

    /**
     * NATIVE RENDER PATH [V9]
     * Renders the internal GPU state directly to the provided canvas.
     * If faceName is provided, it performs a zero-copy GPU rasterization before display.
     */
    public async render(canvas: HTMLCanvasElement, faceName?: string): Promise<void> {
        if (this.compilationPending) await this.compilationPending;
        await this.executeWithAudit(async () => {
            const batchEncoder = this.dispatcher.device.createCommandEncoder({ label: 'render_batch_encoder' });
            if (faceName) {
                await (this.dispatcher as any).rasterize(faceName, batchEncoder);
            }
            await (this.dispatcher as any).render(canvas, batchEncoder);
            this.dispatcher.device.queue.submit([batchEncoder.finish()]);
        });
    }

    /**
     * SOVEREIGN SEEDING [V12]
     * Exposes GPU-native additive injection to the high-level API.
     */
    public async seed(faceName: string, x: number, y: number, radius: number, value: number, z: number = 0): Promise<void> {
        if (this.compilationPending) await this.compilationPending;
        await this.dispatcher.seed(faceName, x, y, radius, value, z);
    }

    // --- Unified High-Level Facade (no need to navigate sub-objects) ---

    public async writeFace(faceName: string, data: Float32Array | number[], parity?: number, fillAllSlots: boolean = true, component: number = 0): Promise<void> {
        return this.io.writeFace(faceName, data, parity, fillAllSlots, component);
    }

    public async readFace(faceName: string, parity?: number, component: number = 0): Promise<Float32Array> {
        return this.io.readFace(faceName, parity, component);
    }

    public async sumField(faceName: string): Promise<number> {
        return this.io.sumField(faceName);
    }

    public async rasterize(faceName: string, encoder?: GPUCommandEncoder, options?: { sliceZ?: number; component?: number }): Promise<void> {
        return this.dispatcher.rasterize(faceName, encoder, options);
    }

    public releaseHostMirror(): void {
        this.buffer.releaseHostMirror();
    }

    public destroy(): void {
        this.buffer.destroy();
        this.dispatcher.destroy();
        this.io.clearPool();
    }

    public async ready(): Promise<void> { }

    private async executeWithAudit(fn: () => Promise<void>): Promise<void> {
        if (!this.context.debug) {
            await fn();
            return;
        }

        const previousLock = this.auditLock;
        let resolveLock: () => void;
        this.auditLock = new Promise(r => resolveLock = r);

        await previousLock;

        let errorPromise: Promise<GPUError | null> | null = null;
        try {
            const device = this.context.device;
            const canAudit = typeof device.pushErrorScope === 'function' && !this.context.isNative;
            if (canAudit) device.pushErrorScope('validation');
            try {
                await fn();
            } finally {
                if (canAudit) errorPromise = device.popErrorScope();
            }
        } finally {
            resolveLock!();
        }

        if (errorPromise) {
            const error = await errorPromise;
            if (error) {
                throw new Error(`[Hypercube GPU Validation] ${error.message}`);
            }
        }
    }
}
