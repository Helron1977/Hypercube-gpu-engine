import { IVirtualGrid } from '../topology/GridAbstractions';
import { MasterBuffer } from '../memory/MasterBuffer';
import { GpuDispatcher } from './GpuDispatcher';
import { ParityManager } from '../infrastructure/ParityManager';
import { IGpuContext } from '../gpu/IGpuContext';
import { GpuErrorMapper } from '../gpu/GpuErrorMapper';
import { SimulationModel } from './SimulationModel';
import { GpuIoSubsystem } from './GpuIoSubsystem';
import { GpuParamSubsystem } from './GpuParamSubsystem';

/**
 * GpuEngine
 * Primary orchestrator for the Hypercube simulation.
 * Handles kernel compilation and dispatch coordination.
 */
export class GpuEngine<TParams extends Record<string, number> = any, TFaces = any> {

    private registeredKernels: Record<string, string> = {};
    private compilationPending: Promise<void> | null = null;
    private auditLock: Promise<void> = Promise.resolve();

    public readonly io: GpuIoSubsystem;
    public readonly paramManager: GpuParamSubsystem<TParams>;
    public readonly params: TParams & { set: (name: keyof TParams, value: number) => TParams };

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

    public get isNative(): boolean {
        return this.context.isNative;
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
            const activeKernels = kernels || this.registeredKernels;
            if (Object.keys(activeKernels).length === 0) {
                throw new Error("GpuEngine: No kernels registered.");
            }

            const baseValues = this.paramManager.getValues();

            if (typeof paramsOrCount === 'number') {
                for (let i = 0; i < paramsOrCount; i++) {
                    await this.dispatcher.dispatch(this.parityManager.currentTick, activeKernels, baseValues);
                    this.parityManager.increment();
                }
            } else {

                const mergedParams = { ...baseValues, ...paramsOrCount } as TParams;
                await this.dispatcher.dispatch(this.parityManager.currentTick, activeKernels, mergedParams);
                this.parityManager.increment();
            }
        });
    }

    public async executeTransient(name: string, source: string, overrides?: Record<string, number>): Promise<void> {
        await this.executeWithAudit(async () => {
            const header = this.dispatcher.getWgslHeader(name, source);
            const combined = header.code + source;
            await this.dispatcher.dispatchOneShot(combined, name, overrides);
        });
    }

    /**
     * Manually synchronizes parameters to the GPU without advancing the simulation tick.
     */
    public destroy(): void {
        this.buffer.destroy();
        this.dispatcher.destroy();
        this.io.clearPool();
    }

    public async ready(): Promise<void> { }

    private async executeWithAudit(fn: () => Promise<void>): Promise<void> {
        // High-performance hot-path bypass:
        // Do not force GPU-CPU synchronization barrier unless strictly in debug mode.
        if (!this.context.debug) {
            await fn();
            return;
        }

        // Serialization lock to prevent WebGPU Error Scope interleaving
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
                if (canAudit) {
                    errorPromise = device.popErrorScope();
                }
            }

        } finally {
            resolveLock!();
        }

        if (errorPromise) {
            const error = await errorPromise;
            if (error) {
                const diagnostic = GpuErrorMapper.mapValidationError(error as GPUValidationError);
                throw new Error(diagnostic);
            }
        }
    }
}
