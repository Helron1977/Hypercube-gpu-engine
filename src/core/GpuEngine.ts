import { IVirtualGrid } from '../topology/VirtualGrid';
import { HypercubeParams, IGpuContext } from '../infrastructure/types';
import { MasterBuffer } from '../memory/MasterBuffer';
import { GpuDispatcher } from './GpuDispatcher';
import { ParityManager } from '../infrastructure/ParityManager';
import { GpuIoSubsystem } from './GpuIoSubsystem';
import { ComputeGraph } from './ComputeGraph';
import { ShapeSubsystem } from './GpuSeeder';
import { ShaderReport } from '../compiler/DirectiveScanner';
import { SimulationVerifier, VerifyOptions, VerifyResult } from './SimulationVerifier';

interface ParamMeta { value: number; min?: number; max?: number; }

export class GpuEngine<TParams extends HypercubeParams = any, TFaces = any> {
    private registeredKernels: Record<string, string> = {};
    private compilationPending: Promise<void> | null = null;
    private auditLock: Promise<void> = Promise.resolve();
    private paramStore: Record<string, number> = {};
    private paramMeta: Map<string, ParamMeta> = new Map();

    public readonly io: GpuIoSubsystem;
    public readonly graph: ComputeGraph;
    public readonly shapes: ShapeSubsystem;
    public readonly params: TParams & { set: (name: keyof TParams, value: number) => TParams };
    public sourceReport?: ShaderReport;

    constructor(
        public readonly vGrid: IVirtualGrid<TParams>,
        public readonly buffer: MasterBuffer,
        public readonly dispatcher: GpuDispatcher,
        public readonly parityManager: ParityManager,
        private readonly context: IGpuContext
    ) {
        if (!context || !context.isInitialized) throw new Error('[GpuEngine] GPU Context must be initialized.');

        this.io = new GpuIoSubsystem(this.vGrid, this.buffer, this.dispatcher, this.parityManager);
        this.graph = new ComputeGraph(this.context, this.vGrid, this.buffer, this.dispatcher, this.parityManager);
        this.shapes = this.dispatcher.shapes;

        const initVals = (this.vGrid.config?.params || {}) as Record<string, any>;
        for (const name of this.dispatcher.getRequiredParamNames()) {
            const raw = initVals[name] ?? 0;
            if (typeof raw === 'object' && raw !== null && 'value' in raw) {
                this.paramMeta.set(name, { value: raw.value, min: raw.min, max: raw.max });
                this.paramStore[name] = raw.value;
            } else {
                this.paramMeta.set(name, { value: raw });
                this.paramStore[name] = raw;
            }
        }

        const setParam = (name: string, value: number) => {
            const meta = this.paramMeta.get(name);
            if (!meta) return;
            let v = value;
            if (meta.min !== undefined) v = Math.max(meta.min, v);
            if (meta.max !== undefined) v = Math.min(meta.max, v);
            meta.value = v;
            this.paramStore[name] = v;
        };

        this.params = new Proxy(this.paramStore, {
            get: (t, prop) => prop === 'set'
                ? (name: string, val: number) => { setParam(name, val); return this.params; }
                : (t as any)[prop],
            set: (_t, prop, val) => { setParam(prop as string, val); return true; }
        }) as any;
    }

    public get isMock(): boolean { return this.context.isMock; }
    public get canBatch(): boolean { return this.graph.canBatch(this.registeredKernels); }
    public getRegisteredRuleNames(): string[] { return Object.keys(this.registeredKernels); }

    public async use(kernels: Record<string, string>): Promise<void> {
        this.registeredKernels = { ...this.registeredKernels, ...kernels };
        this.dispatcher.invalidateActiveMetadata();
        this.graph.invalidate();
        this.compilationPending = this.executeWithAudit(async () => {
            await this.dispatcher.prepareKernels(this.registeredKernels);
            this.dispatcher.precomputeDispatchFlags();
        });
        await this.compilationPending;
    }

    public async step(paramsOrCount: TParams | number = 1, kernels?: Record<string, string>): Promise<void> {
        if (this.compilationPending) await this.compilationPending;
        await this.executeWithAudit(async () => {
            let active = kernels || this.registeredKernels;
            if (Object.keys(active).length === 0) {
                if (this.registeredKernels['main']) active = { main: this.registeredKernels['main'] };
                else throw new Error('GpuEngine: No kernels registered.');
            }
            if (typeof paramsOrCount === 'number') {
                await this.graph.executeBatch(paramsOrCount, active, this.paramStore as TParams);
            } else {
                await this.graph.executeBatch(1, active, { ...this.paramStore, ...paramsOrCount } as TParams);
            }
        });
    }

    public async initialize(ruleName: string = 'init', overrides?: HypercubeParams, strict: boolean = false): Promise<void> {
        if (this.compilationPending) await this.compilationPending;
        const src = this.registeredKernels[ruleName];
        if (!src) {
            if (strict) {
                const avail = Object.keys(this.registeredKernels).join(', ') || 'none';
                throw new Error(`[GpuEngine] Initialization rule '${ruleName}' not found. Available rules: ${avail}.`);
            }
            console.warn(`[GpuEngine] No initialization rule found for name: ${ruleName}`);
            return;
        }
        await this.executeWithAudit(async () => {
            const ruleIndex = this.vGrid.dataContract.rules.findIndex(r => r.type === ruleName);
            const params = overrides ? { ...this.paramStore, ...overrides } as TParams : this.paramStore as TParams;
            await this.dispatcher.dispatch(this.parityManager.currentTick, { [ruleName]: src }, params, undefined, ruleIndex);
            this.parityManager.increment();
        });
    }

    public async executeTransient(name: string, source: string, overrides?: HypercubeParams): Promise<void> {
        if (this.compilationPending) await this.compilationPending;
        await this.executeWithAudit(async () => { await this.dispatcher.dispatchOneShot(source, name, overrides); });
    }

    public setColorLut(rgba256: Uint8Array): void { this.dispatcher.setColorLut(rgba256); }

    public async render(canvas: HTMLCanvasElement, faceName?: string): Promise<void> {
        if (this.compilationPending) await this.compilationPending;
        await this.executeWithAudit(async () => {
            const enc = this.dispatcher.device.createCommandEncoder({ label: 'render_batch_encoder' });
            if (faceName) await this.dispatcher.rasterize(faceName, enc);
            await this.dispatcher.render(canvas, enc);
            this.dispatcher.device.queue.submit([enc.finish()]);
        });
    }

    public async seed(faceName: string, x: number, y: number, radius: number, value: number, z: number = 0): Promise<void> {
        if (this.compilationPending) await this.compilationPending;
        await this.dispatcher.seed(faceName, x, y, radius, value, z);
    }

    public async writeFace(faceName: string, data: Float32Array | number[], parity?: number, fillAllSlots: boolean = true, component: number = 0): Promise<void> {
        return this.io.writeFace(faceName, data, parity, fillAllSlots, component);
    }

    public async readFace(faceName: string, parity?: number, component: number = 0): Promise<Float32Array> {
        return this.io.readFace(faceName, parity, component);
    }

    public async readGlobal(name: string): Promise<Float32Array | Int32Array> {
        return this.io.readGlobal(name);
    }

    public writeGlobal(name: string, values: Float32Array | Int32Array | Uint8Array | number[]): void {
        this.io.writeGlobal(name, values);
    }

    /** Samples up to MAX_SAMPLE_POINTS (256) cells directly from GPU VRAM. */
    public async samplePoints(faceName: string, points: Array<{ x: number; y: number; z?: number }>, component: number = 0): Promise<Float32Array> {
        return this.io.samplePoints(faceName, points, undefined, component);
    }

    public async sumField(faceName: string): Promise<number> { return this.io.sumField(faceName); }
    public async verify(options: VerifyOptions): Promise<VerifyResult> { return SimulationVerifier.verify(this, this.context, options); }
    public async rasterize(faceName: string, encoder?: GPUCommandEncoder, options?: { sliceZ?: number; component?: number }): Promise<void> { return this.dispatcher.rasterize(faceName, encoder, options); }
    public releaseHostMirror(): void { this.buffer.releaseHostMirror(); }

    public destroy(): void {
        this.buffer.destroy();
        this.dispatcher.destroy();
        this.io.clearPool();
    }

    private async executeWithAudit(fn: () => Promise<void>): Promise<void> {
        if (!this.context.debug) { await fn(); return; }
        const prev = this.auditLock;
        let release!: () => void;
        this.auditLock = new Promise(r => { release = r; });
        await prev;

        let errPromise: Promise<GPUError | null> | null = null;
        try {
            const dev = this.context.device;
            const canAudit = typeof dev.pushErrorScope === 'function' && !this.context.isNative;
            if (canAudit) dev.pushErrorScope('validation');
            try { await fn(); } finally { if (canAudit) errPromise = dev.popErrorScope(); }
        } finally { release(); }

        if (errPromise) {
            const err = await errPromise;
            if (err) throw new Error(`[Hypercube GPU Validation] ${err.message}`);
        }
    }
}
