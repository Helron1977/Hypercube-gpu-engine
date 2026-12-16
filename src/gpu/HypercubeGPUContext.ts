import { IGpuContext } from '../infrastructure/types';
export type { IGpuContext };

function ensureGlobalEnums(): void {
    if (typeof globalThis === 'undefined') return;
    const g = globalThis as any;
    g.GPUBufferUsage ||= { MAP_READ: 0x01, MAP_WRITE: 0x02, COPY_SRC: 0x04, COPY_DST: 0x08, INDEX: 0x10, VERTEX: 0x20, UNIFORM: 0x40, STORAGE: 0x80, INDIRECT: 0x100, QUERY_RESOLVE: 0x200 };
    g.GPUMapMode ||= { READ: 0x01, WRITE: 0x02 };
    g.GPUShaderStage ||= { VERTEX: 0x01, FRAGMENT: 0x02, COMPUTE: 0x04 };
    g.GPUTextureUsage ||= { COPY_SRC: 0x01, COPY_DST: 0x02, TEXTURE_BINDING: 0x04, STORAGE_BINDING: 0x08, RENDER_ATTACHMENT: 0x10 };
}
ensureGlobalEnums();

export class HypercubeGPUContext implements IGpuContext {
    private _device: GPUDevice | null = null;
    private _adapter: GPUAdapter | null = null;
    private _nativeGpu: any = null;
    private _isMock = false;
    private _isNative = false;
    private _debug = false;
    private _isLost = false;
    private _isDestroyed = false;
    private _lostMessage: string | null = null;
    private _lastError: string | null = null;
    private _lostPromise: Promise<{ reason: string; message: string }> | null = null;

    public static fromDevice(device: GPUDevice, adapter?: GPUAdapter): HypercubeGPUContext {
        const ctx = new HypercubeGPUContext();
        ctx._device = device;
        ctx._adapter = adapter || null;
        ctx.attachDeviceLost(device);
        return ctx;
    }

    public get isMock(): boolean { return this._isMock; }
    public get isNative(): boolean { return this._isNative; }
    public get isLost(): boolean { return this._isLost; }
    public get lostMessage(): string | null { return this._lostMessage; }
    public get lastError(): string | null { return this._lastError; }
    public get lostPromise(): Promise<{ reason: string; message: string }> | null { return this._lostPromise; }
    public get debug(): boolean { return this._debug; }
    public get isInitialized(): boolean { return this._device !== null && !this._isLost; }
    public get limits(): GPUSupportedLimits { return this.device.limits; }
    public get device(): GPUDevice {
        if (!this._device) throw new Error('[HypercubeGPUContext] Device not initialized. Call initialize() or use fromDevice().');
        return this._device;
    }
    public get adapter(): GPUAdapter {
        if (!this._adapter) throw new Error('[HypercubeGPUContext] Adapter not initialized.');
        return this._adapter;
    }

    public async initialize(mockDevice?: any, debug: boolean = false): Promise<void> {
        this._debug = debug;
        this._isLost = false;
        this._isDestroyed = false;
        this._lostMessage = null;
        this._lastError = null;
        this._lostPromise = null;
        if (mockDevice) {
            this._device = mockDevice;
            this._isMock = true;
            this.attachDeviceLost(mockDevice);
            return;
        }

        const useNative = typeof process !== 'undefined' && process.env.HYPERCUBE_USE_NATIVE === 'true';
        if (typeof navigator === 'undefined' || !navigator.gpu || useNative) {
            if (typeof process !== 'undefined' && process.versions?.node) {
                try { await this.initNativeNode(); return; } catch (e: any) {
                    const msg = e instanceof Error ? e.message : String(e);
                    throw new Error(useNative ? `[HypercubeGPUContext] HYPERCUBE_USE_NATIVE was set but native initialization failed: ${msg}` : `[HypercubeGPUContext] WebGPU unavailable: ${msg}`);
                }
            }
            throw new Error('[HypercubeGPUContext] WebGPU is not supported in this browser.');
        }

        const adapter = await navigator.gpu.requestAdapter();
        if (!adapter) throw new Error('[HypercubeGPUContext] Failed to get GPUAdapter.');
        this._adapter = adapter;
        this._device = await adapter.requestDevice({ label: 'gpu_context_device', requiredLimits: this.buildOptimalLimits(adapter) });
        this._isMock = (adapter as any).isMock === true;
        this.attachDeviceLost(this._device);
    }

    private attachDeviceLost(device: any): void {
        if (!device) return;
        if (typeof device.addEventListener === 'function') {
            try {
                device.addEventListener('uncapturederror', (ev: any) => {
                    const msg = ev?.error?.message || String(ev?.error || 'uncaptured GPU error');
                    this._lastError = msg;
                });
            } catch { /* ignore if unsupported */ }
        }
        if (!device.lost || typeof device.lost.then !== 'function') {
            this._lostPromise = null;
            return;
        }
        this._lostPromise = device.lost.then((info: any) => {
            const reason = String(info?.reason || 'unknown');
            const message = String(info?.message || 'WebGPU device was lost');
            if (!this._isDestroyed) {
                this._isLost = true;
                this._lostMessage = `${reason}: ${message}`;
                this._device = null;
            }
            return { reason, message };
        });
    }

    public buildOptimalLimits(adapter: GPUAdapter): Record<string, number> {
        const a = (adapter as any)?.limits;
        if (!a) return {};
        const MAX_BUF = 2_147_483_648;
        const limits: Record<string, number> = {};
        for (const k of ['maxStorageBufferBindingSize', 'maxBufferSize'] as const) {
            if (typeof a[k] === 'number') limits[k] = Math.min(a[k], MAX_BUF);
        }
        for (const k of ['maxComputeWorkgroupStorageSize', 'maxComputeInvocationsPerWorkgroup', 'maxComputeWorkgroupSizeX', 'maxComputeWorkgroupSizeY', 'maxComputeWorkgroupSizeZ'] as const) {
            if (typeof a[k] === 'number') limits[k] = a[k];
        }
        return limits;
    }

    private async initNativeNode(): Promise<void> {
        const { createRequire } = await import(/* @vite-ignore */ ['node', 'module'].join(':'));
        let webgpu: any;
        try { webgpu = createRequire(import.meta.url)('webgpu'); } catch {
            throw new Error("Package 'webgpu' not found. Install it to use hardware acceleration in Node.");
        }
        const gpu = webgpu.create([]);
        if (!gpu) throw new Error('Failed to create native WebGPU interface.');
        this._nativeGpu = gpu;
        ensureGlobalEnums();
        if (webgpu.globals) {
            const g = globalThis as any;
            for (const [k, v] of Object.entries(webgpu.globals)) if (!g[k]) g[k] = v;
        }
        const adapter = await gpu.requestAdapter();
        if (!adapter) throw new Error('No hardware GPU adapter found.');
        this._adapter = adapter;
        this._device = await adapter.requestDevice({ label: 'native_node_device', requiredLimits: this.buildOptimalLimits(adapter) });
        this._isNative = true;
        this.attachDeviceLost(this._device);
    }

    public async createComputePipelineAsync(code: string, label = 'Compute Pipeline', entryPoint = 'main'): Promise<GPUComputePipeline> {
        return this.device.createComputePipelineAsync({ label, layout: 'auto', compute: { module: this.device.createShaderModule({ code }), entryPoint } });
    }

    public alignToUniform(size: number): number {
        const align = this.device.limits.minUniformBufferOffsetAlignment || 256;
        return Math.ceil(size / align) * align;
    }

    public destroy(): void {
        this._isDestroyed = true;
        this._device?.destroy();
        this._device = null; this._adapter = null; this._nativeGpu = null; this._isMock = false;
    }
}
