import { IGpuContext } from '../infrastructure/types';
export type { IGpuContext };

function ensureGlobalEnums() {
    if (typeof globalThis !== 'undefined') {
        const g = globalThis as any;
        if (!g.GPUBufferUsage) {
            g.GPUBufferUsage = {
                MAP_READ: 0x01, MAP_WRITE: 0x02, COPY_SRC: 0x04, COPY_DST: 0x08,
                INDEX: 0x10, VERTEX: 0x20, UNIFORM: 0x40, STORAGE: 0x80,
                INDIRECT: 0x100, QUERY_RESOLVE: 0x200
            };
        }
        if (!g.GPUMapMode) {
            g.GPUMapMode = { READ: 0x01, WRITE: 0x02 };
        }
        if (!g.GPUShaderStage) {
            g.GPUShaderStage = { VERTEX: 0x01, FRAGMENT: 0x02, COMPUTE: 0x04 };
        }
        if (!g.GPUTextureUsage) {
            g.GPUTextureUsage = {
                COPY_SRC: 0x01, COPY_DST: 0x02, TEXTURE_BINDING: 0x04,
                STORAGE_BINDING: 0x08, RENDER_ATTACHMENT: 0x10
            };
        }
    }
}

ensureGlobalEnums();

/**
 * WebGPU device and adapter lifecycle manager (Browser + Node Dawn + external GPUDevice).
 */
export class HypercubeGPUContext implements IGpuContext {
    private _device: GPUDevice | null = null;
    private _adapter: GPUAdapter | null = null;
    private _nativeGpu: any = null;
    private _isMock: boolean = false;
    private _isNative: boolean = false;
    private _debug: boolean = false;

    constructor() {}

    public static fromDevice(device: GPUDevice, adapter?: GPUAdapter): HypercubeGPUContext {
        const ctx = new HypercubeGPUContext();
        ctx._device = device;
        ctx._adapter = adapter || null;
        ctx._isMock = false;
        ctx._isNative = false;
        return ctx;
    }

    public get isMock(): boolean { return this._isMock; }
    public get isNative(): boolean { return this._isNative; }
    public get debug(): boolean { return this._debug; }

    public get device(): GPUDevice {
        if (!this._device) {
            throw new Error('[HypercubeGPUContext] Device not initialized. Call initialize() or use fromDevice().');
        }
        return this._device;
    }

    public get adapter(): GPUAdapter {
        if (!this._adapter) throw new Error('[HypercubeGPUContext] Adapter not initialized.');
        return this._adapter;
    }

    public get limits(): GPUSupportedLimits { return this.device.limits; }
    public get isInitialized(): boolean { return this._device !== null; }

    public async initialize(mockDevice?: any, debug: boolean = false): Promise<void> {
        this._debug = debug;
        if (mockDevice) {
            this._device = mockDevice;
            this._isMock = true;
            return;
        }

        const useNative = typeof process !== 'undefined' && process.env.HYPERCUBE_USE_NATIVE === 'true';

        if (typeof navigator === 'undefined' || !navigator.gpu || useNative) {
            if (typeof process !== 'undefined' && process.versions?.node) {
                try {
                    await this.initNativeNode();
                    return;
                } catch (e: any) {
                    const msg = e instanceof Error ? e.message : String(e);
                    if (useNative) {
                        throw new Error(`[HypercubeGPUContext] HYPERCUBE_USE_NATIVE was set but native initialization failed: ${msg}`);
                    }
                    throw new Error(`[HypercubeGPUContext] WebGPU unavailable: ${msg}`);
                }
            }
            throw new Error('[HypercubeGPUContext] WebGPU is not supported in this browser.');
        }

        const adapter = await navigator.gpu.requestAdapter();
        if (!adapter) throw new Error('[HypercubeGPUContext] Failed to get GPUAdapter.');
        this._adapter = adapter;

        const requiredLimits = this.buildOptimalLimits(adapter);
        this._device = await adapter.requestDevice({ label: 'gpu_context_device', requiredLimits });
        this._isMock = (adapter as any).isMock === true;
    }

    public buildOptimalLimits(adapter: GPUAdapter): Record<string, number> {
        const a = (adapter as any)?.limits;
        if (!a) return {};
        const MAX_SAFE_BUFFER = 2_147_483_648;
        const limits: Record<string, number> = {};
        if (typeof a.maxStorageBufferBindingSize === 'number') limits.maxStorageBufferBindingSize = Math.min(a.maxStorageBufferBindingSize, MAX_SAFE_BUFFER);
        if (typeof a.maxBufferSize === 'number') limits.maxBufferSize = Math.min(a.maxBufferSize, MAX_SAFE_BUFFER);
        if (typeof a.maxComputeWorkgroupStorageSize === 'number') limits.maxComputeWorkgroupStorageSize = a.maxComputeWorkgroupStorageSize;
        if (typeof a.maxComputeInvocationsPerWorkgroup === 'number') limits.maxComputeInvocationsPerWorkgroup = a.maxComputeInvocationsPerWorkgroup;
        if (typeof a.maxComputeWorkgroupSizeX === 'number') limits.maxComputeWorkgroupSizeX = a.maxComputeWorkgroupSizeX;
        if (typeof a.maxComputeWorkgroupSizeY === 'number') limits.maxComputeWorkgroupSizeY = a.maxComputeWorkgroupSizeY;
        if (typeof a.maxComputeWorkgroupSizeZ === 'number') limits.maxComputeWorkgroupSizeZ = a.maxComputeWorkgroupSizeZ;
        return limits;
    }

    private async initNativeNode() {
        const nodeModSpec = ['node', 'module'].join(':');
        const { createRequire } = await import(/* @vite-ignore */ nodeModSpec);
        const require = createRequire(import.meta.url);

        let webgpu: any;
        try {
            webgpu = require('webgpu');
        } catch {
            throw new Error("Package 'webgpu' not found. Install it to use hardware acceleration in Node.");
        }

        const gpu = webgpu.create([]);
        if (!gpu) throw new Error('Failed to create native WebGPU interface.');
        this._nativeGpu = gpu;
        ensureGlobalEnums();

        const g = globalThis as any;
        if (webgpu.globals) {
            for (const [key, val] of Object.entries(webgpu.globals)) {
                if (!g[key]) g[key] = val;
            }
        }

        const adapter = await gpu.requestAdapter();
        if (!adapter) throw new Error('No hardware GPU adapter found.');
        this._adapter = adapter;

        const requiredLimits = this.buildOptimalLimits(adapter);
        this._device = await adapter.requestDevice({ label: 'native_node_device', requiredLimits });
        this._isMock = false;
        this._isNative = true;
    }

    public async createComputePipelineAsync(wgslSource: string, label = 'Compute Pipeline', entryPoint = 'main'): Promise<GPUComputePipeline> {
        const module = this.device.createShaderModule({ code: wgslSource });
        return this.device.createComputePipelineAsync({ label, layout: 'auto', compute: { module, entryPoint } });
    }

    public alignToUniform(size: number): number {
        const alignment = this.device.limits.minUniformBufferOffsetAlignment || 256;
        return Math.ceil(size / alignment) * alignment;
    }

    public destroy() {
        this._device?.destroy();
        this._device = null;
        this._adapter = null;
        this._nativeGpu = null;
        this._isMock = false;
    }
}
