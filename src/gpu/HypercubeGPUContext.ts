import { IGpuContext } from './IGpuContext';

/**
 * Management of WebGPU device and adapter lifecycle.
 */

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

// Execute immediately upon module load
ensureGlobalEnums();

export class HypercubeGPUContext implements IGpuContext {
    private _device: GPUDevice | null = null;
    private _adapter: GPUAdapter | null = null;
    private _nativeGpu: any = null;
    private _isMock: boolean = false;
    private _isNative: boolean = false;
    private _debug: boolean = false;


    constructor() {}

    /**
     * Wraps an externally created WebGPU GPUDevice (browser, worker, or Node Dawn)
     * with zero environment-specific bootstrapping.
     */
    public static fromDevice(device: GPUDevice, adapter?: GPUAdapter): HypercubeGPUContext {
        const ctx = new HypercubeGPUContext();
        ctx._device = device;
        ctx._adapter = adapter || null;
        ctx._isMock = false;
        ctx._isNative = false;
        return ctx;
    }

    public get isMock(): boolean {
        return this._isMock;
    }

    public get isNative(): boolean {
        return this._isNative;
    }

    public get debug(): boolean {
        return this._debug;
    }


    public get device(): GPUDevice {
        if (!this._device) {
            this.initAutoMock();
            return this._device!;
        }
        return this._device;
    }

    public get adapter(): GPUAdapter {
        if (!this._adapter) throw new Error("[HypercubeGPUContext] Adapter not initialized.");
        return this._adapter;
    }

    public get limits(): GPUSupportedLimits {
        return this.device.limits;
    }

    public get isInitialized(): boolean {
        return this._device !== null;
    }

    private mockLimits: any = { minUniformBufferOffsetAlignment: 256 };

    /**
     * Initializes the GPU context (Browser or Mock).
     */
    public async initialize(mockDevice?: any, debug: boolean = false, limits?: any): Promise<void> {
        this._debug = debug;
        if (this._debug) console.log(`[HypercubeGPUContext] Initializing... navigator: ${typeof navigator !== 'undefined'}, gpu: ${typeof navigator !== 'undefined' ? !!navigator.gpu : 'n/a'}`);
        if (limits) this.mockLimits = { ...this.mockLimits, ...limits };
        if (mockDevice) {
            this._device = mockDevice;
            this._isMock = true;
            return;
        }
        
        const useNative = typeof process !== 'undefined' && process.env.HYPERCUBE_USE_NATIVE === 'true';
        
        if (typeof navigator === 'undefined' || !navigator.gpu || useNative) {
            // Check if we are in Node environments and try native bridge
            if (typeof process !== 'undefined' && process.versions && process.versions.node) {
                try {
                    await this.initNativeNode();
                    return;
                } catch (e: any) {
                    const errorMsg = e instanceof Error ? e.message : String(e);
                    if (this._debug) console.warn("[HypercubeGPUContext] Native Node init failed:", errorMsg);
                    
                    if (useNative) {
                        throw new Error(`[HypercubeGPUContext] HYPERCUBE_USE_NATIVE was set but native initialization failed: ${errorMsg}`);
                    }
                    // Fail silently and proceed to AutoMock
                }
            }

            this.initAutoMock();
            return;
        }

        const adapter = await navigator.gpu.requestAdapter();
        if (!adapter) throw new Error("[HypercubeGPUContext] Failed to get GPUAdapter.");
        this._adapter = adapter;

        const requiredLimits = this.buildOptimalLimits(adapter);
        this._device = await adapter.requestDevice({
            label: 'gpu_context_device',
            requiredLimits
        });
        
        this._isMock = (adapter as any).isMock === true;
    }

    /**
     * Safely requests the adapter's real hardware ceilings (clamped to 2 GB max buffer)
     * instead of hardcoding 128 MB (too small) or 1 GB (crashes on iGPUs).
     */
    public buildOptimalLimits(adapter: GPUAdapter): Record<string, number> {
        const a = (adapter as any)?.limits;
        if (!a) return {};
        const MAX_SAFE_BUFFER = 2_147_483_648; // 2 GB
        const limits: Record<string, number> = {};

        if (typeof a.maxStorageBufferBindingSize === 'number') {
            limits.maxStorageBufferBindingSize = Math.min(a.maxStorageBufferBindingSize, MAX_SAFE_BUFFER);
        }
        if (typeof a.maxBufferSize === 'number') {
            limits.maxBufferSize = Math.min(a.maxBufferSize, MAX_SAFE_BUFFER);
        }
        if (typeof a.maxComputeWorkgroupStorageSize === 'number') {
            limits.maxComputeWorkgroupStorageSize = a.maxComputeWorkgroupStorageSize;
        }
        if (typeof a.maxComputeInvocationsPerWorkgroup === 'number') {
            limits.maxComputeInvocationsPerWorkgroup = a.maxComputeInvocationsPerWorkgroup;
        }
        if (typeof a.maxComputeWorkgroupSizeX === 'number') {
            limits.maxComputeWorkgroupSizeX = a.maxComputeWorkgroupSizeX;
        }
        if (typeof a.maxComputeWorkgroupSizeY === 'number') {
            limits.maxComputeWorkgroupSizeY = a.maxComputeWorkgroupSizeY;
        }
        if (typeof a.maxComputeWorkgroupSizeZ === 'number') {
            limits.maxComputeWorkgroupSizeZ = a.maxComputeWorkgroupSizeZ;
        }
        return limits;
    }

    private async initNativeNode() {
        // Runtime-computed specifier with @vite-ignore keeps Vite browser bundles 100% free of node:module
        const nodeModSpec = ['node', 'module'].join(':');
        const { createRequire } = await import(/* @vite-ignore */ nodeModSpec);
        const require = createRequire(import.meta.url);

        let webgpu: any;
        try {
            webgpu = require('webgpu');
        } catch (e) {
            throw new Error("Package 'webgpu' not found. Please install it to use hardware acceleration in Node.");
        }

        const gpu = webgpu.create([]);
        if (!gpu) throw new Error("Failed to create native WebGPU interface.");
        this._nativeGpu = gpu;

        ensureGlobalEnums();
        
        // Populate global enums from the native package if missing
        const g = globalThis as any;
        if (webgpu.globals) {
            for (const [key, val] of Object.entries(webgpu.globals)) {
                if (!g[key]) g[key] = val;
            }
        }

        const adapter = await gpu.requestAdapter();
        if (!adapter) throw new Error("No hardware GPU adapter found.");
        this._adapter = adapter;

        const requiredLimits = this.buildOptimalLimits(adapter);
        this._device = await adapter.requestDevice({
            label: 'native_node_device',
            requiredLimits
        });

        
        this._isMock = false;
        this._isNative = true;
    }


    private initAutoMock() {
        ensureGlobalEnums();
        
        const bufferStore = new Map<any, Uint8Array>();

        const mockDevice = {
            createShaderModule: () => ({ label: 'mock-shader' }),
            createComputePipeline: () => ({ getBindGroupLayout: () => ({}), label: 'mock-pipeline' }),
            createComputePipelineAsync: async () => ({ getBindGroupLayout: () => ({}), label: 'mock-pipeline' }),
            createBuffer: (desc: any) => {
                const buf = { 
                    destroy: () => {}, size: desc.size, 
                    getMappedRange: () => bufferStore.get(buf)!.buffer,
                    unmap: () => {}, mapAsync: () => Promise.resolve()
                };
                bufferStore.set(buf, new Uint8Array(desc.size));
                return buf;
            },
            createBindGroup: () => ({ label: 'mock-bind-group' }),
            queue: { 
                writeBuffer: (buffer: any, offset: number, data: Uint8Array | Float32Array) => {
                    const storage = bufferStore.get(buffer);
                    if (storage) {
                        const input = data instanceof Uint8Array ? data : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
                        storage.set(input, offset);
                    }
                }, 
                submit: () => {},
                onSubmittedWorkDone: () => Promise.resolve()
            },
            limits: this.mockLimits,
            createCommandEncoder: () => ({
                beginComputePass: () => ({ 
                    setPipeline: () => {}, setBindGroup: () => {}, 
                    setWorkgroupCount: () => {}, dispatchWorkgroups: () => {}, 
                    end: () => {} 
                }),
                copyBufferToBuffer: (src: any, srcOff: number, dst: any, dstOff: number, size: number) => {
                    const s = bufferStore.get(src);
                    const d = bufferStore.get(dst);
                    if (s && d) {
                        d.set(s.subarray(srcOff, srcOff + size), dstOff);
                    }
                },
                finish: () => ({ label: 'mock-command-buffer' })
            }),
            pushErrorScope: () => {},
            popErrorScope: () => Promise.resolve(null)
        } as unknown as GPUDevice;
        this._device = mockDevice;
        this._isMock = true;
        this._isNative = false;
    }


    public async createComputePipelineAsync(wgslSource: string, label = 'Compute Pipeline', entryPoint = 'main'): Promise<GPUComputePipeline> {
        const shaderModule = this.device.createShaderModule({ code: wgslSource });
        
        return await this.device.createComputePipelineAsync({
            label, layout: 'auto',
            compute: { module: shaderModule, entryPoint }
        });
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

    /**
     * Helper to load a WGSL kernel from a URL.
     */
    public static async loadKernel(url: string): Promise<string> {
        const response = await fetch(url);
        if (!response.ok) {
            throw new Error(`Failed to load kernel from URL: ${response.statusText}`);
        }
        return response.text();
    }
}
