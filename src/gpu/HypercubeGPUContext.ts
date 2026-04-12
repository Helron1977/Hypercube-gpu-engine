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
    }
}

// Execute immediately upon module load
ensureGlobalEnums();

export class HypercubeGPUContext implements IGpuContext {
    private _device: GPUDevice | null = null;
    private _adapter: GPUAdapter | null = null;
    private _isMock: boolean = false;
    private _isNative: boolean = false;
    private _debug: boolean = false;


    constructor() {}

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

    /**
     * Initializes the GPU context (Browser or Mock).
     */
    public async initialize(mockDevice?: any, debug: boolean = false): Promise<void> {
        this._debug = debug;

        this._debug = debug;

        if (mockDevice) {
            this._device = mockDevice;
            this._isMock = true;
            return;
        }
        
        if (typeof navigator === 'undefined' || !navigator.gpu) {
            // Check if we are in Node environments and try native bridge
            if (typeof process !== 'undefined' && process.versions && process.versions.node) {
                try {
                    await this.initNativeNode();
                    return;
                } catch (e: any) {
                    process.stderr.write(`[HypercubeGPUContext] Native bridge failed: ${e.message}\n`);
                    // Fail silently and proceed to AutoMock
                }
            }
            this.initAutoMock();
            return;
        }

        const adapter = await navigator.gpu.requestAdapter();
        if (!adapter) throw new Error("[HypercubeGPUContext] Failed to get GPUAdapter.");
        this._adapter = adapter;

        this._device = await adapter.requestDevice({
            label: 'gpu_context_device',
            requiredLimits: { 
                maxStorageBufferBindingSize: 1_073_741_824, 
                maxBufferSize: 1_073_741_824 
            }
        });
        
        this._isMock = (adapter as any).isMock === true;
    }

    private static _nativeGpu: any = null;

    private async initNativeNode() {
        // Use dynamic import to prevent Vite from crashing in browser environments
        const { createRequire } = await import('node:module');
        const require = createRequire(import.meta.url);

        let webgpu: any;
        try {
            webgpu = require('webgpu');
        } catch (e) {
            throw new Error("Package 'webgpu' not found. Please install it to use hardware acceleration in Node.");
        }

        // SINGLETON: Only call webgpu.create once per process
        if (!HypercubeGPUContext._nativeGpu) {
            HypercubeGPUContext._nativeGpu = webgpu.create(this._debug ? ['verbose=1'] : []);
            if (!HypercubeGPUContext._nativeGpu) throw new Error("Failed to create native WebGPU interface.");
        }

        ensureGlobalEnums();
        
        // Populate global enums from the native package if missing
        const g = globalThis as any;
        if (webgpu.globals) {
            for (const [key, val] of Object.entries(webgpu.globals)) {
                if (!g[key]) g[key] = val;
            }
        }

        const adapter = await HypercubeGPUContext._nativeGpu.requestAdapter();
        if (!adapter) throw new Error("No hardware GPU adapter found.");
        this._adapter = adapter;

        // Use more conservative limits for the native bridge to prevent crashes
        const maxBuffer = Math.min(adapter.limits.maxBufferSize, 268435456);
        const maxStorage = Math.min(adapter.limits.maxStorageBufferBindingSize, 268435456);

        this._device = await adapter.requestDevice({
            label: 'native_node_device',
            requiredLimits: { 
                maxStorageBufferBindingSize: maxStorage, 
                maxBufferSize: maxBuffer 
            }
        });

        // NATIVE HARDENING: Listen for validation errors and device loss
        if (this._device) {
            (this._device as any).addEventListener('uncapturederror', (event: any) => {
                process.stderr.write(`[GPU-NATIVE-VALIDATION-ERROR] ${event.error.message}\n`);
            });

            this._device.lost.then((info) => {
                process.stderr.write(`[GPU-NATIVE-DEVICE-LOST] Reason: ${info.reason}, Message: ${info.message}\n`);
                this._device = null;
            });
        }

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
            limits: { minUniformBufferOffsetAlignment: 256 },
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
