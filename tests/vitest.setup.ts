import { vi } from 'vitest';

/**
 * Global WebGPU Mocks for Headless Testing (v7-core)
 * Provides a robust, spec-compliant mock of the WebGPU API.
 */
(globalThis as any).GPUBufferUsage = {
    MAP_READ: 0x01, MAP_WRITE: 0x02, COPY_SRC: 0x04, COPY_DST: 0x08,
    INDEX: 0x10, VERTEX: 0x20, UNIFORM: 0x40, STORAGE: 0x80,
    INDIRECT: 0x100, QUERY_RESOLVE: 0x200
};
(globalThis as any).GPUMapMode = { READ: 0x01, WRITE: 0x02 };
(globalThis as any).GPUShaderStage = { VERTEX: 0x01, FRAGMENT: 0x02, COMPUTE: 0x04 };
(globalThis as any).GPUTextureUsage = {
    COPY_SRC: 0x01, COPY_DST: 0x02, TEXTURE_BINDING: 0x04,
    STORAGE_BINDING: 0x08, RENDER_ATTACHMENT: 0x10
};

// Reinforce visibility for Node context
Object.assign(globalThis, {
    GPUBufferUsage: (globalThis as any).GPUBufferUsage,
    GPUMapMode: (globalThis as any).GPUMapMode,
    GPUShaderStage: (globalThis as any).GPUShaderStage,
    GPUTextureUsage: (globalThis as any).GPUTextureUsage
});

const bufferStore = new Map<any, Uint8Array>();

const mockDevice = {
    createShaderModule: (desc: any) => ({ label: desc.label || 'mock-shader' }),
    createComputePipeline: (desc: any) => ({ 
        getBindGroupLayout: () => ({}), 
        label: desc.label || 'mock-pipeline' 
    }), 
    createComputePipelineAsync: async (desc: any) => ({ 
        getBindGroupLayout: () => ({}), 
        label: desc.label || 'mock-pipeline' 
    }),
    createBuffer: (desc: { size: number, usage: number, label?: string }) => {
        const buf = { 
            destroy: () => {}, 
            size: desc.size, 
            usage: desc.usage,
            label: desc.label,
            getMappedRange: () => bufferStore.get(buf)!.buffer, 
            unmap: () => {}, 
            mapAsync: () => Promise.resolve() 
        };
        bufferStore.set(buf, new Uint8Array(desc.size));
        return buf;
    },
    createBindGroup: (desc: any) => ({ label: desc.label || 'mock-bind-group' }),
    createTexture: (desc: any) => ({
        createView: () => ({}),
        destroy: () => {},
        label: desc.label || 'mock-texture'
    }),
    queue: { 
        writeBuffer: (buffer: any, offset: number, data: any, dataOffset?: number, size?: number) => {
            const storage = bufferStore.get(buffer);
            if (storage) {
                let bytes: Uint8Array;
                if (data instanceof ArrayBuffer) {
                    const start = dataOffset || 0;
                    const len = size !== undefined ? size : (data.byteLength - start);
                    bytes = new Uint8Array(data, start, len);
                } else {
                    const bpe = data.BYTES_PER_ELEMENT || 1;
                    const start = (dataOffset || 0) * bpe;
                    const len = size !== undefined ? size * bpe : (data.byteLength - start);
                    bytes = new Uint8Array(data.buffer, data.byteOffset + start, len);
                }
                storage.set(bytes, offset);
            }
        },
        submit: vi.fn(),
        onSubmittedWorkDone: async () => Promise.resolve() 
    },
    limits: { 
        minUniformBufferOffsetAlignment: 256,
        maxStorageBufferBindingSize: 1073741824,
        maxBufferSize: 1073741824,
        maxComputeInvocationsPerWorkgroup: 256,
        maxComputeWorkgroupSizeX: 256,
        maxComputeWorkgroupSizeY: 256,
        maxComputeWorkgroupSizeZ: 64
    },
    createCommandEncoder: () => ({
        beginComputePass: () => ({ 
            setPipeline: () => {}, 
            setBindGroup: () => {}, 
            setWorkgroupCount: () => {}, 
            dispatchWorkgroups: () => {}, 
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
    pushErrorScope: vi.fn(),
    popErrorScope: vi.fn().mockResolvedValue(null),
    destroy: () => {}
} as unknown as GPUDevice;


vi.stubGlobal('navigator', {
    gpu: {
        requestAdapter: async () => ({
            name: 'Mock WebGPU Adapter',
            isMock: true,
            requestDevice: async () => mockDevice
        })
    }
});
