import { describe, it, expect, beforeEach, vi } from 'vitest';
import { GpuCoreFactory } from '../../../src/core/GpuCoreFactory';
import { HypercubeGPUContext } from '../../../src/gpu/HypercubeGPUContext';

describe('GpuCore: Temporal Rotation Alignment Verification', () => {
    let factory: GpuCoreFactory;
    let mockDevice: any;

    beforeEach(async () => {
        // Persistent context mock
        const bufferStore = new Map<any, ArrayBuffer>();

        mockDevice = {
            createShaderModule: () => ({ label: 'mock-shader' }),
            createComputePipeline: () => ({ getBindGroupLayout: () => ({}), label: 'mock-pipeline' }), 
            createComputePipelineAsync: async () => ({ getBindGroupLayout: () => ({}), label: 'mock-pipeline' }),
            createBuffer: (desc: { size: number }) => {
                const buf = { 
                    destroy: () => {}, size: desc.size, 
                    unmap: () => {}, mapAsync: () => Promise.resolve() 
                };
                bufferStore.set(buf, new ArrayBuffer(desc.size));
                (buf as any).getMappedRange = () => bufferStore.get(buf);
                return buf;
            },
            createBindGroup: () => ({ label: 'mock-bind-group' }),
            queue: { writeBuffer: () => {}, submit: () => {} },
            limits: { minUniformBufferOffsetAlignment: 256 },
            createCommandEncoder: () => ({
                beginComputePass: () => ({ setPipeline: () => {}, setBindGroup: () => {}, dispatchWorkgroups: () => {}, end: () => {} }),
                copyBufferToBuffer: () => {}, finish: () => ({ label: 'mock-command-buffer' })
            })
        } as unknown as GPUDevice;

        factory = new GpuCoreFactory();
    });

    it('should verify that logical Now follows the physical rotation over 4 cycles', async () => {
        const context = new HypercubeGPUContext();
        await context.initialize(mockDevice);

        const descriptor = {
            name: 'beacon-alignment',
            faces: [
                { name: 'beacon', type: 'scalar', isSynchronized: true, numSlots: 3 }
            ],
            rules: [{ type: 'step', source: '// void', faces: ['beacon'] }],
            requirements: { ghostCells: 0 }
        };

        const config = {
            dimensions: { nx: 4, ny: 4, nz: 1 },
            chunks: { x: 1, y: 1 },
            boundaries: {},
            engine: 'beacon-alignment',
            params: {}
        };

        const engine = await factory.build(config as any, descriptor as any, context);
        
        // Physical slot initialization
        const data0 = new Float32Array(16).fill(10.0);
        const data1 = new Float32Array(16).fill(20.0);
        const data2 = new Float32Array(16).fill(30.0);

        // Sector-level injection
        engine.io.writeFaceRaw('chunk_0_0_0', 'beacon', data0, false, 0);
        engine.io.writeFaceRaw('chunk_0_0_0', 'beacon', data1, false, 1);
        engine.io.writeFaceRaw('chunk_0_0_0', 'beacon', data2, false, 2);

        // Rotation logic verification
        let now = engine.io.readFaceRaw('chunk_0_0_0', 'beacon');
        expect(now[0]).toBe(10.0);

        engine.parityManager.increment();
        now = engine.io.readFaceRaw('chunk_0_0_0', 'beacon');
        expect(now[0]).toBe(20.0);

        engine.parityManager.increment();
        now = engine.io.readFaceRaw('chunk_0_0_0', 'beacon');
        expect(now[0]).toBe(30.0);

        engine.parityManager.increment();
        now = engine.io.readFaceRaw('chunk_0_0_0', 'beacon');
        expect(now[0]).toBe(10.0);
    });
});
