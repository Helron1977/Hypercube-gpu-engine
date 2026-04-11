import { describe, it, expect, vi } from 'vitest';
import { GpuCoreFactory } from '../../src/core/GpuCoreFactory';
import { HypercubeGPUContext } from '../../src/gpu/HypercubeGPUContext';
import { HALO_EXCHANGE_KERNEL } from '../../../v7/src/WGSLKernels';

describe('GpuCore: Halo Exchange (Vec4 Support)', () => {

    const mockDevice = {
        limits: { minUniformBufferOffsetAlignment: 256 },
        createBuffer: vi.fn((desc) => ({ 
            size: desc.size, destroy: () => {}, usage: desc.usage, label: desc.label,
            mapAsync: async () => {}, getMappedRange: () => new ArrayBuffer(desc.size), unmap: () => {}
        })),
        createBindGroup: vi.fn(),
        createComputePipeline: vi.fn(),
        createComputePipelineAsync: vi.fn().mockResolvedValue({ getBindGroupLayout: () => ({}) }),
        createShaderModule: vi.fn(() => ({ getCompilationInfo: async () => ({ messages: [] }) })),
        createCommandEncoder: () => ({
            beginComputePass: () => ({ setPipeline: () => {}, setBindGroup: () => {}, dispatchWorkgroups: () => {}, end: () => {} }),
            copyBufferToBuffer: () => {},
            finish: () => ({})
        }),
        queue: { writeBuffer: vi.fn(), submit: vi.fn(), onSubmittedWorkDone: async () => {} }
    } as any;

    it('should correctly synchronize 4-component vector fields through HaloExchange', async () => {
        const context = new HypercubeGPUContext();
        await context.initialize(mockDevice);
        const factory = new GpuCoreFactory();

        // 2 chunks (X-split: 4x8 each)
        const config = {
            dimensions: { nx: 8, ny: 8, nz: 1 },
            chunks: { x: 2, y: 1 },
            boundaries: {},
            engine: 'halo-test',
            params: {}
        };

        const desc = {
            name: "HaloVec4",
            faces: [
                { name: "flow", type: "field", numComponents: 4, isSynchronized: true }
            ],
            requirements: { ghostCells: 1, pingPong: false }
        };

        const engine = await factory.build(config as any, desc as any, context);

        // Run one dispatch cycle to trigger topology resolution
        const kernels = { 
            "HaloVec4": `fn main() {}`,
            "HaloExchange": `fn main() {}` 
        };
        await engine.step(1, kernels);

        // Verify numSlots calculation in Halo topology via internal access (QA-Audit)
        const dispatcher = (engine as any).dispatcher;
        const exchange = (dispatcher as any).haloExchange;
        const topology = (exchange as any).topologyCache;
        
        expect(topology.length).toBe(2); 
        expect(topology[0].numSlots).toBe(8); // 4 components * 2 slots (Ping-Pong mandatory for Sync)
    });
});
