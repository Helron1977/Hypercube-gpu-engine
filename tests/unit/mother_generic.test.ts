import { describe, it, expect, vi } from 'vitest';
import { GpuDispatcher } from '../../src/core/GpuDispatcher';
import { HypercubeGPUContext } from '../../src/gpu/HypercubeGPUContext';
import { VirtualGrid } from '../../src/topology/VirtualGrid';
import { ParityManager } from '../../src/infrastructure/ParityManager';
import { UniformStaging } from '../../src/binding/UniformStaging';
import { TopologicalMapper } from '../../src/binding/TopologicalMapper';

describe('Core: Generic Engine Integration', () => {
    // Hardware context mock
    const mockBuffer = { getMappedRange: () => new ArrayBuffer(2048), unmap: () => {} };
    const mockPass = { setPipeline: vi.fn(), setBindGroup: vi.fn(), dispatchWorkgroups: vi.fn(), end: vi.fn() };
    const mockEncoder = { beginComputePass: () => mockPass, finish: () => ({}) };
    const mockDevice = {
        createBuffer: () => ({ ...mockBuffer, destroy: () => {}, size: 2048 }),
        createBindGroup: () => ({}),
        createComputePipeline: () => ({ getBindGroupLayout: () => ({}) }),
        createComputePipelineAsync: async () => ({ getBindGroupLayout: () => ({}) }),
        createShaderModule: () => ({}),
        createCommandEncoder: () => mockEncoder,
        queue: { writeBuffer: vi.fn(), submit: vi.fn() },
        limits: { minUniformBufferOffsetAlignment: 256 }
    };

    const config = { dimensions: { nx: 32, ny: 32, nz: 1 }, chunks: { x: 1, y: 1, z: 1 }, chunkLayout: { x: 32, y: 32, z: 1 } };
    const descriptor = {
        name: 'generic',
        requirements: { ghostCells: 1 },
        faces: [{ name: 'a', isSynchronized: true }, { name: 'b', isSynchronized: true }],
        rules: [
            { type: 'TensorCore', faces: { f0: 'a', f1: 'a', f2: 'b' }, params: { p0: 2.0, p1: 1.0 } },
            { type: 'DiffusionCore', faces: { f0: 'a', f1: 'b' }, params: { p0: 0.1 } }
        ]
    };
    const vGrid = new VirtualGrid(config as any, descriptor as any);
    const mockMB = { gpuBuffer: {}, strideFace: 1024, totalSlotsPerChunk: 2, layout: { totalStandardSlotsPerChunk: 2 } } as any;
    const mockParity = { getFaceIndices: (n: string) => ({ read: 0, write: 1 }), currentTick: 0 } as any;

    it('should correctly map TensorCore parameters', async () => {
        const context = new HypercubeGPUContext();
        await context.initialize(mockDevice as any);

        const staging = new UniformStaging(vGrid as any, mockMB, mockParity, context);
        const mapper = new TopologicalMapper(context.device, mockMB, staging);
        const dispatcher = new GpuDispatcher(vGrid as any, mockMB, mapper, mockParity, context);
        
        // Mock getPipeline and refreshMetadata if needed
        (dispatcher as any).getPipeline = async () => ({ 
            pipeline: { getBindGroupLayout: () => ({}), label: 'MockPipe' },
            usesAtomics: false, 
            usesGlobals: false 
        });

        await dispatcher.dispatch(0, { 'TensorCore': 'some-wgsl' });

        // writeBuffer execution verification
        expect(mockDevice.queue.writeBuffer).toHaveBeenCalled();
        const callArgs = (mockDevice.queue.writeBuffer as any).mock.calls[0];
        const rawData = callArgs[2];
        const bufferToUse = rawData.buffer || rawData;
        const writtenData = new Float32Array(bufferToUse);
        
        // p0 verification
        expect(writtenData[8]).toBeCloseTo(2.0);
    });
});
