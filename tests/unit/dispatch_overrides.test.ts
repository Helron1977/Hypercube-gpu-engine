import { describe, it, expect, vi } from 'vitest';
import { GpuDispatcher } from '../../src/core/GpuDispatcher';
import { HypercubeGPUContext } from '../../src/gpu/HypercubeGPUContext';
import { VirtualGrid } from '../../src/topology/VirtualGrid';
import { ParityManager } from '../../src/infrastructure/ParityManager';
import { UniformStaging } from '../../src/binding/UniformStaging';
import { TopologicalMapper } from '../../src/binding/TopologicalMapper';

describe('GpuDispatcher: Transient Parameter Overrides', () => {
    beforeEach(() => {
        vi.clearAllMocks();
    });
    const mockDevice = {
        createBuffer: () => ({ destroy: () => {}, size: 2048 }),
        createBindGroup: () => ({}),
        createComputePipeline: () => ({ getBindGroupLayout: () => ({}) }),
        createComputePipelineAsync: async () => ({ getBindGroupLayout: () => ({}) }),
        createShaderModule: () => ({}),
        queue: { writeBuffer: vi.fn(), submit: vi.fn() },
        limits: { minUniformBufferOffsetAlignment: 256 },
        createCommandEncoder: () => ({
            beginComputePass: () => ({ 
                setPipeline: vi.fn(), setBindGroup: vi.fn(), 
                dispatchWorkgroups: vi.fn(), end: vi.fn() 
            }),
            finish: () => ({})
        })
    };

    const config = { 
        dimensions: { nx: 32, ny: 32, nz: 1 }, 
        chunks: { x: 1, y: 1, z: 1 },
        boundaries: { all: { role: 'wall' } },
        engine: 'v5-test',
        params: { p0: 1.0, p1: 2.0 }
    };

    const descriptor = {
        name: 'v5-test',
        version: '5.0.4',
        requirements: { ghostCells: 1, pingPong: true },
        faces: [{ name: 'scalar', type: 'scalar', isSynchronized: true }],
        rules: [{ type: 'Update', faces: ['scalar'] }]
    };

    const vGrid = new VirtualGrid(config as any, descriptor as any);
    const mockMB = { gpuBuffer: {}, strideFace: 1024, totalSlotsPerChunk: 10, layout: { totalStandardSlotsPerChunk: 10 } } as any;
    const parity = new ParityManager(vGrid.dataContract);

    it('should override p0 when passed to dispatch()', async () => {
        const context = new HypercubeGPUContext();
        await context.initialize(mockDevice as any);

        const staging = new UniformStaging(vGrid, mockMB, parity, context);
        const mapper = new TopologicalMapper(context.device, mockMB, staging);
        const dispatcher = new GpuDispatcher(vGrid, mockMB, mapper, parity, context);
        
        await dispatcher.dispatch(0, { 'Update': 'void main() {}' }, { p0: 5.5 });

        expect(mockDevice.queue.writeBuffer).toHaveBeenCalled();
        const callArgs = mockDevice.queue.writeBuffer.mock.calls[0];
        const f32 = new Float32Array(callArgs[2]);

        expect(f32[8]).toBe(5.5);
        
        expect(config.params.p0).toBe(1.0);
    });

    it('should fall back to config params when no override provided', async () => {
        const context = new HypercubeGPUContext();
        await context.initialize(mockDevice as any);

        const staging = new UniformStaging(vGrid, mockMB, parity, context);
        const mapper = new TopologicalMapper(context.device, mockMB, staging);
        const dispatcher = new GpuDispatcher(vGrid, mockMB, mapper, parity, context);
        
        await dispatcher.dispatch(0, { 'Update': 'void main() {}' });

        expect(mockDevice.queue.writeBuffer).toHaveBeenCalled();
        const callArgs = mockDevice.queue.writeBuffer.mock.calls[0];
        const f32 = new Float32Array(callArgs[2]);

        expect(f32[8]).toBe(1.0);
    });
});
