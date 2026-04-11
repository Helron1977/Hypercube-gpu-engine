import { describe, it, expect, vi } from 'vitest';
import { GpuDispatcher } from '../../../src/core/GpuDispatcher';
import { MasterBuffer } from '../../../src/memory/MasterBuffer';
import { VirtualGrid } from '../../../src/topology/VirtualGrid';
import { ParityManager } from '../../../src/infrastructure/ParityManager';
import { HypercubeGPUContext } from '../../../src/gpu/HypercubeGPUContext';
import { UniformStaging } from '../../../src/binding/UniformStaging';
import { TopologicalMapper } from '../../../src/binding/TopologicalMapper';

describe('GpuDispatcher: Atomics Integration', () => {
    const mockDevice = {
        createBuffer: vi.fn((desc: any) => ({ 
            destroy: () => {}, 
            size: desc.size, 
            label: desc.label,
            usage: desc.usage
        })),
        createBindGroup: vi.fn(() => ({})),
        createComputePipeline: () => ({ getBindGroupLayout: () => ({}) }),
        createComputePipelineAsync: async () => ({ getBindGroupLayout: () => ({}) }),
        createShaderModule: vi.fn(),
        queue: { writeBuffer: vi.fn(), submit: vi.fn() },
        limits: { minUniformBufferOffsetAlignment: 256 },
        createCommandEncoder: () => ({
            beginComputePass: () => ({ 
                setPipeline: vi.fn(), setBindGroup: vi.fn(), 
                dispatchWorkgroups: vi.fn(), end: vi.fn() 
            }),
            finish: () => ({}),
            copyBufferToBuffer: vi.fn()
        })
    } as unknown as GPUDevice;

    it('should identify atomic faces and generate CAS loop for atomic_f32', async () => {
        const context = new HypercubeGPUContext();
        await context.initialize(mockDevice as any);

        const descriptor = {
            name: 'atomic-test',
            faces: [
                { name: 'weights', type: 'atomic_f32', isSynchronized: false },
                { name: 'counter', type: 'atomic_u32', isSynchronized: false }
            ],
            rules: [{ type: 'Update', faces: ['weights', 'counter'] }],
            requirements: { ghostCells: 1, pingPong: false }
        };

        const config = { 
            dimensions: { nx: 32, ny: 32, nz: 1 }, 
            chunks: { x: 1, y: 1, z: 1 },
            boundaries: { all: { role: 'wall' } },
            engine: 'atomic-test',
            params: {}
        };

        const vGrid = new VirtualGrid(config as any, descriptor as any);
        const parity = new ParityManager(vGrid.dataContract);
        const mockMB = new MasterBuffer(vGrid, parity, context);
        const staging = new UniformStaging(vGrid, mockMB, parity, context);
        const mapper = new TopologicalMapper(mockDevice as any, mockMB, staging);
        const dispatcher = new GpuDispatcher(vGrid, mockMB, mapper, parity, context);

        const { code: header } = dispatcher.getWgslHeader('Update');

        // Verify resource binding in header
        expect(header).toContain('@group(0) @binding(1) var<storage, read_write> sync_pipe: array<atomic<i32>>');

        // Verify CAS loop implementation
        expect(header).toContain('fn _hypercube_atomicAddF32');
        expect(header).toContain('atomicCompareExchangeWeak');

        // Verify atomic accessors
        expect(header).toContain('fn atomicAdd_weights');
        expect(header).toContain('fn atomicAdd_counter');
        
        // Verify data routing
        expect(header).toContain('sync_pipe[');
    });

    it('should allocate a separate atomic buffer in MasterBuffer', async () => {
        const context = new HypercubeGPUContext();
        await context.initialize(mockDevice as any);

        const descriptor = {
            faces: [{ name: 'a', type: 'atomic_f32', isSynchronized: false }],
            requirements: { ghostCells: 0, pingPong: false }
        };
        const config = { dimensions: { nx: 8, ny: 8, nz: 1 }, chunks: { x: 1, y: 1 }, engine: 't', params: {} };
        const vGrid = new VirtualGrid(config as any, descriptor as any);
        const parity = new ParityManager(vGrid.dataContract);

        const mb = new MasterBuffer(vGrid, parity, context);
        
        // Should have allocated standard gpuBuffer AND atomicBuffer
        expect((mb as any).gpuAtomicBuffer).toBeDefined();
        expect(mockDevice.createBuffer).toHaveBeenCalledWith(expect.objectContaining({
            label: expect.stringContaining('atomic')
        }));
    });
});
