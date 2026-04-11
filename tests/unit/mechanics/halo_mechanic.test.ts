import { describe, it, expect, beforeEach, vi } from 'vitest';
import { GpuCoreFactory } from '../../../src/core/GpuCoreFactory';
import { HaloExchange } from '../../../src/mechanics/HaloExchange';

describe('Mechanics: HaloExchange (Parallel Validation)', () => {
    let factory: GpuCoreFactory;
    let mockDevice: any;
    let mockPass: any;

    beforeEach(() => {
        mockPass = {
            setPipeline: vi.fn(),
            setBindGroup: vi.fn(),
            dispatchWorkgroups: vi.fn(),
            end: vi.fn()
        };

        mockDevice = {
            createShaderModule: vi.fn(() => ({ label: 'mock-shader' })),
            createComputePipeline: vi.fn(() => ({ 
                getBindGroupLayout: vi.fn(() => ({})), 
                label: 'mock-pipeline' 
            })),
            createComputePipelineAsync: vi.fn(async () => ({ 
                getBindGroupLayout: vi.fn(() => ({})), 
                label: 'mock-pipeline' 
            })),
            createBuffer: vi.fn((desc: any) => ({ 
                destroy: vi.fn(), 
                size: desc.size,
                usage: desc.usage,
                label: desc.label || 'mock-buffer'
            })),
            createBindGroup: vi.fn(() => ({ label: 'mock-bind-group' })),
            queue: { 
                writeBuffer: vi.fn(), 
                submit: vi.fn() 
            },
            createCommandEncoder: vi.fn(() => ({
                beginComputePass: vi.fn(() => mockPass),
                finish: vi.fn(() => ({ label: 'mock-command-buffer' }))
            }))
        };

        factory = new GpuCoreFactory();
    });

    it('should correctly resolve topology for a 2-chunk grid', async () => {
        // 1. Setup multi-chunk engine (2x1)
        const engine = await factory.build(
            {
                dimensions: { nx: 8, ny: 4, nz: 1 },
                chunks: { x: 2, y: 1 }, // 2 chunks of 4x4
                boundaries: { all: { role: 'periodic' } },
                engine: "HaloTest",
                params: {}
            },
            {
                name: "HaloTest",
                version: "1.0",
                faces: [{ name: "u", type: "field", isSynchronized: true }],
                rules: [],
                requirements: { ghostCells: 1, pingPong: false }
            }
        );

        // DEBUG: Check joints
        const joints = engine.vGrid.chunks[0].joints;
        // console.log("JOINTS FOUND:", joints.filter(j => j.role === 'joint').length);

        const mechanic = new HaloExchange();
        const encoder = mockDevice.createCommandEncoder();

        // 2. Trigger Halo Mechanic
        await mechanic.execute(
            mockDevice,
            engine.vGrid,
            engine.buffer,
            engine.dispatcher.mapper.getUniformBuffer() || mockDevice.createBuffer({size: 256}),
            engine.dispatcher.mapper.getMetadata(),
            (engine as any).dispatcher.pipelineCache,
            engine.dispatcher.getWgslHeader.bind(engine.dispatcher),
            { 'HaloExchange': '// mock kernel' },
            encoder
        );

        // 3. Verification
        // If it still fails, it means topologyCache was 0.
        // For a 2x1 grid with periodic boundaries, neighbors should exist.
        expect(mockPass.dispatchWorkgroups).toHaveBeenCalled();
        
        const calls = vi.mocked(mockPass.dispatchWorkgroups).mock.calls;
        expect(calls.length).toBeGreaterThan(0);

        mechanic.destroy();
        engine.destroy();
    });
});
