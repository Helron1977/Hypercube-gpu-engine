import { describe, it, expect, vi } from 'vitest';
import { GpuCoreFactory } from '../../../src/core/GpuCoreFactory';
import { HypercubeGPUContext } from '../../../src/gpu/HypercubeGPUContext';
import { SimulationModel } from '../../../src/core/SimulationModel';

describe('GpuCore: Complex Memory Collisions (Aliasing)', () => {

    const mockDevice = {
        limits: { minUniformBufferOffsetAlignment: 256 },
        createBuffer: vi.fn((desc) => ({ size: desc.size, destroy: () => {}, usage: desc.usage, label: desc.label })),
        createBindGroup: vi.fn(),
        createComputePipeline: vi.fn(),
        createComputePipelineAsync: vi.fn().mockResolvedValue({ getBindGroupLayout: () => ({}) }),
        createShaderModule: vi.fn(),
        queue: { writeBuffer: vi.fn(), submit: vi.fn(), onSubmittedWorkDone: async () => {} }
    } as any;

    it('should correctly alias faces across different simulations using basePhysicalOffset', async () => {
        const context = new HypercubeGPUContext();
        await context.initialize(mockDevice);
        const factory = new GpuCoreFactory();

        const commonConfig = {
            dimensions: { nx: 4, ny: 4, nz: 1 },
            chunks: { x: 1, y: 1 },
            boundaries: {},
            engine: 'test',
            params: {}
        };

        // Sim A: 2 faces (u, v)
        const descA = {
            name: "SimA",
            faces: [
                { name: "u", type: "scalar" },
                { name: "v", type: "scalar" }
            ],
            requirements: { ghostCells: 0, pingPong: false }
        };

        const engineA = await factory.build(commonConfig as any, descA as any, false, context);


        // Sim B: 1 face (alias) starting at Index 1 (overlapping v of SimA)
        const descB = {
            name: "SimB",
            faces: [
                { name: "alias", type: "scalar" }
            ],
            requirements: { ghostCells: 0, pingPong: false }
        };

        const engineB = await factory.build(
            commonConfig as any,
            descB as any,
            false,
            context,
            {
                gpuBuffer: engineA.buffer.gpuBuffer,
                rawBuffer: engineA.buffer.rawBuffer,
            },

            1 // basePhysicalOffset
        );

        // Verify Layout Resolution
        // SimA: u at slot 0, v at slot 1
        // SimB: alias at slot 1 (basePhysicalOffset=1 + faceOffset=0)
        expect(engineA.buffer.layout.getFaceOffset(0, 0)).toBe(0);
        expect(engineA.buffer.layout.getFaceOffset(0, 1)).toBe(engineA.buffer.layout.strideFace);
        expect(engineB.buffer.layout.getFaceOffset(0, 0)).toBe(engineA.buffer.layout.strideFace);

        // Test Data Interaction (Host-side aliasing verify)
        const testData = new Float32Array(16).fill(3.14);
        engineA.io.writeFaceRaw('chunk_0_0_0', 'v', testData);
        
        const aliasedData = engineB.io.readFaceRaw('chunk_0_0_0', 'alias');
        expect(aliasedData[0]).toBeCloseTo(3.14, 5);
        expect(aliasedData).toEqual(engineA.io.readFaceRaw('chunk_0_0_0', 'v'));
    });
});
