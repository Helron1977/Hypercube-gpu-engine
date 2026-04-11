import { describe, it, expect, vi, beforeEach } from 'vitest';
import { GpuEngine } from '../../../src/core/GpuEngine';
import { GpuCoreFactory } from '../../../src/core/GpuCoreFactory';
import { HypercubeGPUContext } from '../../../src/gpu/HypercubeGPUContext';

describe('GpuEngine: SimulationModel Integration', () => {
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

    const descriptor = {
        name: 'test-engine',
        version: '1.0.0',
        requirements: { ghostCells: 1, pingPong: true },
        faces: [{ name: 'f', type: 'scalar', isSynchronized: true }],
        rules: [{ type: 'Step', faces: ['f'], params: ['omega', 'viscosity'] }] // Explicit param mapping
    };

    const config = {
        dimensions: { nx: 16, ny: 16, nz: 1 },
        chunks: { x: 1, y: 1, z: 1 },
        boundaries: { all: { role: 'wall' } },
        engine: 'test-engine',
        params: { omega: 1.0, viscosity: 0.1 }
    };

    it('should initialize SimulationModel with parameters from config', async () => {
        const context = new HypercubeGPUContext();
        await context.initialize(mockDevice as any);

        const factory = new GpuCoreFactory();
        const engine = await factory.build(config as any, descriptor as any, context);
        
        expect(engine.model).toBeDefined();
        
        const omega = engine.model.getParam('omega');
        expect(omega).toBeDefined();
        expect(omega?.value).toBe(1.0);
        
        const viscosity = engine.model.getParam('viscosity');
        expect(viscosity).toBeDefined();
        expect(viscosity?.value).toBe(0.1);
    });

    it('should synchronize model changes via engine.params', async () => {
        const context = new HypercubeGPUContext();
        await context.initialize(mockDevice as any);

        const factory = new GpuCoreFactory();
        const engine = await factory.build(config as any, descriptor as any, context);
        
        // Update via params proxy
        engine.params.set('omega' as any, 1.5);
        
        expect(engine.model.getParam('omega')?.value).toBe(1.5);
        expect(engine.params.omega).toBe(1.5);
    });
});
