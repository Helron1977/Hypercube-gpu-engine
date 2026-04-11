import { describe, it, expect, vi, beforeEach } from 'vitest';
import { GpuEngine } from '../../../src/core/GpuEngine';
import { GpuCoreFactory } from '../../../src/core/GpuCoreFactory';
import { HypercubeGPUContext } from '../../../src/gpu/HypercubeGPUContext';

describe('GpuEngine: Parameter API Verification', () => {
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
        rules: [{ type: 'Step', faces: ['f'] }]
    };

    const config = {
        dimensions: { nx: 16, ny: 16, nz: 1 },
        chunks: { x: 1, y: 1, z: 1 },
        boundaries: { all: { role: 'wall' } },
        engine: 'test-engine',
        params: { omega: 1.0, viscosity: 0.1 }
    };

    it('should allow setting parameters via Proxy: engine.params.x = y', async () => {
        const context = new HypercubeGPUContext();
        await context.initialize(mockDevice as any);

        const factory = new GpuCoreFactory();
        const engine = await factory.build(config as any, descriptor as any, false, context);

        
        // Proxy verification
        engine.params.omega = 1.85;
        
        await engine.use({ 'Step': 'void main() {}' });
        await engine.step(1);
        
        // Check if correct value was written to buffer
        expect(mockDevice.queue.writeBuffer).toHaveBeenCalled();
        const calls = mockDevice.queue.writeBuffer.mock.calls;
        const uniformCall = calls.find(c => c[1] === 0); 
        const f32 = new Float32Array(uniformCall[2]);
        
        // UniformLayoutValues.PARAMS_START offset verification
        expect(f32[8]).toBeCloseTo(1.85, 5);
    });

    it('should allow setting parameters via Fluent API: engine.params.set(x, y)', async () => {
        const context = new HypercubeGPUContext();
        await context.initialize(mockDevice as any);

        const factory = new GpuCoreFactory();
        const engine = await factory.build(config as any, descriptor as any, false, context);

        
        // Fluent verification
        engine.params
            .set('omega' as any, 1.2)
            .set('viscosity' as any, 0.5);
            
        await engine.use({ 'Step': 'void main() {}' });
        await engine.step(1);
        
        const calls = mockDevice.queue.writeBuffer.mock.calls;
        const uniformCall = calls.find(c => c[1] === 0);
        const f32 = new Float32Array(uniformCall[2]);
        
        expect(f32[8]).toBeCloseTo(1.2, 5);   // p0 (omega)
        expect(f32[9]).toBeCloseTo(0.5, 5);   // p1 (viscosity)
    });

    it('should return the params object from set() for chaining', async () => {
        const context = new HypercubeGPUContext();
        await context.initialize(mockDevice as any);

        const factory = new GpuCoreFactory();
        const engine = await factory.build(config as any, descriptor as any, false, context);

        
        const p = engine.params.set('omega' as any, 1.1);
        expect(p).toBe(engine.params);
    });
});
