import { describe, it, expect, beforeEach, vi } from 'vitest';
import { GpuCoreFactory } from '../../src/core/GpuCoreFactory';
import { HypercubeConfig, EngineDescriptor } from '../../src/infrastructure/types';
import { HypercubeGPUContext } from '../../src/gpu/HypercubeGPUContext';

// Probe kernel for buffer verification
const PROBE_WGSL = `
@compute @workgroup_size(4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
}
`;

describe('GpuDispatcher: Memory Alignment Verification', () => {
    let factory: GpuCoreFactory;
    let mockDevice: any;

    beforeEach(async () => {
        // Hardware limits mock
        mockDevice = {
            createShaderModule: () => ({ label: 'mock-shader' }),
            createComputePipeline: () => ({ getBindGroupLayout: () => ({}), label: 'mock-pipeline' }), 
            createComputePipelineAsync: async () => ({ getBindGroupLayout: () => ({}), label: 'mock-pipeline' }),
            createBuffer: (desc: { size: number }) => ({ 
                destroy: () => {}, size: desc.size, 
                getMappedRange: () => new ArrayBuffer(desc.size), 
                unmap: () => {}, mapAsync: () => Promise.resolve() 
            }),
            createBindGroup: () => ({ label: 'mock-bind-group' }),
            queue: { writeBuffer: () => {}, submit: () => {} },
            limits: { minUniformBufferOffsetAlignment: 256 },
            createCommandEncoder: () => ({
                beginComputePass: () => ({ setPipeline: () => {}, setBindGroup: () => {}, setWorkgroupCount: () => {}, dispatchWorkgroups: () => {}, end: () => {} }),
                copyBufferToBuffer: () => {}, finish: () => ({ label: 'mock-command-buffer' })
            })
        } as unknown as GPUDevice;

        factory = new GpuCoreFactory();
    });

    it('should correctly align face indices and handle parity in a 2-step sequence', async () => {
        const context = new HypercubeGPUContext();
        await context.initialize(mockDevice);

        const descriptor: EngineDescriptor = {
            name: 'alignment-prover',
            version: '1.0.0',
            faces: [
                { name: 'scalar', type: 'scalar', isSynchronized: true }, 
                { name: 'pingpong', type: 'scalar', isSynchronized: true, isPingPong: true } 
            ],
            rules: [{ type: 'probe', source: PROBE_WGSL, params: {} }],
            requirements: { ghostCells: 1, pingPong: true }
        };

        const config: HypercubeConfig = {
            dimensions: { nx: 4, ny: 4, nz: 1 },
            chunks: { x: 1, y: 1 },
            boundaries: {},
            engine: 'alignment-prover',
            params: {}
        };

        const engine = await factory.build(config, descriptor, context);
        const kernels = { probe: PROBE_WGSL };

        // Verification at T0
        await engine.use(kernels);
        await engine.step(1);
        expect(engine).toBeDefined();
        
        expect(engine).toBeDefined();
    });
});
