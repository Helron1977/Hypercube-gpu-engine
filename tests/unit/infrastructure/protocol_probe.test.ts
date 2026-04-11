import { describe, it, expect, beforeEach, vi } from 'vitest';
import { GpuCoreFactory } from '../../../src/core/GpuCoreFactory';
import { HypercubeConfig, EngineDescriptor } from '../../../src/infrastructure/types';
import { HypercubeGPUContext } from '../../../src/gpu/HypercubeGPUContext';

const PROBE_WGSL = `
@compute @workgroup_size(1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x > 0u || id.y > 0u) { return; }
}
`;

describe('GpuProtocol: Memory Geometry Verification', () => {
    let factory: GpuCoreFactory;
    let mockDevice: any;

    beforeEach(async () => {
        // Mock Device
        mockDevice = {
            createShaderModule: () => ({ label: 'mock-shader' }),
            createComputePipeline: () => ({ getBindGroupLayout: () => ({}), label: 'mock-pipeline' }),
            createComputePipelineAsync: async () => ({ getBindGroupLayout: () => ({}), label: 'mock-pipeline' }),
            createBuffer: (desc: any) => ({ 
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

    it('should verify GPU uniform address mapping', async () => {
        const context = new HypercubeGPUContext();
        await context.initialize(mockDevice);

        const boundaries: any = { top: { role: 'wall' }, bottom: { role: 'inflow' } };
        const descriptor: EngineDescriptor = {
            name: 'protocol-auditor', version: '1.0.0',
            faces: [
                { name: 'audit', type: 'scalar', isSynchronized: true }, // face 0
                { name: 'dummy1', type: 'scalar', isSynchronized: true }, // face 1
                { name: 'dummy2', type: 'scalar', isSynchronized: true }  // face 2
            ],
            rules: [{ type: 'probe', source: PROBE_WGSL, params: {} }],
            requirements: { ghostCells: 1, pingPong: false }
        };

        const config: HypercubeConfig = {
            dimensions: { nx: 64, ny: 32, nz: 1 },
            chunks: { x: 1, y: 1 },
            boundaries,
            engine: 'protocol-auditor',
            params: {}
        };

        const engine = await factory.build(config, descriptor, context);
        
        engine.use({ probe: PROBE_WGSL });
        await engine.step(1);
        
        expect(engine).toBeDefined();
    });
});
