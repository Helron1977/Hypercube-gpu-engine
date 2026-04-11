import { describe, it, expect, beforeEach, vi } from 'vitest';
import { ChunkId } from '../../../src/topology/ChunkId';
import { GpuCoreFactory } from '../../../src/core/GpuCoreFactory';
import { HypercubeConfig, EngineDescriptor } from '../../../src/infrastructure/types';
import { HypercubeGPUContext } from '../../../src/gpu/HypercubeGPUContext';

describe('GpuCore: Feature Upgrade Verification', () => {
    let factory: GpuCoreFactory;
    let mockDevice: any;

    beforeEach(async () => {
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

    const getTestSetup = () => {
        const descriptor: EngineDescriptor = {
            name: 'v02-test',
            version: '1.0.0',
            faces: [
                { name: 'rho', type: 'scalar', isSynchronized: true, isPingPong: true, numSlots: 3 }
            ],
            rules: [{ type: 'step', source: '// void', params: { modulo: 3 }, faces: ['rho'] }],
            requirements: { ghostCells: 1, pingPong: true }
        };

        const config: HypercubeConfig = {
            dimensions: { nx: 4, ny: 4, nz: 1 },
            chunks: { x: 1, y: 1 },
            boundaries: {},
            engine: 'v02-test',
            params: { omega: 1.8 }
        };
        return { config, descriptor };
    };

    it('should expose params directly on vGrid (Proxy Test)', async () => {
        const { config, descriptor } = getTestSetup();
        const context = new HypercubeGPUContext();
        await context.initialize(mockDevice);
        const engine = await factory.build(config, descriptor, context);
        
        expect(engine.vGrid.params).toBeDefined();
        expect(engine.vGrid.params.omega).toBe(1.8);
        
        engine.vGrid.params.omega = 1.9;
        expect(engine.vGrid.config.params.omega).toBe(1.9);
    });

    it('should support Generics for EngineParams and Faces', async () => {
        interface MyParams { [key: string]: number; omega: number; viscosity: number; }
        interface MyFaces { [key: string]: string; rho: string; vel: string; }
        
        const { config, descriptor } = getTestSetup();
        const context = new HypercubeGPUContext();
        await context.initialize(mockDevice);
        const engine = await factory.build<MyParams, MyFaces>(config, descriptor, context);
        expect(engine).toBeDefined();
    });

    it('should generate WGSL headers with Now/Next macros', async () => {
        const { config, descriptor } = getTestSetup();
        const context = new HypercubeGPUContext();
        await context.initialize(mockDevice);
        const engine = await factory.build(config, descriptor, context);
        
        const { code: header } = engine.dispatcher.getWgslHeader('step');
        expect(header).toContain('fn read_rho_Now');
        expect(header).toContain('fn write_rho_Next');
    });

    it('should filter ghost cells with getInnerFaceData()', async () => {
        const { config, descriptor } = getTestSetup();
        const context = new HypercubeGPUContext();
        await context.initialize(mockDevice);
        const engine = await factory.build(config, descriptor, context);
        
        const fullData = new Float32Array(36).fill(7); 
        engine.io.writeFaceRaw(ChunkId.FIRST, 'rho', fullData);
        
        const innerData = engine.io.readInnerFace(ChunkId.FIRST, 'rho');
        expect(innerData.length).toBe(16);
    });

    it('should support modulo 3 for Triple-Buffering parity', async () => {
        const { config, descriptor } = getTestSetup();
        const context = new HypercubeGPUContext();
        await context.initialize(mockDevice);
        const engine = await factory.build(config, descriptor, context);
        
        // Tick 0 -> Now 0, Next 1
        const i0 = engine.parityManager.getFaceIndices('rho');
        expect(i0.slotRead).toBe(0);
        expect(i0.slotWrite).toBe(1);

        engine.parityManager.increment(); // Tick 1
        const i1 = engine.parityManager.getFaceIndices('rho');
        expect(i1.slotRead).toBe(1);
        expect(i1.slotWrite).toBe(2);

        engine.parityManager.increment(); // Tick 2
        const i2 = engine.parityManager.getFaceIndices('rho');
        expect(i2.slotRead).toBe(2);
        expect(i2.slotWrite).toBe(0);
    });

    it('should resolve ready() when engine is fully initialized', async () => {
        const { config, descriptor } = getTestSetup();
        const context = new HypercubeGPUContext();
        await context.initialize(mockDevice);
        const engine = await factory.build(config, descriptor, context);
        await expect(engine.ready()).resolves.toBeUndefined();
    });
});
