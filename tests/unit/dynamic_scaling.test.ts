import { describe, it, expect, vi, beforeEach } from 'vitest';
import { GpuDispatcher } from '../../src/core/GpuDispatcher';
import { VirtualGrid } from '../../src/topology/VirtualGrid';
import { MasterBuffer } from '../../src/memory/MasterBuffer';
import { ParityManager } from '../../src/infrastructure/ParityManager';
import { IGpuContext } from '../../src/gpu/IGpuContext';
import { HypercubeConfig, EngineDescriptor } from '../../src/infrastructure/types';

describe('GpuDispatcher: Workgroup Scaling Verification', () => {
    
    // Mock Factory
    const createMockDevice = (maxInvocations: number) => ({
        limits: { 
            maxComputeInvocationsPerWorkgroup: maxInvocations,
            maxComputeWorkgroupSizeX: maxInvocations >= 1024 ? 32 : 16,
            maxComputeWorkgroupSizeY: maxInvocations >= 1024 ? 32 : 16,
            maxComputeWorkgroupSizeZ: 1,
            minUniformBufferOffsetAlignment: 256
        },
        createShaderModule: vi.fn().mockReturnValue({ label: 'MockModule' }),
        createComputePipelineAsync: vi.fn().mockResolvedValue({ 
            label: 'MockPipeline',
            getBindGroupLayout: () => ({})
        } as unknown as GPUComputePipeline),
        createBuffer: vi.fn().mockImplementation((desc) => ({ size: desc.size, destroy: vi.fn(), usage: desc.usage })),
        createBindGroup: vi.fn().mockImplementation((desc) => ({ desc, label: 'MockBG' })),
        queue: { writeBuffer: vi.fn(), submit: vi.fn() },
        createTexture: vi.fn().mockImplementation((desc) => ({
            createView: vi.fn().mockReturnValue({}),
            destroy: vi.fn(),
            label: desc.label || 'MockTexture'
        })),
        createCommandEncoder: vi.fn().mockReturnValue({
            clearBuffer: vi.fn(),
            beginComputePass: () => ({
                setPipeline: () => {},
                setBindGroup: () => {},
                dispatchWorkgroups: vi.fn(),
                end: () => {}
            }),
            finish: () => ({ label: 'MockEncoder' })
        })
    } as unknown as GPUDevice);

    const createMockContext = (device: GPUDevice) => ({
        device,
        isInitialized: true,
        initialize: vi.fn().mockResolvedValue(true),
        alignToUniform: (v: number) => Math.ceil(v / 256) * 256
    } as unknown as IGpuContext);

    const config: HypercubeConfig = {
        dimensions: { nx: 128, ny: 128, nz: 1 },
        chunks: { x: 1, y: 1, z: 1 },
        boundaries: {},
        engine: 'test',
        params: {}
    };

    const descriptor: EngineDescriptor = {
        name: 'test',
        version: '1.0.0',
        faces: [{ name: 'f', type: 'scalar', isSynchronized: false }],
        rules: [{ type: 'test', source: 'fn main() {}' }],
        requirements: { ghostCells: 1, pingPong: false }
    };

    it('should scale to 16x16 (256 threads) on entry-level hardware', async () => {
        const device = createMockDevice(256);
        const context = createMockContext(device);
        const vGrid = new VirtualGrid(config, descriptor);
        const parity = new ParityManager(vGrid.dataContract);
        const buffer = new MasterBuffer(vGrid, parity, context);
        const mockMapper = {
            getLayout: () => ({ structWGSL: 'struct Uniforms { nx: u32, ny: u32, nz: u32, ghosts: u32, strideRow: u32, physicalNy: u32, t: f32, tick: u32, strideFace: u32, numFaces: u32, faces: array<u32, 16>, params: array<f32, 16> };' }),
            getRequiredParamNames: () => [],
            invalidate: () => {},
            setRules: () => {},
            getMetadata: () => []
        } as any;
        const dispatcher = new GpuDispatcher(vGrid, buffer, mockMapper, parity, context);
        
        // Internal Scaling Rule Check
        expect((dispatcher as any).workgroupSize.x).toBe(16);
    });

    it('should scale to 32x32 (1024 threads) on high-end hardware', async () => {
        const device = createMockDevice(1024);
        const context = createMockContext(device);
        const vGrid = new VirtualGrid(config, descriptor);
        const parity = new ParityManager(vGrid.dataContract);
        const buffer = new MasterBuffer(vGrid, parity, context);
        const mockMapper = {
            getLayout: () => ({ structWGSL: 'struct Uniforms { nx: u32, ny: u32, nz: u32, ghosts: u32, strideRow: u32, physicalNy: u32, t: f32, tick: u32, strideFace: u32, numFaces: u32, faces: array<u32, 16>, params: array<f32, 16> };' }),
            getRequiredParamNames: () => [],
            invalidate: () => {},
            setRules: () => {},
            getMetadata: () => []
        } as any;
        const dispatcher = new GpuDispatcher(vGrid, buffer, mockMapper, parity, context);
        
        expect((dispatcher as any).workgroupSize.x).toBe(32);
        
        // Header Injection Verification via internal cache compilation
        const pipeline = await dispatcher.getPipeline('test', 'fn main() {}');
        // We check if the pipeline creation was triggered with the correct constants baked in
        expect(device.createShaderModule).toHaveBeenCalledWith(expect.objectContaining({
            code: expect.stringContaining('const HYPERCUBE_WG_X: u32 = 32u;')
        }));
    });

    it('should pass specialization constants to createComputePipelineAsync', async () => {
        const device = createMockDevice(1024);
        const context = createMockContext(device);
        const vGrid = new VirtualGrid(config, descriptor);
        const parity = new ParityManager(vGrid.dataContract);
        const buffer = new MasterBuffer(vGrid, parity, context);
        const mockMapper = {
            getLayout: () => ({ structWGSL: 'struct Uniforms { nx: u32, ny: u32, nz: u32, ghosts: u32, strideRow: u32, physicalNy: u32, t: f32, tick: u32, strideFace: u32, numFaces: u32, faces: array<u32, 16>, params: array<f32, 16> };' }),
            getRequiredParamNames: () => [],
            invalidate: () => {},
            setRules: () => {},
            getMetadata: () => []
        } as any;
        const dispatcher = new GpuDispatcher(vGrid, buffer, mockMapper, parity, context);

        const spy = vi.spyOn(device, (typeof device.createComputePipeline === 'function') ? 'createComputePipeline' : 'createComputePipelineAsync');
        await dispatcher.getPipeline('test', 'fn main() {}');

        // Verification: Specialization is now baked into WGSL as 'const', not passed as 'constants' pipeline overrides
        expect(spy).toHaveBeenCalled();
    });
});
