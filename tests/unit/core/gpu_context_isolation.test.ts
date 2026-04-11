import { describe, it, expect, vi } from 'vitest';
import { IGpuContext } from '../../../src/gpu/IGpuContext';
import { GpuDispatcher } from '../../../src/core/GpuDispatcher';
import { MasterBuffer } from '../../../src/memory/MasterBuffer';
import { VirtualGrid } from '../../../src/topology/VirtualGrid';
import { ParityManager } from '../../../src/infrastructure/ParityManager';

describe('GPU Context: Isolation Verification', () => {

    // Mock Context Implementation
    const mockDevice = {
        limits: { minUniformBufferOffsetAlignment: 256 },
        createBuffer: vi.fn().mockReturnValue({ size: 1024, destroy: vi.fn(), label: 'test' }),
        createBindGroup: vi.fn(),
        createComputePipeline: vi.fn(),
        createComputePipelineAsync: vi.fn().mockResolvedValue({ getBindGroupLayout: () => ({}) }),
        createShaderModule: vi.fn(),
        queue: { writeBuffer: vi.fn(), submit: vi.fn() }
    };

    const mockContext: IGpuContext = {
        device: mockDevice as any,
        adapter: {} as any,
        limits: mockDevice.limits as any,
        isInitialized: true,
        isMock: true,
        initialize: async () => {},
        createComputePipelineAsync: async (s, l, e) => mockDevice.createComputePipelineAsync(),
        alignToUniform: (n) => Math.ceil(n / 256) * 256
    };

    const config = { dimensions: { nx: 8, ny: 8, nz: 1 }, chunks: { x: 1, y: 1 } };
    const descriptor = { name: 'test', faces: [{ name: 'a', type: 'scalar' }], rules: [], requirements: { ghostCells: 1 } };
    const vGrid = new VirtualGrid(config as any, descriptor as any);
    const parity = new ParityManager(vGrid.dataContract);

    it('should allow MasterBuffer instantiation with an isolated context', () => {
        // Memory isolation verification
        const buffer = new MasterBuffer(vGrid, parity, mockContext);
        
        expect(buffer).toBeDefined();
        // Check if created buffer belongs to the mock device
        expect(mockDevice.createBuffer).toHaveBeenCalled();
    });

    it('should allow GpuDispatcher instantiation with an isolated context', () => {
        const buffer = { 
            layout: { totalStandardSlotsPerChunk: 1, strideRow: 10 },
            strideFace: 100,
            gpuBuffer: {} 
        } as any; 

        const mockMapper = {
            getLayout: () => ({}),
            getRequiredParamNames: () => [],
            invalidate: () => {},
            setRules: () => {}
        } as any;
        const dispatcher = new GpuDispatcher(vGrid, buffer, mockMapper, parity, mockContext);
        
        expect(dispatcher.device).toBe(mockDevice);
    });

});
