import { describe, it, expect, vi, beforeEach } from 'vitest';
import { GpuDispatcher } from '../../../src/core/GpuDispatcher';

describe('GpuDispatcher Mapper Interaction', () => {
    let dispatcher: GpuDispatcher;
    let mockDevice: any;
    let mockBuffer: any;
    let mockGrid: any;
    let mockMapper: any;
    let mockParity: any;

    beforeEach(() => {
        mockDevice = {
            createCommandEncoder: vi.fn(() => ({
                beginComputePass: vi.fn(() => ({
                    setPipeline: vi.fn(),
                    setBindGroup: vi.fn(),
                    dispatchWorkgroups: vi.fn(),
                    end: vi.fn()
                })),
                finish: vi.fn(),
                clearBuffer: vi.fn()
            })),
            createShaderModule: vi.fn().mockReturnValue({}),
            createComputePipelineAsync: vi.fn().mockResolvedValue({ 
                getBindGroupLayout: vi.fn(() => ({})),
                label: 'MockPipeline'
            }),
            queue: { submit: vi.fn(), writeBuffer: vi.fn() },
            limits: { maxComputeInvocationsPerWorkgroup: 256 }
        };

        mockBuffer = { byteOffset: 0, gpuBuffer: {} };
        mockGrid = { 
            chunks: [{ id: 'C0', localDimensions: { nx: 8, ny: 8, nz: 1 }, uid: 0 }], 
            dataContract: { 
                rules: [{ type: 'test', entryPoint: 'main' }],
                getFaceMappings: () => [],
                getGlobalMappings: () => [],
                requirements: { is3D: false }
            }
        };

        mockMapper = {
            resolve: vi.fn(() => ({ label: 'mock_bg' })),
            resolveGlobal: vi.fn(() => ({ label: 'global_bg' })),
            setRules: vi.fn(),
            sync: vi.fn(),
            invalidate: vi.fn(),
            getRequiredParamNames: vi.fn(() => []),
            getLayout: vi.fn(() => ({})),
            getStagingBuffer: vi.fn(() => undefined),
            getMetadata: vi.fn(() => [])
        };

        mockParity = { currentTick: 0, increment: vi.fn() };

        dispatcher = new GpuDispatcher(mockGrid as any, mockBuffer as any, mockMapper as any, mockParity as any, { device: mockDevice } as any);
    });

    it('should call mapper.resolve() for each chunk during dispatch', async () => {
        await dispatcher.dispatch(0, { 'test': 'wgsl_source' });

        expect(mockMapper.sync).toHaveBeenCalled();
        expect(mockMapper.setRules).toHaveBeenCalled();
        expect(mockMapper.resolve).toHaveBeenCalledWith(mockGrid.chunks[0], 0);
    });

    it('should invalidate mapper cache when kernels change', async () => {
        await dispatcher.dispatch(0, { 'test': 'source_v1' });
        expect(mockMapper.invalidate).toHaveBeenCalledTimes(1);

        // Same kernels: no invalidation
        await dispatcher.dispatch(1, { 'test': 'source_v1' });
        expect(mockMapper.invalidate).toHaveBeenCalledTimes(1);

        // New kernels: second invalidation
        await dispatcher.dispatch(2, { 'test': 'source_v2' });
        expect(mockMapper.invalidate).toHaveBeenCalledTimes(2);
    });
});
