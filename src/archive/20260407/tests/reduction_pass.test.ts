import { describe, it, expect, vi, beforeEach } from 'vitest';
import { ReductionPass } from '../../src/dispatchers/ReductionPass';
import { VirtualGrid } from '../../src/topology/VirtualGrid';
import { MasterBuffer } from '../../src/memory/MasterBuffer';
import { ParityManager } from '../../src/ParityManager';
import { IGpuContext } from '../../src/gpu/IGpuContext';
import { PipelineCache } from '../../src/dispatchers/PipelineCache';
import { UniformStagingManager } from '../../src/dispatchers/UniformStagingManager';
import { HypercubeConfig, EngineDescriptor } from '../../src/types';

describe('ReductionPass: Aggregation and Precision Verification', () => {

    const createMockDevice = () => {
        const stagingBuffer = {
            mapAsync: vi.fn().mockResolvedValue(undefined),
            getMappedRange: vi.fn(),
            unmap: vi.fn(),
            destroy: vi.fn(),
            size: 16
        };

        return {
            limits: {
                maxComputeInvocationsPerWorkgroup: 1024,
                maxComputeWorkgroupSizeX: 32,
                maxComputeWorkgroupSizeY: 32,
                maxComputeWorkgroupSizeZ: 1,
                minUniformBufferOffsetAlignment: 256
            },
            createShaderModule: vi.fn().mockReturnValue({ label: 'MockModule' }),
            createComputePipelineAsync: vi.fn().mockResolvedValue({
                label: 'MockPipeline',
                getBindGroupLayout: () => ({})
            } as unknown as GPUComputePipeline),
            createBuffer: vi.fn().mockImplementation((desc) => {
                if (desc.usage & GPUBufferUsage.MAP_READ) return stagingBuffer;
                return { size: desc.size, destroy: vi.fn(), usage: desc.usage, label: desc.label };
            }),
            createBindGroup: vi.fn().mockImplementation((desc) => ({ desc, label: 'MockBG' })),
            queue: { writeBuffer: vi.fn(), submit: vi.fn() },
            createCommandEncoder: vi.fn().mockReturnValue({
                beginComputePass: () => ({
                    setPipeline: () => { },
                    setBindGroup: () => { },
                    dispatchWorkgroups: () => { },
                    end: () => { }
                }),
                copyBufferToBuffer: vi.fn(),
                finish: () => ({ label: 'MockEncoder' })
            })
        } as unknown as GPUDevice;
    };

    const config: HypercubeConfig = {
        dimensions: { nx: 32, ny: 32, nz: 1 },
        chunks: { x: 1, y: 1, z: 1 },
        boundaries: {},
        engine: 'test',
        params: {}
    };

    const descriptor: EngineDescriptor = {
        name: 'test',
        version: '1.0.0',
        faces: [{ name: 'rho', type: 'scalar', isSynchronized: true }],
        rules: [{ type: 'Reduction', source: 'fn main() {}' }],
        requirements: { ghostCells: 1, pingPong: false }
    };

    let device: GPUDevice;
    let pass: ReductionPass;
    let buffer: MasterBuffer;
    let vGrid: VirtualGrid;
    let pipelineCache: PipelineCache;
    let stagingManager: UniformStagingManager;
    let context: IGpuContext;
    let parity: ParityManager;

    beforeEach(async () => {
        device = createMockDevice();
        context = {
            device,
            isInitialized: true,
            alignToUniform: (v: number) => Math.ceil(v / 256) * 256
        } as unknown as IGpuContext;

        vGrid = new VirtualGrid(config, descriptor);
        parity = new ParityManager(vGrid.dataContract);
        buffer = new MasterBuffer(vGrid, parity, context);
        stagingManager = new UniformStagingManager(vGrid, buffer, parity, context);
        pass = new ReductionPass();
        pipelineCache = new PipelineCache();
        vi.clearAllMocks();
    });

    it('should correctly scale integer results back to float precision', async () => {
        const mockStaging = (device as any).createBuffer({ usage: GPUMapMode.READ });
        // Mocking 1000 in integer buffer. With scale 1e9, result should be 1e-6
        mockStaging.getMappedRange.mockReturnValue(new Int32Array([1000, 0, 0, 0]).buffer);

        const results = await pass.reduce(
            device, vGrid, buffer, parity,
            pipelineCache, stagingManager, (t, s) => ({ code: s } as any),
            'fn main() {}', 1, 1e9
        );

        expect(results[0]).toBeCloseTo(1e-6, 12);
    });
});
