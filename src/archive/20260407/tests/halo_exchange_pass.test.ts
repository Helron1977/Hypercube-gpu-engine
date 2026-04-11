import { describe, it, expect, vi, beforeEach } from 'vitest';
import { HaloExchangePass } from '../../src/dispatchers/HaloExchangePass';
import { VirtualGrid } from '../../src/topology/VirtualGrid';
import { MasterBuffer } from '../../src/memory/MasterBuffer';
import { ParityManager } from '../../src/ParityManager';
import { IGpuContext } from '../../src/gpu/IGpuContext';
import { PipelineCache } from '../../src/dispatchers/PipelineCache';
import { HypercubeConfig, EngineDescriptor } from '../../src/types';

describe('HaloExchangePass: Multi-Chunk Synchronization Verification', () => {

    const createMockDevice = () => {
        const encoder = {
            clearBuffer: vi.fn(),
            beginComputePass: vi.fn().mockReturnValue({
                setPipeline: vi.fn(),
                setBindGroup: vi.fn(),
                dispatchWorkgroups: vi.fn(),
                end: vi.fn()
            }),
            finish: vi.fn().mockReturnValue({ label: 'MockEncoder' })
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
            createBuffer: vi.fn().mockImplementation((desc) => ({ size: desc.size, destroy: vi.fn(), usage: desc.usage, label: desc.label })),
            createBindGroup: vi.fn().mockImplementation((desc) => ({ desc, label: 'MockBG' })),
            queue: { writeBuffer: vi.fn(), submit: vi.fn() },
            createCommandEncoder: vi.fn().mockReturnValue(encoder)
        } as unknown as GPUDevice;
    };

    const config: HypercubeConfig = {
        dimensions: { nx: 64, ny: 1, nz: 1 },
        chunks: { x: 2, y: 1, z: 1 },
        boundaries: {},
        engine: 'test',
        params: {}
    };

    const descriptor: EngineDescriptor = {
        name: 'test',
        version: '1.0.0',
        faces: [{ name: 'f', type: 'scalar', isSynchronized: true }],
        rules: [{ type: 'HaloExchange', source: 'fn main() {}' }],
        requirements: { ghostCells: 1, pingPong: false }
    };

    let device: GPUDevice;
    let pass: HaloExchangePass;
    let buffer: MasterBuffer;
    let vGrid: VirtualGrid;
    let pipelineCache: PipelineCache;
    let mockUniformBuffer: GPUBuffer;

    beforeEach(async () => {
        device = createMockDevice();
        const context = {
            device,
            isInitialized: true,
            alignToUniform: (v: number) => Math.ceil(v / 256) * 256
        } as unknown as IGpuContext;

        vGrid = new VirtualGrid(config, descriptor);
        const parity = new ParityManager(vGrid.dataContract);
        buffer = new MasterBuffer(vGrid, parity, context);
        mockUniformBuffer = device.createBuffer({ size: 256, usage: GPUBufferUsage.UNIFORM });
        pass = new HaloExchangePass();
        pipelineCache = new PipelineCache();
        vi.clearAllMocks();
    });

    it('should reuse the BindGroup for identical configurations', async () => {
        const spyCreateBG = vi.spyOn(device, 'createBindGroup');
        const encoder = device.createCommandEncoder();
        const kernels = { 'HaloExchange': 'fn main() {}' };
        const mockMeta = [
            { vChunk: vGrid.chunks[0], dataOffset: 0, uniformOffset: 0, dataSize: 1024, globalIdx: 0, topology: {} },
            { vChunk: vGrid.chunks[1], dataOffset: 25600, uniformOffset: 256, dataSize: 1024, globalIdx: 1, topology: {} }
        ] as any;

        await pass.execute(device, vGrid, buffer, mockUniformBuffer, mockMeta, pipelineCache, (t, s) => ({ code: s } as any), kernels, encoder);
        expect(spyCreateBG).toHaveBeenCalledTimes(1);

        spyCreateBG.mockClear();
        await pass.execute(device, vGrid, buffer, mockUniformBuffer, mockMeta, pipelineCache, (t, s) => ({ code: s } as any), kernels, encoder);

        expect(spyCreateBG).not.toHaveBeenCalled();
    });

    it('should reuse the Halo Transfer Buffer if topology is stable', async () => {
        const spyCreateBuffer = vi.spyOn(device, 'createBuffer');
        const encoder = device.createCommandEncoder();
        const kernels = { 'HaloExchange': 'fn main() {}' };
        const mockMeta = [
            { vChunk: vGrid.chunks[0], dataOffset: 0, uniformOffset: 0, dataSize: 1024, globalIdx: 0, topology: {} },
            { vChunk: vGrid.chunks[1], dataOffset: 25600, uniformOffset: 256, dataSize: 1024, globalIdx: 1, topology: {} }
        ] as any;

        await pass.execute(device, vGrid, buffer, mockUniformBuffer, mockMeta, pipelineCache, (t, s) => ({ code: s } as any), kernels, encoder);
        spyCreateBuffer.mockClear();

        await pass.execute(device, vGrid, buffer, mockUniformBuffer, mockMeta, pipelineCache, (t, s) => ({ code: s } as any), kernels, encoder);
        expect(spyCreateBuffer).not.toHaveBeenCalled();
    });

    it('should correctly bind atomics at index 3 while keeping topology at index 2', async () => {
        const spyCreateBG = vi.spyOn(device, 'createBindGroup');
        const encoder = device.createCommandEncoder();
        const kernels = { 'HaloExchange': 'fn main() {}' };
        const mockMeta = [
            { vChunk: vGrid.chunks[0], dataOffset: 0, uniformOffset: 0, dataSize: 1024, globalIdx: 0, topology: {} },
            { vChunk: vGrid.chunks[1], dataOffset: 25600, uniformOffset: 256, dataSize: 1024, globalIdx: 1, topology: {} }
        ] as any;

        // Mock joints to trigger topology resolution
        (vGrid.chunks[0] as any).joints = [{ role: 'joint', neighborId: vGrid.chunks[1].id, face: 'right' }];
        (vGrid.chunks[1] as any).joints = [{ role: 'joint', neighborId: vGrid.chunks[0].id, face: 'left' }];

        // Mock atomic buffer in MasterBuffer via getter spy
        const atomicBuf = device.createBuffer({ size: 1024, usage: GPUBufferUsage.STORAGE });
        vi.spyOn(buffer, 'gpuAtomicBuffer', 'get').mockReturnValue(atomicBuf);
        vi.spyOn(buffer, 'atomicOffset', 'get').mockReturnValue(0);

        // Force atomics in getWgslHeader mock return (via metadata.usesAtomics)
        const getWgslHeader = (t: string, s: string) => ({ code: s, usesAtomics: true } as any);

        await pass.execute(device, vGrid, buffer, mockUniformBuffer, mockMeta, pipelineCache, getWgslHeader, kernels, encoder);

        expect(spyCreateBG).toHaveBeenCalled();
        const lastCall = spyCreateBG.mock.calls[spyCreateBG.mock.calls.length - 1][0] as GPUBindGroupDescriptor;
        const entries = Array.from(lastCall.entries);

        const e2 = entries.find(e => e.binding === 2);
        expect(e2).toBeDefined();
        expect((e2!.resource as GPUBufferBinding).buffer.label).toBe('halo_transfer_buffer');

        const e3 = entries.find(e => e.binding === 3);
        expect(e3).toBeDefined();
        expect((e3!.resource as GPUBufferBinding).buffer).toBe(atomicBuf);
    });
});
engine.destroy();
    });
});
