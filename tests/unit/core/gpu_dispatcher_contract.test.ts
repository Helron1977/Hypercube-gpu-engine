import { describe, it, expect, vi, beforeEach } from 'vitest';
import { GpuDispatcher } from '../../../src/core/GpuDispatcher';
import { VirtualGrid } from '../../../src/topology/VirtualGrid';
import { MasterBuffer } from '../../../src/memory/MasterBuffer';
import { ParityManager } from '../../../src/infrastructure/ParityManager';
import { IGpuContext } from '../../../src/gpu/IGpuContext';
import { HypercubeConfig, EngineDescriptor } from '../../../src/infrastructure/types';
import { UniformStaging } from '../../../src/binding/UniformStaging';
import { TopologicalMapper } from '../../../src/binding/TopologicalMapper';

describe('GpuDispatcher: Resource Binding Verification', () => {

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
            createBuffer: vi.fn().mockImplementation((desc) => ({ size: desc.size, destroy: vi.fn(), usage: desc.usage })),
            createBindGroup: vi.fn().mockImplementation((desc) => ({ desc, label: 'MockBG' })),
            queue: { writeBuffer: vi.fn(), submit: vi.fn() },
            createCommandEncoder: vi.fn().mockReturnValue(encoder)
        } as unknown as GPUDevice;
    };

    const createMockContext = (device: GPUDevice) => ({
        device,
        isInitialized: true,
        alignToUniform: (v: number) => Math.ceil(v / 256) * 256
    } as unknown as IGpuContext);

    const config: HypercubeConfig = {
        dimensions: { nx: 32, ny: 32, nz: 1 },
        chunks: { x: 2, y: 1, z: 1 },
        boundaries: {},
        engine: 'test',
        params: {}
    };

    const descriptor: EngineDescriptor = {
        name: 'test',
        version: '1.0.0',
        faces: [{ name: 'f', type: 'scalar', isSynchronized: false }],
        globals: [ { name: 'g', type: 'f32', count: 1 } ],
        rules: [
            { type: 'standard_rule', source: 'fn main() {}', usesAtomics: false, usesGlobals: false }
        ],
        requirements: { ghostCells: 1, pingPong: false }
    };

    let device: GPUDevice;
    let dispatcher: GpuDispatcher;
    let buffer: MasterBuffer;
    let parity: ParityManager;

    beforeEach(async () => {
        device = createMockDevice();
        const context = createMockContext(device);
        const vGrid = new VirtualGrid(config, descriptor);
        parity = new ParityManager(vGrid.dataContract);
        buffer = new MasterBuffer(vGrid, parity, context);
        
        const staging = new UniformStaging(vGrid, buffer, parity, context);
        const mapper = new TopologicalMapper(device, buffer, staging);
        
        dispatcher = new GpuDispatcher(vGrid, buffer, mapper, parity, context);
        vi.clearAllMocks();
    });

    it('should inject required bindings', async () => {
        const spyCreateBG = vi.spyOn(device, 'createBindGroup');
        await dispatcher.dispatch(0, { 'standard_rule': 'fn main() {}' });
        
        const firstBG = spyCreateBG.mock.results[0].value.desc as GPUBindGroupDescriptor;
        const entries = Array.from(firstBG.entries);
        expect(entries.length).toBe(2);
    });

    it('should align BindGroup data offset correctly for Chunk 1', async () => {
        const spyCreateBG = vi.spyOn(device, 'createBindGroup');
        await dispatcher.dispatch(0, { 'standard_rule': 'fn main() {}' });
        
        const chunk1BG = spyCreateBG.mock.results[1].value.desc as GPUBindGroupDescriptor;
        const entries = Array.from(chunk1BG.entries);
        const dataEntry = entries.find(e => e.binding === 0)!;
        const uniformEntry = entries.find(e => e.binding === 4)!;
        
        expect(uniformEntry).toBeDefined();

        // Resource offset verification
        const resource = dataEntry.resource as GPUBufferBinding;
        
        const layout = buffer.layout;
        const expectedByteOffset = buffer.byteOffset + layout.getFaceOffset(1, 0, 0) * 4;
        expect(resource.offset).toBe(expectedByteOffset);
    });

    it('should CLEAR global atomic buffer before dispatch if atomics are present', async () => {
        const encoder = device.createCommandEncoder();
        const spyClear = vi.spyOn(encoder, 'clearBuffer');
        
        (dispatcher as any).needsGlobalClear = true; 
        
        await dispatcher.dispatch(0, { 'standard_rule': 'fn main() {}' });
        expect(spyClear).toHaveBeenCalled();
    });
});
