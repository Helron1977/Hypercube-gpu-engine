import { describe, it, expect, vi, beforeEach } from 'vitest';
import { GpuDispatcher } from '../../../src/core/GpuDispatcher';
import { VirtualGrid } from '../../../src/topology/VirtualGrid';
import { MasterBuffer } from '../../../src/memory/MasterBuffer';
import { ParityManager } from '../../../src/infrastructure/ParityManager';
import { IGpuContext } from '../../../src/gpu/IGpuContext';
import { EngineDescriptor } from '../../../src/infrastructure/types';
import { UniformStaging } from '../../../src/binding/UniformStaging';
import { TopologicalMapper } from '../../../src/binding/TopologicalMapper';

describe('GpuDispatcher: Orchestration and Cache Verification', () => {

    const createMockDevice = (limits = {}) => {
        const encoder = {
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
                maxComputeWorkgroupSizeZ: 64,
                minUniformBufferOffsetAlignment: 256,
                ...limits
            },
            createShaderModule: vi.fn().mockReturnValue({}),
            createComputePipelineAsync: vi.fn().mockResolvedValue({ 
                label: 'MockPipeline',
                getBindGroupLayout: () => ({})
            }),
            createBuffer: vi.fn().mockReturnValue({ size: 1024, destroy: vi.fn(), usage: 0 }),
            createBindGroup: vi.fn().mockReturnValue({ label: 'MockBG' }),
            queue: { writeBuffer: vi.fn(), submit: vi.fn() },
            createCommandEncoder: vi.fn().mockReturnValue(encoder)
        } as any;
    };

    const descriptor: EngineDescriptor = {
        name: 'test',
        version: '1.0.0',
        faces: [{ name: 'scalar', type: 'scalar', isSynchronized: false }],
        rules: [{ type: 'Step', entryPoint: 'main', source: '' }],
        requirements: { is3D: false, ghostCells: 1, pingPong: false }
    };

    let device: any;
    let dispatcher: GpuDispatcher;
    let vGrid: any;

    beforeEach(() => {
        device = createMockDevice();
        vGrid = new VirtualGrid({ dimensions: { nx: 8, ny: 8 }, chunks: { x: 1, y: 1 }, engine: 'test' } as any, descriptor);
        const parity = new ParityManager(vGrid.dataContract);
        const buffer = new MasterBuffer(vGrid, parity, { device } as any);
        
        const staging = new UniformStaging(vGrid, buffer, parity, { device } as any);
        const mapper = new TopologicalMapper(device, buffer, staging);
        
        dispatcher = new GpuDispatcher(vGrid, buffer, mapper, parity, { device } as any);
        vi.clearAllMocks();
    });

    it('should reuse BindGroups from cache on subsequent dispatches', async () => {
        const spyCreateBG = vi.spyOn(device, 'createBindGroup');
        const kernels = { 'Step': 'fn main() {}' };

        // Tick 0: Create BG
        await dispatcher.dispatch(0, kernels);
        const firstCallCount = spyCreateBG.mock.calls.length;
        expect(firstCallCount).toBeGreaterThan(0);

        // Tick 1: Reuse from cache (offsets and pipeline are same)
        await dispatcher.dispatch(1, kernels);
        expect(spyCreateBG.mock.calls.length).toBe(firstCallCount); 
    });

    it('should invalidate cache when kernels change', async () => {
        const spyCreateBG = vi.spyOn(device, 'createBindGroup');
        
        await dispatcher.dispatch(0, { 'Step': 'fn main() {}' });
        const count1 = spyCreateBG.mock.calls.length;

        // Changing kernel source must trigger new pipeline which means new BG
        await dispatcher.dispatch(1, { 'Step': 'fn main() { /* changed */ }' });
        expect(spyCreateBG.mock.calls.length).toBeGreaterThan(count1);
    });

    it('should adapt WorkgroupSize based on hardware limits (3D)', async () => {
        const desc3D = { ...descriptor, requirements: { is3D: true } };
        const vGrid3D = new VirtualGrid({ dimensions: { nx: 8, ny: 8, nz: 8 }, chunks: { x: 1, y: 1 }, engine: 'test' } as any, desc3D as any);
        
        // Mock device with low invocations (256)
        const lowPowerDevice = createMockDevice({ maxComputeInvocationsPerWorkgroup: 256 });
        const parity = (dispatcher as any).parityManager;
        const buffer = (dispatcher as any).buffer;
        const stagingLow = new UniformStaging(vGrid3D, buffer, parity, { device: lowPowerDevice } as any);
        const mapperLow = new TopologicalMapper(lowPowerDevice, buffer, stagingLow);
        const dispatcher3D = new GpuDispatcher(vGrid3D, buffer, mapperLow, parity, { device: lowPowerDevice } as any);
        
        expect((dispatcher3D as any).workgroupSize.z).toBe(4); // Fallback for 256
        
        // Mock device with high invocations (1024)
        const highPowerDevice = createMockDevice({ maxComputeInvocationsPerWorkgroup: 1024 });
        const stagingHigh = new UniformStaging(vGrid3D, buffer, parity, { device: highPowerDevice } as any);
        const mapperHigh = new TopologicalMapper(highPowerDevice, buffer, stagingHigh);
        const dispatcherHigh = new GpuDispatcher(vGrid3D, buffer, mapperHigh, parity, { device: highPowerDevice } as any);
        
        expect((dispatcherHigh as any).workgroupSize.z).toBe(16);
    });

    it('should execute OneShot across chunks via shared recording logic', async () => {
        // Create 2 chunks
        const multiConfig = { dimensions: { nx: 16, ny: 8 }, chunks: { x: 2, y: 1 }, engine: 'test' };
        const vGridMulti = new VirtualGrid(multiConfig as any, descriptor);
        const parity = (dispatcher as any).parityManager;
        const buffer = (dispatcher as any).buffer;
        const stagingMulti = new UniformStaging(vGridMulti, buffer, parity, { device } as any);
        const mapperMulti = new TopologicalMapper(device, buffer, stagingMulti);
        const dispatcherMulti = new GpuDispatcher(vGridMulti, buffer, mapperMulti, parity, { device } as any);
        
        const encoder = device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        const spyDispatch = vi.spyOn(pass, 'dispatchWorkgroups');
        device.createCommandEncoder.mockReturnValue({ ...encoder, beginComputePass: () => pass });

        await dispatcherMulti.dispatchOneShot('fn main() {}', 'OneShot');
        
        // Should dispatch twice (once per chunk)
        expect(spyDispatch).toHaveBeenCalledTimes(2);
    });
});
