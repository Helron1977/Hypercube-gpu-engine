import { describe, it, expect, vi, beforeEach } from 'vitest';
import { TopologicalMapper } from '../../../src/binding/TopologicalMapper';
import { UniformStaging } from '../../../src/binding/UniformStaging';
import { MasterBuffer } from '../../../src/memory/MasterBuffer';
import { VirtualGrid } from '../../../src/topology/VirtualGrid';
import { ParityManager } from '../../../src/infrastructure/ParityManager';
import { IGpuContext } from '../../../src/gpu/IGpuContext';

describe('TopologicalMapper: Global Resource Verification', () => {

    const createMockDevice = () => {
        return {
            createBindGroup: vi.fn().mockImplementation((desc) => ({ desc })),
            createBuffer: vi.fn().mockImplementation((desc) => ({ size: desc.size, destroy: vi.fn(), usage: desc.usage })),
            queue: { writeBuffer: vi.fn() },
            limits: { minUniformBufferOffsetAlignment: 256 }
        } as unknown as GPUDevice;
    };

    const createMockContext = (device: GPUDevice) => ({
        device,
        alignToUniform: (v: number) => Math.ceil(v / 256) * 256
    } as unknown as IGpuContext);

    let device: GPUDevice;
    let mapper: TopologicalMapper;
    let buffer: MasterBuffer;

    beforeEach(() => {
        device = createMockDevice();
        const context = createMockContext(device);
        
        const config = {
            dimensions: { nx: 8, ny: 8, nz: 1 },
            chunks: { x: 1, y: 1 },
            boundaries: {},
            engine: 'test',
            params: { p1: 1.0 }
        };

        const descriptor = {
            name: 'test',
            version: '1.0.0',
            faces: [],
            globals: [{ name: 'g1', type: 'f32', count: 4 }], // 16 bytes
            rules: [{ type: 'r1', source: '', usesGlobals: true }],
            requirements: { ghostCells: 1, pingPong: false }
        };

        const vGrid = new VirtualGrid(config as any, descriptor as any);
        const parity = new ParityManager(vGrid.dataContract);
        buffer = new MasterBuffer(vGrid, parity, context);
        const staging = new UniformStaging(vGrid, buffer, parity, context);
        
        mapper = new TopologicalMapper(device, buffer, staging);
        mapper.setRules([{
            pipeline: { getBindGroupLayout: () => ({}) } as any,
            usesGlobals: true,
            usesAtomics: false
        }]);
    });

    it('should implement resolveGlobal without throwing', () => {
        expect(() => mapper.resolveGlobal()).not.toThrow();
        const bg = mapper.resolveGlobal();
        expect(bg).toBeDefined();
    });

    it('should use the EXACT globalBufferSize for global bindings', () => {
        const spy = vi.spyOn(device, 'createBindGroup');
        
        // 1. Check resolveGlobal
        const bgGlobal = mapper.resolveGlobal() as any;
        const entryGlobal = bgGlobal.desc.entries.find((e: any) => e.binding === 3);
        expect(entryGlobal.resource.size).toBe(buffer.globalBufferSize);
        expect(entryGlobal.resource.size).toBe(16); // 4 * f32

        // 2. Check createBindGroup (resolve)
        const vChunk = { uid: 0, localDimensions: { nx: 8, ny: 8, nz: 1 } } as any;
        const bgChunk = mapper.resolve(vChunk, 0) as any;
        const entryChunkGlobal = bgChunk.desc.entries.find((e: any) => e.binding === 3);
        expect(entryChunkGlobal.resource.size).toBe(buffer.globalBufferSize);
        expect(entryChunkGlobal.resource.size).toBe(16);
    });
});
