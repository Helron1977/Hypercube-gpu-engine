import { describe, it, expect, beforeEach, vi } from 'vitest';
import { MemoryLayout } from '../../../src/memory/MemoryLayout';
import { DataContract } from '../../../src/infrastructure/DataContract';
import { IVirtualGrid } from '../../../src/topology/GridAbstractions';
import { MemoryTransferEngine } from '../../../src/memory/MemoryTransferEngine';
import { GpuStorage } from '../../../src/memory/GpuStorage';

describe('MemoryTransferEngine (TDD)', () => {
    let device: GPUDevice;
    let vGrid: IVirtualGrid;
    let layout: MemoryLayout;
    let storage: GpuStorage;
    let rawBuffer: ArrayBuffer;

    beforeEach(async () => {
        // Mock GPUDevice and Queue
        device = {
            queue: {
                writeBuffer: vi.fn(),
                submit: vi.fn()
            },
            createCommandEncoder: vi.fn(() => ({
                beginComputePass: vi.fn(),
                copyBufferToBuffer: vi.fn(),
                finish: vi.fn()
            }))
        } as any;

        const contract = new DataContract({
            name: 'Test',
            version: '1.0.0',
            rules: [],
            requirements: { ghostCells: 0, pingPong: false },
            faces: [{ name: 'u', type: 'scalar', numComponents: 1, numSlots: 1, isSynchronized: false }]
        });
        vGrid = { chunks: [{ id: 'c1', localDimensions: { nx: 4, ny: 4, nz: 1 } }], dataContract: contract } as any;
        layout = new MemoryLayout(vGrid);
        
        // Mock GpuStorage
        storage = {
            gpuBuffer: { size: layout.standardByteLength } as any,
            gpuGlobalStagingBuffer: { size: 1024 } as any
        } as any;

        rawBuffer = new ArrayBuffer(layout.byteLength);
        const hostMem = { standard: rawBuffer, atomic: new ArrayBuffer(0), global: new ArrayBuffer(0) };
    });

    it('should implement syncToDevice using writeBuffer', () => {
        const hostMem = { standard: rawBuffer, atomic: new ArrayBuffer(0), global: new ArrayBuffer(0) };
        const engine = new MemoryTransferEngine(device, vGrid, layout, storage, hostMem);
        engine.syncToDevice();
        expect(device.queue.writeBuffer).toHaveBeenCalled();
    });

    it('should implement syncFacesToHost using command encoder copies', () => {
        const hostMem = { standard: rawBuffer, atomic: new ArrayBuffer(0), global: new ArrayBuffer(0) };
        const engine = new MemoryTransferEngine(device, vGrid, layout, storage, hostMem);
        const encoder = device.createCommandEncoder();
        
        engine.syncFacesToHost(['u'], encoder);
        expect(encoder.copyBufferToBuffer).toHaveBeenCalled();
    });

    it('should respect physical offsets from MemoryLayout during sync', () => {
        const hostMem = { standard: rawBuffer, atomic: new ArrayBuffer(0), global: new ArrayBuffer(0) };
        const engine = new MemoryTransferEngine(device, vGrid, layout, storage, hostMem);
        const encoder = device.createCommandEncoder();
        
        vi.spyOn(layout, 'getFaceOffset');
        engine.syncFacesToHost(['u'], encoder);
        expect(layout.getFaceOffset).toHaveBeenCalled();
    });
});
