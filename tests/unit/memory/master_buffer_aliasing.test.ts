import { describe, it, expect, beforeEach } from 'vitest';
import { MasterBuffer } from '../../../src/memory/MasterBuffer';
import { MemoryLayout } from '../../../src/memory/MemoryLayout';
import { DataContract } from '../../../src/infrastructure/DataContract';
import { ParityManager } from '../../../src/infrastructure/ParityManager';
import { IGpuContext } from '../../../src/gpu/IGpuContext';
import { IVirtualGrid } from '../../../src/topology/GridAbstractions';
import { EngineDescriptor } from '../../../src/infrastructure/types';

describe('MasterBuffer: V7.1 Memory Aliasing & Binding Alignment', () => {
    let mockContext: IGpuContext;
    let dummyDescriptor: EngineDescriptor;
    let vGrid: IVirtualGrid;

    beforeEach(async () => {
        const adapter = await (globalThis as any).navigator.gpu.requestAdapter();
        const device = await adapter.requestDevice();
        mockContext = { device } as any;

        dummyDescriptor = {
            name: 'DummyEngine',
            version: '1.0.0',
            faces: [
                { name: 'u', type: 'scalar', isSynchronized: true },
                { name: 'v', type: 'atomic_f32', isSynchronized: true }
            ],
            globals: [
                { name: 'gravity', type: 'f32', count: 1 }
            ],
            rules: [],
            requirements: { ghostCells: 1, pingPong: true }
        };

        const dataContract = new DataContract(dummyDescriptor);
        vGrid = {
            dimensions: { nx: 16, ny: 16, nz: 1 },
            chunks: [{ id: 'c0', localDimensions: { nx: 16, ny: 16, nz: 1 }, dataOffset: 0, dataSize: 1024, uniformOffset: 0 }],
            dataContract
        } as any;
    });

    it('[CORE-01] MemoryLayout must enforce V7.1 Binding Standard', () => {
        const layout = new MemoryLayout(vGrid);
        
        // Face 0 (u) is standard -> Binding 0
        expect(layout.getBinding(0)).toBe(0);
        
        // Face 1 (v) is atomic -> Binding 1 (V7.1 Standard)
        expect(layout.getBinding(1)).toBe(1);
    });

    it('[CORE-02] MasterBuffer must support Host-Side Aliasing', async () => {
        const parity = new ParityManager(vGrid.dataContract);
        const bufferA = new MasterBuffer(vGrid, parity, mockContext);

        // 2. Create secondary MasterBuffer sharing same raw buffers
        const bufferB = new MasterBuffer(vGrid, parity, mockContext, {
            rawBuffer: bufferA.rawBuffer,
            rawAtomicBuffer: bufferA.rawAtomicBuffer,
            rawGlobalBuffer: bufferA.rawGlobalBuffer,
            gpuBuffer: bufferA.gpuBuffer,
            gpuAtomicBuffer: bufferA.gpuAtomicBuffer,
            gpuGlobalBuffer: bufferA.gpuGlobalBuffer
        });

        // 3. Verify Referential Identity (The core of aliasing)
        expect(bufferB.rawBuffer).toBe(bufferA.rawBuffer);
        expect(bufferB.rawAtomicBuffer).toBe(bufferA.rawAtomicBuffer);
        expect(bufferB.rawGlobalBuffer).toBe(bufferA.rawGlobalBuffer);

        // 4. Verify GPU Resource Sharing
        expect(bufferB.gpuBuffer).toBe(bufferA.gpuBuffer);
        expect(bufferB.gpuAtomicBuffer).toBe(bufferA.gpuAtomicBuffer);
        expect(bufferB.gpuGlobalBuffer).toBe(bufferA.gpuGlobalBuffer);
    });

    it('[CORE-03] Global Synchronization must update rawGlobalBuffer', async () => {
        const parity = new ParityManager(vGrid.dataContract);
        const buffer = new MasterBuffer(vGrid, parity, mockContext);

        const globalView = new Float32Array(buffer.rawGlobalBuffer);
        globalView[0] = 9.81;

        // Verify that the view effectively changed the underlying buffer
        expect(new Float32Array(buffer.rawGlobalBuffer)[0]).toBeCloseTo(9.81);
        
        // Verify sync method exists
        expect(buffer.syncGlobalsToDevice).toBeDefined();
    });
});
