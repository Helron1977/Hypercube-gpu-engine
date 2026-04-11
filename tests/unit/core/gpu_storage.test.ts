import { describe, it, expect, beforeEach } from 'vitest';
import { GpuStorage } from '../../../src/memory/GpuStorage';
import { MemoryLayout } from '../../../src/memory/MemoryLayout';
import { DataContract } from '../../../src/infrastructure/DataContract';
import { IVirtualGrid } from '../../../src/topology/GridAbstractions';

describe('GpuStorage (TDD)', () => {
    let device: GPUDevice;
    let layout: MemoryLayout;

    beforeEach(async () => {
        // Mocking WebGPU Device via vitest.setup.ts globals
        device = await (navigator.gpu.requestAdapter() as any).then((a: any) => a.requestDevice());
        
        const contract = new DataContract({
            name: 'TestContract',
            version: '1.0.0',
            rules: [],
            faces: [{ name: 'u', type: 'scalar', numComponents: 1, numSlots: 2, isSynchronized: true }],
            requirements: { ghostCells: 1, pingPong: true, is3D: false }
        });

        const vGrid: IVirtualGrid = {
            chunks: [{ id: 'c1', localDimensions: { nx: 64, ny: 64, nz: 1 } }],
            dataContract: contract
        } as any;

        layout = new MemoryLayout(vGrid);
    });

    it('should allocate standard buffer according to layout', () => {
        const storage = new GpuStorage(device, layout);
        expect(storage.gpuBuffer).toBeDefined();
        // Check size or usage if possible (depending on mock)
    });

    it('should allocate atomic buffer only if required', () => {
        // No atomics in default layout
        const storage = new GpuStorage(device, layout);
        expect(storage.gpuAtomicBuffer).toBeUndefined();

        const vGridAtomic = { 
            chunks: [{ id: 'c1', localDimensions: { nx: 8, ny: 8, nz: 1 } }], 
            dataContract: new DataContract({
                name: 'Atomic',
                version: '1.0.0',
                rules: [],
                requirements: { ghostCells: 0, pingPong: false },
                faces: [{ name: 'a', type: 'atomic_u32', numComponents: 1, numSlots: 1, isSynchronized: true }]
            }) 
        } as any;
        const layoutAtomic = new MemoryLayout(vGridAtomic);
        
        const storageAtomic = new GpuStorage(device, layoutAtomic);
        expect(storageAtomic.gpuAtomicBuffer).toBeDefined();
    });

    it('should destroy all allocated buffers on destroy()', () => {
        const storage = new GpuStorage(device, layout);
        const buffer = storage.gpuBuffer;
        vi.spyOn(buffer, 'destroy');
        
        storage.destroy();
        expect(buffer.destroy).toHaveBeenCalled();
    });
});
