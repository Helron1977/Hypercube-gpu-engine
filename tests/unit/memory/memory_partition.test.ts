import { describe, it, expect, beforeEach } from 'vitest';
import { MemoryLayout } from '../../../src/memory/MemoryLayout';
import { DataContract } from '../../../src/infrastructure/DataContract';
import { IVirtualGrid } from '../../../src/topology/GridAbstractions';
// @ts-ignore
import { LogicalPartitionMapper } from '../../../src/memory/LogicalPartitionMapper';

describe('LogicalPartitionMapper (TDD)', () => {
    let layout: MemoryLayout;
    let vGrid: IVirtualGrid;

    beforeEach(() => {
        const contract = new DataContract({
            name: 'TestContract',
            version: '1.0.0',
            rules: [],
            requirements: { ghostCells: 1, pingPong: true },
            faces: [
                { name: 'u', type: 'scalar', numComponents: 1, numSlots: 2, isSynchronized: true },
                { name: 'p', type: 'scalar', numComponents: 1, numSlots: 1, isSynchronized: true }
            ]
        });

        vGrid = {
            chunks: [
                { id: 'c1', localDimensions: { nx: 8, ny: 8, nz: 1 } },
                { id: 'c2', localDimensions: { nx: 8, ny: 8, nz: 1 } }
            ],
            dataContract: contract
        } as any;

        layout = new MemoryLayout(vGrid);
    });

    it('should create Float32Array views for all chunks and faces', () => {
        const rawBuffer = new ArrayBuffer(layout.byteLength);
        const mapper = new LogicalPartitionMapper(layout, rawBuffer);
        
        const views = mapper.map();
        expect(views.size).toBe(2);
        expect(views.get('c1')).toBeDefined();
        
        const c1 = views.get('c1')!;
        // 2 slots for u + 1 slot for p = 3 faces physically
        expect(c1.physical.faces.length).toBe(3);
        expect(c1.physical.faces[0] instanceof Float32Array).toBe(true);
    });

    it('should maintain referential parity with the source rawBuffer', () => {
        const rawBuffer = new ArrayBuffer(layout.byteLength);
        const mapper = new LogicalPartitionMapper(layout, rawBuffer);
        const views = mapper.map();
        
        const faceView = views.get('c1')!.physical.faces[0];
        faceView[0] = 42.0;

        const mainArray = new Float32Array(rawBuffer);
        // Logical offset calculation is required to verify the exact index
        expect(mainArray.some(v => v === 42.0)).toBe(true);
    });
});
