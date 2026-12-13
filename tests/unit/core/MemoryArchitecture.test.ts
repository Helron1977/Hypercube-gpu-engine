import { describe, it, expect, vi } from 'vitest';
import { MemoryLayout } from '../../../src/memory/MemoryLayout';
import { DataContract } from '../../../src/infrastructure/DataContract';
import { IVirtualGrid } from '../../../src/topology/GridAbstractions';

describe('MemoryArchitecture Certification', () => {

    const mockContract = new DataContract({
        name: 'test',
        version: '7.0',
        rules: [],
        requirements: { ghostCells: 1, is3D: false, pingPong: true },
        faces: [
            { name: 'u', type: 'scalar', numSlots: 2, numComponents: 1, isSynchronized: true },
            { name: 'v', type: 'scalar', numSlots: 1, numComponents: 1, isSynchronized: false },
            { name: 'at', type: 'atomic_u32', numSlots: 1, numComponents: 1, isSynchronized: false }
        ]
    });

    const mockGrid: IVirtualGrid = {
        dataContract: mockContract,
        chunks: [
            { id: 'c0', localDimensions: { nx: 64, ny: 64, nz: 1 }, x: 0, y: 0 },
            { id: 'c1', localDimensions: { nx: 64, ny: 64, nz: 1 }, x: 1, y: 0 }
        ],
        chunkLayout: { x: 2, y: 1, z: 1 },
        config: { params: {} }
    } as any;

    describe('MemoryLayout', () => {
        const layout = new MemoryLayout(mockGrid);

        it('should calculate physical dimensions including ghosts', () => {
            // 64 + 2*1 = 66
            expect(layout.pNx).toBe(66);
            expect(layout.pNy).toBe(66);
        });

        it('should align strideRow to 16 floats (64 bytes)', () => {
            // 66 rounded up to multiple of 16 is 80
            expect(layout.strideRow).toBe(80);
        });

        it('should calculate strideFace with 4-float alignment', () => {
            // cellsPerFace = 80 * 66 = 5280
            // 5280 is multiple of 4, so strideFace = 5280
            expect(layout.strideFace).toBe(5280);
        });

        it('should correctly route bindings (Standard vs Atomic)', () => {
            expect(layout.getBinding(0)).toBe(0); // u (scalar)
            expect(layout.getBinding(1)).toBe(0); // v (scalar)
            expect(layout.getBinding(2)).toBe(1); // at (atomic)
        });

        it('should calculate stable offsets for multi-slot faces', () => {
            const u0 = layout.getFaceOffset(0, 0, 0);
            const u1 = layout.getFaceOffset(0, 0, 1);

            // u has 2 slots. Offset difference should be strideFace
            expect(u1 - u0).toBe(layout.strideFace);
        });

        it('should align chunk strides to 256 bytes (64 floats)', () => {
            // totalStandardSlots = u (2) + v (1) = 3
            // rawStandardStride = 3 * 5280 = 15840 floats (63360 bytes)
            // 63360 is multiple of 256? Yes (63360 / 256 = 247.5) -> No!
            // Wait, 63360 / 256 = 247.5. Next multiple is 248 * 256 = 63488 bytes.
            // 63488 bytes / 4 = 15872 floats.
            expect(layout.strideChunkStandard).toBe(15872);
        });

        it('should calculate inter-chunk offsets correctly', () => {
            const c0_u0 = layout.getFaceOffset(0, 0, 0);
            const c1_u0 = layout.getFaceOffset(1, 0, 0);

            expect(c1_u0 - c0_u0).toBe(layout.strideChunkStandard);
        });
    });

    describe('LogicalPartitionMapping', () => {
        // Here we could test the LogicalPartitionMapper if we mock the context properly
        it('should have a high efficiency ratio for aligned grids', () => {
            const layout = new MemoryLayout(mockGrid);
            expect(layout.efficiencyRatio).toBeGreaterThan(0.5);
        });
    });
});
