import { describe, it, expect } from 'vitest';
import { MemoryLayout } from '../../../src/memory/MemoryLayout';
import { IVirtualGrid } from '../../../src/topology/GridAbstractions';

describe('Memory: Layout Alignment Verification', () => {
    it('should calculate correct offsets with Warp-coalesced strideRow and chunk-alignment', () => {
        const mockGrid = {
            chunks: [
                { id: 'c0', localDimensions: { nx: 128, ny: 128, nz: 1 } },
                { id: 'c1', localDimensions: { nx: 128, ny: 128, nz: 1 } }
            ],
            dataContract: {
                getFaceMappings: () => [
                    { name: 'rho', isPingPong: true, numComponents: 1, numSlots: 2 },
                    { name: 'vx', isPingPong: false, numComponents: 1, numSlots: 1 }
                ],
                getGlobalMappings: () => [],
                descriptor: {
                    requirements: { ghostCells: 1 }
                }
            }
        };

        const layout = new MemoryLayout(mockGrid as unknown as IVirtualGrid);

        // pNx verification
        expect(layout.strideRow).toBe(144);
        
        // strideFace = 144 * 130 * 1 = 18720
        expect(layout.strideFace).toBe(18720);

        // Face 0 offset
        expect(layout.getFaceOffset(0, 0, 0)).toBe(0);
        
        // Face 0, Slot 1 offset (Ping-pong)
        expect(layout.getFaceOffset(0, 0, 1)).toBe(18720);

        // Face 1 offset
        expect(layout.getFaceOffset(0, 1, 0)).toBe(37440);

        // Chunk 1, Face 0 offset (aligned stride)
        expect(layout.getFaceOffset(1, 0, 0)).toBe(56192);
        
        // WebGPU alignment verification (256 bytes)
        expect(layout.getFaceOffset(1, 0, 0) % 64).toBe(0);
    });
});
