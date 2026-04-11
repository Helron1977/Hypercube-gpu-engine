import { describe, it, expect } from 'vitest';
import { MemoryLayout } from '../../../src/memory/MemoryLayout';
import { IVirtualGrid } from '../../../src/topology/GridAbstractions';

describe('Memory: Atomic/Standard Split Precision Verification', () => {
    
    // Test scenario: Standard and Atomic mixed mapping
    const mockGrid = {
        chunks: [
            { id: 'c0', localDimensions: { nx: 32, ny: 32, nz: 1 } },
            { id: 'c1', localDimensions: { nx: 32, ny: 32, nz: 1 } }
        ],
        dataContract: {
            getFaceMappings: () => [
                { name: 'S1', type: 'scalar', numComponents: 1, numSlots: 1, pointerOffset: 0 }, 
                { name: 'A1', type: 'atomic_f32', numComponents: 1, numSlots: 1, pointerOffset: 1 }, 
                { name: 'S2', type: 'vector', numComponents: 3, numSlots: 2, pointerOffset: 2 }, 
                { name: 'A2', type: 'atomic_u32', numComponents: 1, numSlots: 1, pointerOffset: 3 }  
            ],
            getGlobalMappings: () => [],
            descriptor: {
                requirements: { ghostCells: 1 }
            }
        }
    };

    const layout = new MemoryLayout(mockGrid as unknown as IVirtualGrid);
    
    // Alignment verification
    const STRIDE = 1632;
    
    const STRIDE_CHUNK_STD = 11456;
    const STRIDE_CHUNK_ATOMIC = 3264;

    it('should correctly identify bindings for all faces', () => {
        expect(layout.getBinding(0)).toBe(0); // S1
        expect(layout.getBinding(1)).toBe(1); // A1 (Atomic)
        expect(layout.getBinding(2)).toBe(0); // S2
        expect(layout.getBinding(3)).toBe(1); // A2 (Atomic)
    });

    it('should calculate precise intra-buffer offsets for Chunk 0', () => {
        // Standard binding verification
        expect(layout.getFaceOffset(0, 0)).toBe(0); // S1
        expect(layout.getFaceOffset(0, 2, 1)).toBe(4 * STRIDE); 

        // Atomic binding verification
        expect(layout.getFaceOffset(0, 1)).toBe(0); // A1
        expect(layout.getFaceOffset(0, 3)).toBe(1 * STRIDE); // A2
    });

    it('should handle multi-chunk continuity with chunk-level alignment', () => {
        // Chunk 1, Standard Start = strideChunkStandard
        expect(layout.getFaceOffset(1, 0)).toBe(STRIDE_CHUNK_STD);
        
        // Chunk 1, Atomic Start = strideChunkAtomic (no padding needed for 3264)
        expect(layout.getFaceOffset(1, 1)).toBe(STRIDE_CHUNK_ATOMIC);
    });

    it('should map Logical CPU offsets (LogicalFaceOffset) correctly', () => {
        const stdSizeFloats = layout.standardByteLength / 4;
        expect(stdSizeFloats).toBe(2 * STRIDE_CHUNK_STD); // 2 chunks

        // A1 (Chunk 0, Binding 1) logically follows all Standard Buffer
        expect(layout.getLogicalFaceOffset(0, 1)).toBe(stdSizeFloats);
        
        // A2 (Chunk 0, Binding 1, offset 1*STRIDE in atmoic buffer)
        expect(layout.getLogicalFaceOffset(0, 3)).toBe(stdSizeFloats + STRIDE);

        // A1 (Chunk 1, Binding 1, offset STRIDE_CHUNK_ATOMIC)
        expect(layout.getLogicalFaceOffset(1, 1)).toBe(stdSizeFloats + STRIDE_CHUNK_ATOMIC);
    });

    it('should ensure byte lengths are multiples of 256 for WebGPU safety', () => {
        expect(layout.standardByteLength % 256).toBe(0);
        expect(layout.atomicByteLength % 256).toBe(0);
    });
});
