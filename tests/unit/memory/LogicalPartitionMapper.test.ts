import { describe, it, expect } from 'vitest';
import { LogicalPartitionMapper } from '../../../src/memory/LogicalPartitionMapper';
import { MappingContext } from '../../../src/memory/MemoryLayout';

describe('LogicalPartitionMapper: Clean Spatial Mapping', () => {

    it('extractInner should correctly handle 16-float strideRow alignment (2D)', () => {
        // MappingContext for 10x10 with ghosts=1
        const context: MappingContext = {
            nx: 10, ny: 10, nz: 1,
            ghosts: 1,
            strideRow: 16, // Aligned 12 to 16
            sliceSize: 16 * 12 // strideRow * pNy
        };

        const strideRow = 16;
        const pNy = 12; // 10 + 2 ghosts
        const fullData = new Float32Array(strideRow * pNy);
        
        // Pattern: Integer = Y offset, Decimals = X offset / 100
        for (let y = 0; y < pNy; y++) {
            for (let x = 0; x < strideRow; x++) {
                fullData[y * strideRow + x] = y + x / 100;
            }
        }

        // ACT
        const result = LogicalPartitionMapper.extractInner(fullData, context);
        
        // VERIFY: Net grid is 10x10.
        // Net Y=1 -> pY=2. Source row starts at 2 * 16 = 32.
        // ghosts = 1. So first cell (x=0,y=1) is at index 33. Value is 2.01.
        expect(result[10]).toBeCloseTo(2.01, 5);
        expect(result[19]).toBeCloseTo(2.10, 5);
    });

    it('extractInner should correctly handle 3D slice addressing (StrideFace)', () => {
        const nx = 4, ny = 4, nz = 4, ghosts = 1;
        const context: MappingContext = {
            nx, ny, nz,
            ghosts,
            strideRow: 16,
            sliceSize: 16 * 6 // strideRow * pNy
        };

        const sliceSize = 16 * 6;
        const fullData = new Float32Array(sliceSize * 6);
        
        // Pattern: Z.YYXX
        for (let z = 0; z < 6; z++) {
            for (let y = 0; y < 6; y++) {
                for (let x = 0; x < 16; x++) {
                    fullData[z * sliceSize + y * 16 + x] = z + y/100 + x/10000;
                }
            }
        }

        const result = LogicalPartitionMapper.extractInner(fullData, context);
        
        // Net Z=1 → physical zOff = 1 + ghosts = 2
        // Net Y=1 → physical yOff = 1 + ghosts = 2  
        // Net X=1 → physical xOff = 1 + ghosts = 2
        // srcIndex = 2 * 96 + 2 * 16 + 2 = 192 + 32 + 2 = 226.
        // Value: 2.0202
        expect(result[21]).toBeCloseTo(2.0202, 4);
    });

    it('injectInner should correctly pack logical data into physical buffer', () => {
        const nx = 4, ny = 4, ghosts = 1;
        const context: MappingContext = {
            nx, ny, nz: 1,
            ghosts,
            strideRow: 16,
            sliceSize: 16 * 6
        };

        const physicalBuffer = new Float32Array(16 * 6);
        const logicalData = new Float32Array(nx * ny).fill(1.0);

        // ACT
        LogicalPartitionMapper.injectInner(logicalData, physicalBuffer, context);

        // VERIFY: First real cell (0,0) -> p(1,1) -> 1 * 16 + 1 = 17
        expect(physicalBuffer[17]).toBe(1.0);
        // Padding/Ghost should still be 0
        expect(physicalBuffer[0]).toBe(0);
        expect(physicalBuffer[16]).toBe(0); // Ghost cell
    });

    it('should bypass loops when ghosts = 0 (Fast Path)', () => {
        const nx = 4, ny = 4, ghosts = 0;
        const context: MappingContext = {
            nx, ny, nz: 1,
            ghosts,
            strideRow: 16,
            sliceSize: 64
        };

        const physicalBuffer = new Float32Array(16).fill(0);
        const logicalData = new Float32Array(16).fill(7.0);

        // ACT
        LogicalPartitionMapper.injectInner(logicalData, physicalBuffer, context);

        // VERIFY: Direct set
        expect(physicalBuffer[0]).toBe(7.0);
        expect(physicalBuffer[15]).toBe(7.0);
    });

    it('should handle 1D scenarios correctly', () => {
        const nx = 8, ny = 1, nz = 1, ghosts = 1;
        // pNx = 10 -> strideRow = 16
        // pNy = 3
        const context: MappingContext = {
            nx, ny, nz,
            ghosts,
            strideRow: 16,
            sliceSize: 48 
        };

        const physicalBuffer = new Float32Array(48).fill(0);
        const logicalData = new Float32Array(8).fill(9.0);

        // ACT
        LogicalPartitionMapper.injectInner(logicalData, physicalBuffer, context);

        // VERIFY: pY offset = 1. pX offset = 1.
        // Index = 1 * 16 + 1 = 17.
        expect(physicalBuffer[17]).toBe(9.0);
        expect(physicalBuffer[17 + 7]).toBe(9.0);
        expect(physicalBuffer[16]).toBe(0); // Ghost
    });
});
