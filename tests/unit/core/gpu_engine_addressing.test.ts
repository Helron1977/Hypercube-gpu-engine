import { expect, test, describe, vi } from 'vitest';
import { GpuEngine } from '../../../src/core/GpuEngine';
import { DataContract } from '../../../src/infrastructure/DataContract';
import { ParityManager } from '../../../src/infrastructure/ParityManager';
import { MasterBuffer } from '../../../src/memory/MasterBuffer';
import { IGpuContext } from '../../../src/gpu/IGpuContext';
import { MemoryLayout } from '../../../src/memory/MemoryLayout';

describe('GpuEngine: Addressing Integration (Full Stack)', () => {
    
    test('Integration: getInnerFaceData should correctly handle 16-float strideRow alignment', async () => {
        // Enforce nx=10 -> pNx=12 -> aligned strideRow=16
        const descriptor = {
            name: 'test-stride',
            requirements: { ghostCells: 1, is3D: false },
            faces: [{ name: 'f', type: 'scalar' }]
        };
        const dc = new DataContract(descriptor as any);
        
        const mockVGrid = {
            dimensions: { nx: 10, ny: 10, nz: 1 },
            config: { params: {} },
            dataContract: dc,
            chunks: [{ id: 'c0', localDimensions: { nx: 10, ny: 10, nz: 1 } }]
        };
        
        // REAL MemoryLayout logic test
        const layout = new MemoryLayout(mockVGrid as any);
        const strideRow = layout.strideRow; // 16
        const fullData = new Float32Array(layout.strideFace);
        
        // Pattern: Integer = Y offset, Decimals = X offset / 100
        for (let y = 0; y < layout.pNy; y++) {
            for (let x = 0; x < strideRow; x++) {
                fullData[y * strideRow + x] = y + x / 100;
            }
        }

        const mockBuffer = {
            layout,
            getFaceData: vi.fn().mockReturnValue(fullData)
        } as any;
        
        const mockDispatcher = { 
            getRequiredParamNames: () => [],
            layout: layout 
        } as any;

        const mockParity = {
            getFaceIndices: () => ({ read: 0 })
        } as any;
        
        const engine = new GpuEngine(mockVGrid as any, mockBuffer, mockDispatcher, mockParity, { isInitialized: true } as any);

        // ACT
        const result = engine.io.readInnerFace('c0', 'f');
        
        // VERIFY: Integration check
        // Net Y=1 -> pY=2. Source row starts at 2 * 16 = 32.
        // ghosts = 1. So first cell (x=0,y=1) is at index 33. Value is 2.01.
        expect(result[10]).toBeCloseTo(2.01, 5);
        expect(result[19]).toBeCloseTo(2.10, 5);
    });

    test('Integration: getInnerFaceData should correctly handle 3D slice addressing (StrideFace)', () => {
        const nx = 4, ny = 4, nz = 4, ghosts = 1;
        const descriptor = {
            name: 'test-3d',
            requirements: { ghostCells: ghosts, is3D: true },
            faces: [{ name: 'f', type: 'scalar' }]
        };
        const dc = new DataContract(descriptor as any);
        const mockVGrid = {
            dimensions: { nx, ny, nz },
            config: { params: {} },
            dataContract: dc,
            chunks: [{ id: 'c0', localDimensions: { nx, ny, nz } }]
        };

        const layout = new MemoryLayout(mockVGrid as any);
        const fullData = new Float32Array(layout.strideFace);
        
        // Pattern: Z.YYXX
        for (let z = 0; z < layout.pNz; z++) {
            for (let y = 0; y < layout.pNy; y++) {
                for (let x = 0; x < layout.strideRow; x++) {
                    fullData[z * layout.sliceSize + y * layout.strideRow + x] = z + y/100 + x/10000;
                }
            }
        }

        const mockBuffer = { layout, getFaceData: () => fullData } as any;
        const engine = new GpuEngine(mockVGrid as any, mockBuffer, { getRequiredParamNames: () => [] } as any, { getFaceIndices: () => ({ read:0 }) } as any, { isInitialized: true } as any);

        const result = engine.io.readInnerFace('c0', 'f');
        
        // Net Z=1 → physical zOff = 1 + ghosts = 2
        // Net Y=1 → physical yOff = 1 + ghosts = 2  
        // Net X=1 → physical xOff = 1 + ghosts = 2
        // srcIndex = 2 * 96 (sliceSize) + 2 * 16 (strideRow) + 2 = 192 + 32 + 2 = 226.
        // Value: 2.0202
        expect(result[21]).toBeCloseTo(2.0202, 4);
    });

    test('getInnerFaceData should throw if vGrid.chunks is empty (Engine validation)', () => {
        const mockVGrid = {
            dimensions: { nx: 10, ny: 10, nz: 1 },
            config: { params: {} },
            dataContract: new DataContract({ requirements: { ghostCells: 1 }, faces: [{ name: 'f'}] } as any),
            chunks: []
        };
        const engine = new GpuEngine(mockVGrid as any, { layout: {}, getFaceData: vi.fn().mockReturnValue(new Float32Array(0)) } as any, { getRequiredParamNames: () => [] } as any, { getFaceIndices: () => ({ read:0 }) } as any, { isInitialized: true } as any);
        expect(() => engine.io.readInnerFace('c0', 'f')).toThrowError("vGrid.chunks is strictly mandatory and cannot be empty");
    });
});
