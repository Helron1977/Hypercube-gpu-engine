import { describe, it, expect, vi, beforeEach } from 'vitest';
import { GpuIoSubsystem } from '../../../src/core/GpuIoSubsystem';
import { ChunkId } from '../../../src/topology/ChunkId';

describe('GpuIoSubsystem - Optimization (Selective & Throttled)', () => {
    let mockVGrid: any;
    let mockBuffer: any;
    let mockDispatcher: any;
    let mockParity: any;

    beforeEach(() => {
        mockVGrid = {
            chunks: [{ id: ChunkId.FIRST, localDimensions: { nx: 4, ny: 4, nz: 1 } }],
            dimensions: { nx: 4, ny: 4, nz: 1 },
            dataContract: {
                getFace: vi.fn().mockReturnValue({ name: 'u', numComponents: 1 }),
                getGlobal: vi.fn().mockReturnValue({ name: 'dt', byteOffset: 4, count: 1 }),
                requirements: { ghosts: 0 }
            }
        };

        mockBuffer = {
            getChunk: vi.fn().mockReturnValue({ id: ChunkId.FIRST }),
            syncFacesToHost: vi.fn(async () => {
                // Simulate some delay for mapAsync
                await new Promise(resolve => setTimeout(resolve, 50));
            }),
            readGlobalData: vi.fn(),
            getFaceData: vi.fn().mockReturnValue(new Float32Array(16)),
            layout: {
                getMappingContext: vi.fn().mockReturnValue({ nx: 4, ny: 4, nz: 1, ghosts: 0, strideRow: 4, sliceSize: 16 })
            }
        };

        mockDispatcher = {};
        mockParity = {
            getFaceIndices: vi.fn().mockReturnValue({ slotRead: 0, slotWrite: 1 })
        };
    });

    it('should throttle concurrent readFace calls when throttle=true', async () => {
        const io = new GpuIoSubsystem(mockVGrid, mockBuffer, mockDispatcher, mockParity);
        
        // Launch first read (will take 50ms)
        const p1 = io.readFace('u', 0, true);
        
        // Launch second read immediately (should be throttled)
        const p2 = io.readFace('u', 0, true);
        
        await Promise.all([p1, p2]);

        // syncFacesToHost should only have been called ONCE
        expect(mockBuffer.syncFacesToHost).toHaveBeenCalledTimes(1);
    });

    it('should NOT throttle concurrent readFace calls when throttle=false', async () => {
        const io = new GpuIoSubsystem(mockVGrid, mockBuffer, mockDispatcher, mockParity);
        
        // Launch two reads (blocking/sequential as per MasterBuffer queue but called twice)
        const p1 = io.readFace('u', 0, false);
        const p2 = io.readFace('u', 0, false);
        
        await Promise.all([p1, p2]);

        // syncFacesToHost should have been called TWICE
        expect(mockBuffer.syncFacesToHost).toHaveBeenCalledTimes(2);
    });
});
