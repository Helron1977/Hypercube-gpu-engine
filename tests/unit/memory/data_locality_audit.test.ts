import { describe, it, expect, beforeEach } from 'vitest';
import { MemoryLayout } from '../../../src/memory/MemoryLayout';
import { UniformStaging } from '../../../src/binding/UniformStaging';
import { MasterBuffer } from '../../../src/memory/MasterBuffer';
import { ParityManager } from '../../../src/infrastructure/ParityManager';
import { IGpuContext } from '../../../src/gpu/IGpuContext';
import { IVirtualGrid } from '../../../src/topology/GridAbstractions';

/**
 * QA AUDIT: Data Locality and Presence Integrity
 * Objective: Ensure that host-side memory partitions match exactly the GPU-side binding offsets.
 */
describe('QA Audit: Memory Mapping & Data Locality', () => {

    const createMockGrid = (nx: number, ny: number, faces: any[]) => {
        const mockDataContract: any = {
            getFaceMappings: () => faces.map((f, i) => ({
                ...f,
                faceIndex: i,
                pointerOffset: i * (f.numSlots || 1),
                physicalOffset: i * 100 // Dummy physical offset
            })),
            getGlobalMappings: () => [],
            calculateGlobalBytes: () => 0,
            requirements: { ghosts: 0, is3D: false },
            rules: []
        };
        const mockGrid: any = {
            chunks: [
                { id: 'c0', x: 0, y: 0, localDimensions: { nx, ny, nz: 1 }, joints: [] },
                { id: 'c1', x: 1, y: 0, localDimensions: { nx, ny, nz: 1 }, joints: [] }
            ],
            chunkLayout: { x: 2, y: 1 },
            dataContract: mockDataContract,
            config: {
                maxRules: 8,
                boundaries: {},
                params: {}
            }
        };
        return { grid: mockGrid as any, dataContract: mockDataContract as any };
    };

    const mockContext: any = {
        device: {
            createBuffer: () => ({ size: 1000000, usage: 0, destroy: () => { } }),
            queue: { writeBuffer: () => { } }
        }
    };

    it('[QA-AUDIT-LOC-01] should maintain 256-byte alignment for all chunk data offsets', () => {
        const faces = [{ name: 'f1', numComponents: 1, numSlots: 1, type: 'scalar' }];
        const { grid, dataContract } = createMockGrid(17, 17, faces);
        const pm = new ParityManager(dataContract);
        const buffer = new MasterBuffer(grid, pm, mockContext);
        const staging = new UniformStaging(grid, buffer, pm);

        const metadata = staging.getMetadata();

        metadata.forEach((m, i) => {
            expect(m.dataOffset % 256, `Chunk ${i} dataOffset (${m.dataOffset}) must be 256-byte aligned`).toBe(0);
        });
    });

    it('[QA-AUDIT-LOC-02] should synchronize MemoryLayout chunk stride with UniformStagingManager dataOffset', () => {
        const faces = [{ name: 'f1', numComponents: 1, numSlots: 1, type: 'scalar' }];
        const { grid, dataContract } = createMockGrid(16, 16, faces); // 16*16*4 = 1024 bytes (Aligned)
        const pm = new ParityManager(dataContract);
        const buffer = new MasterBuffer(grid, pm, mockContext);
        const staging = new UniformStaging(grid, buffer, pm);

        const metadata = staging.getMetadata();
        const layout = buffer.layout;

        // Physical offset of chunk 1 face 0 slot 0 (in floats)
        const layoutOffset = layout.getFaceOffset(1, 0, 0);
        const stagingOffset = metadata[1].dataOffset / 4;

        expect(stagingOffset).toBe(layoutOffset);
    });

    it('[QA-AUDIT-LOC-03] should detect data collision between overlapping face views (Presence Control)', () => {
        const faces = [
            { name: 'u', numComponents: 1, numSlots: 1, type: 'scalar' },
            { name: 'v', numComponents: 1, numSlots: 1, type: 'scalar' }
        ];
        const { grid, dataContract } = createMockGrid(8, 8, faces);
        const pm = new ParityManager(dataContract);
        const mb = new MasterBuffer(grid, pm, mockContext);

        const viewU = mb.getFaceData('c0', 'u');
        const viewV = mb.getFaceData('c0', 'v');

        viewU.fill(1.0);
        viewV.fill(2.0);

        // If they overlap, viewU[0] might have been overwritten by 2.0
        expect(viewU[0]).toBe(1.0);
        expect(viewV[0]).toBe(2.0);
    });
});
