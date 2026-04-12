import { describe, it, expect, beforeEach } from 'vitest';
import { GpuCoreFactory } from '../../../src/core/GpuCoreFactory';
import { ChunkId } from '../../../src/topology/ChunkId';

describe('GpuIoSubsystem - Multi-Face Integration', () => {
    let factory: GpuCoreFactory;

    beforeEach(() => {
        factory = new GpuCoreFactory();
    });

    it('should correctly address multiple independent faces (u, v) with ping-pong', async () => {
        // 1. Setup double-species simulation (like Gray-Scott)
        const engine = await factory.build(
            {
                dimensions: { nx: 8, ny: 8, nz: 1 },
                chunks: { x: 1, y: 1 },
                boundaries: { all: { role: 'periodic' } },
                engine: "MultiSpecTest",
                params: {}
            },
            {
                name: "MultiSpecTest",
                version: "1.0",
                faces: [
                    { name: "u", type: "field", isSynchronized: true }, // faceIndex 0, slots 2
                    { name: "v", type: "field", isSynchronized: true }  // faceIndex 2, slots 2 (Regression: index was 4 in bug)
                ],
                rules: [],
                requirements: { ghostCells: 1, pingPong: true }
            }
        );

        const chunkId = ChunkId.FIRST;
        const size = 8 * 8;
        
        const dataU = new Float32Array(size).fill(0.123);
        const dataV = new Float32Array(size).fill(0.456);

        // 2. Test Injection (Inner) - This verifies MasterBuffer.setFaceData
        // We use injectData because it writes to the Now/Read slot by default, which matches initial state seeding.
        engine.io.injectData('u', dataU);
        engine.io.injectData('v', dataV);

        // 3. Test Extraction (Inner)
        const extractedU = engine.io.readInnerFace(chunkId, 'u');
        const extractedV = engine.io.readInnerFace(chunkId, 'v');

        expect(extractedU[0]).toBeCloseTo(0.123, 6);
        expect(extractedV[0]).toBeCloseTo(0.456, 6);
        expect(extractedU.length).toBe(64);
        expect(extractedV.length).toBe(64);

        // 4. Test Parity Increment (Rotation)
        engine.parityManager.increment(); // currentTick 0 -> 1. readSlot: 1, writeSlot: 0 (cyclic)
        
        const dataU2 = new Float32Array(size).fill(0.789);
        engine.io.writeInnerFace(chunkId, 'u', dataU2); // write to Slot 0
        
        const extractedU2 = engine.io.readInnerFace(chunkId, 'u', 0); // Force read from Slot 0
        expect(extractedU2[0]).toBeCloseTo(0.789, 6);

        engine.destroy();
    });

    it('should resolve ReferenceError during high-frequency reading (Pooling Regression)', async () => {
        const engine = await factory.build(
            {
                dimensions: { nx: 4, ny: 4, nz: 1 },
                chunks: { x: 1, y: 1 },
                boundaries: { all: { role: 'periodic' } },
                engine: "PoolRegressionTest",
                params: {}
            },
            {
                name: "PoolRegressionTest",
                version: "1.0",
                faces: [{ name: "u", type: "field", isSynchronized: true }],
                rules: [],
                requirements: { ghostCells: 1, pingPong: true }
            }
        );

        // Replaying the bug: multiple reads using the internal poolKey
        // This will throw ReferenceError if resolvedParity is still used instead of resolvedSlot
        expect(() => {
            engine.io.readInnerFace(ChunkId.FIRST, 'u');
            engine.io.readInnerFace(ChunkId.FIRST, 'u');
        }).not.toThrow();

        engine.destroy();
    });

    it('should correctly handle multi-component faces (Vectors)', async () => {
        const engine = await factory.build(
            {
                dimensions: { nx: 4, ny: 4, nz: 1 },
                chunks: { x: 1, y: 1 },
                boundaries: { all: { role: 'periodic' } },
                engine: "VectorTest",
                params: {}
            },
            {
                name: "VectorTest",
                version: "1.0",
                faces: [
                    { name: "scalar", type: "field", isSynchronized: true }, // Index 0, Slots 2
                    { name: "vector", type: "vector", isSynchronized: true } // Index 2, Slots 2, Comps 3 (Total face slots = 6)
                    // Index of Next face would be 2 + 6 = 8.
                ],
                rules: [],
                requirements: { ghostCells: 1, pingPong: true }
            }
        );

        const vData = new Float32Array(4 * 4 * 3).fill(7.0); // 48 values
        
        expect(() => {
            engine.io.injectData('vector', vData);
        }).not.toThrow();

        const extracted = engine.io.readInnerFace(ChunkId.FIRST, 'vector');
        expect(extracted[0]).toBeCloseTo(7.0, 6);
        expect(extracted.length).toBe(48);

        engine.destroy();
    });
});
