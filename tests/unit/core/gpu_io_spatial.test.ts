import { describe, it, expect, beforeEach } from 'vitest';
import { GpuCoreFactory } from '../../../src/core/GpuCoreFactory';
import { ChunkId } from '../../../src/topology/ChunkId';

describe('GpuIoSubsystem - Précision Spatiale & Pooling', () => {
    let factory: GpuCoreFactory;

    beforeEach(() => {
        factory = new GpuCoreFactory();
    });

    it('should correctly handle ghost cells and memory pooling', async () => {
        // 1. Setup avec 1 cellule fantôme (ghosts: 1)
        const engine = await factory.build(
            {
                dimensions: { nx: 4, ny: 4, nz: 1 },
                chunks: { x: 1, y: 1, z: 1 },
                boundaries: { all: { role: 'periodic' } },
                engine: "IoPrecisionTest",
                params: {}
            },
            {
                name: "IoPrecisionTest",
                version: "1.0",
                faces: [{ name: "u", type: "field", numSlots: 1, isPingPong: false, isSynchronized: true }],
                rules: [],
                requirements: { ghostCells: 1, pingPong: false }
            }
        );

        const chunkId = ChunkId.FIRST;
        const logicalSize = 4 * 4 * 1; // 16
        const testData = new Float32Array(logicalSize).fill(0);
        testData[0] = 123.0; // Valeur unique au début (logique)

        // 2. Injection via "Inner" (Automappage) - Force Parité 0
        engine.io.writeInnerFace(chunkId, 'u', testData, 0);

        // 3. Vérification Physique (Brute) - Force Parité 0
        const rawPhysical = engine.io.readFaceRaw(chunkId, 'u', 0);
        expect(rawPhysical.some(v => v === 123.0)).toBe(true);

        // 4. Lecture via "Inner"
        const extracted = engine.io.readInnerFace(chunkId, 'u', 0);
        expect(extracted[0]).toBe(123.0);
        expect(extracted.length).toBe(16);

        // 5. Test du POOLING (Référence mémoire)
        const extracted2 = engine.io.readInnerFace(chunkId, 'u');
        
        // Les deux appels doivent renvoyer la même instance d'objet Float32Array
        expect(extracted).toBe(extracted2); 

        engine.destroy();
    });

    it('should throw error on invalid chunk access', async () => {
        const engine = await factory.build(
            {
                dimensions: { nx: 4, ny: 4, nz: 1 },
                chunks: { x: 1, y: 1 },
                boundaries: {},
                engine: "ErrTest",
                params: {}
            },
            {
                name: "ErrTest",
                version: "1.0",
                faces: [{ name: "u", type: "field", isSynchronized: true }],
                rules: [],
                requirements: { ghostCells: 0, pingPong: false }
            }
        );

        expect(() => engine.io.readInnerFace('invalid_id', 'u')).toThrowError("[GpuIo] Unknown chunk ID");
        
        engine.destroy();
    });
});
