import { expect, test, describe, beforeAll } from 'vitest';
import { linkSimulation } from '../../src/core/createSimulation';
import { SharedMasterBuffer } from '../../src/memory/SharedMasterBuffer';
import { HypercubeGPUContext } from '../../src/gpu/HypercubeGPUContext';
import { HypercubeManifest } from '../../src/infrastructure/types';

describe('MultiPhysicsHub: Shared Memory Verification', () => {
    let context: HypercubeGPUContext;

    beforeAll(async () => {
        // Initialize context
        context = new HypercubeGPUContext();
        await context.initialize();
    });

    test('Should share physical buffer between two engines via linkSimulation', async () => {
        const manifestA: HypercubeManifest = {
            name: 'EngineA',
            version: '1.0.0',
            engine: {
                name: 'CoreA',
                version: '1.0.0',
                faces: [{ name: 'f1', type: 'scalar', isSynchronized: false }],
                rules: [{ type: 'writer', source: 'write_f1_Now(x, y, 1.23);' }],
                requirements: { ghostCells: 0, pingPong: false }
            },
            config: {
                dimensions: { nx: 16, ny: 16, nz: 1 },
                chunks: { x: 1, y: 1 },
                boundaries: {},
                engine: 'CoreA',
                params: {}
            }
        };

        const manifestB: HypercubeManifest = {
            name: 'EngineB',
            version: '1.0.0',
            engine: {
                name: 'CoreB',
                version: '1.0.0',
                faces: [{ name: 'f2', type: 'scalar', isSynchronized: false }],
                rules: [{ type: 'reader', source: 'let v = read_f2_Now(x, y);' }],
                requirements: { ghostCells: 0, pingPong: false }
            },
            config: {
                dimensions: { nx: 16, ny: 16, nz: 1 },
                chunks: { x: 1, y: 1 },
                boundaries: {},
                engine: 'CoreB',
                params: {}
            }
        };

        // Create shared pool
        const shared = new SharedMasterBuffer(context, 1024 * 1024, 1024 * 1024);

        // Link engines
        const engineA = await linkSimulation(manifestA, shared);
        const engineB = await linkSimulation(manifestB, shared);

        // Verify offsets
        expect(engineA.buffer.byteOffset).toBe(0);
        expect(engineB.buffer.byteOffset).toBeGreaterThan(0);
        expect(engineB.buffer.byteOffset % 256).toBe(0); // WebGPU Alignment

        // Buffer reference integrity
        expect(engineA.buffer.gpuBuffer).toBe(shared.gpuBuffer);
        expect(engineB.buffer.gpuBuffer).toBe(shared.gpuBuffer);

        // Success
        shared.destroy();
    });
});
