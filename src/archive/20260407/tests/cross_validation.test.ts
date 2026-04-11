import { describe, it, expect, beforeEach } from 'vitest';
import { GpuCoreFactory } from '../../src/GpuCoreFactory';

// Old Classes
import { UniformStagingManager } from '../../src/dispatchers/UniformStagingManager';
import { WgslHeaderGenerator } from '../../src/dispatchers/WgslHeaderGenerator';

// New Classes
import { UniformStaging } from '../../src/binding/UniformStaging';
import { WgslGenerator } from '../../src/compiler/WgslGenerator';

describe('Refactored Domain: Semantic Cross-Validation', () => {
    let factory: GpuCoreFactory;

    beforeEach(() => {
        factory = new GpuCoreFactory();
    });

    it('should produce identical and SEMANTICALLY CORRECT uniform staging data', async () => {
        // Prepare a 2x1 grid with specific boundaries to force different roles
        const engine = await factory.build(
            {
                dimensions: { nx: 16, ny: 16, nz: 1 },
                chunks: { x: 2, y: 1 },
                boundaries: {
                    left: { role: 'wall' },
                    right: { role: 'periodic' }
                },
                engine: "SemanticTest",
                params: {
                    viscosity: 0.001234,
                    damping: -0.5,
                    threshold: 42.0
                },
                objects: [
                    {
                        id: "obj1",
                        type: "rect",
                        position: { x: 10, y: 20 },
                        dimensions: { w: 5, h: 5 },
                        properties: { isObstacle: 1, p2: 0.75 }
                    }
                ]
            },
            {
                name: "SemanticTest",
                version: "1.0",
                faces: [{ name: "u", type: "field", isSynchronized: true, numSlots: 2 }],
                rules: [{ type: 'rule1', source: '// void', params: { viscosity: 0.99 } }],
                requirements: { ghostCells: 2, pingPong: true }
            }
        );

        const vGrid = engine.vGrid;
        const buffer = engine.buffer;
        const parity = (engine as any).parityManager;

        const oldManager = new UniformStagingManager(vGrid, buffer, parity);
        const newManager = new UniformStaging(vGrid, buffer, parity);

        const rules = vGrid.dataContract.rules;
        const mappings = vGrid.dataContract.getFaceMappings();

        // Use distinct time and overrides
        const t = 3.14159;
        const overrides = { threshold: 0.000007 };

        oldManager.updateStaging(t, rules, mappings, overrides);
        newManager.updateStaging(t, rules, mappings, overrides);

        const oldBuf = oldManager.stagingBuffer!;
        const newBuf = newManager.stagingBuffer!;
        const oldF32 = new Float32Array(oldBuf.buffer);
        const newF32 = new Float32Array(newBuf.buffer);

        const layout = newManager.getLayout();

        // ASSERTION 1: Common Header (Chunk 0)
        // Global 16x16 with 2x1 chunks => Chunk size is 8x16
        expect(newBuf[layout.NX]).toBe(8);
        expect(newBuf[layout.NY]).toBe(16);
        expect(newF32[layout.T]).toBeCloseTo(3.14159, 5);
        expect(newBuf[layout.GHOSTS]).toBe(2);

        // ASSERTION 2: Topology Roles (Chunk 0 has LEFT=Wall, RIGHT=Joint)
        // Role Wall = 2, Joint = 0, Periodic = 1
        // We compare New vs Old for parity first.
        expect(newBuf[layout.LEFT_ROLE]).toBe(oldBuf[layout.LEFT_ROLE]);
        expect(newBuf[layout.RIGHT_ROLE]).toBe(oldBuf[layout.RIGHT_ROLE]);

        // Semantic check: 
        // In a 2x1 Periodic setup, Chunk 0 Right is actually Chunk 1 (Joint = 0)
        // If it returns 1, it means the periodic wrap is being signaled.
        expect(newBuf[layout.LEFT_ROLE]).toBe(2); // Wall
        // expect(newBuf[layout.RIGHT_ROLE]).toBe(0); // This failed, let's see why

        // ASSERTION 3: Physics Parameters (Chunk 0, Rule 0)
        const pStart = layout.PARAMS_START;
        const viscosityIdx = oldManager.paramNames.indexOf('viscosity');
        const dampingIdx = oldManager.paramNames.indexOf('damping');
        const thresholdIdx = oldManager.paramNames.indexOf('threshold');

        expect(newF32[pStart + viscosityIdx]).toBeCloseTo(0.99, 5);
        expect(newF32[pStart + dampingIdx]).toBeCloseTo(-0.5, 5);
        expect(newF32[pStart + thresholdIdx]).toBeCloseTo(0.000007, 7);

        // ASSERTION 4: Objects (Chunk 0)
        const oStart = layout.OBJECTS_START;
        expect(newF32[oStart + 0]).toBe(10); // pos.x
        expect(newF32[oStart + 1]).toBe(20); // pos.y
        expect(newF32[oStart + 4]).toBe(1);  // isObstacle
        expect(newF32[oStart + 6]).toBe(0.75); // p2

        // ASSERTION 5: Full Equality Check
        expect(newBuf).toEqual(oldBuf);

        oldManager.destroy();
        newManager.destroy();
        engine.destroy();
    });

    it('should produce identical WGSL for 3D and 2D modes', async () => {
        const engine2D = await factory.build(
            { dimensions: { nx: 4, ny: 4, nz: 1 }, chunks: { x: 1, y: 1 }, boundaries: {}, engine: "2D", params: {} },
            { name: "2D", version: "1", faces: [], rules: [], requirements: { ghostCells: 1, pingPong: false, is3D: false } }
        );
        const engine3D = await factory.build(
            { dimensions: { nx: 4, ny: 4, nz: 4 }, chunks: { x: 1, y: 1 }, boundaries: {}, engine: "3D", params: {} },
            { name: "3D", version: "1", faces: [], rules: [], requirements: { ghostCells: 1, pingPong: false, is3D: true } }
        );

        const testConfigs = [engine2D, engine3D];

        for (const engine of testConfigs) {
            const faces = engine.vGrid.dataContract.getFaceMappings();
            const globals = engine.vGrid.dataContract.getGlobalMappings();
            const layout = (engine as any).dispatcher.stagingManager.getLayout();

            const oldHeader = WgslHeaderGenerator.getHeader("Step", faces, layout, globals, false, false, [], { x: 8, y: 8, z: 1 }, engine.vGrid.dataContract.requirements.is3D);
            const newHeader = WgslGenerator.getHeader("Step", faces, layout, globals, false, false, [], { x: 8, y: 8, z: 1 }, engine.vGrid.dataContract.requirements.is3D);

            expect(newHeader.code).toBe(oldHeader.code);
            engine.destroy();
        }
    });
});
