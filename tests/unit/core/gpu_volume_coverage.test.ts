import { expect, test, describe } from 'vitest';
import { GpuCoreFactory } from '../../../src/core/GpuCoreFactory';
import { HypercubeGPUContext } from '../../../src/gpu/HypercubeGPUContext';

/**
 * 3D Volume Coverage Test
 * Prevents Z-axis dead zone regressions where WGSL @workgroup_size(X,Y,Z_LITERAL) 
 * diverges from the GpuDispatcher workgroup dynamic sizing.
 */
describe('GPU 3D Volume Dispatch Coverage', () => {
    test('Kernel must write to all Z layers using override constants', async () => {
        // Skip in headless mock environment where shaders aren't actually executed
        const adapter = await navigator.gpu?.requestAdapter();
        if ((adapter as any)?.isMock) return;

        const context = new HypercubeGPUContext();
        await context.initialize(null, true);
        const factory = new GpuCoreFactory();

        const engine = await factory.build(
            {
                dimensions: { nx: 16, ny: 16, nz: 16 },
                chunks: { x: 1, y: 1, z: 1 },
                boundaries: { all: { role: 'periodic' } },
                engine: "CoverageTest",
                params: { nz: 16.0 }
            },
            {
                name: "CoverageTest",
                version: "1.0",
                faces: [{ name: "u", type: "field", numSlots: 1, isPingPong: false, isSynchronized: true }],
                rules: [{ type: "Fill_3d", source: "", faces: ["u"], usesGlobals: false }],
                requirements: { ghostCells: 1, pingPong: false, is3D: true }
            },
            context
        );
        // Kernel writes 1.0 to EVERY valid cell.
        // If HYPERCUBE_WG_Z is not respected natively by the shader,
        // some upper layers will remain 0.0.
        const FILL_KERNEL = `
        @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, HYPERCUBE_WG_Z)
        fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
            let px = gid.x; let py = gid.y; let pz = gid.z;
            if (px >= uniforms.nx || py >= uniforms.ny || pz >= u32(get_params().nz)) { return; }
            write_u_Next(px, py, pz, 1.0);
        }
        `;

        await engine.use({ "Fill_3d": FILL_KERNEL });

        // Execute pass
        await engine.step(1);

        // Verify Host extraction
        const c0 = await engine.getFace('u');
        expect(c0.length).toBe(16 * 16 * 16);

        let deadCells = 0;
        for (let z = 0; z < 16; z++) {
            let zSum = 0;
            for (let y = 0; y < 16; y++) {
                for (let x = 0; x < 16; x++) {
                    const val = c0[(z * 16 + y) * 16 + x];
                    zSum += val;
                    if (val === 0) deadCells++;
                }
            }
            // Each layer should perfectly sum to 256 (16x16 * 1.0)
            expect(zSum).toBe(256);
        }

        expect(deadCells).toBe(0);
    });
});
