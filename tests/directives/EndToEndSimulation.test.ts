import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import { GpuCoreFactory } from '../../src/core/GpuCoreFactory';
import { GpuEngine } from '../../src/core/GpuEngine';
import { HypercubeGPUContext } from '../../src/gpu/HypercubeGPUContext';

const runNativeGpu = process.env.HYPERCUBE_USE_NATIVE === 'true';
const describeGpu = runNativeGpu ? describe : describe.skip;

describeGpu('End-to-End Sovereign Certification (Real Native WebGPU)', () => {
    let context: HypercubeGPUContext;

    beforeEach(async () => {
        context = new HypercubeGPUContext();
        await context.initialize(undefined, false);
        expect(context.isNative).toBe(true);
    });

    afterEach(() => {
        context?.destroy();
    });

    it('should execute a full "Identity" simulation (1x1) on real GPU hardware', async () => {
        const wgsl = `
            // @face u scalar pingpong sync
            // @grid 1x1
            // @rule main fn main_fn

            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main_fn(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
                write_u(id.x, id.y, 123.0);
            }
        `;

        const engine = await GpuCoreFactory.build('Identity', wgsl, {}, false, context);
        expect(engine).toBeInstanceOf(GpuEngine);

        await engine.io.writeFace('u', new Float32Array([10.0]), undefined, true);
        await engine.step(1);

        const dataPos1 = await engine.io.readFace('u');
        expect(dataPos1[0]).toBe(123.0);

        engine.destroy();
    });

    it('should support multiple entry points and multi-step batching on real GPU hardware', async () => {
        const wgsl = `
            // @face u scalar pingpong sync
            // @grid 8x8
            // @rule init fn init_fn
            // @rule step fn step_fn

            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn init_fn(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
                write_u(id.x, id.y, 42.0);
            }

            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn step_fn(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
                let v = read_u(id.x, id.y);
                write_u(id.x, id.y, v * 2.0);
            }
        `;

        const engine = await GpuCoreFactory.build('MultiEntry', wgsl, {}, false, context);

        await engine.initialize('init');
        expect((await engine.io.readFace('u'))[0]).toBe(42.0);

        // Execute 3 steps in a single batched CommandEncoder: 42 * 2^3 = 336
        await engine.step(3);
        expect((await engine.io.readFace('u'))[0]).toBe(336.0);

        engine.destroy();
    });

    it('should propagate values across multi-chunk boundaries via batched P1+P2 halo sync on real GPU hardware', async () => {
        const wgsl = `
            // @grid 16x4
            // @chunks 2x1
            // @ghosts 1
            // @face u scalar pingpong sync
            // @rule shift fn main

            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
                // Shift right by 1 cell per tick using left neighbor (reads ghost cell at x == 0)
                let leftVal = read_u(id.x - 1u, id.y);
                write_u(id.x, id.y, leftVal);
            }
        `;

        const engine = await GpuCoreFactory.build('HaloShiftE2E', wgsl, {
            boundaries: { all: { role: 'periodic' } }
        }, false, context);

        // Place impulse 99.0 at (x=7, y=2) — the right edge of chunk 0 (nx=8)
        const initial = new Float32Array(16 * 4).fill(0);
        initial[2 * 16 + 7] = 99.0;
        await engine.io.writeFace('u', initial, undefined, true);

        // Sync initial ghosts then run 3 batched ticks:
        // Tick 0: x=7 -> x=8 (chunk 1, local x=0) requires chunk 0->1 halo
        // Tick 1: x=8 -> x=9
        // Tick 2: x=9 -> x=10
        engine.dispatcher.boundarySync.syncAll(engine.vGrid, engine.buffer, engine.parityManager, 'read');
        await engine.step(3);

        const result = await engine.io.readFace('u');
        expect(result[2 * 16 + 10]).toBe(99.0);
        expect(result[2 * 16 + 7]).toBe(0.0);

        engine.destroy();
    });

    it('should execute a P3 workgroup-tiled Laplacian and a P4 3D power-of-2 padded slice kernel on real GPU hardware', async () => {
        // 1. P3 Workgroup SRAM Tiled 2D Stencil (8x8 with halo=1)
        const tiledWgsl = `
            // @grid 8x8
            // @ghosts 1
            // @face u scalar pingpong sync
            // @tile u 1
            // @rule lap fn main

            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(
                @builtin(global_invocation_id) gid: vec3<u32>,
                @builtin(local_invocation_id) lid: vec3<u32>
            ) {
                load_tile_u(lid.xy, gid.xy);
                if (gid.x >= uniforms.nx || gid.y >= uniforms.ny) { return; }
                let sum4 = read_tile_u(lid.xy, 1, 0) + read_tile_u(lid.xy, -1, 0)
                         + read_tile_u(lid.xy, 0, 1) + read_tile_u(lid.xy, 0, -1);
                write_u(gid.x, gid.y, sum4);
            }
        `;
        const tiledEngine = await GpuCoreFactory.build('TiledGpuE2E', tiledWgsl, {}, false, context);
        const init2D = new Float32Array(8 * 8).fill(0);
        init2D[3 * 8 + 3] = 10.0;
        await tiledEngine.io.writeFace('u', init2D, undefined, true);
        await tiledEngine.step(1);

        const out2D = await tiledEngine.io.readFace('u');
        // Direct 4-neighbors of (3,3) must each receive 10.0 via SRAM workgroup tile
        expect(out2D[3 * 8 + 4]).toBe(10.0);
        expect(out2D[3 * 8 + 2]).toBe(10.0);
        expect(out2D[4 * 8 + 3]).toBe(10.0);
        expect(out2D[2 * 8 + 3]).toBe(10.0);
        expect(out2D[3 * 8 + 3]).toBe(0.0);
        tiledEngine.destroy();

        // 2. P4 3D Power-of-2 Slice Anti-Aliasing (64x64x4 -> sliceSize = 4112)
        const wgsl3D = `
            // @grid 64x64x4
            // @face phi scalar pingpong sync
            // @rule copyz fn main

            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, HYPERCUBE_WG_Z)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny || id.z >= uniforms.nz) { return; }
                let v = read_phi(id.x, id.y, id.z);
                write_phi(id.x, id.y, id.z, v + f32(id.z) * 10.0);
            }
        `;
        const eng3D = await GpuCoreFactory.build('P4Gpu3DE2E', wgsl3D, {}, false, context);
        expect(eng3D.buffer.layout.sliceSize).toBe(4112);

        const init3D = new Float32Array(64 * 64 * 4).fill(1.0);
        await eng3D.io.writeFace('phi', init3D, undefined, true);
        await eng3D.step(1);

        const out3D = await eng3D.io.readFace('phi');
        // Verify slice z=0 -> 1.0, z=1 -> 11.0, z=2 -> 21.0, z=3 -> 31.0 (proving CPU & GPU sliceSize=4112 parity!)
        expect(out3D[0 * 4096 + 5]).toBe(1.0);
        expect(out3D[1 * 4096 + 5]).toBe(11.0);
        expect(out3D[2 * 4096 + 5]).toBe(21.0);
        expect(out3D[3 * 4096 + 5]).toBe(31.0);
        eng3D.destroy();
    });
});
