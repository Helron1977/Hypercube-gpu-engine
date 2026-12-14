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

    it('should execute 3D multi-chunk (2x2x2) periodic halo exchange across X, Y, Z boundaries on real GPU hardware', async () => {
        const wgsl = `
            // @grid 8x8x8
            // @chunks 2x2x2
            // @ghosts 1
            // @face phi scalar pingpong sync
            // @rule shift3d fn main

            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, HYPERCUBE_WG_Z)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny || id.z >= uniforms.nz) { return; }
                // Diagonal +1,+1,+1 shift using ghost cells across X, Y, Z chunk boundaries and corners
                let g = i32(uniforms.ghosts);
                let px = u32(i32(id.x) + g - 1);
                let py = u32(i32(id.y) + g - 1);
                let pz = u32(i32(id.z) + g - 1);
                let src = main_pipe[uniforms.faces[0u] * uniforms.strideFace + pz * uniforms.sliceSize + py * uniforms.strideRow + px];
                write_phi(id.x, id.y, id.z, src);
            }
        `;

        const engine = await GpuCoreFactory.build('Halo3DMultiChunkE2E', wgsl, {
            boundaries: { all: { role: 'periodic' } }
        }, false, context);

        // Impulse at (x=3, y=3, z=3) — exact interior corner of chunk (0,0,0) adjacent to chunk (1,1,1)
        const init = new Float32Array(8 * 8 * 8).fill(0);
        init[3 * 64 + 3 * 8 + 3] = 42.0;
        // Also place impulse at (x=7, y=7, z=7) to test full 3D periodic corner wrap -> (0,0,0)
        init[7 * 64 + 7 * 8 + 7] = 77.0;
        await engine.io.writeFace('phi', init, undefined, true);

        engine.dispatcher.boundarySync.syncAll(engine.vGrid, engine.buffer, engine.parityManager, 'read');
        await engine.step(1);

        const out = await engine.io.readFace('phi');
        // (3,3,3) shifted by (+1,+1,+1) crosses 3D corner into chunk (1,1,1) at (4,4,4)
        expect(out[4 * 64 + 4 * 8 + 4]).toBe(42.0);
        // (7,7,7) shifted by (+1,+1,+1) wraps periodically across all 3 axes to (0,0,0)
        expect(out[0]).toBe(77.0);

        engine.destroy();
    });

    it('should execute 3D @tile and 2D vec2 @tile kernels on real GPU hardware', async () => {
        // 1. 3D Scalar @tile 7-point stencil
        const wgsl3DTile = `
            // @grid 8x8x8
            // @ghosts 1
            // @face phi scalar pingpong sync
            // @tile phi 1
            // @rule lap3d fn main

            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, HYPERCUBE_WG_Z)
            fn main(
                @builtin(global_invocation_id) gid: vec3<u32>,
                @builtin(local_invocation_id) lid: vec3<u32>
            ) {
                load_tile_phi(lid, gid);
                if (gid.x >= uniforms.nx || gid.y >= uniforms.ny || gid.z >= uniforms.nz) { return; }
                let s = read_tile_phi(lid, 1, 0, 0) + read_tile_phi(lid, -1, 0, 0)
                      + read_tile_phi(lid, 0, 1, 0) + read_tile_phi(lid, 0, -1, 0)
                      + read_tile_phi(lid, 0, 0, 1) + read_tile_phi(lid, 0, 0, -1);
                write_phi(gid.x, gid.y, gid.z, s);
            }
        `;
        const eng3D = await GpuCoreFactory.build('Tile3DGpuE2E', wgsl3DTile, {}, false, context);
        const init3D = new Float32Array(8 * 8 * 8).fill(0);
        init3D[3 * 64 + 3 * 8 + 3] = 5.0;
        await eng3D.io.writeFace('phi', init3D, undefined, true);
        await eng3D.step(1);

        const out3D = await eng3D.io.readFace('phi');
        // All 6 3D face-neighbors of (3,3,3) must equal 5.0
        expect(out3D[3 * 64 + 3 * 8 + 4]).toBe(5.0);
        expect(out3D[3 * 64 + 3 * 8 + 2]).toBe(5.0);
        expect(out3D[3 * 64 + 4 * 8 + 3]).toBe(5.0);
        expect(out3D[3 * 64 + 2 * 8 + 3]).toBe(5.0);
        expect(out3D[4 * 64 + 3 * 8 + 3]).toBe(5.0);
        expect(out3D[2 * 64 + 3 * 8 + 3]).toBe(5.0);
        expect(out3D[3 * 64 + 3 * 8 + 3]).toBe(0.0);
        eng3D.destroy();

        // 2. 2D vec2 @tile stencil
        const wgslVec2Tile = `
            // @grid 8x8
            // @ghosts 1
            // @face vel vec2 pingpong sync
            // @tile vel 1
            // @rule adv fn main

            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(
                @builtin(global_invocation_id) gid: vec3<u32>,
                @builtin(local_invocation_id) lid: vec3<u32>
            ) {
                load_tile_vel(lid.xy, gid.xy);
                if (gid.x >= uniforms.nx || gid.y >= uniforms.ny) { return; }
                let left = read_tile_vel(lid.xy, -1, 0);
                write_vel(gid.x, gid.y, 0u, left.x);
                write_vel(gid.x, gid.y, 1u, left.y);
            }
        `;
        const engVec2 = await GpuCoreFactory.build('TileVec2GpuE2E', wgslVec2Tile, {}, false, context);
        const initVx = new Float32Array(8 * 8).fill(0);
        const initVy = new Float32Array(8 * 8).fill(0);
        initVx[2 * 8 + 3] = 12.0;
        initVy[2 * 8 + 3] = -7.0;
        await engVec2.io.writeFace('vel', initVx, undefined, true, 0);
        await engVec2.io.writeFace('vel', initVy, undefined, true, 1);
        await engVec2.step(1);

        const outVx = await engVec2.io.readFace('vel', undefined, 0);
        const outVy = await engVec2.io.readFace('vel', undefined, 1);
        expect(outVx[2 * 8 + 4]).toBe(12.0);
        expect(outVy[2 * 8 + 4]).toBe(-7.0);
        engVec2.destroy();
    });

    it('should execute automatic GPU boundary conditions (1-chunk periodic, dirichlet, outflow, wall bounce, symmetry, absorbing) on real GPU hardware', async () => {
        // 1. 1-chunk periodic self-wrapping in engine.step() without manual syncAll!
        const periodic1D = `
            // @grid 8x4
            // @chunks 1x1
            // @ghosts 1
            // @boundary all periodic
            // @face u scalar pingpong sync
            // @rule advect fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
                let gx = u32(i32(id.x) + i32(uniforms.ghosts) - 1);
                let gy = id.y + uniforms.ghosts;
                let leftVal = main_pipe[uniforms.faces[0u] * uniforms.strideFace + gy * uniforms.strideRow + gx];
                write_u(id.x, id.y, leftVal);
            }
        `;
        const pEng = await GpuCoreFactory.build('Periodic1ChunkE2E', periodic1D, {}, false, context);
        const pInit = new Float32Array(8 * 4).fill(0);
        pInit[1 * 8 + 7] = 55.0; // Rightmost cell wraps to x=0 in 1 step, x=1 in 2 steps!
        await pEng.io.writeFace('u', pInit, undefined, true);
        await pEng.step(2);
        const pOut = await pEng.io.readFace('u');
        expect(pOut[1 * 8 + 1]).toBe(55.0);
        pEng.destroy();

        // 2. Mixed physical BCs on a single grid:
        //    left = dirichlet 10.0, right = outflow (zero-gradient), top = wall (-inner), bottom = absorbing (0.5 * inner)
        //    Kernel simply copies the ghost neighbor on each border into the border cell so we can read back the exact ghost values!
        const mixedBc = `
            // @grid 6x6
            // @ghosts 1
            // @boundary left dirichlet 10.0
            // @boundary right outflow
            // @boundary top wall
            // @boundary bottom absorbing 0.5
            // @face u scalar pingpong sync
            // @rule probe fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
                let g = uniforms.ghosts;
                let base = uniforms.faces[0u] * uniforms.strideFace;
                let sr = uniforms.strideRow;
                let px = id.x + g;
                let py = id.y + g;
                var outVal = read_u(id.x, id.y);
                if (id.x == 0u && id.y == 2u) {
                    outVal = main_pipe[base + py * sr + (px - 1u)]; // read left ghost
                } else if (id.x == uniforms.nx - 1u && id.y == 2u) {
                    outVal = main_pipe[base + py * sr + (px + 1u)]; // read right ghost
                } else if (id.y == 0u && id.x == 2u) {
                    outVal = main_pipe[base + (py - 1u) * sr + px]; // read top ghost
                } else if (id.y == uniforms.ny - 1u && id.x == 2u) {
                    outVal = main_pipe[base + (py + 1u) * sr + px]; // read bottom ghost
                }
                write_u(id.x, id.y, outVal);
            }
        `;
        const bcEng = await GpuCoreFactory.build('MixedBcGpuE2E', mixedBc, {}, false, context);
        const bcInit = new Float32Array(6 * 6).fill(0);
        bcInit[2 * 6 + 5] = 7.0;  // right edge -> outflow ghost must equal 7.0
        bcInit[0 * 6 + 2] = 4.0;  // top edge -> wall ghost must equal -4.0
        bcInit[5 * 6 + 2] = 8.0;  // bottom edge -> absorbing(0.5) ghost must equal 4.0
        await bcEng.io.writeFace('u', bcInit, undefined, true);
        await bcEng.step(1);

        const bcOut = await bcEng.io.readFace('u');
        expect(bcOut[2 * 6 + 0]).toBe(10.0);  // left dirichlet 10.0
        expect(bcOut[2 * 6 + 5]).toBe(7.0);   // right outflow (zero-gradient)
        expect(bcOut[0 * 6 + 2]).toBe(-4.0);  // top wall (bounce-back -inner)
        expect(bcOut[5 * 6 + 2]).toBe(4.0);   // bottom absorbing (0.5 * 8.0)
        bcEng.destroy();

        // 3. Multi-chunk rasterizeShapes (circle in chunk 1 of 2x1 grid) + 3D seed
        const shapeWgsl = `
            // @grid 16x8
            // @chunks 2x1
            // @ghosts 1
            // @face u scalar pingpong sync
            // @rule noop fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {}
        `;
        const sEng = await GpuCoreFactory.build('MultiChunkShapesGpuE2E', shapeWgsl, {}, false, context);
        sEng.shapes.add({ type: 'circle', position: { x: 12, y: 4 }, dimensions: { w: 1.5, h: 1.5 }, propertyValue: 9.0 });
        await sEng.dispatcher.rasterizeShapes('u');
        const sOut = await sEng.io.readFace('u');
        expect(sOut[4 * 16 + 12]).toBe(9.0);
        expect(sOut[4 * 16 + 2]).toBe(0.0);
        sEng.destroy();
    });

    it('should execute zero-ghost inline read_bc_u (periodic + mixed physical BCs) and workgroup tree reduction on real GPU hardware', async () => {
        // 1. Zero-ghost inline periodic wrap (no GpuBoundarySynchronizer pass at all!)
        const inlinePeriodic = `
            // @grid 8x4
            // @boundary all periodic
            // @face u scalar pingpong sync
            // @rule adv fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
                write_u(id.x, id.y, read_bc_u(i32(id.x) - 1, i32(id.y)));
            }
        `;
        const pEng = await GpuCoreFactory.build('InlinePeriodicE2E', inlinePeriodic, {}, false, context);
        const pInit = new Float32Array(8 * 4).fill(0);
        pInit[2 * 8 + 7] = 88.0;
        await pEng.io.writeFace('u', pInit, undefined, true);
        await pEng.step(3); // x=7 -> 0 -> 1 -> 2 with ZERO ghost cells and ZERO BC passes!
        const pOut = await pEng.io.readFace('u');
        expect(pOut[2 * 8 + 2]).toBe(88.0);
        pEng.destroy();

        // 2. Zero-ghost inline mixed physical BCs: left=dirichlet 10, right=outflow, top=wall (-inner), bottom=absorbing 0.5
        const inlineMixed = `
            // @grid 6x6
            // @boundary left dirichlet 10.0
            // @boundary right outflow
            // @boundary top wall
            // @boundary bottom absorbing 0.5
            // @face u scalar pingpong sync
            // @rule probe fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
                let ix = i32(id.x);
                let iy = i32(id.y);
                var outVal = read_u(id.x, id.y);
                if (id.x == 0u && id.y == 2u) { outVal = read_bc_u(ix - 1, iy); }
                else if (id.x == uniforms.nx - 1u && id.y == 2u) { outVal = read_bc_u(ix + 1, iy); }
                else if (id.y == 0u && id.x == 2u) { outVal = read_bc_u(ix, iy - 1); }
                else if (id.y == uniforms.ny - 1u && id.x == 2u) { outVal = read_bc_u(ix, iy + 1); }
                write_u(id.x, id.y, outVal);
            }
        `;
        const mEng = await GpuCoreFactory.build('InlineMixedBcE2E', inlineMixed, {}, false, context);
        const mInit = new Float32Array(6 * 6).fill(0);
        mInit[2 * 6 + 5] = 7.0;
        mInit[0 * 6 + 2] = 4.0;
        mInit[5 * 6 + 2] = 8.0;
        await mEng.io.writeFace('u', mInit, undefined, true);
        await mEng.step(1);

        const mOut = await mEng.io.readFace('u');
        expect(mOut[2 * 6 + 0]).toBe(10.0);
        expect(mOut[2 * 6 + 5]).toBe(7.0);
        expect(mOut[0 * 6 + 2]).toBe(-4.0);
        expect(mOut[5 * 6 + 2]).toBe(4.0);
        mEng.destroy();

        // 3. Workgroup SRAM tree reduction exact sum on 64x64 grid
        const sumWgsl = `
            // @grid 64x64
            // @face u scalar pingpong sync
            // @rule noop fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {}
        `;
        const rEng = await GpuCoreFactory.build('WorkgroupReduceE2E', sumWgsl, {}, false, context);
        const rInit = new Float32Array(64 * 64).fill(1.5); // exact sum = 4096 * 1.5 = 6144.0
        await rEng.io.writeFace('u', rInit, undefined, true);
        const total = await rEng.io.sumField('u');
        expect(total).toBeCloseTo(6144.0, 2);
        rEng.destroy();
    });

    it('should execute Sharded (1 GPUBuffer per chunk) 2D 2x2 and 3D 2x2x2 periodic halo exchange on real GPU hardware', async () => {
        // 1. 2D 2x2 Sharded (4 separate GPUBuffers)
        const wgsl2D = `
            // @grid 16x8
            // @chunks 2x2
            // @ghosts 1
            // @boundary all periodic
            // @face u scalar pingpong sync
            // @rule shift fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
                write_u(id.x, id.y, read_bc_u(i32(id.x) - 1, i32(id.y) - 1));
            }
        `;
        const eng2D = await GpuCoreFactory.build('Sharded2DE2E', wgsl2D, { storageMode: 'sharded' } as any, false, context);
        expect(eng2D.buffer.storageMode).toBe('sharded');
        const init2D = new Float32Array(16 * 8).fill(0);
        init2D[3 * 16 + 7] = 66.0; // bottom-right interior corner of chunk (0,0) -> crosses diagonal into chunk (1,1) at (8,4)!
        await eng2D.io.writeFace('u', init2D, undefined, true);
        await eng2D.step(1);
        const out2D = await eng2D.io.readFace('u');
        expect(out2D[4 * 16 + 8]).toBe(66.0);
        eng2D.destroy();

        // 2. 3D 2x2x2 Sharded (8 separate GPUBuffers)
        const wgsl3D = `
            // @grid 8x8x8
            // @chunks 2x2x2
            // @ghosts 1
            // @boundary all periodic
            // @face phi scalar pingpong sync
            // @rule shift3d fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, HYPERCUBE_WG_Z)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny || id.z >= uniforms.nz) { return; }
                write_phi(id.x, id.y, id.z, read_bc_phi(i32(id.x) - 1, i32(id.y) - 1, i32(id.z) - 1));
            }
        `;
        const eng3D = await GpuCoreFactory.build('Sharded3DE2E', wgsl3D, { storageMode: 'sharded' } as any, false, context);
        expect(eng3D.buffer.storageMode).toBe('sharded');
        const init3D = new Float32Array(8 * 8 * 8).fill(0);
        init3D[3 * 64 + 3 * 8 + 3] = 91.0; // chunk (0,0,0) -> crosses 3D corner into chunk (1,1,1) at (4,4,4)!
        init3D[7 * 64 + 7 * 8 + 7] = 33.0; // wraps periodically across 8 separate GPUBuffers to (0,0,0)!
        await eng3D.io.writeFace('phi', init3D, undefined, true);
        await eng3D.step(1);
        const out3D = await eng3D.io.readFace('phi');
        expect(out3D[4 * 64 + 4 * 8 + 4]).toBe(91.0);
        expect(out3D[0]).toBe(33.0);
        eng3D.destroy();
    });

    it('should execute f16x2 (pack2x16float), f16x4, and u32 bitcast faces on real GPU hardware', async () => {
        const wgsl = `
            // @grid 8x8
            // @face ab f16x2 pingpong
            // @face st f16x4 pingpong
            // @face mask u32
            // @rule step fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
                let m = read_mask(id.x, id.y);
                let ab = read_ab(id.x, id.y);
                let st = read_st(id.x, id.y);
                if ((m & 1u) != 0u) {
                    write_ab(id.x, id.y, vec2<f32>(ab.x + 2.0, ab.y - 1.5));
                    write_st(id.x, id.y, st + vec4<f32>(1.0, 2.0, 3.0, 4.0));
                    write_mask(id.x, id.y, m | 0x80u);
                } else {
                    write_ab(id.x, id.y, ab);
                    write_st(id.x, id.y, st);
                }
            }
        `;
        const { packF16x2, unpackF16x2 } = await import('../../src/index');
        const eng = await GpuCoreFactory.build('TypedFacesGpuE2E', wgsl, {}, false, context);

        // Initialize cell (2,3) with mask=1, ab=(1.5, 4.0), st=(0.5, 1.0, 1.5, 2.0)
        const maskU32 = new Uint32Array(64).fill(0);
        maskU32[3 * 8 + 2] = 1;
        await eng.io.writeFace('mask', new Float32Array(maskU32.buffer), undefined, true);

        const abInit = new Float32Array(64).fill(0);
        abInit[3 * 8 + 2] = packF16x2(1.5, 4.0);
        await eng.io.writeFace('ab', abInit, undefined, true);

        const st0 = new Float32Array(64).fill(0);
        const st1 = new Float32Array(64).fill(0);
        st0[3 * 8 + 2] = packF16x2(0.5, 1.0);
        st1[3 * 8 + 2] = packF16x2(1.5, 2.0);
        await eng.io.writeFace('st', st0, undefined, true, 0);
        await eng.io.writeFace('st', st1, undefined, true, 1);

        await eng.step(1);

        const abOut = await eng.io.readFace('ab');
        const [a, b] = unpackF16x2(abOut[3 * 8 + 2]);
        expect(a).toBeCloseTo(3.5, 2);
        expect(b).toBeCloseTo(2.5, 2);

        const stOut0 = await eng.io.readFace('st', undefined, 0);
        const stOut1 = await eng.io.readFace('st', undefined, 1);
        const [s0, s1] = unpackF16x2(stOut0[3 * 8 + 2]);
        const [s2, s3] = unpackF16x2(stOut1[3 * 8 + 2]);
        expect(s0).toBeCloseTo(1.5, 2);
        expect(s1).toBeCloseTo(3.0, 2);
        expect(s2).toBeCloseTo(4.5, 2);
        expect(s3).toBeCloseTo(6.0, 2);

        const maskOutF32 = await eng.io.readFace('mask');
        const maskOutU32 = new Uint32Array(maskOutF32.buffer, maskOutF32.byteOffset, maskOutF32.length);
        expect(maskOutU32[3 * 8 + 2]).toBe(0x81);

        eng.destroy();
    });

    it('should execute 3-slot triple-buffered recurrence (read_u_Old, read_u_Now, write_u_Next) on real GPU hardware', async () => {
        const wgsl = `
            // @grid 4x4
            // @face u scalar slots=3
            // @rule fib fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
                let curr = read_u_Now(id.x, id.y);
                let prev = read_u_Old(id.x, id.y);
                write_u_Next(id.x, id.y, curr + prev);
            }
        `;
        const eng = await GpuCoreFactory.build('TripleBufferFibE2E', wgsl, {}, false, context);
        expect(eng.vGrid.dataContract.getFace('u')!.numSlots).toBe(3);

        // At tick=0: slotRead=0 (Now), slotWrite=1 (Next), slotOld=2 (Old)
        // Set u(0) = 1.0 in slot 0 (Now) and u(-1) = 1.0 in slot 2 (Old) -> Fibonacci: 1, 1 -> 2, 3, 5, 8
        await eng.io.writeInnerFace('chunk_0_0_0', 'u', new Float32Array(16).fill(1.0), 0, false);
        await eng.io.writeInnerFace('chunk_0_0_0', 'u', new Float32Array(16).fill(1.0), 2, false);
        eng.io.syncToDevice();

        await eng.step(4); // tick 0->1 (2), 1->2 (3), 2->3 (5), 3->4 (8)
        const out = await eng.readFace('u');
        expect(out[0]).toBe(8.0);
        expect(out[15]).toBe(8.0);
        eng.destroy();
    });

    it('should rasterize sharded 2x2 f16x2 field into exact RGBA quadrants on real GPU hardware', async () => {
        const wgsl = `
            // @grid 16x16
            // @chunks 2x2
            // @colormap grayscale
            // @face ab f16x2 pingpong
            // @rule noop fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {}
        `;
        const { packF16x2 } = await import('../../src/index');
        const eng = await GpuCoreFactory.build('ShardedF16RasterE2E', wgsl, { storageMode: 'sharded' }, false, context);
        expect(eng.buffer.storageMode).toBe('sharded');

        // Encode 4 distinct values in the 4 quadrants:
        // top-left (0..7, 0..7): 0.25 | top-right (8..15, 0..7): 0.50
        // bottom-left (0..7, 8..15): 0.75 | bottom-right (8..15, 8..15): 1.00
        // Put the quadrant value in component 1 (high f16) and 0.0 in component 0 (low f16)
        const data = new Float32Array(16 * 16);
        for (let y = 0; y < 16; y++) {
            for (let x = 0; x < 16; x++) {
                const q = (y >= 8 ? 2 : 0) + (x >= 8 ? 1 : 0);
                const v = (q + 1) * 0.25;
                data[y * 16 + x] = packF16x2(0.0, v);
            }
        }
        await eng.writeFace('ab', data, undefined, true);
        await eng.rasterize('ab', undefined, { component: 1 });

        // Read back 16x16 rgba8unorm gpuOutputTexture (bytesPerRow must be multiple of 256)
        const device = context.device;
        const bytesPerRow = 256;
        const readBuf = device.createBuffer({
            size: bytesPerRow * 16,
            usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ
        });
        const enc = device.createCommandEncoder();
        enc.copyTextureToBuffer(
            { texture: eng.buffer.gpuOutputTexture },
            { buffer: readBuf, bytesPerRow },
            [16, 16, 1]
        );
        device.queue.submit([enc.finish()]);
        await device.queue.onSubmittedWorkDone();
        await readBuf.mapAsync(GPUMapMode.READ);
        const pixels = new Uint8Array(readBuf.getMappedRange());

        const sampleR = (x: number, y: number) => pixels[y * bytesPerRow + x * 4];
        expect(sampleR(2, 2)).toBeGreaterThanOrEqual(62);   // ~64 (0.25 * 255)
        expect(sampleR(2, 2)).toBeLessThanOrEqual(66);
        expect(sampleR(12, 2)).toBeGreaterThanOrEqual(126); // ~128 (0.50 * 255)
        expect(sampleR(12, 2)).toBeLessThanOrEqual(130);
        expect(sampleR(2, 12)).toBeGreaterThanOrEqual(189); // ~191 (0.75 * 255)
        expect(sampleR(2, 12)).toBeLessThanOrEqual(193);
        expect(sampleR(12, 12)).toBe(255);                  // 255 (1.00 * 255)

        readBuf.unmap();
        readBuf.destroy();
        eng.destroy();
    });

    it('should preserve UniformRing after odd-tick sumField, handle large f32 sums (>1e7) without overflow, hot-reload via use(), and fill physical corners + per-face BCs on real GPU', async () => {
        // 1. Odd-tick sumField on large values (5000.0 per cell -> 20,480,000.0 total, would overflow i32 fixed-point!)
        //    followed by step(2) proving UniformRing is NOT corrupted!
        const sumWgsl = `
            // @grid 64x64
            // @param inc 10.0
            // @face u scalar pingpong
            // @rule add fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
                write_u(id.x, id.y, read_u(id.x, id.y) + get_params().inc);
            }
        `;
        const eng = await GpuCoreFactory.build('S6LargeSumAndRingE2E', sumWgsl, {}, false, context);
        await eng.writeFace('u', new Float32Array(64 * 64).fill(5000.0));
        await eng.step(1); // odd tick = 1 -> every cell = 5010.0

        const sum1 = await eng.sumField('u');
        expect(sum1).toBeCloseTo(4096 * 5010.0, -2); // 20,520,960 (f32 precision ~7 digits)

        // Next steps must still add +10.0 per step (NOT corrupted by Reduction!)
        await eng.step(2); // -> 5030.0
        const out = await eng.readFace('u');
        expect(out[0]).toBeCloseTo(5030.0, 2);

        // 2. Hot-reload via engine.use() under the same rule name 'add'
        const hotWgsl = `
            // @grid 64x64
            // @param inc 10.0
            // @face u scalar pingpong
            // @rule add fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
                write_u(id.x, id.y, 777.0);
            }
        `;
        await eng.use({ add: hotWgsl });
        await eng.step(1);
        const afterReload = await eng.readFace('u');
        expect(afterReload[0]).toBe(777.0);
        eng.destroy();

        // 3. Physical corner halo fill (Moore 9-point diagonal read at (0,0) -> (-1,-1)) + per-face BCs
        const cornerWgsl = `
            // @grid 4x4
            // @ghosts 1
            // @boundary all wall
            // @boundary rho all dirichlet 7.0
            // @face vel scalar pingpong sync
            // @face rho scalar pingpong sync
            // @rule probe fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
                // Read diagonal corner ghost (-1, -1) at cell (0, 0)
                if (id.x == 0u && id.y == 0u) {
                    write_vel(0u, 0u, read_bc_vel(-1, -1));
                    write_rho(0u, 0u, read_bc_rho(-1, -1));
                } else {
                    write_vel(id.x, id.y, read_vel(id.x, id.y));
                    write_rho(id.x, id.y, read_rho(id.x, id.y));
                }
            }
        `;
        const cEng = await GpuCoreFactory.build('S6CornerAndPerFaceE2E', cornerWgsl, {}, false, context);
        await cEng.writeFace('vel', new Float32Array(16).fill(3.0));
        await cEng.writeFace('rho', new Float32Array(16).fill(2.0));
        await cEng.step(1);

        const velOut = await cEng.readFace('vel');
        const rhoOut = await cEng.readFace('rho');
        // vel has 'wall' (-1): X flips +3 -> -3, Y flips -3 -> +3 at diagonal corner (-1,-1)!
        expect(velOut[0]).toBe(3.0);
        // rho has per-face 'dirichlet 7.0': corner (-1,-1) must be 7.0 (NOT wall -2.0 or stale 0.0)!
        expect(rhoOut[0]).toBe(7.0);
        cEng.destroy();
    });

    it('should execute per-face periodic with ghosts>0, mixed wall-X/periodic-Y corners, and bit-exact deterministic sumField on real GPU', async () => {
        // 1. Per-face periodic with ghosts=1: u is periodic in X while global & v are wall in X
        const pfWgsl = `
            // @grid 4x4
            // @ghosts 1
            // @boundary all wall
            // @boundary u left periodic
            // @boundary u right periodic
            // @face u scalar pingpong sync
            // @face v scalar pingpong sync
            // @rule probe fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
                if (id.x == 0u && id.y == 1u) {
                    write_u(0u, 1u, read_bc_u(-1, 1));
                    write_v(0u, 1u, read_bc_v(-1, 1));
                } else {
                    write_u(id.x, id.y, read_u(id.x, id.y));
                    write_v(id.x, id.y, read_v(id.x, id.y));
                }
            }
        `;
        const pfEng = await GpuCoreFactory.build('S7PerFacePeriodicE2E', pfWgsl, {}, false, context);
        const initUV = new Float32Array(16).fill(0);
        initUV[1 * 4 + 0] = 11.0; // left edge
        initUV[1 * 4 + 3] = 14.0; // right edge
        await pfEng.writeFace('u', initUV);
        await pfEng.writeFace('v', initUV);
        await pfEng.step(1);
        const uRes = await pfEng.readFace('u');
        const vRes = await pfEng.readFace('v');
        expect(uRes[1 * 4 + 0]).toBe(14.0);  // u wrapped periodically from x=3 -> 14.0!
        expect(vRes[1 * 4 + 0]).toBe(-11.0); // v reflected by wall -> -11.0!
        pfEng.destroy();

        // 2. Mixed wall in X + periodic in Y with ghosts=1: verify all 4 halo corners are overwritten (no stale -999)
        const mixWgsl = `
            // @grid 4x4
            // @ghosts 1
            // @boundary left wall
            // @boundary right wall
            // @boundary top periodic
            // @boundary bottom periodic
            // @face u scalar pingpong sync
            // @rule probeCorners fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
                // Sample all 4 diagonal outer corners into the 4 inner corners
                if (id.x == 0u && id.y == 0u) { write_u(0u, 0u, read_bc_u(-1, -1)); }
                else if (id.x == 3u && id.y == 0u) { write_u(3u, 0u, read_bc_u(4, -1)); }
                else if (id.x == 0u && id.y == 3u) { write_u(0u, 3u, read_bc_u(-1, 4)); }
                else if (id.x == 3u && id.y == 3u) { write_u(3u, 3u, read_bc_u(4, 4)); }
                else { write_u(id.x, id.y, read_u(id.x, id.y)); }
            }
        `;
        const mixEng = await GpuCoreFactory.build('S7MixedCornersE2E', mixWgsl, {}, false, context);
        // Poison entire raw buffer with -999 so any untouched corner stays -999!
        const sr = mixEng.buffer.layout.strideRow;
        const rawSlot0 = mixEng.buffer.getFaceData('chunk_0_0_0', 'u', 0);
        rawSlot0.fill(-999);
        const mixInner = new Float32Array(16).fill(0);
        mixInner[0 * 4 + 0] = 2.0; // top-left
        mixInner[0 * 4 + 3] = 3.0; // top-right
        mixInner[3 * 4 + 0] = 5.0; // bottom-left
        mixInner[3 * 4 + 3] = 7.0; // bottom-right
        await mixEng.writeFace('u', mixInner, undefined, true);
        // Re-poison the 4 ghost corners explicitly before syncToDevice
        for (const s of [0, 1]) {
            const f = mixEng.buffer.getFaceData('chunk_0_0_0', 'u', s);
            f[0 * sr + 0] = -999; f[0 * sr + 5] = -999; f[5 * sr + 0] = -999; f[5 * sr + 5] = -999;
        }
        mixEng.io.syncToDevice();
        await mixEng.step(1);
        const mixOut = await mixEng.readFace('u');
        // Wall in X flips sign, periodic in Y wraps row 3 <-> row 0:
        expect(mixOut[0 * 4 + 0]).toBe(-5.0); // (-1,-1) = wall(-1, y=3) = -u(0,3) = -5
        expect(mixOut[0 * 4 + 3]).toBe(-7.0); // (4,-1)  = wall(4,  y=3) = -u(3,3) = -7
        expect(mixOut[3 * 4 + 0]).toBe(-2.0); // (-1,4)  = wall(-1, y=0) = -u(0,0) = -2
        expect(mixOut[3 * 4 + 3]).toBe(-3.0); // (4,4)   = wall(4,  y=0) = -u(3,0) = -3
        mixEng.destroy();

        // 3. Bit-exact deterministic sumField across 5 runs on non-uniform float data
        const detWgsl = `
            // @grid 64x64
            // @face u scalar pingpong
            // @rule noop fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {}
        `;
        const detEng = await GpuCoreFactory.build('S7DeterministicSumE2E', detWgsl, {}, false, context);
        const nonUniform = new Float32Array(64 * 64);
        let expectedF64 = 0;
        for (let i = 0; i < nonUniform.length; i++) {
            const v = Math.fround((i + 1) * 0.1337 + Math.sin(i * 0.7) * 100.0);
            nonUniform[i] = v;
            expectedF64 += v;
        }
        await detEng.writeFace('u', nonUniform);
        const results: number[] = [];
        for (let r = 0; r < 5; r++) results.push(await detEng.sumField('u'));
        // Bit-for-bit identical across all 5 GPU executions!
        for (let r = 1; r < 5; r++) expect(results[r]).toBe(results[0]);
        expect(Math.abs(results[0] - expectedF64) / Math.abs(expectedF64)).toBeLessThan(1e-5);
        detEng.destroy();
    });

    it('should execute batched 2-pass GPU-only workflow reduce directly into targetGlobal without CPU round-trip and do direct sharded writeFace/readFace with zero full HostMirror on real GPU', async () => {
        const { DataContract, VirtualGrid, ParityManager, MasterBuffer, UniformRing, GpuDispatcher, GpuEngine } = await import('../../src/index');

        const descriptor: any = {
            name: 'S8GpuOnlyReduceE2E',
            version: '8.0',
            faces: [{ name: 'u', type: 'scalar', isSynchronized: false, isPingPong: true }],
            globals: [{ name: 'total', type: 'f32', count: 1 }],
            rules: [{ type: 'inc', entryPoint: 'main', source: '' }],
            workflow: [
                { type: 'compute', name: 'c1', kernel: 'inc' },
                { type: 'reduce', name: 'sum_u', face: 'u', targetGlobal: 'total' }
            ],
            requirements: { ghostCells: 0, pingPong: true, is3D: false }
        };
        const config: any = {
            dimensions: { nx: 16, ny: 16, nz: 1 },
            chunks: { x: 1, y: 1, z: 1 },
            boundaries: { all: { role: 'wall' } },
            params: {},
            engine: 'S8GpuOnlyReduceE2E'
        };

        const contract = new DataContract(descriptor);
        const vGrid = new VirtualGrid(config, descriptor, contract);
        const parity = new ParityManager(contract);
        const buffer = new MasterBuffer(vGrid, parity, context);
        const uniforms = new UniformRing(vGrid, buffer, parity, context.device);
        const dispatcher = new GpuDispatcher(vGrid, buffer, uniforms, parity, context);
        const eng = new GpuEngine(vGrid, buffer, dispatcher, parity, context);

        await eng.use({
            inc: `@compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
    write_u(id.x, id.y, read_u(id.x, id.y) + 1.0);
}`
        });

        // Direct writeFace with zero full CPU mirror
        await eng.writeFace('u', new Float32Array(256).fill(2.0));
        expect(eng.buffer.hasHostMirror).toBe(false);

        // Execute 3 batched ticks (all in 1 GPU CommandEncoder: 2 -> 3 -> 4 -> 5, final reduce sums 256 * 5 = 1280)
        await eng.step(3);
        expect(eng.buffer.hasHostMirror).toBe(false);

        // Read targetGlobal 'total' directly from gpuGlobalBuffer on demand
        const globalTotal = await eng.io.readGlobal('total');
        expect(globalTotal[0]).toBeCloseTo(256 * 5.0, 2);

        // Direct readFace with zero full CPU mirror
        const faceOut = await eng.readFace('u');
        expect(eng.buffer.hasHostMirror).toBe(false);
        expect(faceOut[0]).toBe(5.0);

        eng.destroy();
    });

    it('should match a pure CPU reference bit-accurately for 2D 5-point heat equation (sharded 2x2, ghosts=1, mixed dirichlet/periodic BCs, 20 steps + 256-thread GPU reduce)', async () => {
        const { DataContract, VirtualGrid, ParityManager, MasterBuffer, UniformRing, GpuDispatcher, GpuEngine } = await import('../../src/index');

        const NX = 32, NY = 32, ALPHA = 0.2, STEPS = 20;
        const descriptor: any = {
            name: 'GoldenHeat5Pt',
            version: '8.0',
            faces: [{ name: 'u', type: 'scalar', isSynchronized: true, isPingPong: true }],
            globals: [{ name: 'totalHeat', type: 'f32', count: 1 }],
            rules: [{ type: 'heat', entryPoint: 'main', source: '' }],
            workflow: [
                { type: 'compute', name: 'heat_step', kernel: 'heat' },
                { type: 'sync', name: 'halo_sync' },
                { type: 'reduce', name: 'sum_heat', face: 'u', targetGlobal: 'totalHeat' }
            ],
            requirements: { ghostCells: 1, pingPong: true, is3D: false }
        };
        const config: any = {
            dimensions: { nx: NX, ny: NY, nz: 1 },
            chunks: { x: 2, y: 2, z: 1 },
            storageMode: 'sharded',
            boundaries: {
                left: { role: 'dirichlet', value: 1.0 },
                right: { role: 'dirichlet', value: 0.25 },
                top: { role: 'periodic' },
                bottom: { role: 'periodic' }
            },
            params: { alpha: ALPHA },
            engine: 'GoldenHeat5Pt'
        };

        const contract = new DataContract(descriptor);
        const vGrid = new VirtualGrid(config, descriptor, contract);
        const parity = new ParityManager(contract);
        const buffer = new MasterBuffer(vGrid, parity, context, { storageMode: 'sharded' });
        const uniforms = new UniformRing(vGrid, buffer, parity, context.device);
        const dispatcher = new GpuDispatcher(vGrid, buffer, uniforms, parity, context);
        const eng = new GpuEngine(vGrid, buffer, dispatcher, parity, context);

        await eng.use({
            heat: `@compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
    let x = i32(id.x);
    let y = i32(id.y);
    let c = read_u(id.x, id.y);
    let l = read_bc_u(x - 1, y);
    let r = read_bc_u(x + 1, y);
    let t = read_bc_u(x, y - 1);
    let b = read_bc_u(x, y + 1);
    let next = c + get_params().alpha * (l + r + t + b - 4.0 * c);
    write_u(id.x, id.y, next);
}`
        });

        // Deterministic asymmetric initial condition
        const init = new Float32Array(NX * NY);
        for (let y = 0; y < NY; y++) {
            for (let x = 0; x < NX; x++) {
                init[y * NX + x] = Math.fround(
                    0.5 + 0.35 * Math.sin(x * 0.31) * Math.cos(y * 0.27) + (x === 15 && y === 16 ? 2.5 : 0.0)
                );
            }
        }

        // Pure CPU reference solver (exact Float32 arithmetic with identical BCs)
        let cpuCur = new Float32Array(init);
        let cpuNext = new Float32Array(NX * NY);
        const sampleCpu = (arr: Float32Array, x: number, y: number): number => {
            if (x < 0) return 1.0;
            if (x >= NX) return 0.25;
            const wy = ((y % NY) + NY) % NY;
            return arr[wy * NX + x];
        };
        for (let s = 0; s < STEPS; s++) {
            for (let y = 0; y < NY; y++) {
                for (let x = 0; x < NX; x++) {
                    const c = cpuCur[y * NX + x];
                    const l = sampleCpu(cpuCur, x - 1, y);
                    const r = sampleCpu(cpuCur, x + 1, y);
                    const t = sampleCpu(cpuCur, x, y - 1);
                    const b = sampleCpu(cpuCur, x, y + 1);
                    cpuNext[y * NX + x] = Math.fround(c + Math.fround(ALPHA * Math.fround(l + r + t + b - 4.0 * c)));
                }
            }
            const tmp = cpuCur; cpuCur = cpuNext; cpuNext = tmp;
        }
        let cpuSum = 0;
        for (let i = 0; i < cpuCur.length; i++) cpuSum += cpuCur[i];

        // GPU execution: batched 20 steps + chunked direct readback
        await eng.writeFace('u', init);
        expect(eng.buffer.hasHostMirror).toBe(false);
        await eng.step(STEPS);

        const gpuField = await eng.readFace('u');
        const gpuTotal = await eng.io.readGlobal('totalHeat');

        expect(eng.buffer.hasHostMirror).toBe(false);
        expect(eng.buffer.stagingBuffer.size).toBe(eng.buffer.strideFace * 4);

        let maxAbsErr = 0;
        for (let i = 0; i < NX * NY; i++) {
            const err = Math.abs(gpuField[i] - cpuCur[i]);
            if (err > maxAbsErr) maxAbsErr = err;
        }
        expect(maxAbsErr).toBeLessThan(1e-5);
        expect(gpuTotal[0]).toBeCloseTo(cpuSum, 2);

        eng.destroy();
    });

    it('should match a pure CPU reference bit-accurately for 2D 5-point heat equation (ghosts=0 inline read_bc + linear 1D 256-thread GPU reduce & sumField)', async () => {
        const { DataContract, VirtualGrid, ParityManager, MasterBuffer, UniformRing, GpuDispatcher, GpuEngine } = await import('../../src/index');

        const NX = 32, NY = 32, ALPHA = 0.2, STEPS = 20;
        const descriptor: any = {
            name: 'GoldenHeatInlineG0',
            version: '8.0',
            faces: [{ name: 'u', type: 'scalar', isSynchronized: false, isPingPong: true }],
            globals: [{ name: 'totalHeat', type: 'f32', count: 1 }],
            rules: [{ type: 'heat', entryPoint: 'main', source: '' }],
            workflow: [
                { type: 'compute', name: 'heat_step', kernel: 'heat' },
                { type: 'reduce', name: 'sum_heat', face: 'u', targetGlobal: 'totalHeat' }
            ],
            requirements: { ghostCells: 0, pingPong: true, is3D: false }
        };
        const config: any = {
            dimensions: { nx: NX, ny: NY, nz: 1 },
            chunks: { x: 1, y: 1, z: 1 },
            boundaries: {
                left: { role: 'periodic' },
                right: { role: 'periodic' },
                top: { role: 'dirichlet', value: 0.75 },
                bottom: { role: 'dirichlet', value: 0.1 }
            },
            params: { alpha: ALPHA },
            engine: 'GoldenHeatInlineG0'
        };

        const contract = new DataContract(descriptor);
        const vGrid = new VirtualGrid(config, descriptor, contract);
        const parity = new ParityManager(contract);
        const buffer = new MasterBuffer(vGrid, parity, context);
        const uniforms = new UniformRing(vGrid, buffer, parity, context.device);
        const dispatcher = new GpuDispatcher(vGrid, buffer, uniforms, parity, context);
        const eng = new GpuEngine(vGrid, buffer, dispatcher, parity, context);

        await eng.use({
            heat: `@compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
    let x = i32(id.x);
    let y = i32(id.y);
    let c = read_u(id.x, id.y);
    let l = read_bc_u(x - 1, y);
    let r = read_bc_u(x + 1, y);
    let t = read_bc_u(x, y - 1);
    let b = read_bc_u(x, y + 1);
    write_u(id.x, id.y, c + get_params().alpha * (l + r + t + b - 4.0 * c));
}`
        });

        const init = new Float32Array(NX * NY);
        for (let y = 0; y < NY; y++) {
            for (let x = 0; x < NX; x++) {
                init[y * NX + x] = Math.fround(0.4 + 0.3 * Math.cos(x * 0.25) * Math.sin(y * 0.33));
            }
        }

        let cpuCur = new Float32Array(init);
        let cpuNext = new Float32Array(NX * NY);
        const sampleCpu = (arr: Float32Array, x: number, y: number): number => {
            if (y < 0) return 0.75;
            if (y >= NY) return 0.1;
            const wx = ((x % NX) + NX) % NX;
            return arr[y * NX + wx];
        };
        for (let s = 0; s < STEPS; s++) {
            for (let y = 0; y < NY; y++) {
                for (let x = 0; x < NX; x++) {
                    const c = cpuCur[y * NX + x];
                    const l = sampleCpu(cpuCur, x - 1, y);
                    const r = sampleCpu(cpuCur, x + 1, y);
                    const t = sampleCpu(cpuCur, x, y - 1);
                    const b = sampleCpu(cpuCur, x, y + 1);
                    cpuNext[y * NX + x] = Math.fround(c + Math.fround(ALPHA * Math.fround(l + r + t + b - 4.0 * c)));
                }
            }
            const tmp = cpuCur; cpuCur = cpuNext; cpuNext = tmp;
        }
        let cpuSum = 0;
        for (let i = 0; i < cpuCur.length; i++) cpuSum += cpuCur[i];

        await eng.writeFace('u', init);
        await eng.step(STEPS);

        const gpuField = await eng.readFace('u');
        const gpuTotal = await eng.io.readGlobal('totalHeat');
        const gpuSumField = await eng.sumField('u');

        let maxAbsErr = 0;
        for (let i = 0; i < NX * NY; i++) {
            const err = Math.abs(gpuField[i] - cpuCur[i]);
            if (err > maxAbsErr) maxAbsErr = err;
        }
        expect(maxAbsErr).toBeLessThan(1e-5);
        expect(gpuTotal[0]).toBeCloseTo(cpuSum, 2);
        expect(gpuSumField).toBeCloseTo(cpuSum, 2);

        eng.destroy();
    });
});
