import { GpuCoreFactory, HypercubeGPUContext } from '../src/index.js';

interface BenchResult {
    name: string;
    grid: string;
    steps: number;
    elapsedMs: number;
    mlups: number;
    effBwGBs: number;
}

async function runBench(
    context: HypercubeGPUContext,
    name: string,
    wgsl: string,
    cells: number,
    steps: number,
    gridLabel: string,
    batched: boolean = true,
    warmupSteps: number = 8
): Promise<BenchResult> {
    const engine = await GpuCoreFactory.build(`Bench_${name.replace(/[^a-zA-Z0-9]/g, '_')}`, wgsl, {}, false, context);
    const init = new Float32Array(cells).fill(1.0);
    await engine.io.writeFace('u', init, undefined, true);

    // Warmup
    await engine.step(warmupSteps);
    await context.device.queue.onSubmittedWorkDone();

    // Measure
    const t0 = performance.now();
    if (batched) {
        await engine.step(steps);
    } else {
        for (let i = 0; i < steps; i++) {
            await engine.step(1);
        }
    }
    await context.device.queue.onSubmittedWorkDone();
    const elapsedMs = performance.now() - t0;

    engine.destroy();

    const mlups = (cells * steps) / (elapsedMs * 1000);
    // Ideal minimum DRAM traffic per cell update: 1 f32 read + 1 f32 write = 8 bytes
    const effBwGBs = (cells * 8 * steps) / (elapsedMs * 1e6);
    return { name, grid: gridLabel, steps, elapsedMs, mlups, effBwGBs };
}

async function runReductionBench(context: HypercubeGPUContext): Promise<void> {
    const N = 1024;
    const cells = N * N;
    const baseWgsl = `
        // @grid ${N}x${N}
        // @face u scalar pingpong sync
        // @rule noop fn main
        @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
        fn main(@builtin(global_invocation_id) id: vec3<u32>) {}
    `;
    const engine = await GpuCoreFactory.build('BenchReduce', baseWgsl, {}, false, context);
    await engine.io.writeFace('u', new Float32Array(cells).fill(1.0), undefined, true);

    const naiveSrc = `
        @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
        fn main(@builtin(global_invocation_id) id: vec3<u32>) {
            if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
            atomicAdd_reduction(0u, read_u(id.x, id.y), uniforms.params[7u]);
        }
    `;

    // Warmup both
    await engine.io.reduceField('u', naiveSrc);
    await engine.io.sumField('u');

    const iters = 10;
    const tNaive0 = performance.now();
    for (let i = 0; i < iters; i++) await engine.io.reduceField('u', naiveSrc);
    const naiveMs = (performance.now() - tNaive0) / iters;

    const tTree0 = performance.now();
    for (let i = 0; i < iters; i++) await engine.io.sumField('u');
    const treeMs = (performance.now() - tTree0) / iters;

    engine.destroy();

    console.log('\nGPU Reduction Benchmark (1024x1024 = 1.05M cells, avg of 10 runs incl. readback)');
    console.log('─'.repeat(92));
    console.log(`  Naive per-thread atomicAdd_reduction : ${naiveMs.toFixed(2)} ms`);
    console.log(`  Workgroup SRAM tree workgroupReduceAdd: ${treeMs.toFixed(2)} ms  (${(naiveMs / treeMs).toFixed(2)}x speedup)`);
    console.log('─'.repeat(92));
}

async function main() {
    process.env.HYPERCUBE_USE_NATIVE = 'true';
    const context = new HypercubeGPUContext();
    await context.initialize();

    if (context.isMock) {
        console.error('[BENCH] Native WebGPU unavailable (running in mock mode). Aborting.');
        process.exit(1);
    }

    const results: BenchResult[] = [];
    const N2D = 512;
    const CELLS_2D = N2D * N2D;
    const STEPS_2D = 128;

    const wgsl2DGhostPass = `
        // @grid ${N2D}x${N2D}
        // @ghosts 1
        // @boundary all periodic
        // @face u scalar pingpong sync
        // @rule lap fn main
        @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
        fn main(@builtin(global_invocation_id) id: vec3<u32>) {
            if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
            let ix = i32(id.x);
            let iy = i32(id.y);
            let c = read_u(id.x, id.y);
            let s = read_bc_u(ix + 1, iy) + read_bc_u(ix - 1, iy) + read_bc_u(ix, iy + 1) + read_bc_u(ix, iy - 1);
            write_u(id.x, id.y, c + 0.1 * (s - 4.0 * c));
        }
    `;

    const wgsl2DInline = `
        // @grid ${N2D}x${N2D}
        // @boundary all periodic
        // @face u scalar pingpong sync
        // @rule lap fn main
        @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
        fn main(@builtin(global_invocation_id) id: vec3<u32>) {
            if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
            let ix = i32(id.x);
            let iy = i32(id.y);
            let c = read_u(id.x, id.y);
            let s = read_bc_u(ix + 1, iy) + read_bc_u(ix - 1, iy) + read_bc_u(ix, iy + 1) + read_bc_u(ix, iy - 1);
            write_u(id.x, id.y, c + 0.1 * (s - 4.0 * c));
        }
    `;

    const wgsl2DTiledZeroGhost = `
        // @grid ${N2D}x${N2D}
        // @boundary all periodic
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
            let c = read_tile_u(lid.xy, 0, 0);
            let s = read_tile_u(lid.xy, 1, 0) + read_tile_u(lid.xy, -1, 0)
                  + read_tile_u(lid.xy, 0, 1) + read_tile_u(lid.xy, 0, -1);
            write_u(gid.x, gid.y, c + 0.1 * (s - 4.0 * c));
        }
    `;

    const wgsl2DVec4 = `
        // @grid ${N2D}x${N2D}
        // @face u scalar pingpong sync
        // @rule scale4 fn main
        @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
        fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
            let x = gid.x * 4u;
            let y = gid.y;
            if (x + 3u >= uniforms.nx || y >= uniforms.ny) { return; }
            let v = read4_u(x, y);
            write4_u(x, y, v * 0.999 + vec4<f32>(0.001));
        }
    `;

    // Large grid VRAM saturation: 2048x2048 (4.19M cells, 16 MB/slot > L2 cache)
    const NBIG = 2048;
    const CELLS_BIG = NBIG * NBIG;
    const STEPS_BIG = 64;

    const wgslBigInline = `
        // @grid ${NBIG}x${NBIG}
        // @boundary all periodic
        // @face u scalar pingpong sync
        // @rule lap fn main
        @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
        fn main(@builtin(global_invocation_id) id: vec3<u32>) {
            if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
            let ix = i32(id.x);
            let iy = i32(id.y);
            let c = read_u(id.x, id.y);
            let s = read_bc_u(ix + 1, iy) + read_bc_u(ix - 1, iy) + read_bc_u(ix, iy + 1) + read_bc_u(ix, iy - 1);
            write_u(id.x, id.y, c + 0.1 * (s - 4.0 * c));
        }
    `;

    const wgslBigVec4 = `
        // @grid ${NBIG}x${NBIG}
        // @face u scalar pingpong sync
        // @rule stream4 fn main
        @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
        fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
            let x = gid.x * 4u;
            let y = gid.y;
            if (x + 3u >= uniforms.nx || y >= uniforms.ny) { return; }
            let v = read4_u(x, y);
            write4_u(x, y, v * 0.999 + vec4<f32>(0.001));
        }
    `;

    const wgslBigF16x2 = `
        // @grid ${NBIG}x${NBIG}
        // @face u f16x2 pingpong sync
        // @rule stream_f16x2 fn main
        @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
        fn main(@builtin(global_invocation_id) id: vec3<u32>) {
            if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
            let v = read_u(id.x, id.y);
            write_u(id.x, id.y, v * 0.999 + vec2<f32>(0.001, 0.002));
        }
    `;

    // 3D Large grid: 128x128x128 (2.1M voxels, 8.4 MB/slot)
    const N3D = 128;
    const CELLS_3D = N3D * N3D * N3D;
    const STEPS_3D = 32;

    const wgsl3DInline = `
        // @grid ${N3D}x${N3D}x${N3D}
        // @boundary all periodic
        // @face u scalar pingpong sync
        // @rule lap3d fn main
        @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, HYPERCUBE_WG_Z)
        fn main(@builtin(global_invocation_id) id: vec3<u32>) {
            if (id.x >= uniforms.nx || id.y >= uniforms.ny || id.z >= uniforms.nz) { return; }
            let ix = i32(id.x);
            let iy = i32(id.y);
            let iz = i32(id.z);
            let c = read_u(id.x, id.y, id.z);
            let s = read_bc_u(ix + 1, iy, iz) + read_bc_u(ix - 1, iy, iz)
                  + read_bc_u(ix, iy + 1, iz) + read_bc_u(ix, iy - 1, iz)
                  + read_bc_u(ix, iy, iz + 1) + read_bc_u(ix, iy, iz - 1);
            write_u(id.x, id.y, id.z, c + 0.05 * (s - 6.0 * c));
        }
    `;

    results.push(await runBench(context, '2D 5-pt Ghost-Pass (Unbatched)', wgsl2DGhostPass, CELLS_2D, STEPS_2D, `${N2D}x${N2D}`, false));
    results.push(await runBench(context, '2D 5-pt Ghost-Pass (Batched)', wgsl2DGhostPass, CELLS_2D, STEPS_2D, `${N2D}x${N2D}`, true));
    results.push(await runBench(context, '2D 5-pt Inline read_bc (Zero-Pass)', wgsl2DInline, CELLS_2D, STEPS_2D, `${N2D}x${N2D}`, true));
    results.push(await runBench(context, '2D 5-pt @tile Zero-Ghost', wgsl2DTiledZeroGhost, CELLS_2D, STEPS_2D, `${N2D}x${N2D}`, true));
    results.push(await runBench(context, '2D Scale vec4', wgsl2DVec4, CELLS_2D, STEPS_2D, `${N2D}x${N2D}`, true));
    results.push(await runBench(context, '2D 5-pt Inline SATURATION', wgslBigInline, CELLS_BIG, STEPS_BIG, `${NBIG}x${NBIG}`, true, 4));
    results.push(await runBench(context, '2D STREAM vec4 SATURATION', wgslBigVec4, CELLS_BIG, STEPS_BIG, `${NBIG}x${NBIG}`, true, 4));
    // f16x2 updates 2 scalars per cell (2 * CELLS_BIG effective scalar updates in 1/2 the VRAM!)
    const f16Res = await runBench(context, '2D STREAM f16x2 (2x packed, eff f32)', wgslBigF16x2, CELLS_BIG, STEPS_BIG, `${NBIG}x${NBIG}x2`, true, 4);
    results.push({ ...f16Res, mlups: f16Res.mlups * 2, effBwGBs: f16Res.effBwGBs * 2 });
    results.push(await runBench(context, '3D 7-pt Inline SATURATION (P4)', wgsl3DInline, CELLS_3D, STEPS_3D, `${N3D}x${N3D}x${N3D}`, true, 4));

    console.log('\nHypercube GPU Core — Native WebGPU Benchmark (Post High-ROI Optimizations)');
    console.log('─'.repeat(94));
    console.log(
        'Scenario'.padEnd(40) +
        'Grid'.padEnd(14) +
        'Steps'.padStart(7) +
        'Time (ms)'.padStart(11) +
        'MLUPS'.padStart(11) +
        'Eff. GB/s'.padStart(11)
    );
    console.log('─'.repeat(94));
    for (const r of results) {
        console.log(
            r.name.padEnd(40) +
            r.grid.padEnd(14) +
            String(r.steps).padStart(7) +
            r.elapsedMs.toFixed(2).padStart(11) +
            r.mlups.toFixed(1).padStart(11) +
            r.effBwGBs.toFixed(2).padStart(11)
        );
    }
    console.log('─'.repeat(94));

    await runReductionBench(context);

    context.destroy();
}

main().catch(err => {
    console.error(err);
    process.exit(1);
});
