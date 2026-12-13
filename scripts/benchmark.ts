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

    const wgsl2DGlobal = `
        // @grid ${N2D}x${N2D}
        // @ghosts 1
        // @face u scalar pingpong sync
        // @rule lap fn main
        @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
        fn main(@builtin(global_invocation_id) id: vec3<u32>) {
            if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
            let x = id.x;
            let y = id.y;
            let c = read_u(x, y);
            let s = read_u(x + 1u, y) + read_u(x - 1u, y) + read_u(x, y + 1u) + read_u(x, y - 1u);
            write_u(x, y, c + 0.1 * (s - 4.0 * c));
        }
    `;

    const wgsl2DTiled = `
        // @grid ${N2D}x${N2D}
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

    const N3D = 64;
    const CELLS_3D = N3D * N3D * N3D;
    const STEPS_3D = 64;

    const wgsl3DGlobal = `
        // @grid ${N3D}x${N3D}x${N3D}
        // @ghosts 1
        // @face u scalar pingpong sync
        // @rule lap3d fn main
        @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, HYPERCUBE_WG_Z)
        fn main(@builtin(global_invocation_id) id: vec3<u32>) {
            if (id.x >= uniforms.nx || id.y >= uniforms.ny || id.z >= uniforms.nz) { return; }
            let c = read_u(id.x, id.y, id.z);
            let s = read_u(id.x + 1u, id.y, id.z) + read_u(id.x - 1u, id.y, id.z)
                  + read_u(id.x, id.y + 1u, id.z) + read_u(id.x, id.y - 1u, id.z)
                  + read_u(id.x, id.y, id.z + 1u) + read_u(id.x, id.y, id.z - 1u);
            write_u(id.x, id.y, id.z, c + 0.05 * (s - 6.0 * c));
        }
    `;

    const wgsl3DTiled = `
        // @grid ${N3D}x${N3D}x${N3D}
        // @ghosts 1
        // @face u scalar pingpong sync
        // @tile u 1
        // @rule lap3d fn main
        @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, HYPERCUBE_WG_Z)
        fn main(
            @builtin(global_invocation_id) gid: vec3<u32>,
            @builtin(local_invocation_id) lid: vec3<u32>
        ) {
            load_tile_u(lid, gid);
            if (gid.x >= uniforms.nx || gid.y >= uniforms.ny || gid.z >= uniforms.nz) { return; }
            let c = read_tile_u(lid, 0, 0, 0);
            let s = read_tile_u(lid, 1, 0, 0) + read_tile_u(lid, -1, 0, 0)
                  + read_tile_u(lid, 0, 1, 0) + read_tile_u(lid, 0, -1, 0)
                  + read_tile_u(lid, 0, 0, 1) + read_tile_u(lid, 0, 0, -1);
            write_u(gid.x, gid.y, gid.z, c + 0.05 * (s - 6.0 * c));
        }
    `;

    const wgsl2D25PtGlobal = `
        // @grid ${N2D}x${N2D}
        // @ghosts 2
        // @face u scalar pingpong sync
        // @rule blur5x5 fn main
        @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
        fn main(@builtin(global_invocation_id) id: vec3<u32>) {
            if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
            let gx = i32(id.x) + i32(uniforms.ghosts);
            let gy = i32(id.y) + i32(uniforms.ghosts);
            let base = uniforms.faces[0u] * uniforms.strideFace;
            var acc = 0.0;
            for (var dy = -2; dy <= 2; dy = dy + 1) {
                let rowOff = base + u32(gy + dy) * uniforms.strideRow;
                for (var dx = -2; dx <= 2; dx = dx + 1) {
                    acc = acc + main_pipe[rowOff + u32(gx + dx)];
                }
            }
            write_u(id.x, id.y, acc * 0.04);
        }
    `;

    const wgsl2D25PtTiled = `
        // @grid ${N2D}x${N2D}
        // @ghosts 2
        // @face u scalar pingpong sync
        // @tile u 2
        // @rule blur5x5 fn main
        @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
        fn main(
            @builtin(global_invocation_id) gid: vec3<u32>,
            @builtin(local_invocation_id) lid: vec3<u32>
        ) {
            load_tile_u(lid.xy, gid.xy);
            if (gid.x >= uniforms.nx || gid.y >= uniforms.ny) { return; }
            var acc = 0.0;
            for (var dy = -2; dy <= 2; dy = dy + 1) {
                for (var dx = -2; dx <= 2; dx = dx + 1) {
                    acc = acc + read_tile_u(lid.xy, dx, dy);
                }
            }
            write_u(gid.x, gid.y, acc * 0.04);
        }
    `;

    results.push(await runBench(context, '2D 5-pt Global (Unbatched 1/submit)', wgsl2DGlobal, CELLS_2D, STEPS_2D, `${N2D}x${N2D}`, false));
    results.push(await runBench(context, '2D 5-pt Global (Batched P1)', wgsl2DGlobal, CELLS_2D, STEPS_2D, `${N2D}x${N2D}`, true));
    results.push(await runBench(context, '2D 5-pt @tile SRAM (Batched P1+P3)', wgsl2DTiled, CELLS_2D, STEPS_2D, `${N2D}x${N2D}`, true));
    results.push(await runBench(context, '2D 25-pt 5x5 Global (Batched P1)', wgsl2D25PtGlobal, CELLS_2D, STEPS_2D, `${N2D}x${N2D}`, true));
    results.push(await runBench(context, '2D 25-pt 5x5 @tile SRAM (P1+P3)', wgsl2D25PtTiled, CELLS_2D, STEPS_2D, `${N2D}x${N2D}`, true));
    results.push(await runBench(context, '2D Scale vec4 (Batched P1+P3)', wgsl2DVec4, CELLS_2D, STEPS_2D, `${N2D}x${N2D}`, true));
    results.push(await runBench(context, '3D 7-pt Global (Batched P1+P4)', wgsl3DGlobal, CELLS_3D, STEPS_3D, `${N3D}x${N3D}x${N3D}`, true));
    results.push(await runBench(context, '3D 7-pt @tile SRAM (Batched P1+P3+P4)', wgsl3DTiled, CELLS_3D, STEPS_3D, `${N3D}x${N3D}x${N3D}`, true));

    console.log('\nHypercube GPU Core — Native WebGPU Benchmark');
    console.log('─'.repeat(92));
    console.log(
        'Scenario'.padEnd(40) +
        'Grid'.padEnd(12) +
        'Steps'.padStart(7) +
        'Time (ms)'.padStart(11) +
        'MLUPS'.padStart(11) +
        'Eff. GB/s'.padStart(11)
    );
    console.log('─'.repeat(92));
    for (const r of results) {
        console.log(
            r.name.padEnd(40) +
            r.grid.padEnd(12) +
            String(r.steps).padStart(7) +
            r.elapsedMs.toFixed(2).padStart(11) +
            r.mlups.toFixed(1).padStart(11) +
            r.effBwGBs.toFixed(2).padStart(11)
        );
    }
    console.log('─'.repeat(92));

    context.destroy();
}

main().catch(err => {
    console.error(err);
    process.exit(1);
});
