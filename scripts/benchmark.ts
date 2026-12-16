import { GpuCoreFactory, HypercubeGPUContext } from '../src/index.js';

interface BenchResult {
    name: string;
    grid: string;
    steps: number;
    elapsedMs: number;
    mlups: number;
    vramBwGBs: number;
    note?: string;
}

async function runBench(
    context: HypercubeGPUContext,
    name: string,
    wgsl: string,
    cells: number,
    steps: number,
    gridLabel: string,
    batched: boolean = true,
    warmupSteps: number = 8,
    bytesPerCellStep: number = 8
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
    const vramBwGBs = (cells * bytesPerCellStep * steps) / (elapsedMs * 1e6);
    return { name, grid: gridLabel, steps, elapsedMs, mlups, vramBwGBs };
}

async function runReductionBench(context: HypercubeGPUContext): Promise<void> {
    const device = context.device;

    const benchGrid = async (N: number, label: string, iters: number) => {
        const cells = N * N;
        const bytes = cells * 4;
        const baseWgsl = `
            // @grid ${N}x${N}
            // @face u scalar
            // @global total f32 1
            // @rule noop fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {}
        `;
        const engine = await GpuCoreFactory.build(`BenchReduce_${N}`, baseWgsl, {}, false, context);
        // Initialize on GPU to avoid slow CPU allocation on 67M cells
        await engine.dispatcher.dispatchOneShot(`
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
                write_u(id.x, id.y, 1.0);
            }
        `, `init_reduce_${N}`);
        await device.queue.onSubmittedWorkDone();

        // Reference baseline: expert hand-written raw WebGPU 2-pass partials tree (no atomics, deterministic)
        const elemsPerWg = 256 * 8;
        const numWgs = Math.ceil(cells / elemsPerWg);
        const wgX = Math.min(numWgs, 65535);
        const wgY = Math.ceil(numWgs / 65535);
        const rawTwoPassCode = `
            @group(0) @binding(0) var<storage, read> src: array<f32>;
            @group(0) @binding(1) var<storage, read_write> partials: array<f32>;
            var<workgroup> sdata: array<f32, 256>;
            @compute @workgroup_size(256, 1, 1)
            fn pass1(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
                let wgIdx = wgid.y * nwg.x + wgid.x;
                let base = wgIdx * ${elemsPerWg}u + lid.x;
                var acc: f32 = 0.0;
                for (var k: u32 = 0u; k < 8u; k = k + 1u) {
                    let idx = base + k * 256u;
                    if (idx < ${cells}u) { acc += src[idx]; }
                }
                sdata[lid.x] = acc;
                workgroupBarrier();
                for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
                    if (lid.x < s) { sdata[lid.x] += sdata[lid.x + s]; }
                    workgroupBarrier();
                }
                if (lid.x == 0u) { partials[wgIdx] = sdata[0u]; }
            }
            @compute @workgroup_size(256, 1, 1)
            fn pass2(@builtin(local_invocation_id) lid: vec3<u32>) {
                var acc: f32 = 0.0;
                var i: u32 = lid.x;
                while (i < ${wgX * wgY}u) {
                    acc += partials[i];
                    i += 256u;
                }
                sdata[lid.x] = acc;
                workgroupBarrier();
                for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
                    if (lid.x < s) { sdata[lid.x] += sdata[lid.x + s]; }
                    workgroupBarrier();
                }
                if (lid.x == 0u) { partials[0u] = sdata[0u]; }
            }
        `;
        const rawMod = device.createShaderModule({ code: rawTwoPassCode });
        const rawP1 = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: rawMod, entryPoint: 'pass1' } });
        const rawP2 = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: rawMod, entryPoint: 'pass2' } });
        const partialsBuf = device.createBuffer({
            size: Math.max(16, wgX * wgY * 4),
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC
        });
        const stagingBuf = device.createBuffer({
            size: 16,
            usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST
        });
        const chunkSlice = engine.buffer.getChunkBuffer(0);
        const bg1 = device.createBindGroup({
            layout: rawP1.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: chunkSlice.buffer, offset: chunkSlice.offset, size: bytes } },
                { binding: 1, resource: { buffer: partialsBuf } }
            ]
        });
        const bg2 = device.createBindGroup({
            layout: rawP2.getBindGroupLayout(0),
            entries: [{ binding: 1, resource: { buffer: partialsBuf } }]
        });

        const runRawReadback = async (): Promise<number> => {
            const enc = device.createCommandEncoder();
            const p1 = enc.beginComputePass();
            p1.setPipeline(rawP1); p1.setBindGroup(0, bg1); p1.dispatchWorkgroups(wgX, wgY, 1); p1.end();
            const p2 = enc.beginComputePass();
            p2.setPipeline(rawP2); p2.setBindGroup(0, bg2); p2.dispatchWorkgroups(1, 1, 1); p2.end();
            enc.copyBufferToBuffer(partialsBuf, 0, stagingBuf, 0, 4);
            device.queue.submit([enc.finish()]);
            await stagingBuf.mapAsync(GPUMapMode.READ, 0, 4);
            const val = new Float32Array(stagingBuf.getMappedRange(0, 4))[0];
            stagingBuf.unmap();
            return val;
        };

        // Hypercube in-loop 2-pass GPU-only reduction (pre-compiled bindGroups, zero CPU round-trip)
        const { Reduction } = await import('../src/mechanics/Reduction.js');
        const sumSpec = Reduction.buildDefaultSumKernel(engine.vGrid, engine.buffer, 'u');
        const compiledGpuReduce = await engine.dispatcher.prepareGpuReduce(sumSpec.source, 'total', sumSpec.dispatch);

        // Warmup & verify exactness
        const refRaw = await runRawReadback();
        const refSum = await engine.io.sumField('u');
        const encCheck = device.createCommandEncoder();
        Reduction.recordGpuReduce(encCheck, compiledGpuReduce, 0);
        device.queue.submit([encCheck.finish()]);
        await device.queue.onSubmittedWorkDone();
        const refGpu = (await engine.readGlobal('total'))[0];
        if (Math.abs(refRaw - cells) > cells * 1e-4 || Math.abs(refSum - cells) > 1 || Math.abs(refGpu - cells) > cells * 1e-4) {
            throw new Error(`Reduction mismatch on ${N}x${N}: raw=${refRaw}, sumField=${refSum}, gpuReduce=${refGpu}, expected=${cells}`);
        }

        // 1) Pure GPU batched throughput (zero readback latency — isolates VRAM bandwidth)
        const tRawGpu0 = performance.now();
        {
            const enc = device.createCommandEncoder();
            for (let i = 0; i < iters; i++) {
                const p1 = enc.beginComputePass();
                p1.setPipeline(rawP1); p1.setBindGroup(0, bg1); p1.dispatchWorkgroups(wgX, wgY, 1); p1.end();
                const p2 = enc.beginComputePass();
                p2.setPipeline(rawP2); p2.setBindGroup(0, bg2); p2.dispatchWorkgroups(1, 1, 1); p2.end();
            }
            device.queue.submit([enc.finish()]);
            await device.queue.onSubmittedWorkDone();
        }
        const rawGpuMs = (performance.now() - tRawGpu0) / iters;

        const tHcGpu0 = performance.now();
        {
            const enc = device.createCommandEncoder();
            for (let i = 0; i < iters; i++) {
                Reduction.recordGpuReduce(enc, compiledGpuReduce, 0);
            }
            device.queue.submit([enc.finish()]);
            await device.queue.onSubmittedWorkDone();
        }
        const hcGpuMs = (performance.now() - tHcGpu0) / iters;

        // 2) On-demand host readback (launch + PCIe mapAsync latency included)
        const tRawRb0 = performance.now();
        for (let i = 0; i < iters; i++) await runRawReadback();
        const rawRbMs = (performance.now() - tRawRb0) / iters;

        const tSumRb0 = performance.now();
        for (let i = 0; i < iters; i++) await engine.io.sumField('u');
        const sumRbMs = (performance.now() - tSumRb0) / iters;

        compiledGpuReduce.dispose();
        partialsBuf.destroy();
        stagingBuf.destroy();
        engine.destroy();

        const bw = (ms: number) => ((bytes / (ms * 1e6))).toFixed(1).padStart(6);
        console.log(`\nGPU Reduction — ${label} (${(bytes / (1024 * 1024)).toFixed(0)} MiB, avg of ${iters} runs)`);
        console.log('─'.repeat(104));
        console.log(`  [GPU-only batched]  2-pass raw WGSL partials (reference) : ${rawGpuMs.toFixed(3).padStart(7)} ms  (${bw(rawGpuMs)} GB/s)`);
        console.log(`  [GPU-only batched]  Hypercube 2-pass in-loop GPU reduce  : ${hcGpuMs.toFixed(3).padStart(7)} ms  (${bw(hcGpuMs)} GB/s, ${(rawGpuMs / hcGpuMs).toFixed(2)}x vs raw)`);
        console.log(`  [Incl. readback]    2-pass raw WGSL partials (reference) : ${rawRbMs.toFixed(3).padStart(7)} ms  (${bw(rawRbMs)} GB/s)`);
        console.log(`  [Incl. readback]    Hypercube sumField (2-pass GPU, 16B) : ${sumRbMs.toFixed(3).padStart(7)} ms  (${bw(sumRbMs)} GB/s, ${(rawRbMs / sumRbMs).toFixed(2)}x vs raw)`);
        console.log('─'.repeat(104));
    };

    await benchGrid(1024, '1024x1024 = 1.05M cells (latency-dominated)', 20);
    await benchGrid(8192, '8192x8192 = 67.1M cells (bandwidth-dominated)', 10);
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
    // f16x2: 8 bytes/cell actual VRAM traffic (1 u32 read + 1 u32 write for 2 packed f16 scalars = 16 B/cell f32-equivalent)
    const f16Res = await runBench(context, '2D STREAM f16x2 (2x packed)', wgslBigF16x2, CELLS_BIG, STEPS_BIG, `${NBIG}x${NBIG}x2`, true, 4, 8);
    results.push({ ...f16Res, mlups: f16Res.mlups * 2, note: `f32-eq: ${(f16Res.vramBwGBs * 2).toFixed(1)} GB/s` });
    results.push(await runBench(context, '3D 7-pt Inline SATURATION (P4)', wgsl3DInline, CELLS_3D, STEPS_3D, `${N3D}x${N3D}x${N3D}`, true, 4));

    console.log('\nHypercube GPU Core — Native WebGPU Benchmark (Post High-ROI Optimizations)');
    console.log('─'.repeat(112));
    console.log(
        'Scenario'.padEnd(40) +
        'Grid'.padEnd(14) +
        'Steps'.padStart(7) +
        'Time (ms)'.padStart(11) +
        'MLUPS'.padStart(11) +
        'VRAM GB/s'.padStart(11) +
        '  Notes'
    );
    console.log('─'.repeat(112));
    for (const r of results) {
        console.log(
            r.name.padEnd(40) +
            r.grid.padEnd(14) +
            String(r.steps).padStart(7) +
            r.elapsedMs.toFixed(2).padStart(11) +
            r.mlups.toFixed(1).padStart(11) +
            r.vramBwGBs.toFixed(2).padStart(11) +
            (r.note ? `  ${r.note}` : '')
        );
    }
    console.log('─'.repeat(112));

    await runReductionBench(context);

    context.destroy();
}

main().catch(err => {
    console.error(err);
    process.exit(1);
});
