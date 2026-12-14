import { describe, it, expect, beforeAll, afterAll } from 'vitest';
import {
    HypercubeGPUContext,
    GpuCoreFactory,
    DataContract,
    VirtualGrid,
    ParityManager,
    MasterBuffer,
    UniformRing,
    GpuDispatcher,
    GpuEngine,
    packF16x2,
    unpackF16x2
} from '../../src/index';

const isNativeGpu = process.env.HYPERCUBE_USE_NATIVE === 'true';

/**
 * Dedicated Golden GPU vs CPU Reference Suite (Real Native WebGPU / Dawn).
 * Run with: npm run test:golden  (or npm run test:gpu)
 *
 * Verifies real compiled WGSL shaders end-to-end against pure CPU reference solvers:
 * 1. 2D 5-point heat equation (sharded 2x2, ghosts=1, mixed dirichlet/periodic) + 256-thread GPU reduce
 * 2. 2D 5-point heat equation (ghosts=0 inline read_bc, periodic/dirichlet) + 1D linear 256-thread reduce & sumField
 * 3. 3D 7-point heat equation (16x16x16, ghosts=0 inline read_bc periodic) + 3D sumField
 * 4. 2D coupled f16x2 packed faces (32x32, pack2x16float) vs CPU Float16 reference
 * 5. 3D > 2 GB sharded auto-selection (512x512x512, 2 ping-pong f32 faces = 2.32 GB VRAM) + 3D halo + sumField
 */
describe.skipIf(!isNativeGpu)('Golden GPU vs CPU Reference Suite (Real Native WebGPU)', () => {
    let context: HypercubeGPUContext;

    beforeAll(async () => {
        context = new HypercubeGPUContext();
        await context.initialize();
        if (context.isMock) {
            throw new Error('[Golden GPU] Native WebGPU adapter unavailable — refusing to pass on mock.');
        }
    });

    afterAll(() => {
        context?.device?.destroy();
    });

    it('1. 2D 5-point heat equation (sharded 2x2, ghosts=1, dirichlet X + periodic Y, 20 steps + 256-thread GPU reduce) matches CPU reference', async () => {
        const NX = 32, NY = 32, ALPHA = 0.2, STEPS = 20;
        const descriptor: any = {
            name: 'Golden2DHalo',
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
            engine: 'Golden2DHalo'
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
    let x = i32(id.x); let y = i32(id.y);
    let c = read_u(id.x, id.y);
    let n = read_bc_u(x - 1, y) + read_bc_u(x + 1, y) + read_bc_u(x, y - 1) + read_bc_u(x, y + 1);
    write_u(id.x, id.y, c + get_params().alpha * (n - 4.0 * c));
}`
        });

        const init = new Float32Array(NX * NY);
        for (let y = 0; y < NY; y++) {
            for (let x = 0; x < NX; x++) {
                init[y * NX + x] = Math.fround(0.5 + 0.35 * Math.sin(x * 0.31) * Math.cos(y * 0.27) + (x === 15 && y === 16 ? 2.5 : 0.0));
            }
        }

        let cpuCur = new Float32Array(init);
        let cpuNext = new Float32Array(NX * NY);
        const sampleCpu = (arr: Float32Array, x: number, y: number): number => {
            if (x < 0) return 1.0;
            if (x >= NX) return 0.25;
            return arr[(((y % NY) + NY) % NY) * NX + x];
        };
        for (let s = 0; s < STEPS; s++) {
            for (let y = 0; y < NY; y++) {
                for (let x = 0; x < NX; x++) {
                    const c = cpuCur[y * NX + x];
                    const n = sampleCpu(cpuCur, x - 1, y) + sampleCpu(cpuCur, x + 1, y) + sampleCpu(cpuCur, x, y - 1) + sampleCpu(cpuCur, x, y + 1);
                    cpuNext[y * NX + x] = Math.fround(c + Math.fround(ALPHA * Math.fround(n - 4.0 * c)));
                }
            }
            [cpuCur, cpuNext] = [cpuNext, cpuCur];
        }
        let cpuSum = 0;
        for (let i = 0; i < cpuCur.length; i++) cpuSum += cpuCur[i];

        await eng.writeFace('u', init);
        await eng.step(STEPS);
        const gpuField = await eng.readFace('u');
        const gpuTotal = await eng.io.readGlobal('totalHeat');

        expect(eng.buffer.hasHostMirror).toBe(false);
        expect(eng.buffer.stagingBuffer.size).toBe(eng.buffer.strideFace * 4);

        let maxAbsErr = 0;
        for (let i = 0; i < NX * NY; i++) maxAbsErr = Math.max(maxAbsErr, Math.abs(gpuField[i] - cpuCur[i]));
        expect(maxAbsErr).toBeLessThan(1e-5);
        expect(gpuTotal[0]).toBeCloseTo(cpuSum, 2);

        eng.destroy();
    });

    it('2. 2D 5-point heat equation (ghosts=0 inline read_bc, periodic X + dirichlet Y, 20 steps + 1D linear 256-thread reduce & sumField) matches CPU reference', async () => {
        const NX = 32, NY = 32, ALPHA = 0.2, STEPS = 20;
        const descriptor: any = {
            name: 'Golden2DInline',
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
            engine: 'Golden2DInline'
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
    let x = i32(id.x); let y = i32(id.y);
    let c = read_u(id.x, id.y);
    let n = read_bc_u(x - 1, y) + read_bc_u(x + 1, y) + read_bc_u(x, y - 1) + read_bc_u(x, y + 1);
    write_u(id.x, id.y, c + get_params().alpha * (n - 4.0 * c));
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
            return arr[y * NX + (((x % NX) + NX) % NX)];
        };
        for (let s = 0; s < STEPS; s++) {
            for (let y = 0; y < NY; y++) {
                for (let x = 0; x < NX; x++) {
                    const c = cpuCur[y * NX + x];
                    const n = sampleCpu(cpuCur, x - 1, y) + sampleCpu(cpuCur, x + 1, y) + sampleCpu(cpuCur, x, y - 1) + sampleCpu(cpuCur, x, y + 1);
                    cpuNext[y * NX + x] = Math.fround(c + Math.fround(ALPHA * Math.fround(n - 4.0 * c)));
                }
            }
            [cpuCur, cpuNext] = [cpuNext, cpuCur];
        }
        let cpuSum = 0;
        for (let i = 0; i < cpuCur.length; i++) cpuSum += cpuCur[i];

        await eng.writeFace('u', init);
        await eng.step(STEPS);
        const gpuField = await eng.readFace('u');
        const gpuTotal = await eng.io.readGlobal('totalHeat');
        const gpuSumField = await eng.sumField('u');

        let maxAbsErr = 0;
        for (let i = 0; i < NX * NY; i++) maxAbsErr = Math.max(maxAbsErr, Math.abs(gpuField[i] - cpuCur[i]));
        expect(maxAbsErr).toBeLessThan(1e-5);
        expect(gpuTotal[0]).toBeCloseTo(cpuSum, 2);
        expect(gpuSumField).toBeCloseTo(cpuSum, 2);

        eng.destroy();
    });

    it('3. 3D 7-point heat equation (16x16x16, ghosts=0 inline periodic, 10 steps + 3D sumField) matches CPU reference', async () => {
        const N = 16, N2 = N * N, ALPHA = 0.1, STEPS = 10;
        const src = `
            // @grid 16x16x16
            // @ghosts 0
            // @boundary all periodic
            // @face u scalar pingpong
            // @param alpha 0.1
            // @rule heat3d fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, HYPERCUBE_WG_Z)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny || id.z >= uniforms.nz) { return; }
                let x = i32(id.x); let y = i32(id.y); let z = i32(id.z);
                let c = read_u(id.x, id.y, id.z);
                let n = read_bc_u(x-1,y,z) + read_bc_u(x+1,y,z)
                      + read_bc_u(x,y-1,z) + read_bc_u(x,y+1,z)
                      + read_bc_u(x,y,z-1) + read_bc_u(x,y,z+1);
                write_u(id.x, id.y, id.z, c + get_params().alpha * (n - 6.0 * c));
            }
        `;
        const eng = await GpuCoreFactory.build('Golden3DHeat', src, {}, false, context);
        const init = new Float32Array(N * N * N);
        for (let z = 0; z < N; z++) {
            for (let y = 0; y < N; y++) {
                for (let x = 0; x < N; x++) {
                    init[z * N2 + y * N + x] = Math.fround(1.0 + 0.5 * Math.sin(x * 0.4) * Math.cos(y * 0.3) * Math.sin(z * 0.5 + 0.2));
                }
            }
        }

        let cpuCur = new Float32Array(init);
        let cpuNext = new Float32Array(init.length);
        const w = (v: number) => (v + N) % N;
        for (let s = 0; s < STEPS; s++) {
            for (let z = 0; z < N; z++) {
                for (let y = 0; y < N; y++) {
                    for (let x = 0; x < N; x++) {
                        const i = z * N2 + y * N + x;
                        const c = cpuCur[i];
                        const n = cpuCur[z * N2 + y * N + w(x - 1)] + cpuCur[z * N2 + y * N + w(x + 1)]
                                + cpuCur[z * N2 + w(y - 1) * N + x] + cpuCur[z * N2 + w(y + 1) * N + x]
                                + cpuCur[w(z - 1) * N2 + y * N + x] + cpuCur[w(z + 1) * N2 + y * N + x];
                        cpuNext[i] = Math.fround(c + Math.fround(ALPHA * Math.fround(n - 6.0 * c)));
                    }
                }
            }
            [cpuCur, cpuNext] = [cpuNext, cpuCur];
        }
        let cpuSum = 0;
        for (let i = 0; i < cpuCur.length; i++) cpuSum += cpuCur[i];

        await eng.writeFace('u', init);
        await eng.step(STEPS);
        const gpuField = await eng.readFace('u');
        const gpuSum = await eng.sumField('u');

        let maxAbsErr = 0;
        for (let i = 0; i < init.length; i++) maxAbsErr = Math.max(maxAbsErr, Math.abs(gpuField[i] - cpuCur[i]));
        expect(maxAbsErr).toBeLessThan(1e-5);
        expect(gpuSum).toBeCloseTo(cpuSum, 1);

        eng.destroy();
    });

    it('4. 2D coupled f16x2 packed faces (32x32, 10 steps) matches CPU Float16 reference', async () => {
        const NX = 32, NY = 32, STEPS = 10;
        const src = `
            // @grid 32x32
            // @ghosts 0
            // @boundary all periodic
            // @face uv f16x2 pingpong
            // @rule step fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
                let x = i32(id.x); let y = i32(id.y);
                let c = read_uv(id.x, id.y);
                let n = (read_bc_uv(x-1,y) + read_bc_uv(x+1,y) + read_bc_uv(x,y-1) + read_bc_uv(x,y+1)) * 0.25;
                let nextU = c.x + 0.2 * (n.x - c.x);
                let nextV = c.y + 0.1 * (c.x - c.y);
                write_uv(id.x, id.y, vec2<f32>(nextU, nextV));
            }
        `;
        const eng = await GpuCoreFactory.build('GoldenF16x2', src, {}, false, context);
        const initPairs = new Float32Array(NX * NY * 2);
        const packedInit = new Float32Array(NX * NY);
        for (let i = 0; i < NX * NY; i++) {
            const u = Math.fround(0.5 + 0.4 * Math.sin(i * 0.13));
            const v = Math.fround(0.2 + 0.3 * Math.cos(i * 0.07));
            packedInit[i] = packF16x2(u, v);
            const [qu, qv] = unpackF16x2(packedInit[i]);
            initPairs[i * 2] = qu;
            initPairs[i * 2 + 1] = qv;
        }

        let cpuCur = new Float32Array(initPairs);
        let cpuNext = new Float32Array(initPairs.length);
        const wx = (x: number) => (x + NX) % NX;
        const wy = (y: number) => (y + NY) % NY;
        for (let s = 0; s < STEPS; s++) {
            for (let y = 0; y < NY; y++) {
                for (let x = 0; x < NX; x++) {
                    const idx = y * NX + x;
                    const cx = cpuCur[idx * 2], cy = cpuCur[idx * 2 + 1];
                    const avgX = 0.25 * (
                        cpuCur[(y * NX + wx(x - 1)) * 2] + cpuCur[(y * NX + wx(x + 1)) * 2] +
                        cpuCur[(wy(y - 1) * NX + x) * 2] + cpuCur[(wy(y + 1) * NX + x) * 2]
                    );
                    const nu = cx + 0.2 * (avgX - cx);
                    const nv = cy + 0.1 * (cx - cy);
                    const [qu, qv] = unpackF16x2(packF16x2(nu, nv));
                    cpuNext[idx * 2] = qu;
                    cpuNext[idx * 2 + 1] = qv;
                }
            }
            [cpuCur, cpuNext] = [cpuNext, cpuCur];
        }

        await eng.writeFace('uv', packedInit);
        await eng.step(STEPS);
        const gpuPacked = await eng.readFace('uv');

        let maxErr = 0;
        for (let i = 0; i < NX * NY; i++) {
            const [gu, gv] = unpackF16x2(gpuPacked[i]);
            maxErr = Math.max(maxErr, Math.abs(gu - cpuCur[i * 2]), Math.abs(gv - cpuCur[i * 2 + 1]));
        }
        // f16 ULP at 0.5 is 2^-11 = 0.000488; allow <= 10 ULPs across 10 coupled steps (FMA / RTZ vs RNE)
        expect(maxErr).toBeLessThan(5e-3);

        eng.destroy();
    });

    it('5. 3D > 2 GB sharded simulation (512x512x512, 2 ping-pong f32 faces = 2.32 GB VRAM) auto-shards, executes 3D halo + exact sumField with zero HostMirror', async () => {
        if ((context.device.limits.maxStorageBufferBindingSize || 0) < 300 * 1024 * 1024) return;

        const src = `
            // @grid 512x512x512
            // @chunks 2x2x2
            // @ghosts 1
            // @boundary all periodic
            // @face u scalar pingpong sync
            // @face v scalar pingpong sync
            // @rule step fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, HYPERCUBE_WG_Z)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny || id.z >= uniforms.nz) { return; }
                let x = i32(id.x); let y = i32(id.y); let z = i32(id.z);
                let c = read_u(id.x, id.y, id.z);
                let n = read_bc_u(x-1,y,z) + read_bc_u(x+1,y,z)
                      + read_bc_u(x,y-1,z) + read_bc_u(x,y+1,z)
                      + read_bc_u(x,y,z-1) + read_bc_u(x,y,z+1);
                write_u(id.x, id.y, id.z, c + 0.1 * (n - 6.0 * c) + 1.0);
                write_v(id.x, id.y, id.z, read_v(id.x, id.y, id.z) + 2.0);
            }
        `;

        const eng = await GpuCoreFactory.build('Golden3D_Over2GB', src, { storageMode: 'auto' }, false, context);
        expect(eng.buffer.storageMode).toBe('sharded');
        expect(eng.buffer.layout.standardByteLength).toBeGreaterThan(2 * 1024 * 1024 * 1024);
        expect(eng.buffer.hasHostMirror).toBe(false);

        await eng.step(2);
        await context.device.queue.onSubmittedWorkDone();

        const sumU = await eng.sumField('u');
        expect(sumU).toBe(512 * 512 * 512 * 2);
        expect(eng.buffer.hasHostMirror).toBe(false);

        eng.destroy();
    });
});
