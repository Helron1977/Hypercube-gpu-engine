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
import { SessionManager } from '../../mcp/SessionManager';

const isNativeGpu = process.env.HYPERCUBE_USE_NATIVE === 'true';

/**
 * Dedicated Golden GPU vs CPU Reference Suite (Real Native WebGPU / Dawn).
 * Run with: npm run test:golden  (or npm run test:gpu)
 *
 * Verifies real compiled WGSL shaders end-to-end against pure CPU reference solvers:
 * 1. 2D 5-point heat (sharded 2x2, ghosts=1, dirichlet X + periodic Y, ODD 21 steps + 256-thread GPU reduce)
 * 2. 2D 5-point heat (ghosts=0 inline read_bc, periodic X + dirichlet Y, ODD 19 steps + 1D linear reduce & sumField)
 * 3. 3D 7-point heat (16x16x16, ghosts=0 inline periodic, ODD 11 steps + 3D sumField)
 * 4. 2D coupled f16x2 packed faces (32x32, ODD 11 steps) vs CPU IEEE-754 Float16 reference
 * 5. 3D > 2 GB auto-sharded (512^3, 2 ping-pong f32 faces = 2.32 GB VRAM, ghosts=1, ODD 3 steps):
 *    non-uniform compact 7-pt diffusion across all 8 chunk boundaries (x/y/z = 255<->256),
 *    64 boundary-straddling voxels verified cell-by-cell vs CPU + non-integer float sumField vs f64 CPU
 * 6. Non-integer random float reduction (256x256 mixed-sign floats): 2-pass GPU reduce & sumField vs f64 CPU + same-GPU determinism
 * 7. Physical boundary roles (wall, neumann, symmetry, absorbing) + ghosts=2 + uneven 2x2 chunks (25x19) over ODD 5 steps vs CPU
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

    it('1. 2D 5-point heat (sharded 2x2, ghosts=1, dirichlet X + periodic Y, ODD 21 steps + 256-thread GPU reduce) matches CPU reference', async () => {
        const NX = 32, NY = 32, ALPHA = 0.2, STEPS = 21;
        const descriptor: any = {
            name: 'Golden2DHaloOdd',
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
            engine: 'Golden2DHaloOdd'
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
        expect(eng.parityManager.currentTick % 2).toBe(1);

        const gpuField = await eng.readFace('u');
        const gpuTotal = await eng.io.readGlobal('totalHeat');

        expect(eng.buffer.hasHostMirror).toBe(false);
        expect(eng.buffer.stagingBuffer.size).toBe(eng.buffer.strideFace * 4);

        let maxAbsErr = 0;
        for (let i = 0; i < NX * NY; i++) maxAbsErr = Math.max(maxAbsErr, Math.abs(gpuField[i] - cpuCur[i]));
        expect(maxAbsErr).toBeLessThan(1e-5);
        expect(Math.abs(gpuTotal[0] - cpuSum) / Math.abs(cpuSum)).toBeLessThan(1e-5);

        eng.destroy();
    });

    it('2. 2D 5-point heat (ghosts=0 inline read_bc, periodic X + dirichlet Y, ODD 19 steps + 1D linear reduce & sumField) matches CPU reference', async () => {
        const NX = 32, NY = 32, ALPHA = 0.2, STEPS = 19;
        const descriptor: any = {
            name: 'Golden2DInlineOdd',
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
            engine: 'Golden2DInlineOdd'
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
        expect(eng.parityManager.currentTick % 2).toBe(1);

        const gpuField = await eng.readFace('u');
        const gpuTotal = await eng.io.readGlobal('totalHeat');
        const gpuSumField = await eng.sumField('u');

        let maxAbsErr = 0;
        for (let i = 0; i < NX * NY; i++) maxAbsErr = Math.max(maxAbsErr, Math.abs(gpuField[i] - cpuCur[i]));
        expect(maxAbsErr).toBeLessThan(1e-5);
        expect(Math.abs(gpuTotal[0] - cpuSum) / Math.abs(cpuSum)).toBeLessThan(1e-5);
        expect(Math.abs(gpuSumField - cpuSum) / Math.abs(cpuSum)).toBeLessThan(1e-6);

        eng.destroy();
    });

    it('3. 3D 7-point heat (16x16x16, ghosts=0 inline periodic, ODD 11 steps + 3D sumField) matches CPU reference', async () => {
        const N = 16, N2 = N * N, ALPHA = 0.1, STEPS = 11;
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
        const eng = await GpuCoreFactory.build('Golden3DHeatOdd', src, {}, false, context);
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
        expect(Math.abs(gpuSum - cpuSum) / Math.abs(cpuSum)).toBeLessThan(1e-6);

        eng.destroy();
    });

    it('4. 2D coupled f16x2 packed faces (32x32, ODD 101 steps) matches CPU IEEE-754 RNE reference with zero RTZ drift', async () => {
        const NX = 32, NY = 32, STEPS = 101;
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
        const eng = await GpuCoreFactory.build('GoldenF16x2Odd101', src, {}, false, context);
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
                    const avgX = Math.fround(0.25 * (
                        cpuCur[(y * NX + wx(x - 1)) * 2] + cpuCur[(y * NX + wx(x + 1)) * 2] +
                        cpuCur[(wy(y - 1) * NX + x) * 2] + cpuCur[(wy(y + 1) * NX + x) * 2]
                    ));
                    const nu = Math.fround(cx + Math.fround(0.2 * Math.fround(avgX - cx)));
                    const nv = Math.fround(cy + Math.fround(0.1 * Math.fround(cx - cy)));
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
        // With explicit IEEE-754 RNE pre-rounding (_hc_pack_f16x2_rne), RTZ drift is eliminated even over 101 steps!
        expect(maxErr).toBeLessThan(1e-3);

        eng.destroy();
    });

    it('5. 3D > 2 GB auto-sharded (512^3, 2.32 GB VRAM, ghosts=1, ODD 3 steps): non-uniform 7-pt diffusion across all 8 chunk seams AND 3D domain periodic wrap (x=511<->0) matches CPU & f64 sum', async (ctx) => {
        if ((context.device.limits.maxStorageBufferBindingSize || 0) < 300 * 1024 * 1024) {
            ctx.skip();
            return;
        }

        const STEPS = 3; // odd step count!
        const ALPHA = 0.1;
        // Box A: center 8-chunk corner [250..261]^3 (straddles x/y/z = 255 <-> 256)
        // Box B: domain periodic X seam gx in [508..511] U [0..3], gy/gz in [250..261] (straddles x = 511 <-> 0 AND y/z = 255 <-> 256)
        const BOX_MIN = 246, BOX_SIZE = 20;

        const descriptor: any = {
            name: 'Golden3DOver2GBHalo',
            version: '8.0',
            faces: [
                { name: 'u', type: 'scalar', isSynchronized: true, isPingPong: true },
                { name: 'v', type: 'scalar', isSynchronized: false, isPingPong: true }
            ],
            globals: [
                { name: 'probeCenter', type: 'f32', count: 64 },
                { name: 'probePeriodic', type: 'f32', count: 64 }
            ],
            rules: [{ type: 'heat3d', entryPoint: 'main', source: '' }],
            requirements: { ghostCells: 1, pingPong: true, is3D: true }
        };
        const config: any = {
            dimensions: { nx: 512, ny: 512, nz: 512 },
            chunks: { x: 2, y: 2, z: 2 },
            storageMode: 'auto',
            boundaries: { all: { role: 'periodic' } },
            params: { alpha: ALPHA },
            engine: 'Golden3DOver2GBHalo'
        };

        const contract = new DataContract(descriptor);
        const vGrid = new VirtualGrid(config, descriptor, contract);
        const parity = new ParityManager(contract);
        const buffer = new MasterBuffer(vGrid, parity, context, { storageMode: 'auto' });
        const uniforms = new UniformRing(vGrid, buffer, parity, context.device);
        const dispatcher = new GpuDispatcher(vGrid, buffer, uniforms, parity, context);
        const eng = new GpuEngine(vGrid, buffer, dispatcher, parity, context);

        expect(eng.buffer.storageMode).toBe('sharded');
        expect(eng.buffer.layout.standardByteLength).toBeGreaterThan(2 * 1024 * 1024 * 1024);
        expect(eng.buffer.hasHostMirror).toBe(false);

        // GPU one-shot init (automatically sets ghostsDirty = true!)
        const initWgsl = `@compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, HYPERCUBE_WG_Z)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= uniforms.nx || id.y >= uniforms.ny || id.z >= uniforms.nz) { return; }
    let gx = id.x + uniforms.offsetX;
    let gy = id.y + uniforms.offsetY;
    let gz = id.z + uniforms.offsetZ;
    var val = 0.0;
    if (gx >= 250u && gx <= 261u && gy >= 250u && gy <= 261u && gz >= 250u && gz <= 261u) {
        let fx = f32(gx - 250u); let fy = f32(gy - 250u); let fz = f32(gz - 250u);
        val = 1.5 + 0.7 * sin(fx * 0.73 + 0.1) + 0.5 * cos(fy * 0.61 - 0.2) + 0.4 * sin(fz * 0.53 + 0.3);
    } else if ((gx >= 508u || gx <= 3u) && gy >= 250u && gy <= 261u && gz >= 250u && gz <= 261u) {
        let lx = select(gx + 4u, gx - 508u, gx >= 508u);
        let fx = f32(lx); let fy = f32(gy - 250u); let fz = f32(gz - 250u);
        val = 2.0 + 0.6 * cos(fx * 0.81 + 0.2) + 0.4 * sin(fy * 0.49) - 0.3 * cos(fz * 0.57);
    }
    write_u_T0(id.x, id.y, id.z, val);
    write_u_T1(id.x, id.y, id.z, val);
}`;
        await eng.dispatcher.dispatchOneShot(initWgsl, 'init_impulse');
        // No manual ghostsDirty = true needed: dispatchOneShot marks ghosts dirty automatically!

        await eng.use({
            heat3d: `@compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, HYPERCUBE_WG_Z)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= uniforms.nx || id.y >= uniforms.ny || id.z >= uniforms.nz) { return; }
    let x = i32(id.x); let y = i32(id.y); let z = i32(id.z);
    let c = read_u(id.x, id.y, id.z);
    let n = read_bc_u(x-1,y,z) + read_bc_u(x+1,y,z)
          + read_bc_u(x,y-1,z) + read_bc_u(x,y+1,z)
          + read_bc_u(x,y,z-1) + read_bc_u(x,y,z+1);
    write_u(id.x, id.y, id.z, c + get_params().alpha * (n - 6.0 * c));
}`
        });

        await eng.step(STEPS);
        expect(eng.parityManager.currentTick).toBe(STEPS);
        expect(eng.buffer.hasHostMirror).toBe(false);

        const probeWgsl = `@compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, HYPERCUBE_WG_Z)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= uniforms.nx || id.y >= uniforms.ny || id.z >= uniforms.nz) { return; }
    let gx = id.x + uniforms.offsetX;
    let gy = id.y + uniforms.offsetY;
    let gz = id.z + uniforms.offsetZ;
    if (gx >= 254u && gx <= 257u && gy >= 254u && gy <= 257u && gz >= 254u && gz <= 257u) {
        let idx = (gz - 254u) * 16u + (gy - 254u) * 4u + (gx - 254u);
        write_global_probeCenter(idx, read_u(id.x, id.y, id.z));
    }
    if ((gx >= 510u || gx <= 1u) && gy >= 254u && gy <= 257u && gz >= 254u && gz <= 257u) {
        let px = select(gx + 2u, gx - 510u, gx >= 510u);
        let idx = (gz - 254u) * 16u + (gy - 254u) * 4u + px;
        write_global_probePeriodic(idx, read_u(id.x, id.y, id.z));
    }
}`;
        await eng.dispatcher.dispatchOneShot(probeWgsl, 'probe_8chunk_and_periodic');
        const gpuCenter = await eng.io.readGlobal('probeCenter');
        const gpuPeriodic = await eng.io.readGlobal('probePeriodic');
        const gpuSum = await eng.sumField('u');

        // Pure CPU reference for Box A (center) and Box B (periodic x=511<->0 seam)
        const S = BOX_SIZE, S2 = S * S;
        const solveBox = (initFn: (lx: number, ly: number, lz: number) => number) => {
            let cur = new Float32Array(S * S * S);
            let next = new Float32Array(S * S * S);
            for (let z = 0; z < S; z++) for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
                cur[z * S2 + y * S + x] = initFn(x, y, z);
            }
            for (let s = 0; s < STEPS; s++) {
                next.fill(0);
                for (let z = 1; z < S - 1; z++) for (let y = 1; y < S - 1; y++) for (let x = 1; x < S - 1; x++) {
                    const i = z * S2 + y * S + x;
                    const c = cur[i];
                    const n = cur[i - 1] + cur[i + 1] + cur[i - S] + cur[i + S] + cur[i - S2] + cur[i + S2];
                    next[i] = Math.fround(c + Math.fround(ALPHA * Math.fround(n - 6.0 * c)));
                }
                [cur, next] = [next, cur];
            }
            return cur;
        };

        // Box A: gx = BOX_MIN + lx
        const cpuA = solveBox((lx, ly, lz) => {
            const gx = BOX_MIN + lx, gy = BOX_MIN + ly, gz = BOX_MIN + lz;
            if (gx >= 250 && gx <= 261 && gy >= 250 && gy <= 261 && gz >= 250 && gz <= 261) {
                const fx = gx - 250, fy = gy - 250, fz = gz - 250;
                return Math.fround(1.5 + 0.7 * Math.sin(fx * 0.73 + 0.1) + 0.5 * Math.cos(fy * 0.61 - 0.2) + 0.4 * Math.sin(fz * 0.53 + 0.3));
            }
            return 0;
        });
        // Box B: wrapped gx = (502 + lx) % 512 -> seam 511<->0 is at lx = 9<->10; impulse lx in [6..13] (508..511, 0..3)
        const cpuB = solveBox((lx, ly, lz) => {
            const gy = BOX_MIN + ly, gz = BOX_MIN + lz;
            if (lx >= 6 && lx <= 13 && gy >= 250 && gy <= 261 && gz >= 250 && gz <= 261) {
                const fx = lx - 6, fy = gy - 250, fz = gz - 250;
                return Math.fround(2.0 + 0.6 * Math.cos(fx * 0.81 + 0.2) + 0.4 * Math.sin(fy * 0.49) - 0.3 * Math.cos(fz * 0.57));
            }
            return 0;
        });

        let cpuSumF64 = 0;
        for (let i = 0; i < cpuA.length; i++) cpuSumF64 += cpuA[i] + cpuB[i];

        let maxErrCenter = 0, maxErrPeriodic = 0;
        for (let dz = 0; dz < 4; dz++) {
            for (let dy = 0; dy < 4; dy++) {
                for (let dx = 0; dx < 4; dx++) {
                    const pIdx = dz * 16 + dy * 4 + dx;
                    const cIdxA = (254 + dz - BOX_MIN) * S2 + (254 + dy - BOX_MIN) * S + (254 + dx - BOX_MIN);
                    // Probe B: px=0..3 corresponds to gx=510,511,0,1 -> lx=8,9,10,11
                    const cIdxB = (254 + dz - BOX_MIN) * S2 + (254 + dy - BOX_MIN) * S + (8 + dx);
                    maxErrCenter = Math.max(maxErrCenter, Math.abs(gpuCenter[pIdx] - cpuA[cIdxA]));
                    maxErrPeriodic = Math.max(maxErrPeriodic, Math.abs(gpuPeriodic[pIdx] - cpuB[cIdxB]));
                }
            }
        }
        expect(maxErrCenter).toBeLessThan(1e-5);
        expect(maxErrPeriodic).toBeLessThan(1e-5);
        expect(Math.abs(gpuSum - cpuSumF64) / Math.abs(cpuSumF64)).toBeLessThan(1e-5);
        expect(eng.buffer.hasHostMirror).toBe(false);

        eng.destroy();
    });

    it('6. Non-integer random float reduction (256x256 mixed-sign): 2-pass GPU reduce & sumField match f64 CPU and are bit-exact on same GPU', async () => {
        const NX = 256, NY = 256, N = NX * NY;
        const descriptor: any = {
            name: 'GoldenRandomReduce',
            version: '8.0',
            faces: [{ name: 'u', type: 'scalar', isSynchronized: false, isPingPong: false }],
            globals: [{ name: 'total', type: 'f32', count: 1 }],
            rules: [{ type: 'noop', entryPoint: 'main', source: '' }],
            workflow: [{ type: 'reduce', name: 'sum_u', face: 'u', targetGlobal: 'total' }],
            requirements: { ghostCells: 0, pingPong: false, is3D: false }
        };
        const config: any = {
            dimensions: { nx: NX, ny: NY, nz: 1 },
            chunks: { x: 1, y: 1, z: 1 },
            boundaries: { all: { role: 'wall' } },
            params: {},
            engine: 'GoldenRandomReduce'
        };

        const contract = new DataContract(descriptor);
        const vGrid = new VirtualGrid(config, descriptor, contract);
        const parity = new ParityManager(contract);
        const buffer = new MasterBuffer(vGrid, parity, context);
        const uniforms = new UniformRing(vGrid, buffer, parity, context.device);
        const dispatcher = new GpuDispatcher(vGrid, buffer, uniforms, parity, context);
        const eng = new GpuEngine(vGrid, buffer, dispatcher, parity, context);

        await eng.use({ noop: `@compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1) fn main() {}` });

        // Deterministic PRNG (xorshift32) producing non-integer mixed-sign floats in [-50, +120]
        const data = new Float32Array(N);
        let seed = 0x12345678;
        let cpuF64 = 0;
        for (let i = 0; i < N; i++) {
            seed ^= seed << 13; seed ^= seed >>> 17; seed ^= seed << 5;
            const u01 = (seed >>> 0) / 4294967296;
            const v = Math.fround(-50.12345 + u01 * 170.98765);
            data[i] = v;
            cpuF64 += v;
        }

        await eng.writeFace('u', data);
        await eng.step(1);
        const gpuReduce1 = (await eng.io.readGlobal('total'))[0];
        await eng.step(1);
        const gpuReduce2 = (await eng.io.readGlobal('total'))[0];
        const sumField1 = await eng.sumField('u');
        const sumField2 = await eng.sumField('u');

        // Same-GPU bit-exact determinism
        expect(gpuReduce2).toBe(gpuReduce1);
        expect(sumField2).toBe(sumField1);

        // Explicit relative tolerances vs f64 CPU reference on 65,536 non-integer floats:
        // - gpuReduce1 finalizes workgroup partials in f32 on GPU -> tolerance 2e-6
        // - sumField1 finalizes workgroup partials in f64 on CPU -> tolerance 1e-6
        expect(Math.abs(gpuReduce1 - cpuF64) / Math.abs(cpuF64)).toBeLessThan(2e-6);
        expect(Math.abs(sumField1 - cpuF64) / Math.abs(cpuF64)).toBeLessThan(1e-6);

        eng.destroy();
    });

    it('7. Physical BCs (wall, neumann, symmetry, absorbing) + ghosts=2 + uneven 2x2 chunks (25x19) over ODD 5 steps match CPU reference', async () => {
        const NX = 25, NY = 19, STEPS = 5;
        const descriptor: any = {
            name: 'GoldenAllBCsG2Uneven',
            version: '8.0',
            faces: [{ name: 'u', type: 'scalar', isSynchronized: true, isPingPong: true }],
            rules: [{ type: 'stencil2', entryPoint: 'main', source: '' }],
            requirements: { ghostCells: 2, pingPong: true, is3D: false }
        };
        const config: any = {
            dimensions: { nx: NX, ny: NY, nz: 1 },
            chunks: { x: 2, y: 2, z: 1 }, // uneven chunks: 13+12 in X, 10+9 in Y!
            boundaries: {
                left: { role: 'wall' },                              // -inner mirror
                right: { role: 'neumann', value: 0.25 },             // edge + dist * 0.25
                top: { role: 'symmetry' },                           // +inner mirror
                bottom: { role: 'absorbing', factor: 0.5, value: 0.2 } // 0.5 * edge + 0.2
            },
            params: {},
            engine: 'GoldenAllBCsG2Uneven'
        };

        const contract = new DataContract(descriptor);
        const vGrid = new VirtualGrid(config, descriptor, contract);
        const parity = new ParityManager(contract);
        const buffer = new MasterBuffer(vGrid, parity, context);
        const uniforms = new UniformRing(vGrid, buffer, parity, context.device);
        const dispatcher = new GpuDispatcher(vGrid, buffer, uniforms, parity, context);
        const eng = new GpuEngine(vGrid, buffer, dispatcher, parity, context);

        // Radius-2 stencil exercising BOTH ghost layer 1 AND ghost layer 2 across all 4 borders & uneven chunk seams
        await eng.use({
            stencil2: `@compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
    let x = i32(id.x); let y = i32(id.y);
    let c = read_u(id.x, id.y);
    let r1 = read_bc_u(x-1, y) + read_bc_u(x+1, y) + read_bc_u(x, y-1) + read_bc_u(x, y+1);
    let r2 = read_bc_u(x-2, y) + read_bc_u(x+2, y) + read_bc_u(x, y-2) + read_bc_u(x, y+2);
    write_u(id.x, id.y, 0.5 * c + 0.08 * r1 + 0.045 * r2);
}`
        });

        const init = new Float32Array(NX * NY);
        for (let y = 0; y < NY; y++) {
            for (let x = 0; x < NX; x++) {
                init[y * NX + x] = Math.fround(0.6 + 0.4 * Math.sin(x * 0.37 + 0.2) * Math.cos(y * 0.41 - 0.1));
            }
        }

        // Exact CPU reference matching axial X -> Y boundary application for radius 2
        let cpuCur = new Float32Array(init);
        let cpuNext = new Float32Array(NX * NY);
        const sampleX = (arr: Float32Array, x: number, y: number): number => {
            if (x < 0) {
                const mx = Math.min(NX - 1, -1 - x);
                return -arr[y * NX + mx]; // wall (-1 mirror)
            }
            if (x >= NX) {
                const dist = x - (NX - 1);
                return Math.fround(arr[y * NX + (NX - 1)] + dist * 0.25); // neumann (+0.25/cell)
            }
            return arr[y * NX + x];
        };
        const sampleXY = (arr: Float32Array, x: number, y: number): number => {
            if (y < 0) {
                const my = Math.min(NY - 1, -1 - y);
                return sampleX(arr, x, my); // symmetry (+1 mirror)
            }
            if (y >= NY) {
                return Math.fround(0.5 * sampleX(arr, x, NY - 1) + 0.2); // absorbing (0.5 * edge + 0.2)
            }
            return sampleX(arr, x, y);
        };

        for (let s = 0; s < STEPS; s++) {
            for (let y = 0; y < NY; y++) {
                for (let x = 0; x < NX; x++) {
                    const c = cpuCur[y * NX + x];
                    const r1 = sampleXY(cpuCur, x - 1, y) + sampleXY(cpuCur, x + 1, y) + sampleXY(cpuCur, x, y - 1) + sampleXY(cpuCur, x, y + 1);
                    const r2 = sampleXY(cpuCur, x - 2, y) + sampleXY(cpuCur, x + 2, y) + sampleXY(cpuCur, x, y - 2) + sampleXY(cpuCur, x, y + 2);
                    cpuNext[y * NX + x] = Math.fround(0.5 * c + 0.08 * r1 + 0.045 * r2);
                }
            }
            [cpuCur, cpuNext] = [cpuNext, cpuCur];
        }

        await eng.writeFace('u', init);
        await eng.step(STEPS);
        const gpuField = await eng.readFace('u');

        let maxAbsErr = 0;
        for (let i = 0; i < NX * NY; i++) maxAbsErr = Math.max(maxAbsErr, Math.abs(gpuField[i] - cpuCur[i]));
        expect(maxAbsErr).toBeLessThan(1e-5);

        eng.destroy();
    });

    it('8. 9-point diagonal stencil (Moore / x±1, y±1) on sharded 2x2 with mixed wall X + periodic Y over ODD 9 steps matches CPU reference (verifies physical & inter-chunk corners)', async () => {
        const NX = 24, NY = 24, STEPS = 9;
        const src = `
            // @grid 24x24
            // @chunks 2x2
            // @ghosts 1
            // @boundary left wall
            // @boundary right wall
            // @boundary top periodic
            // @boundary bottom periodic
            // @face u scalar pingpong sync
            // @rule moore fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
                let x = i32(id.x); let y = i32(id.y);
                let c = read_u(id.x, id.y);
                let axial = read_bc_u(x-1, y) + read_bc_u(x+1, y) + read_bc_u(x, y-1) + read_bc_u(x, y+1);
                let diag  = read_bc_u(x-1, y-1) + read_bc_u(x+1, y-1) + read_bc_u(x-1, y+1) + read_bc_u(x+1, y+1);
                write_u(id.x, id.y, 0.4 * c + 0.1 * axial + 0.05 * diag);
            }
        `;
        const eng = await GpuCoreFactory.build('Golden9PtMixedCorners', src, { storageMode: 'sharded' }, false, context);
        const init = new Float32Array(NX * NY);
        for (let y = 0; y < NY; y++) {
            for (let x = 0; x < NX; x++) {
                // Strong values near physical corners (0,0), (23,0), (0,23), (23,23) and chunk junction (11..12, 11..12)
                init[y * NX + x] = Math.fround(1.0 + 0.8 * Math.sin(x * 0.45 + 0.3) * Math.cos(y * 0.51 - 0.2));
            }
        }

        let cpuCur = new Float32Array(init);
        let cpuNext = new Float32Array(NX * NY);
        const sampleMixed = (arr: Float32Array, x: number, y: number): number => {
            const wy = ((y % NY) + NY) % NY; // periodic in Y
            if (x < 0) return -arr[wy * NX + 0];            // wall (-1 mirror) on left
            if (x >= NX) return -arr[wy * NX + (NX - 1)];   // wall (-1 mirror) on right
            return arr[wy * NX + x];
        };
        for (let s = 0; s < STEPS; s++) {
            for (let y = 0; y < NY; y++) {
                for (let x = 0; x < NX; x++) {
                    const c = cpuCur[y * NX + x];
                    const axial = sampleMixed(cpuCur, x - 1, y) + sampleMixed(cpuCur, x + 1, y) + sampleMixed(cpuCur, x, y - 1) + sampleMixed(cpuCur, x, y + 1);
                    const diag = sampleMixed(cpuCur, x - 1, y - 1) + sampleMixed(cpuCur, x + 1, y - 1) + sampleMixed(cpuCur, x - 1, y + 1) + sampleMixed(cpuCur, x + 1, y + 1);
                    cpuNext[y * NX + x] = Math.fround(0.4 * c + 0.1 * axial + 0.05 * diag);
                }
            }
            [cpuCur, cpuNext] = [cpuNext, cpuCur];
        }

        await eng.writeFace('u', init);
        await eng.step(STEPS);
        const gpuField = await eng.readFace('u');

        let maxAbsErr = 0;
        for (let i = 0; i < NX * NY; i++) maxAbsErr = Math.max(maxAbsErr, Math.abs(gpuField[i] - cpuCur[i]));
        expect(maxAbsErr).toBeLessThan(1e-5);

        eng.destroy();
    });

    it('9. 1D reduction wgY > 1 overflow path (12000x12000 = 144M floats = 576 MB -> 70,313 workgroups, wgX=65535 wgY=2) matches f64 analytical sum', async (ctx) => {
        if ((context.device.limits.maxBufferSize || 0) < 600 * 1024 * 1024) {
            ctx.skip();
            return;
        }

        const NX = 12000, NY = 12000; // 144,000,000 cells -> ceil(144M / 2048) = 70,313 workgroups > 65,535!
        const descriptor: any = {
            name: 'GoldenReduceWgYOverflow',
            version: '8.0',
            faces: [{ name: 'u', type: 'scalar', isSynchronized: false, isPingPong: false }],
            globals: [{ name: 'total', type: 'f32', count: 1 }],
            rules: [{ type: 'noop', entryPoint: 'main', source: '' }],
            workflow: [{ type: 'reduce', name: 'sum_u', face: 'u', targetGlobal: 'total' }],
            requirements: { ghostCells: 0, pingPong: false, is3D: false }
        };
        const config: any = {
            dimensions: { nx: NX, ny: NY, nz: 1 },
            chunks: { x: 1, y: 1, z: 1 },
            boundaries: { all: { role: 'wall' } },
            params: {},
            engine: 'GoldenReduceWgYOverflow'
        };

        const contract = new DataContract(descriptor);
        const vGrid = new VirtualGrid(config, descriptor, contract);
        const parity = new ParityManager(contract);
        const buffer = new MasterBuffer(vGrid, parity, context);
        const uniforms = new UniformRing(vGrid, buffer, parity, context.device);
        const dispatcher = new GpuDispatcher(vGrid, buffer, uniforms, parity, context);
        const eng = new GpuEngine(vGrid, buffer, dispatcher, parity, context);

        // Initialize 144M non-negative non-canceling cells: sin^2(0.01*x) * cos^2(0.013*y) -> sum ~ N/4 (~3.6e7)
        const initWgsl = `@compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
    let sx = sin(f32(id.x) * 0.01);
    let cy = cos(f32(id.y) * 0.013);
    write_u(id.x, id.y, (sx * sx) * (cy * cy));
}`;
        await eng.dispatcher.dispatchOneShot(initWgsl, 'init_144m');
        await eng.use({ noop: `@compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1) fn main() {}` });

        // Exercise BOTH 2-pass GPU reduce AND sumField across wgY=2 (wgX=65535, wgY=2 -> 131,070 slots)
        await eng.step(1);
        const gpuReduce = (await eng.io.readGlobal('total'))[0];
        const gpuSumField = await eng.sumField('u');

        let sumSin2X = 0, sumCos2Y = 0;
        for (let x = 0; x < NX; x++) { const s = Math.sin(x * 0.01); sumSin2X += s * s; }
        for (let y = 0; y < NY; y++) { const c = Math.cos(y * 0.013); sumCos2Y += c * c; }
        const expectedF64 = sumSin2X * sumCos2Y;

        expect(Math.abs(gpuReduce - expectedF64) / Math.abs(expectedF64)).toBeLessThan(1e-5);
        expect(Math.abs(gpuSumField - expectedF64) / Math.abs(expectedF64)).toBeLessThan(1e-6);
        expect(eng.buffer.hasHostMirror).toBe(false);

        eng.destroy();
    });

    it('10. 3D sharded 2x2x2 (32^3, ghosts=1, plane=324 > 256) with maxDispatchZ=1 exercises halo grid-stride loop over ODD 5 steps and matches CPU reference', async () => {
        const { GpuBoundarySynchronizer } = await import('../../src/index');
        const N = 32, N2 = N * N, ALPHA = 0.1, STEPS = 5;
        const src = `
            // @grid 32x32x32
            // @chunks 2x2x2
            // @ghosts 1
            // @boundary all periodic
            // @face u scalar pingpong sync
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
        const eng = await GpuCoreFactory.build('Golden3DGridStrideHalo', src, { storageMode: 'sharded' }, false, context);
        // Replace boundarySync with maxDispatchZ = 1 BEFORE running any steps:
        // Each 16^3 chunk has halo planes of 18*18 = 324 elements (> 256), forcing >= 2 grid-stride iterations per thread!
        eng.dispatcher.boundarySync.destroy();
        (eng.dispatcher as any).boundarySync = new GpuBoundarySynchronizer(context, 1);

        const init = new Float32Array(N * N * N);
        for (let z = 0; z < N; z++) {
            for (let y = 0; y < N; y++) {
                for (let x = 0; x < N; x++) {
                    init[z * N2 + y * N + x] = Math.fround(1.0 + 0.6 * Math.sin(x * 0.29 + 0.1) * Math.cos(y * 0.31 - 0.2) * Math.sin(z * 0.37 + 0.3));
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

        await eng.writeFace('u', init);
        await eng.step(STEPS);
        const gpuField = await eng.readFace('u');

        // Verify ALL 32,768 voxels (including every element at index >= 256 of each 18x18 halo plane!)
        let maxAbsErr = 0;
        for (let i = 0; i < init.length; i++) maxAbsErr = Math.max(maxAbsErr, Math.abs(gpuField[i] - cpuCur[i]));
        expect(maxAbsErr).toBeLessThan(1e-5);

        eng.destroy();
    });

    it('11. Real 3D LBM D3Q19 (pull-streaming + BGK collision) on sharded 2x2x2 (16^3, ghosts=1, ODD 15 steps): matches CPU across all 19 populations, conserves mass & momentum, and matches analytical shear-wave viscosity decay', async () => {
        const N = 16, N2 = N * N, N3 = N * N * N, STEPS = 15, OMEGA = 1.2;
        const CX = [0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0];
        const CY = [0, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1];
        const CZ = [0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1];
        const W  = [1 / 3, 1 / 18, 1 / 18, 1 / 18, 1 / 18, 1 / 18, 1 / 18,
                    1 / 36, 1 / 36, 1 / 36, 1 / 36, 1 / 36, 1 / 36, 1 / 36, 1 / 36, 1 / 36, 1 / 36, 1 / 36, 1 / 36];

        const d3q19Wgsl = `
const D3Q19_CX = array<i32, 19>(0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0);
const D3Q19_CY = array<i32, 19>(0, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1);
const D3Q19_CZ = array<i32, 19>(0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1);
const D3Q19_W  = array<f32, 19>(
    0.3333333432674408,
    0.0555555559694767, 0.0555555559694767, 0.0555555559694767, 0.0555555559694767, 0.0555555559694767, 0.0555555559694767,
    0.02777777798473835, 0.02777777798473835, 0.02777777798473835, 0.02777777798473835,
    0.02777777798473835, 0.02777777798473835, 0.02777777798473835, 0.02777777798473835,
    0.02777777798473835, 0.02777777798473835, 0.02777777798473835, 0.02777777798473835
);

@compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, HYPERCUBE_WG_Z)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= uniforms.nx || id.y >= uniforms.ny || id.z >= uniforms.nz) { return; }
    let x = i32(id.x); let y = i32(id.y); let z = i32(id.z);
    let omega = get_params().omega;

    var f: array<f32, 19>;
    var rho: f32 = 0.0;
    var ux: f32 = 0.0;
    var uy: f32 = 0.0;
    var uz: f32 = 0.0;

    // Pull-streaming across all 19 lattice velocities (faces + 12 diagonal edges via 3D halos)
    for (var q: u32 = 0u; q < 19u; q = q + 1u) {
        let fq = read_bc_f(x - D3Q19_CX[q], y - D3Q19_CY[q], z - D3Q19_CZ[q], q);
        f[q] = fq;
        rho = rho + fq;
        ux = ux + fq * f32(D3Q19_CX[q]);
        uy = uy + fq * f32(D3Q19_CY[q]);
        uz = uz + fq * f32(D3Q19_CZ[q]);
    }
    let invRho = 1.0 / rho;
    ux = ux * invRho; uy = uy * invRho; uz = uz * invRho;
    let uu = ux * ux + uy * uy + uz * uz;

    // BGK collision
    for (var q: u32 = 0u; q < 19u; q = q + 1u) {
        let cu = f32(D3Q19_CX[q]) * ux + f32(D3Q19_CY[q]) * uy + f32(D3Q19_CZ[q]) * uz;
        let feq = D3Q19_W[q] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * uu);
        write_f(id.x, id.y, id.z, q, f[q] + omega * (feq - f[q]));
    }
}`;

        const descriptor: any = {
            name: 'GoldenD3Q19Sharded',
            version: '8.0',
            faces: [{ name: 'f', type: 'scalar', isSynchronized: true, isPingPong: true, numComponents: 19 }],
            rules: [{ type: 'lbm', entryPoint: 'main', source: '' }],
            requirements: { ghostCells: 1, pingPong: true, is3D: true }
        };
        const config: any = {
            dimensions: { nx: N, ny: N, nz: N },
            chunks: { x: 2, y: 2, z: 2 },
            storageMode: 'sharded',
            boundaries: { all: { role: 'periodic' } },
            params: { omega: OMEGA },
            engine: 'GoldenD3Q19Sharded'
        };

        const contract = new DataContract(descriptor);
        const vGrid = new VirtualGrid(config, descriptor, contract);
        const parity = new ParityManager(contract);
        const buffer = new MasterBuffer(vGrid, parity, context, { storageMode: 'sharded' });
        const uniforms = new UniformRing(vGrid, buffer, parity, context.device);
        const dispatcher = new GpuDispatcher(vGrid, buffer, uniforms, parity, context);
        const eng = new GpuEngine(vGrid, buffer, dispatcher, parity, context);
        await eng.use({ lbm: d3q19Wgsl });

        // Initialize 3D shear wave: ux(y) = u0 * sin(2*pi*y/N), uy = 0.005 * cos(2*pi*z/N), uz = 0, rho = 1.0
        // Analytical Navier-Stokes viscosity decay: u_x(y, t) = u0 * sin(k*y) * exp(-nu * k^2 * t), nu = (1/omega - 0.5)/3
        const u0 = 0.04;
        const kWave = (2 * Math.PI) / N;
        let cpuCur: Float32Array[] = Array.from({ length: 19 }, () => new Float32Array(N3));
        let cpuNext: Float32Array[] = Array.from({ length: 19 }, () => new Float32Array(N3));
        let mass0 = 0, px0 = 0, py0 = 0, pz0 = 0;

        for (let z = 0; z < N; z++) {
            for (let y = 0; y < N; y++) {
                const ux = Math.fround(u0 * Math.sin(kWave * y));
                const uy = Math.fround(0.005 * Math.cos(kWave * z));
                const uz = 0;
                const rho = 1.0;
                const uu = ux * ux + uy * uy + uz * uz;
                for (let x = 0; x < N; x++) {
                    const idx = z * N2 + y * N + x;
                    for (let q = 0; q < 19; q++) {
                        const cu = CX[q] * ux + CY[q] * uy + CZ[q] * uz;
                        const fq = Math.fround(W[q] * rho * (1 + 3 * cu + 4.5 * cu * cu - 1.5 * uu));
                        cpuCur[q][idx] = fq;
                        mass0 += fq;
                        px0 += fq * CX[q]; py0 += fq * CY[q]; pz0 += fq * CZ[q];
                    }
                }
            }
        }

        for (let q = 0; q < 19; q++) await eng.writeFace('f', cpuCur[q], undefined, true, q);
        expect(eng.buffer.hasHostMirror).toBe(false);

        // Pure CPU D3Q19 reference solver
        const wrap = (v: number) => (v + N) % N;
        for (let s = 0; s < STEPS; s++) {
            for (let z = 0; z < N; z++) {
                for (let y = 0; y < N; y++) {
                    for (let x = 0; x < N; x++) {
                        const idx = z * N2 + y * N + x;
                        let rho = 0, ux = 0, uy = 0, uz = 0;
                        const fIn = new Float32Array(19);
                        for (let q = 0; q < 19; q++) {
                            const sx = wrap(x - CX[q]), sy = wrap(y - CY[q]), sz = wrap(z - CZ[q]);
                            const fq = cpuCur[q][sz * N2 + sy * N + sx];
                            fIn[q] = fq;
                            rho += fq; ux += fq * CX[q]; uy += fq * CY[q]; uz += fq * CZ[q];
                        }
                        ux /= rho; uy /= rho; uz /= rho;
                        const uu = ux * ux + uy * uy + uz * uz;
                        for (let q = 0; q < 19; q++) {
                            const cu = CX[q] * ux + CY[q] * uy + CZ[q] * uz;
                            const feq = W[q] * rho * (1 + 3 * cu + 4.5 * cu * cu - 1.5 * uu);
                            cpuNext[q][idx] = Math.fround(fIn[q] + OMEGA * (feq - fIn[q]));
                        }
                    }
                }
            }
            [cpuCur, cpuNext] = [cpuNext, cpuCur];
        }

        await eng.step(STEPS);
        expect(eng.parityManager.currentTick).toBe(STEPS);
        expect(eng.buffer.hasHostMirror).toBe(false);

        const gpuPop: Float32Array[] = [];
        for (let q = 0; q < 19; q++) gpuPop.push(await eng.readFace('f', undefined, q));

        // 1. Voxel-by-voxel comparison across ALL 19 populations (77,824 floats)
        let maxAbsErr = 0;
        let massFinal = 0, pxFinal = 0, pyFinal = 0, pzFinal = 0;
        let sinProjUx = 0, sinNorm = 0;
        for (let z = 0; z < N; z++) {
            for (let y = 0; y < N; y++) {
                const sinY = Math.sin(kWave * y);
                for (let x = 0; x < N; x++) {
                    const idx = z * N2 + y * N + x;
                    let rho = 0, mx = 0, my = 0, mz = 0;
                    for (let q = 0; q < 19; q++) {
                        const g = gpuPop[q][idx];
                        maxAbsErr = Math.max(maxAbsErr, Math.abs(g - cpuCur[q][idx]));
                        rho += g; mx += g * CX[q]; my += g * CY[q]; mz += g * CZ[q];
                    }
                    massFinal += rho; pxFinal += mx; pyFinal += my; pzFinal += mz;
                    sinProjUx += (mx / rho) * sinY;
                    sinNorm += sinY * sinY;
                }
            }
        }
        expect(maxAbsErr).toBeLessThan(1e-5);

        // 2. Mass & momentum conservation
        expect(Math.abs(massFinal - mass0) / mass0).toBeLessThan(1e-6);
        expect(Math.abs(pxFinal - px0) / N3).toBeLessThan(1e-6);
        expect(Math.abs(pyFinal - py0) / N3).toBeLessThan(1e-6);
        expect(Math.abs(pzFinal - pz0) / N3).toBeLessThan(1e-6);

        // 3. Analytical kinematic viscosity decay: u_x(t) = u0 * exp(-nu * k^2 * t)
        const nu = (1 / OMEGA - 0.5) / 3;
        const measuredAmp = sinProjUx / sinNorm;
        const analyticalAmp = u0 * Math.exp(-nu * kWave * kWave * STEPS);
        expect(Math.abs(measuredAmp - analyticalAmp) / analyticalAmp).toBeLessThan(0.015);

        eng.destroy();
    });

    it('Golden 12: 3D kernel with @workgroup_size(8, 8, 1) + @rule init + samplePoints + readGlobal on real GPU', async () => {
        const N = 16;
        const shader = `
            // @grid 16x16x16
            // @face u scalar pingpong sync
            // @global probe f32 2
            // @rule init fn init_3d
            // @rule step fn step_3d
            @compute @workgroup_size(8, 8, 1)
            fn init_3d(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny || id.z >= uniforms.nz) { return; }
                write_u(id.x, id.y, id.z, f32(id.z * 256u + id.y * 16u + id.x + 1u));
            }
            @compute @workgroup_size(4, 4, 1)
            fn step_3d(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny || id.z >= uniforms.nz) { return; }
                let v = read_u(id.x, id.y, id.z) + 1000.0;
                write_u(id.x, id.y, id.z, v);
                if (id.x == 15u && id.y == 15u && id.z == 15u) {
                    write_global_probe(0u, v);
                    write_global_probe(1u, f32(id.z));
                }
            }
        `;
        const eng = await GpuCoreFactory.build('Golden12_3D_WGZ1', shader, {}, false, context);
        // Hardware default for 3D on RTX 2080 is 8x8x4; per-pipeline dispatch must honor z=1
        expect(eng.dispatcher.workgroupSize.z).toBeGreaterThan(1);
        expect(eng.canBatch).toBe(true);

        await eng.initialize('init');
        await eng.step(3); // 3 batched steps

        const full = await eng.readFace('u');
        let maxAbsErr = 0;
        for (let z = 0; z < N; z++) {
            for (let y = 0; y < N; y++) {
                for (let x = 0; x < N; x++) {
                    const idx = z * N * N + y * N + x;
                    const expected = idx + 1 + 3000;
                    maxAbsErr = Math.max(maxAbsErr, Math.abs(full[idx] - expected));
                }
            }
        }
        // Every single slice z=0..15 must be computed (previously z=4..15 stayed 0)
        expect(maxAbsErr).toBe(0);

        const sampled = await eng.samplePoints('u', [
            { x: 0, y: 0, z: 0 },
            { x: 7, y: 3, z: 11 },
            { x: 15, y: 15, z: 15 }
        ]);
        expect(Array.from(sampled)).toEqual([3001, 11 * 256 + 3 * 16 + 7 + 3001, 4096 + 3000]);
        expect(eng.buffer.hasHostMirror).toBe(false);

        const probe = await eng.readGlobal('probe');
        expect(Array.from(probe)).toEqual([4096 + 3000, 15]);

        eng.destroy();
    });

    it('Golden 13: verify (stable + conservation + 2-res convergence + unstable CFL explosion) & MCP sweep on real GPU', async () => {
        const heatShader = `
            // @grid 16x16
            // @ghosts 0
            // @boundary all periodic
            // @face u scalar pingpong sync
            // @param alpha 0.20
            // @rule init fn init_mode
            // @rule step fn diffuse
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn init_mode(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
                let x = f32(id.x) / f32(uniforms.nx);
                let y = f32(id.y) / f32(uniforms.ny);
                let cb = select(-1.0, 1.0, ((id.x + id.y) & 1u) == 0u);
                let v = 1.0 + 0.5 * cos(6.2831853 * x) * cos(6.2831853 * y) + 0.01 * cb;
                write_u(id.x, id.y, v);
            }
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn diffuse(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
                let ix = i32(id.x); let iy = i32(id.y);
                let c = read_u(id.x, id.y);
                let lap = read_bc_u(ix - 1, iy) + read_bc_u(ix + 1, iy) + read_bc_u(ix, iy - 1) + read_bc_u(ix, iy + 1) - 4.0 * c;
                write_u(id.x, id.y, c + get_params().alpha * lap);
            }
        `;

        // Part A: Stable alpha = 0.20 (< 0.25) -> conserved mass + 2-resolution convergence (16^2 vs 32^2)
        const eng = await GpuCoreFactory.build('Golden13_Verify', heatShader, {}, false, context);
        await eng.initialize('init');
        const okRes = await eng.verify({
            face: 'u',
            steps: 20,
            checkEvery: 5,
            conservationTol: 1e-5,
            compareResolution: { source: heatShader, factor: 2, stepsMultiplier: 4, sampleGrid: 4 }
        });
        expect(okRes.stable).toBe(true);
        expect(okRes.reason).toBe('ok');
        expect(okRes.conservation?.conserved).toBe(true);
        expect(okRes.conservation!.relDrift).toBeLessThan(1e-5);
        expect(okRes.convergence?.fineStable).toBe(true);
        expect(okRes.convergence!.l2Diff).toBeLessThan(0.05);

        // Part B: Unstable alpha = 0.35 (> 0.25 CFL limit) -> detects exact explosion tick
        eng.params.set('alpha', 0.35);
        await eng.initialize('init');
        const badRes = await eng.verify({ face: 'u', steps: 60, checkEvery: 1, maxAbs: 10 });
        expect(badRes.stable).toBe(false);
        expect(['divergence', 'nan', 'inf']).toContain(badRes.reason);
        expect(badRes.explodedAtTick).toBeDefined();
        expect(badRes.stepsExecuted).toBeLessThan(60);
        eng.destroy();

        // Part C: MCP SessionManager.sweep across stable & unstable alpha values on real GPU
        const sessions = new SessionManager(context);
        try {
            const session = await sessions.spawn(heatShader);
            const sweepOut = await sessions.sweep(session.id, {
                grid: { alpha: [0.05, 0.15, 0.20, 0.35] },
                steps: 40,
                metrics: { faces: ['u'], sums: ['u'], maxAbs: 10 }
            });
            expect(sweepOut.runsCount).toBe(4);
            expect(sweepOut.results[0].stable).toBe(true);
            expect(sweepOut.results[1].stable).toBe(true);
            expect(sweepOut.results[2].stable).toBe(true);
            expect(sweepOut.results[3].stable).toBe(false);
            // Higher stable diffusivity decays peak amplitude faster
            expect(sweepOut.results[0].metrics.faces!.u.max).toBeGreaterThan(sweepOut.results[1].metrics.faces!.u.max);
            expect(sweepOut.results[1].metrics.faces!.u.max).toBeGreaterThan(sweepOut.results[2].metrics.faces!.u.max);
        } finally {
            sessions.destroyAll();
        }
    });

    it('Golden 14: 3D workgroup shape equivalence (8x8x4 vs 16x4x4 vs 32x4x2 vs 32x4x1) on sharded 2x2x2 (32^3, ghosts=1, ODD 7 steps) is bit-exact', async () => {
        const N = 32, STEPS = 7;
        const src = `
            // @grid 32x32x32
            // @chunks 2x2x2
            // @ghosts 1
            // @boundary all periodic
            // @face u scalar pingpong sync
            // @param alpha 0.08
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
        const init = new Float32Array(N * N * N);
        for (let z = 0; z < N; z++) {
            for (let y = 0; y < N; y++) {
                for (let x = 0; x < N; x++) {
                    init[z * N * N + y * N + x] = Math.fround(0.5 + Math.sin(x * 0.23 + 0.1) * Math.cos(y * 0.31 - 0.2) * Math.sin(z * 0.19 + 0.4));
                }
            }
        }

        const shapes = [
            { x: 8, y: 8, z: 4 },
            { x: 16, y: 4, z: 4 },
            { x: 32, y: 4, z: 2 },
            { x: 32, y: 4, z: 1 }
        ];
        let reference: Float32Array | null = null;
        for (const wg of shapes) {
            const eng = await GpuCoreFactory.build(`Golden14_WG_${wg.x}x${wg.y}x${wg.z}`, src, { storageMode: 'sharded', workgroupSize: wg }, false, context);
            expect(eng.dispatcher.workgroupSize).toEqual(wg);
            await eng.writeFace('u', init);
            await eng.step(STEPS);
            const field = await eng.readFace('u');
            if (!reference) {
                reference = new Float32Array(field);
            } else {
                let maxDiff = 0;
                for (let i = 0; i < field.length; i++) {
                    const d = Math.abs(field[i] - reference[i]);
                    if (d > maxDiff) maxDiff = d;
                }
                expect(maxDiff).toBe(0);
            }
            eng.destroy();
        }
    });

    it('Golden 15: 3D halo multi-wg grid-stride (maxDispatchZ=2, plane=756 > 512) with ghosts=2, uneven 2x2x2 chunks (49x47x45), mixed BCs (wall/neumann/symmetry/absorbing/periodic) in packed & sharded modes matches CPU', async () => {
        const { GpuBoundarySynchronizer } = await import('../../src/index');
        const NX = 49, NY = 47, NZ = 45, STEPS = 3;
        const NXY = NX * NY;
        const descriptor: any = {
            name: 'Golden15_3DGridStrideG2Uneven',
            version: '8.0',
            faces: [{ name: 'u', type: 'scalar', isSynchronized: true, isPingPong: true }],
            rules: [{ type: 'stencil3d', entryPoint: 'main', source: '' }],
            requirements: { ghostCells: 2, pingPong: true, is3D: true }
        };
        const baseConfig: any = {
            dimensions: { nx: NX, ny: NY, nz: NZ },
            chunks: { x: 2, y: 2, z: 2 }, // uneven 25+24, 24+23, 23+22 -> physical planes up to 28*27=756 > 2*256
            boundaries: {
                left: { role: 'wall' },
                right: { role: 'neumann', value: 0.1 },
                top: { role: 'symmetry' },
                bottom: { role: 'absorbing', factor: 0.5, value: 0.15 },
                front: { role: 'periodic' },
                back: { role: 'periodic' }
            },
            params: {},
            engine: 'Golden15_3DGridStrideG2Uneven'
        };
        const wgsl = `@compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, HYPERCUBE_WG_Z)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= uniforms.nx || id.y >= uniforms.ny || id.z >= uniforms.nz) { return; }
    let x = i32(id.x); let y = i32(id.y); let z = i32(id.z);
    let c = read_u(id.x, id.y, id.z);
    let r1 = read_bc_u(x-1,y,z) + read_bc_u(x+1,y,z) + read_bc_u(x,y-1,z) + read_bc_u(x,y+1,z) + read_bc_u(x,y,z-1) + read_bc_u(x,y,z+1);
    let r2 = read_bc_u(x-2,y,z) + read_bc_u(x+2,y,z) + read_bc_u(x,y-2,z) + read_bc_u(x,y+2,z) + read_bc_u(x,y,z-2) + read_bc_u(x,y,z+2);
    write_u(id.x, id.y, id.z, 0.4 * c + 0.06 * r1 + 0.04 * r2);
}`;

        const init = new Float32Array(NX * NY * NZ);
        for (let z = 0; z < NZ; z++) {
            for (let y = 0; y < NY; y++) {
                for (let x = 0; x < NX; x++) {
                    init[z * NXY + y * NX + x] = Math.fround(0.7 + 0.3 * Math.sin(x * 0.21 + 0.1) * Math.cos(y * 0.27 - 0.3) * Math.sin(z * 0.17 + 0.2));
                }
            }
        }

        // Exact axial X -> Y -> Z CPU reference for radius 2
        let cpuCur = new Float32Array(init);
        let cpuNext = new Float32Array(init.length);
        const sX = (a: Float32Array, x: number, y: number, z: number): number => {
            if (x < 0) return -a[z * NXY + y * NX + Math.min(NX - 1, -1 - x)];
            if (x >= NX) return Math.fround(a[z * NXY + y * NX + (NX - 1)] + (x - (NX - 1)) * 0.1);
            return a[z * NXY + y * NX + x];
        };
        const sXY = (a: Float32Array, x: number, y: number, z: number): number => {
            if (y < 0) return sX(a, x, Math.min(NY - 1, -1 - y), z);
            if (y >= NY) return Math.fround(0.5 * sX(a, x, NY - 1, z) + 0.15);
            return sX(a, x, y, z);
        };
        const sXYZ = (a: Float32Array, x: number, y: number, z: number): number => {
            const wz = ((z % NZ) + NZ) % NZ;
            return sXY(a, x, y, wz);
        };
        for (let s = 0; s < STEPS; s++) {
            for (let z = 0; z < NZ; z++) {
                for (let y = 0; y < NY; y++) {
                    for (let x = 0; x < NX; x++) {
                        const i = z * NXY + y * NX + x;
                        const c = cpuCur[i];
                        const r1 = sXYZ(cpuCur, x - 1, y, z) + sXYZ(cpuCur, x + 1, y, z)
                                 + sXYZ(cpuCur, x, y - 1, z) + sXYZ(cpuCur, x, y + 1, z)
                                 + sXYZ(cpuCur, x, y, z - 1) + sXYZ(cpuCur, x, y, z + 1);
                        const r2 = sXYZ(cpuCur, x - 2, y, z) + sXYZ(cpuCur, x + 2, y, z)
                                 + sXYZ(cpuCur, x, y - 2, z) + sXYZ(cpuCur, x, y + 2, z)
                                 + sXYZ(cpuCur, x, y, z - 2) + sXYZ(cpuCur, x, y, z + 2);
                        cpuNext[i] = Math.fround(0.4 * c + 0.06 * r1 + 0.04 * r2);
                    }
                }
            }
            [cpuCur, cpuNext] = [cpuNext, cpuCur];
        }

        for (const storageMode of ['packed', 'sharded'] as const) {
            const cfg = { ...baseConfig, storageMode };
            const contract = new DataContract(descriptor);
            const vGrid = new VirtualGrid(cfg, descriptor, contract);
            const parity = new ParityManager(contract);
            const buffer = new MasterBuffer(vGrid, parity, context);
            const uniforms = new UniformRing(vGrid, buffer, parity, context.device);
            const dispatcher = new GpuDispatcher(vGrid, buffer, uniforms, parity, context);
            dispatcher.boundarySync.destroy();
            (dispatcher as any).boundarySync = new GpuBoundarySynchronizer(context, 2);
            const eng = new GpuEngine(vGrid, buffer, dispatcher, parity, context);

            await eng.use({ stencil3d: wgsl });
            await eng.writeFace('u', init);
            await eng.step(STEPS);
            const gpuField = await eng.readFace('u');

            let maxAbsErr = 0;
            for (let i = 0; i < init.length; i++) {
                const e = Math.abs(gpuField[i] - cpuCur[i]);
                if (e > maxAbsErr) maxAbsErr = e;
            }
            expect(maxAbsErr).toBeLessThan(1e-5);
            eng.destroy();
        }
    });

    it('Golden 16: Gray-Scott 256x256 1500-step sweep acceptance test flags all 6 runs transient and ranks secant elasticity (kill ~ -14 vs feed ~ +1.1)', async () => {
        const grayScott = `
            // @grid 256x256
            // @ghosts 0
            // @boundary all periodic
            // @face u scalar pingpong
            // @face v scalar pingpong
            // @param feed 0.037 [0.01, 0.08, 0.001]
            // @param kill 0.060 [0.03, 0.075, 0.001]
            // @param du 0.16
            // @param dv 0.08
            // @rule init fn init_field
            // @rule step fn step_gs
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn init_field(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
                let fx = f32(id.x) - f32(uniforms.nx) * 0.5;
                let fy = f32(id.y) - f32(uniforms.ny) * 0.5;
                let r2 = fx * fx + fy * fy;
                let ring = abs(sqrt(r2) - 28.0) < 4.5 && (sin(atan2(fy, fx) * 5.0) > -0.2);
                let core = (abs(fx) < 8.0 && abs(fy) < 8.0);
                let seed = core || ring;
                write_u(id.x, id.y, select(1.0, 0.50, seed));
                write_v(id.x, id.y, select(0.0, 0.25, seed));
            }
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn step_gs(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
                let x = i32(id.x); let y = i32(id.y);
                let u = read_u(id.x, id.y); let v = read_v(id.x, id.y);
                let lapU = read_bc_u(x-1,y) + read_bc_u(x+1,y) + read_bc_u(x,y-1) + read_bc_u(x,y+1) - 4.0 * u;
                let lapV = read_bc_v(x-1,y) + read_bc_v(x+1,y) + read_bc_v(x,y-1) + read_bc_v(x,y+1) - 4.0 * v;
                let p = get_params();
                let uvv = u * v * v;
                write_u(id.x, id.y, clamp(u + (p.du * lapU - uvv + p.feed * (1.0 - u)), 0.0, 1.0));
                write_v(id.x, id.y, clamp(v + (p.dv * lapV + uvv - (p.feed + p.kill) * v), 0.0, 1.0));
            }
        `;
        const sessions = new SessionManager(context);
        try {
            const s = await sessions.spawn(grayScott);
            const out = await sessions.sweep(s.id, {
                grid: { feed: [0.025, 0.037, 0.055], kill: [0.055, 0.062] },
                steps: 1500,
                metrics: { faces: ['v'], sums: ['v'] }
            });
            expect(out.regimeSummary).toBeDefined();
            expect(out.regimeSummary!.tailSteps).toBe(150);
            expect(out.regimeSummary!.allSteady).toBe(false);
            expect(out.regimeSummary!.transientRuns).toBe(6);
            expect(out.results.every(r => r.regime === 'transient')).toBe(true);

            const sumSens = out.sensitivity.find(m => m.metric === 'sums.v')!;
            expect(sumSens.elasticityType).toBe('secant');
            expect(sumSens.rankedParams[0].param).toBe('kill');
            expect(sumSens.rankedParams[0].elasticity!).toBeLessThan(-10);
            expect(sumSens.rankedParams[1].param).toBe('feed');
            expect(sumSens.rankedParams[1].elasticity!).toBeGreaterThan(0.8);
            expect(sumSens.rankedParams[1].elasticity!).toBeLessThan(1.5);
        } finally {
            sessions.destroyAll();
        }
    });
});
