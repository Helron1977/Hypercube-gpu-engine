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

    it('4. 2D coupled f16x2 packed faces (32x32, ODD 11 steps) matches CPU Float16 reference', async () => {
        const NX = 32, NY = 32, STEPS = 11;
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
        const eng = await GpuCoreFactory.build('GoldenF16x2Odd', src, {}, false, context);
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
        // f16 ULP at 0.5 is 2^-11 = 0.000488; allow <= 11 ULPs across 11 coupled steps (FMA / RTZ vs RNE)
        expect(maxErr).toBeLessThan(5.5e-3);

        eng.destroy();
    });

    it('5. 3D > 2 GB auto-sharded (512^3, 2.32 GB VRAM, ghosts=1, ODD 3 steps): non-uniform 7-pt diffusion across all 8 chunk boundaries matches CPU reference & f64 sum', async () => {
        if ((context.device.limits.maxStorageBufferBindingSize || 0) < 300 * 1024 * 1024) return;

        const STEPS = 3; // odd step count!
        const ALPHA = 0.1;
        // Compact non-uniform support [250..261]^3 straddling all 8 chunks (boundary at 255 <-> 256 on X, Y, Z)
        const BOX_MIN = 246, BOX_SIZE = 20; // [246..265]^3 guarantees zero boundary effects over 3 steps

        const descriptor: any = {
            name: 'Golden3DOver2GBHalo',
            version: '8.0',
            faces: [
                { name: 'u', type: 'scalar', isSynchronized: true, isPingPong: true },
                { name: 'v', type: 'scalar', isSynchronized: false, isPingPong: true }
            ],
            globals: [{ name: 'probe', type: 'f32', count: 64 }],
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

        // GPU one-shot initialization of non-uniform floating-point impulse straddling [250..261]^3
        // (writes both ping-pong slots so slot 0 starts exact with zero CPU HostMirror)
        const initWgsl = `@compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, HYPERCUBE_WG_Z)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= uniforms.nx || id.y >= uniforms.ny || id.z >= uniforms.nz) { return; }
    let gx = id.x + uniforms.offsetX;
    let gy = id.y + uniforms.offsetY;
    let gz = id.z + uniforms.offsetZ;
    var val = 0.0;
    if (gx >= 250u && gx <= 261u && gy >= 250u && gy <= 261u && gz >= 250u && gz <= 261u) {
        let fx = f32(gx - 250u);
        let fy = f32(gy - 250u);
        let fz = f32(gz - 250u);
        val = 1.5 + 0.7 * sin(fx * 0.73 + 0.1) + 0.5 * cos(fy * 0.61 - 0.2) + 0.4 * sin(fz * 0.53 + 0.3);
    }
    write_u_T0(id.x, id.y, id.z, val);
    write_u_T1(id.x, id.y, id.z, val);
}`;
        await eng.dispatcher.dispatchOneShot(initWgsl, 'init_impulse');
        eng.dispatcher.ghostsDirty = true;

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

        // Extract the 4x4x4 = 64 voxels [254..257]^3 directly across all 8 chunks into global 'probe'
        const probeWgsl = `@compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, HYPERCUBE_WG_Z)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= uniforms.nx || id.y >= uniforms.ny || id.z >= uniforms.nz) { return; }
    let gx = id.x + uniforms.offsetX;
    let gy = id.y + uniforms.offsetY;
    let gz = id.z + uniforms.offsetZ;
    if (gx >= 254u && gx <= 257u && gy >= 254u && gy <= 257u && gz >= 254u && gz <= 257u) {
        let idx = (gz - 254u) * 16u + (gy - 254u) * 4u + (gx - 254u);
        write_global_probe(idx, read_u(id.x, id.y, id.z));
    }
}`;
        await eng.dispatcher.dispatchOneShot(probeWgsl, 'probe_8chunk_corner');
        const gpuProbe = await eng.io.readGlobal('probe');
        const gpuSum = await eng.sumField('u');

        // Pure CPU reference on the exact 20x20x20 sub-box [246..265]^3 (zero outside)
        const S = BOX_SIZE, S2 = S * S;
        let cpuCur = new Float32Array(S * S * S);
        let cpuNext = new Float32Array(S * S * S);
        for (let gz = 250; gz <= 261; gz++) {
            for (let gy = 250; gy <= 261; gy++) {
                for (let gx = 250; gx <= 261; gx++) {
                    const fx = gx - 250, fy = gy - 250, fz = gz - 250;
                    const val = Math.fround(1.5 + 0.7 * Math.sin(fx * 0.73 + 0.1) + 0.5 * Math.cos(fy * 0.61 - 0.2) + 0.4 * Math.sin(fz * 0.53 + 0.3));
                    cpuCur[(gz - BOX_MIN) * S2 + (gy - BOX_MIN) * S + (gx - BOX_MIN)] = val;
                }
            }
        }
        for (let s = 0; s < STEPS; s++) {
            cpuNext.fill(0);
            for (let z = 1; z < S - 1; z++) {
                for (let y = 1; y < S - 1; y++) {
                    for (let x = 1; x < S - 1; x++) {
                        const i = z * S2 + y * S + x;
                        const c = cpuCur[i];
                        const n = cpuCur[i - 1] + cpuCur[i + 1] + cpuCur[i - S] + cpuCur[i + S] + cpuCur[i - S2] + cpuCur[i + S2];
                        cpuNext[i] = Math.fround(c + Math.fround(ALPHA * Math.fround(n - 6.0 * c)));
                    }
                }
            }
            [cpuCur, cpuNext] = [cpuNext, cpuCur];
        }
        let cpuSumF64 = 0;
        for (let i = 0; i < cpuCur.length; i++) cpuSumF64 += cpuCur[i];

        // Verify ALL 64 voxels straddling the 8-chunk corner (8 voxels per chunk across X/Y/Z halos!)
        let maxAbsErr = 0;
        for (let dz = 0; dz < 4; dz++) {
            for (let dy = 0; dy < 4; dy++) {
                for (let dx = 0; dx < 4; dx++) {
                    const pIdx = dz * 16 + dy * 4 + dx;
                    const cIdx = (254 + dz - BOX_MIN) * S2 + (254 + dy - BOX_MIN) * S + (254 + dx - BOX_MIN);
                    maxAbsErr = Math.max(maxAbsErr, Math.abs(gpuProbe[pIdx] - cpuCur[cIdx]));
                }
            }
        }
        expect(maxAbsErr).toBeLessThan(1e-5);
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

        // Explicit relative tolerances vs f64 CPU reference on 65,536 non-integer floats
        expect(Math.abs(gpuReduce1 - cpuF64) / Math.abs(cpuF64)).toBeLessThan(1e-5);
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
});
