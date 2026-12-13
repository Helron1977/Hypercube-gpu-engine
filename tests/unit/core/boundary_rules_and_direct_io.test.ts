import { describe, it, expect, vi } from 'vitest';
import {
    GpuCoreFactory,
    GpuBoundarySynchronizer,
    DataContract,
    VirtualGrid,
    ParityManager,
    MasterBuffer,
    UniformRing,
    GpuDispatcher,
    GpuEngine,
    HypercubeGPUContext,
    resolveBoundarySide,
    resolveBoundaryRule
} from '../../../src/index';

/**
 * Pure CPU reference executor for GpuBoundarySynchronizer SyncTasks (stages 0 -> 1 -> 2).
 * Verifies exact final ghost cell values in headless CI without requiring hardware GPU.
 */
function executeSyncTasksCpu(tasks: any[], data: Float32Array): void {
    for (const stage of [0, 1, 2]) {
        const stTasks = tasks.filter(t => t.stage === stage);
        const snapshot = new Float32Array(data);
        for (const t of stTasks) {
            for (let o = 0; o < t.countOuter; o++) {
                for (let i = 0; i < t.countInner; i++) {
                    const delta = o * t.strideOuter + i * t.strideInner;
                    data[t.dstOffset + delta] = snapshot[t.srcOffset + delta] * t.factor + t.bias;
                }
            }
        }
    }
}

describe('Lot S8 — Architectural Unification (Pure BC Rule, 2-Pass GPU Reduce, Single Path, Zero Full-Mirror I/O, CPU Halo Value Verification) (TDD)', () => {

    it('1. Shared pure boundary rule resolver (resolveBoundarySide + resolveBoundaryRule) must be the single source of truth', () => {
        const bounds: any = {
            all: { role: 'wall' },
            left: { role: 'dirichlet', value: 5.0 },
            faces: {
                u: { left: { role: 'periodic' }, top: { role: 'neumann', value: 2.0 } },
                v: { all: { role: 'absorbing', factor: 0.25, value: 1.0 } }
            }
        };

        expect(resolveBoundarySide(bounds, 'u', 'left').role).toBe('periodic');
        expect(resolveBoundaryRule(resolveBoundarySide(bounds, 'u', 'left'))).toEqual({
            kind: 'periodic', factor: 1.0, bias: 0.0, value: 0.0
        });
        expect(resolveBoundaryRule(resolveBoundarySide(bounds, 'u', 'top'))).toEqual({
            kind: 'neumann', factor: 1.0, bias: 2.0, value: 2.0
        });
        expect(resolveBoundaryRule(resolveBoundarySide(bounds, 'v', 'right'))).toEqual({
            kind: 'edge', factor: 0.25, bias: 1.0, value: 1.0
        });
        expect(resolveBoundaryRule(resolveBoundarySide(bounds, 'other', 'left'))).toEqual({
            kind: 'fixed', factor: 0.0, bias: 5.0, value: 5.0
        });
        expect(resolveBoundaryRule(resolveBoundarySide(bounds, 'other', 'right'))).toEqual({
            kind: 'mirror', factor: -1.0, bias: 0.0, value: 0.0
        });
    });

    it('2. CPU halo emulation of SyncTasks must produce exact final ghost values for mixed wall-X/periodic-Y corners AND per-face periodic', async () => {
        const src = `
            // @grid 4x4
            // @ghosts 1
            // @boundary left wall
            // @boundary right wall
            // @boundary top periodic
            // @boundary bottom periodic
            // @boundary u left periodic
            // @boundary u right periodic
            // @face u scalar pingpong sync
            // @face v scalar pingpong sync
            // @rule noop fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {}
        `;
        const engine = await GpuCoreFactory.build('CpuHaloValues', src);
        const sync = new GpuBoundarySynchronizer({ device: engine.dispatcher.device, isInitialized: true } as any);
        const layout = engine.buffer.layout;
        const sr = layout.strideRow;
        const sf = layout.strideFace;
        const uSlot = engine.parityManager.getFaceIndices('u').read;
        const vSlot = engine.parityManager.getFaceIndices('v').read;

        // Allocate synthetic chunk buffer and poison ALL ghosts with -999
        const buf = new Float32Array(layout.strideChunkStandard).fill(-999);
        const setCell = (slot: number, x: number, y: number, val: number) => {
            buf[slot * sf + (y + 1) * sr + (x + 1)] = val;
        };
        const getGhost = (slot: number, px: number, py: number) => buf[slot * sf + py * sr + px];

        // Fill 4x4 interior for u and v with distinct values (10 + y*4 + x)
        for (let y = 0; y < 4; y++) {
            for (let x = 0; x < 4; x++) {
                const val = 10 + y * 4 + x; // row 0: 10..13, row 3: 22..25
                setCell(uSlot, x, y, val);
                setCell(vSlot, x, y, val);
            }
        }

        const tasks = (sync as any).buildSyncTasks(engine.vGrid, layout, 1, [
            { faceName: 'u', slot: uSlot, component: 0 },
            { faceName: 'v', slot: vSlot, component: 0 }
        ], false);

        executeSyncTasksCpu(tasks, buf);

        // u: periodic in X AND Y -> left ghost of (0,1) wraps to (3,1)=17; top-left corner (0,0) wraps to (3,3)=25
        expect(getGhost(uSlot, 0, 2)).toBe(17);
        expect(getGhost(uSlot, 0, 0)).toBe(25);
        expect(getGhost(uSlot, 5, 5)).toBe(10);

        // v: wall in X (-inner) AND periodic in Y -> left ghost of (0,1) = -14;
        //    all 4 corners overwritten (zero -999 left!):
        expect(getGhost(vSlot, 0, 2)).toBe(-14);
        expect(getGhost(vSlot, 0, 0)).toBe(-22); // wall(-1, y=3) = -v(0,3) = -22
        expect(getGhost(vSlot, 5, 0)).toBe(-25); // wall(4,  y=3) = -v(3,3) = -25
        expect(getGhost(vSlot, 0, 5)).toBe(-10); // wall(-1, y=0) = -v(0,0) = -10
        expect(getGhost(vSlot, 5, 5)).toBe(-13); // wall(4,  y=0) = -v(3,0) = -13

        sync.destroy();
        engine.destroy();
    });

    it('3. Workflow reduce with targetGlobal must execute 2-pass GPU-only inside the SAME batched CommandEncoder (0 mapAsync, 1 submit for N ticks)', async () => {
        const context = new HypercubeGPUContext();
        await context.initialize();

        const descriptor: any = {
            name: 'GpuOnlyBatchReduce',
            version: '8.0',
            faces: [{ name: 'u', type: 'scalar', isSynchronized: false, isPingPong: true }],
            globals: [{ name: 'total', type: 'f32', count: 1 }],
            rules: [{ type: 'step', entryPoint: 'main', source: '' }],
            workflow: [
                { type: 'compute', name: 'c1', kernel: 'step' },
                { type: 'reduce', name: 'sum_u', face: 'u', targetGlobal: 'total' }
            ],
            requirements: { ghostCells: 0, pingPong: true, is3D: false }
        };
        const config: any = {
            dimensions: { nx: 8, ny: 8, nz: 1 },
            chunks: { x: 1, y: 1, z: 1 },
            boundaries: { all: { role: 'wall' } },
            params: {},
            engine: 'GpuOnlyBatchReduce'
        };

        const contract = new DataContract(descriptor);
        const vGrid = new VirtualGrid(config, descriptor, contract);
        const parity = new ParityManager(contract);
        const buffer = new MasterBuffer(vGrid, parity, context);
        const uniforms = new UniformRing(vGrid, buffer, parity, context.device);
        const dispatcher = new GpuDispatcher(vGrid, buffer, uniforms, parity, context);
        const engine = new GpuEngine(vGrid, buffer, dispatcher, parity, context);

        await engine.use({ step: `@compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1) fn main() {}` });

        // Must be batchable because reduce writes directly to targetGlobal on GPU!
        expect(engine.graph.canBatch({ step: `@compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1) fn main() {}` })).toBe(true);

        const encSpy = vi.spyOn(context.device, 'createCommandEncoder');
        const submitSpy = vi.spyOn(context.device.queue, 'submit');
        const reduceCpuSpy = vi.spyOn(dispatcher, 'reduce');
        encSpy.mockClear();
        submitSpy.mockClear();
        reduceCpuSpy.mockClear();

        await engine.step(4);

        // All 4 ticks (compute + 2-pass reduce -> gpuGlobalBuffer) recorded in 1 single CommandEncoder & 1 submit, ZERO CPU mapAsync!
        expect(encSpy).toHaveBeenCalledTimes(1);
        expect(submitSpy).toHaveBeenCalledTimes(1);
        expect(reduceCpuSpy).toHaveBeenCalledTimes(0);

        engine.destroy();
    });

    it('4. Direct face writeFace/readFace must NEVER allocate a full-grid HostMemory mirror (hasHostMirror stays false)', async () => {
        const src = `
            // @grid 32x32
            // @chunks 2x2
            // @ghosts 1
            // @face u scalar pingpong sync
            // @face v scalar pingpong sync
            // @face w scalar pingpong sync
            // @rule noop fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {}
        `;
        const engine = await GpuCoreFactory.build('ZeroMirrorDirectIO', src, { storageMode: 'sharded' });
        expect(engine.buffer.hasHostMirror).toBe(false);

        const input = new Float32Array(32 * 32);
        for (let i = 0; i < input.length; i++) input[i] = i + 1;

        await engine.writeFace('u', input, undefined, true);
        expect(engine.buffer.hasHostMirror).toBe(false);

        const output = await engine.readFace('u');
        expect(engine.buffer.hasHostMirror).toBe(false);
        expect(output[0]).toBe(1);
        expect(output[32 * 32 - 1]).toBe(1024);
        expect(output[17 * 32 + 19]).toBe(17 * 32 + 19 + 1);

        engine.destroy();
    });
});
