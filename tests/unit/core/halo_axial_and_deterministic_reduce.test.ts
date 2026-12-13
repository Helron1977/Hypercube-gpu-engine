import { describe, it, expect } from 'vitest';
import { WgslReflect } from 'wgsl_reflect';
import {
    GpuCoreFactory,
    GpuBoundarySynchronizer,
    KernelCompiler,
    createUniformLayout
} from '../../../src/index';

describe('Lot S7 — Mixed Halo Corners, Per-Face Periodic with Ghosts, Global Buffer Isolation & Bit-Exact Reduction (TDD)', () => {

    it('1. Per-face periodic with ghosts>0 must emit periodic wrap (factor=1) instead of silently falling back to wall (factor=-1)', async () => {
        const src = `
            // @grid 4x4
            // @ghosts 1
            // @boundary all wall
            // @boundary u left periodic
            // @boundary u right periodic
            // @face u scalar pingpong sync
            // @face v scalar pingpong sync
            // @rule noop fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {}
        `;
        const engine = await GpuCoreFactory.build('PerFacePeriodicGhosts', src);
        const sync = new GpuBoundarySynchronizer({ device: engine.dispatcher.device, isInitialized: true } as any);

        const uSlot = engine.parityManager.getFaceIndices('u').read;
        const vSlot = engine.parityManager.getFaceIndices('v').read;
        const tasks: any[] = (sync as any).buildSyncTasks(
            engine.vGrid,
            engine.buffer.layout,
            1,
            [
                { faceName: 'u', slot: uSlot, component: 0 },
                { faceName: 'v', slot: vSlot, component: 0 }
            ],
            false
        );

        const sf = engine.buffer.layout.strideFace;
        const uXTasks = tasks.filter(t => t.stage === 0 && Math.floor(t.dstOffset / sf) === uSlot);
        const vXTasks = tasks.filter(t => t.stage === 0 && Math.floor(t.dstOffset / sf) === vSlot);

        // u left/right must be periodic copies (factor = 1, bias = 0, srcOffset != dstOffset)
        expect(uXTasks).toHaveLength(2);
        for (const t of uXTasks) {
            expect(t.factor).toBe(1.0);
            expect(t.bias).toBe(0.0);
            expect(Math.abs(t.dstOffset - t.srcOffset)).toBe(4); // wrapped across nx=4!
        }

        // v left/right must remain wall (factor = -1)
        expect(vXTasks).toHaveLength(2);
        for (const t of vXTasks) {
            expect(t.factor).toBe(-1.0);
        }

        sync.destroy();
        engine.destroy();
    });

    it('2. Mixed boundaries (wall in X + periodic in Y) must run Y periodic in Stage 1 over fullX = nx + 2*ghosts to fill all 4 halo corners', async () => {
        const src = `
            // @grid 4x4
            // @ghosts 1
            // @boundary left wall
            // @boundary right wall
            // @boundary top periodic
            // @boundary bottom periodic
            // @face u scalar pingpong sync
            // @rule noop fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {}
        `;
        const engine = await GpuCoreFactory.build('MixedWallXPeriodicY', src);
        const sync = new GpuBoundarySynchronizer({ device: engine.dispatcher.device, isInitialized: true } as any);
        const slot = engine.parityManager.getFaceIndices('u').read;

        const tasks: any[] = (sync as any).buildSyncTasks(
            engine.vGrid,
            engine.buffer.layout,
            1,
            [{ faceName: 'u', slot, component: 0 }],
            false
        );

        const stage0 = tasks.filter(t => t.stage === 0);
        const stage1 = tasks.filter(t => t.stage === 1);

        // Stage 0: left & right wall (X)
        expect(stage0).toHaveLength(2);
        // Stage 1: top & bottom periodic (Y) MUST cover fullX = 4 + 2*1 = 6 cells (including X ghosts -> all 4 corners!)
        expect(stage1).toHaveLength(2);
        for (const t of stage1) {
            expect(t.countInner).toBe(6);
            expect(t.factor).toBe(1.0);
            expect(t.bias).toBe(0.0);
        }

        sync.destroy();
        engine.destroy();
    });

    it('3. Accessing rawGlobalBuffer must NOT materialize HostMemory (standard/atomic CPU mirror remains unallocated)', async () => {
        const src = `
            // @grid 64x64
            // @global total f32 1
            // @face u scalar pingpong
            // @rule main fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {}
        `;
        const engine = await GpuCoreFactory.build('IsolatedGlobalHost', src);
        expect(engine.buffer.hasHostMirror).toBe(false);

        const gBuf = engine.buffer.rawGlobalBuffer;
        expect(gBuf.byteLength).toBe(4);
        // Standard/atomic HostMemory MUST still be null (0 MB CPU mirror allocated!)
        expect(engine.buffer.hasHostMirror).toBe(false);

        engine.destroy();
    });

    it('4. Deterministic reduction block (workgroupReduceSlot) must emit lock-free f32 partial array without CAS atomics', () => {
        const compiler = new KernelCompiler();
        const layout = createUniformLayout(8, 16);
        const faces: any[] = [{ name: 'u', type: 'scalar', pointerOffset: 0, numSlots: 1, numComponents: 1 }];
        const src = `
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(
                @builtin(global_invocation_id) id: vec3<u32>,
                @builtin(local_invocation_index) lid: u32,
                @builtin(workgroup_id) wg: vec3<u32>,
                @builtin(num_workgroups) nwg: vec3<u32>
            ) {
                var val = 0.0;
                if (id.x < uniforms.nx && id.y < uniforms.ny) { val = read_u(id.x, id.y); }
                let wgIdx = (wg.z * nwg.y + wg.y) * nwg.x + wg.x;
                workgroupReduceSlot(0u, wgIdx, lid, val);
            }
        `;
        const res = compiler.compile('DetReduce', src, faces, layout, [], [], { x: 16, y: 16, z: 1 }, false, false, 'Reduction');
        expect(res.code).toContain('var<storage, read_write> reduction_partials: array<f32>;');
        expect(res.code).toContain('fn workgroupReduceSlot(');
        expect(res.code).not.toContain('atomicCompareExchangeWeak');
        expect(() => new WgslReflect(res.code)).not.toThrow();
    });
});
