import { describe, it, expect, vi } from 'vitest';
import { WgslReflect } from 'wgsl_reflect';
import {
    GpuCoreFactory,
    GpuBoundarySynchronizer,
    KernelCompiler,
    createUniformLayout
} from '../../../src/index';

describe('Blind Spots Certification — Halo 2D/3D Zero-Race & Extended @tile (TDD)', () => {

    describe('Angle mort #2 — GpuBoundarySynchronizer (Zero-Race, 3D Strided Collapsing, 1-Chunk Periodic, 2D Dispatch)', () => {
        function expandTaskOffsets(tasks: any[]): { dstCounts: Map<number, number>; pairs: Array<{ src: number; dst: number }> } {
            const dstCounts = new Map<number, number>();
            const pairs: Array<{ src: number; dst: number }> = [];
            for (const t of tasks) {
                const countInner = t.countInner ?? t.count;
                const strideInner = t.strideInner ?? t.stride;
                const countOuter = t.countOuter ?? 1;
                const strideOuter = t.strideOuter ?? 0;
                for (let o = 0; o < countOuter; o++) {
                    for (let i = 0; i < countInner; i++) {
                        const delta = o * strideOuter + i * strideInner;
                        const src = t.srcOffset + delta;
                        const dst = t.dstOffset + delta;
                        dstCounts.set(dst, (dstCounts.get(dst) || 0) + 1);
                        pairs.push({ src, dst });
                    }
                }
            }
            return { dstCounts, pairs };
        }

        it('should produce 100% disjoint destination writes and interior-only source reads for 2D 2x2 periodic grid (zero data race)', async () => {
            const source = `
                // @grid 16x16
                // @chunks 2x2
                // @ghosts 1
                // @face u scalar pingpong sync
                // @rule main fn main
                @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {}
            `;
            const engine = await GpuCoreFactory.build('HaloRace2D', source, {
                boundaries: { all: { role: 'periodic' } }
            });
            const sync = new GpuBoundarySynchronizer({ device: engine.dispatcher.device, isInitialized: true } as any);
            const tasks = (sync as any).buildSyncTasks(engine.vGrid, engine.buffer.layout, 1, [0]);

            const { dstCounts, pairs } = expandTaskOffsets(tasks);
            // Every written ghost cell must have EXACTLY ONE writer (no race condition)
            for (const [dst, count] of dstCounts.entries()) {
                expect(count, `Duplicate write detected at buffer offset ${dst}`).toBe(1);
            }

            // Every chunk is 8x8 with ghost=1 -> 4 faces (4*8 = 32) + 4 corners (4) = 36 ghost cells per chunk -> 144 total
            expect(dstCounts.size).toBe(4 * 36);

            // Sequential X -> Y stages: Stage 0 reads strictly interior [1..8]x[1..8];
            // Stage 1 reads [0..9]x[1..8] (interior + Stage 0 X-ghosts) and NEVER overlaps its own dsts.
            const { strideRow, strideChunkStandard } = engine.buffer.layout;
            for (const stage of [0, 1]) {
                const stTasks = tasks.filter((t: any) => t.stage === stage);
                const stExp = expandTaskOffsets(stTasks);
                for (const { src } of stExp.pairs) {
                    expect(stExp.dstCounts.has(src), `Intra-stage RW race at offset ${src} in stage ${stage}`).toBe(false);
                    const local = src % strideChunkStandard;
                    const y = Math.floor(local / strideRow);
                    const x = local % strideRow;
                    expect(x).toBeGreaterThanOrEqual(stage === 0 ? 1 : 0);
                    expect(x).toBeLessThanOrEqual(stage === 0 ? 8 : 9);
                    expect(y).toBeGreaterThanOrEqual(1);
                    expect(y).toBeLessThanOrEqual(8);
                }
            }

            sync.destroy();
            engine.destroy();
        });

        it('should collapse 3D halo faces into O(1) 2D-strided tasks per face/edge/corner with zero overlapping writes', async () => {
            const source = `
                // @grid 16x16x16
                // @chunks 2x2x2
                // @ghosts 1
                // @face phi scalar pingpong sync
                // @rule main fn main
                @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, HYPERCUBE_WG_Z)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {}
            `;
            const engine = await GpuCoreFactory.build('HaloCollapse3D', source, {
                boundaries: { all: { role: 'periodic' } }
            });
            const sync = new GpuBoundarySynchronizer({ device: engine.dispatcher.device, isInitialized: true } as any);
            const tasks = (sync as any).buildSyncTasks(engine.vGrid, engine.buffer.layout, 1, [0]);

            // Unified sequential X->Y->Z stages: 8 chunks * 6 axial faces * 1 ghost layer = 48 tasks (covers all 26 neighbors!)
            expect(tasks.length).toBe(8 * 6);

            const { dstCounts } = expandTaskOffsets(tasks);
            for (const [dst, count] of dstCounts.entries()) {
                expect(count, `Duplicate 3D write at offset ${dst}`).toBe(1);
            }

            // Per 8x8x8 chunk with ghost=1: shell volume = 10^3 - 8^3 = 488 voxels -> 8 chunks * 488 = 3904
            expect(dstCounts.size).toBe(8 * (10 * 10 * 10 - 8 * 8 * 8));

            const { strideRow, sliceSize, strideChunkStandard } = engine.buffer.layout;
            for (const stage of [0, 1, 2]) {
                const stExp = expandTaskOffsets(tasks.filter((t: any) => t.stage === stage));
                for (const { src } of stExp.pairs) {
                    expect(stExp.dstCounts.has(src), `Intra-stage 3D RW race at offset ${src} in stage ${stage}`).toBe(false);
                    const local = src % strideChunkStandard;
                    const z = Math.floor(local / sliceSize);
                    const rem = local % sliceSize;
                    const y = Math.floor(rem / strideRow);
                    const x = rem % strideRow;
                    expect(x).toBeGreaterThanOrEqual(stage === 0 ? 1 : 0);
                    expect(x).toBeLessThanOrEqual(stage === 0 ? 8 : 9);
                    expect(y).toBeGreaterThanOrEqual(stage <= 1 ? 1 : 0);
                    expect(y).toBeLessThanOrEqual(stage <= 1 ? 8 : 9);
                    expect(z).toBeGreaterThanOrEqual(1);
                    expect(z).toBeLessThanOrEqual(8);
                }
            }

            sync.destroy();
            engine.destroy();
        });

        it('should synchronize ghost cells on a 1-chunk periodic grid (self-joints)', async () => {
            const source = `
                // @grid 16x16
                // @chunks 1x1
                // @ghosts 1
                // @face u scalar pingpong sync
                // @rule main fn main
                @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {}
            `;
            const engine = await GpuCoreFactory.build('HaloPeriodicSingle', source, {
                boundaries: { all: { role: 'periodic' } }
            });
            const device = engine.dispatcher.device;
            const submitSpy = vi.spyOn(device.queue, 'submit');
            submitSpy.mockClear();

            const sync = new GpuBoundarySynchronizer({ device, isInitialized: true } as any);
            sync.syncAll(engine.vGrid, engine.buffer, engine.parityManager, 'write');

            expect(submitSpy).toHaveBeenCalledTimes(1);

            sync.destroy();
            engine.destroy();
        });

        it('should use 2D workgroup dispatch when taskCount exceeds 65535 without truncating tasks', async () => {
            const source = `
                // @grid 16x8
                // @chunks 2x1
                // @ghosts 1
                // @face u scalar pingpong sync
                // @rule main fn main
                @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {}
            `;
            const engine = await GpuCoreFactory.build('Halo2DDispatch', source, {
                boundaries: { all: { role: 'periodic' } }
            });
            const device = engine.dispatcher.device;
            const sync = new GpuBoundarySynchronizer({ device, isInitialized: true } as any);

            // Prime cache then simulate 70000 tasks on stage 0
            sync.syncAll(engine.vGrid, engine.buffer, engine.parityManager, 'write');
            const firstPlan = Array.from((sync as any).stagePlans.values())[0] as any[][];
            firstPlan[0][0].taskCount = 70000;

            const dispatchSpy = vi.fn();
            const fakeEncoder: any = {
                beginComputePass: () => ({
                    setPipeline: vi.fn(),
                    setBindGroup: vi.fn(),
                    dispatchWorkgroups: dispatchSpy,
                    end: vi.fn()
                })
            };

            sync.syncAll(engine.vGrid, engine.buffer, engine.parityManager, 'write', fakeEncoder);
            expect(dispatchSpy).toHaveBeenCalledWith(65535, 2, 1);

            sync.destroy();
            engine.destroy();
        });
    });

    describe('Angle mort #3 — Extended @tile (3D Scalar, 2D vec2/vec4, and 16KB SRAM Budget Guard)', () => {
        it('should emit valid 3D var<workgroup> SRAM tiling helpers using uniforms.sliceSize', () => {
            const compiler = new KernelCompiler();
            const layout = createUniformLayout(8, 16);
            const faces: any[] = [
                { name: 'phi', type: 'scalar', isPingPong: true, requiresSync: true, pointerOffset: 0, numSlots: 2, numComponents: 1 }
            ];
            const source = `
                // @face phi scalar pingpong sync
                // @tile phi 1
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

            const res = compiler.compile('Tiled3D', source, faces, layout, [], [], { x: 4, y: 4, z: 4 }, true);
            // (4+2)^3 = 216
            expect(res.code).toContain('var<workgroup> _hc_tile_phi: array<f32, 216>;');
            expect(res.code).toContain('fn load_tile_phi(lid: vec3<u32>, gid: vec3<u32>)');
            expect(res.code).toContain('fn read_tile_phi(lid: vec3<u32>, dx: i32, dy: i32, dz: i32) -> f32');
            expect(res.code).toContain('uniforms.sliceSize');
            expect(() => new WgslReflect(res.code)).not.toThrow();
        });

        it('should emit valid 2D vec2 and vec4 var<workgroup> SRAM tiling helpers for multi-component faces', () => {
            const compiler = new KernelCompiler();
            const layout = createUniformLayout(8, 16);
            const faces: any[] = [
                { name: 'vel', type: 'vec2', isPingPong: true, requiresSync: true, pointerOffset: 0, numSlots: 2, numComponents: 2 },
                { name: 'q', type: 'vec4', isPingPong: false, requiresSync: false, pointerOffset: 4, numSlots: 1, numComponents: 4 }
            ];
            const source = `
                // @face vel vec2 pingpong sync
                // @face q vec4
                // @tile vel 1
                // @tile q 1
                @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
                fn main(
                    @builtin(global_invocation_id) gid: vec3<u32>,
                    @builtin(local_invocation_id) lid: vec3<u32>
                ) {
                    load_tile_vel(lid.xy, gid.xy);
                    load_tile_q(lid.xy, gid.xy);
                    if (gid.x >= uniforms.nx || gid.y >= uniforms.ny) { return; }
                    let v = read_tile_vel(lid.xy, 1, 0);
                    let qv = read_tile_q(lid.xy, 0, -1);
                    write_vel(gid.x, gid.y, 0u, v.x + qv.x);
                    write_vel(gid.x, gid.y, 1u, v.y + qv.w);
                }
            `;

            const res = compiler.compile('TiledVec2Vec4', source, faces, layout, [], [], { x: 8, y: 8, z: 1 }, false);
            expect(res.code).toContain('var<workgroup> _hc_tile_vel: array<vec2<f32>, 100>;');
            expect(res.code).toContain('fn read_tile_vel(lid: vec2<u32>, dx: i32, dy: i32) -> vec2<f32>');
            expect(res.code).toContain('var<workgroup> _hc_tile_q: array<vec4<f32>, 100>;');
            expect(res.code).toContain('fn read_tile_q(lid: vec2<u32>, dx: i32, dy: i32) -> vec4<f32>');
            expect(() => new WgslReflect(res.code)).not.toThrow();
        });

        it('should reject @tile configurations exceeding WebGPU 16384-byte workgroup SRAM budget', () => {
            const compiler = new KernelCompiler();
            const layout = createUniformLayout(8, 16);
            const faces: any[] = [
                { name: 'phi', type: 'scalar', isPingPong: true, requiresSync: true, pointerOffset: 0, numSlots: 2, numComponents: 1 }
            ];
            const source = `
                // @face phi scalar pingpong sync
                // @tile phi 1
                @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, HYPERCUBE_WG_Z)
                fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
                    load_tile_phi(lid, gid);
                }
            `;

            // (16+2)^3 * 4 bytes = 23328 bytes > 16384 bytes WebGPU guarantee
            expect(() =>
                compiler.compile('TooBigTile3D', source, faces, layout, [], [], { x: 16, y: 16, z: 16 }, true)
            ).toThrow(/16384|SRAM|workgroup/i);
        });

        it('should resolve vec2/vec3/vec4 numComponents in DataContract and support component-indexed I/O', async () => {
            const source = `
                // @grid 4x4
                // @face vel vec2 pingpong sync
                // @face q vec4
                // @rule main fn main
                @compute @workgroup_size(4, 4, 1)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {}
            `;
            const engine = await GpuCoreFactory.build('VecIoTest', source);
            expect(engine.vGrid.dataContract.getFace('vel')?.numComponents).toBe(2);
            expect(engine.vGrid.dataContract.getFace('q')?.numComponents).toBe(4);

            const c0 = new Float32Array(16).fill(3.5);
            const c1 = new Float32Array(16).fill(-9.25);
            await engine.io.writeFace('vel', c0, undefined, true, 0);
            await engine.io.writeFace('vel', c1, undefined, true, 1);

            const r0 = await engine.io.readFace('vel', undefined, 0);
            const r1 = await engine.io.readFace('vel', undefined, 1);
            expect(r0[0]).toBe(3.5);
            expect(r1[0]).toBe(-9.25);
            expect(() => engine.buffer.getFaceData(engine.vGrid.chunks[0].id, 'vel', 0, 2)).toThrow(/out of bounds/i);

            engine.destroy();
        });
    });
});
