import { describe, it, expect, vi } from 'vitest';
import { WgslReflect } from 'wgsl_reflect';
import {
    GpuCoreFactory,
    KernelCompiler,
    DirectiveScanner,
    DataContract,
    createUniformLayout,
    BoundaryCode
} from '../../../src/index';

describe('Production Readiness Audit — P0, P1 & P3 Fixes (TDD)', () => {
    it('P0-2: MasterBuffer.gpuOutputTexture must always be a 2D texture [nx, ny, 1] even for 3D grids', async () => {
        const src = `
            // @grid 16x12x8
            // @face u scalar pingpong
            // @rule step fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, HYPERCUBE_WG_Z)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {}
        `;
        const eng = await GpuCoreFactory.build('Tex3D2D', src);
        const texSpy = vi.spyOn(eng.dispatcher.device, 'createTexture');
        texSpy.mockClear();

        void eng.buffer.gpuOutputTexture;
        expect(texSpy).toHaveBeenCalledTimes(1);
        const desc = texSpy.mock.calls[0][0] as GPUTextureDescriptor;
        expect(desc.size).toEqual([16, 12, 1]);
        eng.destroy();
    });

    it('P0-3: WgslInlineBoundaryBlock emits valid typed Dirichlet returns for f16x2, f16x4, u32, and i32', () => {
        const compiler = new KernelCompiler();
        const layout = createUniformLayout(8, 16);
        const geom = {
            strideRow: 16, sliceSize: 256, strideFace: 256, ghosts: 0,
            nx: 8, ny: 8, nz: 1, isMonoChunk: true,
            boundaries: { left: { role: 'dirichlet', value: 3 }, all: { role: 'outflow' } }
        };

        for (const [type, expectedRet] of [
            ['f16x2', 'return vec2<f32>(3.0);'],
            ['f16x4', 'return vec4<f32>(3.0);'],
            ['u32', 'return 3u;'],
            ['i32', 'return 3i;']
        ] as const) {
            const faces: any[] = [{ name: 'u', type, pointerOffset: 0, numSlots: 2, numComponents: type === 'f16x4' ? 2 : 1 }];
            const src = `
                @compute @workgroup_size(8, 8, 1)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                    let v = read_bc_u(i32(id.x) - 1, i32(id.y));
                    write_u(id.x, id.y, v);
                }
            `;
            const res = compiler.compile(`TypedBC_${type}`, src, faces, layout, [], [], { x: 8, y: 8, z: 1 }, false, false, 'Simulation', 'main', geom);
            expect(res.code).toContain(expectedRet);
            expect(() => new WgslReflect(res.code)).not.toThrow();
        }
    });

    it('P0-4: GpuCoreFactory.build rejects malformed WGSL directives instead of silently ignoring report.errors', async () => {
        const badBoundary = `
            // @grid 8x8
            // @boundary all bogus_role
            // @face u scalar
            // @rule step fn main
            @compute @workgroup_size(8, 8, 1) fn main() {}
        `;
        await expect(GpuCoreFactory.build('BadBoundary', badBoundary)).rejects.toThrow(/Invalid @boundary/i);

        const badGrid = `
            // @grid nope
            // @face u scalar
            // @rule step fn main
            @compute @workgroup_size(8, 8, 1) fn main() {}
        `;
        await expect(GpuCoreFactory.build('BadGrid', badGrid)).rejects.toThrow(/Invalid @grid/i);
    });

    it('P1: DirectiveScanner supports comp=N on @face and DataContract rejects numSlots > 4', async () => {
        const src = `
            // @grid 8x8x8
            // @face f scalar pingpong comp=19
            // @rule step fn main
            @compute @workgroup_size(4, 4, 4) fn main() {}
        `;
        const report = new DirectiveScanner().scan(src);
        expect(report.directives.faces[0].numComponents).toBe(19);
        const eng = await GpuCoreFactory.build('Comp19Dir', src);
        expect(eng.vGrid.dataContract.getFace('f')?.numComponents).toBe(19);
        eng.destroy();

        expect(() => new DataContract({
            name: 'TooManySlots',
            version: '8.0',
            faces: [{ name: 'u', type: 'scalar', isSynchronized: false, numSlots: 5 }],
            rules: [],
            requirements: { ghostCells: 0, pingPong: false }
        })).toThrow(/numSlots/i);
    });

    it('P1: GpuRenderer & GpuSeeder throw on unknown face, handle uneven chunks/3D sliceZ, negative shapes, and batch seed submits', async () => {
        const src = `
            // @grid 15x16
            // @chunks 2x2
            // @face u scalar pingpong
            // @rule step fn main
            @compute @workgroup_size(8, 8, 1) fn main() {}
        `;
        const eng = await GpuCoreFactory.build('RendererSeederAudit', src);
        await expect(eng.rasterize('nonexistent')).rejects.toThrow(/Unknown face/i);
        await expect(eng.seed('nonexistent', 1, 1, 2, 1)).rejects.toThrow(/Unknown face/i);
        await expect(eng.dispatcher.rasterizeShapes('nonexistent')).rejects.toThrow(/Unknown face/i);

        // Uneven packed 2x2 chunks (8+7 in X): rasterize uses per-chunk originX (0 and 8) instead of floor(15/2)=7
        const writeSpy = vi.spyOn(eng.dispatcher.device.queue, 'writeBuffer');
        writeSpy.mockClear();
        await eng.rasterize('u');
        const rasterCalls = writeSpy.mock.calls.filter(c => c[2] instanceof Uint32Array && (c[2] as Uint32Array).length === 12);
        const originsX = rasterCalls.map(c => (c[2] as Uint32Array)[2]);
        expect(originsX).toContain(0);
        expect(originsX).toContain(8);

        // seed() on 4 chunks * 2 slots submits in 1 single queue.submit() instead of 8
        const submitSpy = vi.spyOn(eng.dispatcher.device.queue, 'submit');
        submitSpy.mockClear();
        await eng.seed('u', 4, 4, 2, 1.0);
        expect(submitSpy).toHaveBeenCalledTimes(1);

        // ShapeSubsystem preserves propertyValue: 0
        eng.shapes.add({ type: 'circle', position: { x: 4, y: 4 }, dimensions: { w: 2, h: 2 }, propertyValue: 0 });
        expect((eng.shapes as any).shapes[0].propertyValue).toBe(0);

        eng.destroy();

        // 3D uneven chunks in Z (10 = 4 + 3 + 3): sliceZ=8 belongs to chunk z=2 (origin.z=7, localZ=1)
        const src3d = `
            // @grid 8x8x10
            // @chunks 1x1x3
            // @face u scalar pingpong
            // @rule step fn main
            @compute @workgroup_size(4, 4, 2) fn main() {}
        `;
        const eng3d = await GpuCoreFactory.build('Uneven3DZ', src3d, { storageMode: 'sharded' });
        const w3d = vi.spyOn(eng3d.dispatcher.device.queue, 'writeBuffer');
        w3d.mockClear();
        await eng3d.rasterize('u', undefined, { sliceZ: 8 });
        const c3d = w3d.mock.calls.filter(c => c[2] instanceof Uint32Array && (c[2] as Uint32Array).length === 12);
        expect(c3d.length).toBe(1);
        expect((c3d[0][2] as Uint32Array)[9]).toBe(1); // localZ = 8 - 7 = 1
        eng3d.destroy();
    });

    it('P1: WgslTileBlock checks front/back periodic in 3D and per-face boundary overrides', () => {
        const compiler = new KernelCompiler();
        const layout = createUniformLayout(8, 16);
        const faces: any[] = [{ name: 'u', type: 'scalar', pointerOffset: 0, numSlots: 2, numComponents: 1 }];
        const src = `
            // @tile u 1
            @compute @workgroup_size(4, 4, 4)
            fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
                load_tile_u(lid, gid);
                write_u(gid.x, gid.y, gid.z, read_tile_u(lid, 0, 0, 0));
            }
        `;
        // X and Y periodic, Z wall -> must NOT bitmask-wrap Z
        const res = compiler.compile('Tile3DMixed', src, faces, layout, [], [], { x: 4, y: 4, z: 4 }, true, false, 'Simulation', 'main', {
            strideRow: 8, sliceSize: 64, strideFace: 512, ghosts: 0, nx: 8, ny: 8, nz: 8, isMonoChunk: true,
            boundaries: {
                left: { role: 'periodic' }, right: { role: 'periodic' },
                top: { role: 'periodic' }, bottom: { role: 'periodic' },
                front: { role: 'wall' }, back: { role: 'wall' }
            }
        });
        expect(res.code).toContain('clamp(wgOriginZ + tz + g');
        expect(() => new WgslReflect(res.code)).not.toThrow();
    });

    it('P3: GpuEngine.writeGlobal writes global directly, VirtualGrid emits only 6 axial joints, BoundaryCode is single source', async () => {
        const src = `
            // @grid 8x8
            // @chunks 2x2
            // @face u scalar pingpong
            // @global g f32 2
            // @rule step fn main
            @compute @workgroup_size(8, 8, 1) fn main() {}
        `;
        const eng = await GpuCoreFactory.build('WriteGlobalAndAxial', src);
        for (const ch of eng.vGrid.chunks) {
            expect(ch.joints.length).toBeLessThanOrEqual(6);
        }
        await eng.writeGlobal('g', [3.5, -2.25]);
        const vals = await eng.readGlobal('g');
        expect(Array.from(vals)).toEqual([3.5, -2.25]);
        expect(BoundaryCode.periodic).toBe(1);
        eng.destroy();
    });
});
