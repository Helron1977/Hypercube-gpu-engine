import { describe, it, expect, vi } from 'vitest';
import { WgslReflect } from 'wgsl_reflect';
import {
    KernelCompiler,
    createUniformLayout,
    GpuCoreFactory
} from '../../../src/index';

describe('High-ROI WebGPU Optimizations Certification (TDD)', () => {

    describe('1. Hierarchical Workgroup Tree Reduction (workgroupReduceAdd)', () => {
        it('should emit var<workgroup> tree reduction helper in Reduction mode matching workgroup size', () => {
            const compiler = new KernelCompiler();
            const layout = createUniformLayout(8, 16);
            const faces: any[] = [{ name: 'u', type: 'scalar', pointerOffset: 0, numSlots: 1, numComponents: 1 }];
            const src = `
                @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
                fn main(
                    @builtin(global_invocation_id) id: vec3<u32>,
                    @builtin(local_invocation_index) lid: u32
                ) {
                    var v = 0.0;
                    if (id.x < uniforms.nx && id.y < uniforms.ny) { v = read_u(id.x, id.y); }
                    workgroupReduceAdd(0u, lid, v, uniforms.params[7u]);
                }
            `;

            const res = compiler.compile('ReduceTree', src, faces, layout, [], [], { x: 16, y: 16, z: 1 }, false, false, 'Reduction');
            expect(res.code).toContain('var<workgroup> _hc_reduce_sram: array<f32, 256>;');
            expect(res.code).toContain('fn workgroupReduceAdd(idx: u32, lid: u32, val: f32, scale: f32)');
            expect(res.code).toContain('workgroupBarrier();');
            expect(() => new WgslReflect(res.code)).not.toThrow();
        });

        it('should isolate Reduction bindGroupCache per GPUComputePipeline instance when multiple reduction shaders run', async () => {
            const source = `
                // @grid 8x8
                // @face u scalar pingpong sync
                // @rule noop fn main
                @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {}
            `;
            const engine = await GpuCoreFactory.build('MultiReduceBindGroup', source);
            const bgSpy = vi.spyOn(engine.dispatcher.device, 'createBindGroup');
            bgSpy.mockClear();

            const customA = `@compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1) fn main(@builtin(global_invocation_id) id: vec3<u32>) { atomicAdd_reduction(0u, read_u(id.x, id.y), uniforms.params[7u]); }`;
            await engine.io.reduceField('u', customA);
            await engine.io.sumField('u');

            // customA (1) + sumField pass1 (1) + sumField pass2 finalize (1) = 3 distinct cached bind groups
            expect(bgSpy).toHaveBeenCalledTimes(3);
            await engine.io.sumField('u');
            expect(bgSpy).toHaveBeenCalledTimes(3);

            engine.destroy();
        });
    });

    describe('2. Compile-Time Geometry Specialization Constants (const STRIDE_ROW / SLICE_SIZE / STRIDE_FACE / GHOSTS)', () => {
        it('should specialize geometry constants in WGSL when geometry metadata is passed to KernelCompiler', () => {
            const compiler = new KernelCompiler();
            const layout = createUniformLayout(8, 16);
            const faces: any[] = [{ name: 'u', type: 'scalar', isPingPong: true, requiresSync: true, pointerOffset: 0, numSlots: 2, numComponents: 1 }];
            const src = `
                @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                    write_u(id.x, id.y, read_u(id.x, id.y));
                }
            `;

            const res = compiler.compile(
                'SpecGeom', src, faces, layout, [], [], { x: 16, y: 16, z: 1 }, false, false, 'Simulation', 'main',
                { strideRow: 512, sliceSize: 262144, strideFace: 262144, ghosts: 0, nx: 512, ny: 512, nz: 1, isMonoChunk: true }
            );

            expect(res.code).toContain('const HYPERCUBE_GHOSTS: u32 = 0u;');
            expect(res.code).toContain('const HYPERCUBE_STRIDE_ROW: u32 = 512u;');
            expect(res.code).toContain('const HYPERCUBE_SLICE_SIZE: u32 = 262144u;');
            expect(res.code).toContain('const HYPERCUBE_STRIDE_FACE: u32 = 262144u;');
            expect(res.code).toContain('HYPERCUBE_STRIDE_ROW');
            expect(res.code).toContain('HYPERCUBE_STRIDE_FACE');
            // getIndex & accessors should use compile-time constants instead of uniforms.strideRow / uniforms.strideFace
            expect(res.code).not.toContain('uniforms.strideRow');
            expect(res.code).not.toContain('uniforms.strideFace');
            expect(() => new WgslReflect(res.code)).not.toThrow();
        });
    });

    describe('3. Zero-Barrier Inline Boundary Accessor (read_bc_<face>) for Mono-Chunk & Ghost Pass-Through for Multi-Chunk', () => {
        it('should emit bitmask periodic wrap in read_bc_u for power-of-2 mono-chunk grid with ghosts=0', () => {
            const compiler = new KernelCompiler();
            const layout = createUniformLayout(8, 16);
            const faces: any[] = [{ name: 'u', type: 'scalar', isPingPong: true, requiresSync: true, pointerOffset: 0, numSlots: 2, numComponents: 1 }];
            const src = `
                @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                    let ix = i32(id.x);
                    let iy = i32(id.y);
                    write_u(id.x, id.y, read_bc_u(ix - 1, iy));
                }
            `;

            const res = compiler.compile(
                'InlinePeriodic', src, faces, layout, [], [], { x: 16, y: 16, z: 1 }, false, false, 'Simulation', 'main',
                { strideRow: 512, sliceSize: 262144, strideFace: 262144, ghosts: 0, nx: 512, ny: 512, nz: 1, isMonoChunk: true, boundaries: { all: { role: 'periodic' } } }
            );

            expect(res.code).toContain('fn read_bc_u(ix: i32, iy: i32) -> f32');
            // Power-of-2 fast bitmask wrap (& 511u)
            expect(res.code).toContain('& 511u');
            expect(() => new WgslReflect(res.code)).not.toThrow();
        });

        it('should emit inline mixed physical BCs (dirichlet, outflow, wall, absorbing) in read_bc_u when ghosts=0', () => {
            const compiler = new KernelCompiler();
            const layout = createUniformLayout(8, 16);
            const faces: any[] = [{ name: 'u', type: 'scalar', isPingPong: true, requiresSync: true, pointerOffset: 0, numSlots: 2, numComponents: 1 }];
            const src = `
                @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                    write_u(id.x, id.y, read_bc_u(i32(id.x) - 1, i32(id.y)));
                }
            `;

            const res = compiler.compile(
                'InlineMixedBC', src, faces, layout, [], [], { x: 8, y: 8, z: 1 }, false, false, 'Simulation', 'main',
                {
                    strideRow: 16, sliceSize: 128, strideFace: 128, ghosts: 0, nx: 8, ny: 8, nz: 1, isMonoChunk: true,
                    boundaries: {
                        left: { role: 'dirichlet', value: 10.0 },
                        right: { role: 'outflow' },
                        top: { role: 'wall' },
                        bottom: { role: 'absorbing', factor: 0.5 }
                    }
                }
            );

            expect(res.code).toContain('fn read_bc_u(ix: i32, iy: i32) -> f32');
            expect(res.code).toContain('return 10'); // dirichlet inline return
            expect(() => new WgslReflect(res.code)).not.toThrow();
        });

        it('should use direct ghost-buffer indexing in read_bc_u when ghosts > 0 and bypass GpuBoundarySynchronizer when ghosts === 0', async () => {
            const source = `
                // @grid 16x16
                // @boundary all periodic
                // @face u scalar pingpong sync
                // @rule main fn main
                @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                    if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
                    write_u(id.x, id.y, read_bc_u(i32(id.x) - 1, i32(id.y)));
                }
            `;
            const engine = await GpuCoreFactory.build('ZeroGhostInlineBC', source);
            const syncSpy = vi.spyOn(engine.dispatcher.boundarySync, 'syncAll');

            // ghosts === 0 -> ZERO boundarySync calls during step(10)!
            await engine.step(10);
            expect(syncSpy).not.toHaveBeenCalled();

            engine.destroy();
        });

        it('should emit multi-component 3D read_bc_f(ix, iy, iz, d) for both ghosts>0 and ghosts=0 inline', () => {
            const compiler = new KernelCompiler();
            const layout = createUniformLayout(8, 16);
            const faces: any[] = [{ name: 'f', type: 'scalar', isPingPong: true, requiresSync: true, pointerOffset: 0, numSlots: 2, numComponents: 19 }];
            const src = `
                @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, HYPERCUBE_WG_Z)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                    write_f(id.x, id.y, id.z, 0u, read_bc_f(i32(id.x) - 1, i32(id.y), i32(id.z) + 1, 0u));
                }
            `;

            const resGhosts = compiler.compile(
                'MultiComp3DGhosts', src, faces, layout, [], [], { x: 4, y: 4, z: 4 }, true, false, 'Simulation', 'main',
                { strideRow: 10, sliceSize: 100, strideFace: 1000, ghosts: 1, nx: 8, ny: 8, nz: 8, isMonoChunk: false, boundaries: { all: { role: 'periodic' } } }
            );
            expect(resGhosts.code).toContain('fn read_bc_f(ix: i32, iy: i32, iz: i32, d: u32) -> f32');
            expect(resGhosts.code).toContain('(uniforms.faces[0u][0u] + d) * HYPERCUBE_STRIDE_FACE + off');
            expect(() => new WgslReflect(resGhosts.code)).not.toThrow();

            const resInline = compiler.compile(
                'MultiComp3DInline', src, faces, layout, [], [], { x: 4, y: 4, z: 4 }, true, false, 'Simulation', 'main',
                { strideRow: 8, sliceSize: 64, strideFace: 512, ghosts: 0, nx: 8, ny: 8, nz: 8, isMonoChunk: true, boundaries: { all: { role: 'periodic' } } }
            );
            expect(resInline.code).toContain('fn read_bc_f(ix: i32, iy: i32, iz: i32, d: u32) -> f32');
            expect(resInline.code).toContain('(u32(iz) & 7u) * HYPERCUBE_SLICE_SIZE');
            expect(resInline.code).toContain('(uniforms.faces[0u][0u] + d) * HYPERCUBE_STRIDE_FACE + off');
            expect(() => new WgslReflect(resInline.code)).not.toThrow();
        });
    });
});
