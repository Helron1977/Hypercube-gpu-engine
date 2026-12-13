import { describe, it, expect, vi } from 'vitest';
import fs from 'fs';
import path from 'path';
import { WgslReflect } from 'wgsl_reflect';
import {
    DirectiveScanner,
    KernelCompiler,
    createUniformLayout,
    MemoryLayout,
    DataContract,
    VirtualGrid,
    ParityManager,
    MasterBuffer,
    UniformStaging,
    GpuCoreFactory,
    HypercubeGPUContext
} from '../../../src/index';
import { LogicalPartitionMapper } from '../../../src/memory/LogicalPartitionMapper';

describe('Optimizations P3–P6 Certification (TDD)', () => {

    describe('P3 — Workgroup SRAM Tiling (@tile) & Vectorized vec4 Accessors', () => {
        it('should parse // @tile directives in DirectiveScanner with optional halo width', () => {
            const scanner = new DirectiveScanner();
            const source = `
                // @face u scalar pingpong sync
                // @face v scalar
                // @tile u 1
                // @tile v
            `;
            const report = scanner.scan(source);
            expect((report.directives as any).tiles).toEqual([
                { face: 'u', halo: 1 },
                { face: 'v', halo: 1 }
            ]);
        });

        it('should emit valid var<workgroup> SRAM tiling helpers when @tile is declared', () => {
            const compiler = new KernelCompiler();
            const layout = createUniformLayout(8, 16, 0);
            const faces: any[] = [
                { name: 'u', type: 'scalar', isPingPong: true, requiresSync: true, pointerOffset: 0, numSlots: 2, numComponents: 1 }
            ];
            const source = `
                // @face u scalar pingpong sync
                // @tile u 1
                @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
                fn main(
                    @builtin(global_invocation_id) gid: vec3<u32>,
                    @builtin(local_invocation_id) lid: vec3<u32>
                ) {
                    load_tile_u(lid.xy, gid.xy);
                    if (gid.x >= uniforms.nx || gid.y >= uniforms.ny) { return; }
                    let c = read_tile_u(lid.xy, 0, 0);
                    let lap = read_tile_u(lid.xy, 1, 0) + read_tile_u(lid.xy, -1, 0)
                            + read_tile_u(lid.xy, 0, 1) + read_tile_u(lid.xy, 0, -1) - 4.0 * c;
                    write_u(gid.x, gid.y, c + 0.1 * lap);
                }
            `;

            const res = compiler.compile('TiledLaplacian', source, faces, layout, [], [], { x: 8, y: 8, z: 1 }, false);
            expect(res.code).toContain('var<workgroup> _hc_tile_u:');
            expect(res.code).toContain('fn load_tile_u(lid: vec2<u32>, gid: vec2<u32>)');
            expect(res.code).toContain('fn read_tile_u(lid: vec2<u32>, dx: i32, dy: i32) -> f32');
            expect(res.code).toContain('workgroupBarrier();');

            // Verify generated WGSL parses cleanly with WgslReflect
            expect(() => new WgslReflect(res.code)).not.toThrow();
        });

        it('should emit read4_<face> and write4_<face> vec4 helpers on demand', () => {
            const compiler = new KernelCompiler();
            const layout = createUniformLayout(8, 16, 0);
            const faces: any[] = [
                { name: 'u', type: 'scalar', isPingPong: true, requiresSync: true, pointerOffset: 0, numSlots: 2, numComponents: 1 }
            ];
            const source = `
                @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
                fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
                    let x = gid.x * 4u;
                    let y = gid.y;
                    if (x >= uniforms.nx || y >= uniforms.ny) { return; }
                    let v4 = read4_u(x, y);
                    write4_u(x, y, v4 * 2.0);
                }
            `;

            const res = compiler.compile('Vec4Kernel', source, faces, layout, [], [], { x: 8, y: 8, z: 1 }, false);
            expect(res.code).toContain('fn read4_u(x: u32, y: u32) -> vec4<f32>');
            expect(res.code).toContain('fn write4_u(x: u32, y: u32, val: vec4<f32>)');
            expect(() => new WgslReflect(res.code)).not.toThrow();

            // Must NOT emit vec4 helpers when unused
            const plainSrc = `@compute @workgroup_size(8, 8, 1) fn main() { write_u(0u, 0u, 1.0); }`;
            const plainRes = compiler.compile('PlainKernel', plainSrc, faces, layout);
            expect(plainRes.code).not.toContain('fn read4_u');
        });
    });

    describe('P4 — 3D Cache Set-Associativity Anti-Aliasing Padding (sliceSize)', () => {
        it('should pad power-of-2 3D sliceSize (>= 4096) by +16 floats and expose sliceSize in Uniforms & getIndex3D', async () => {
            const context = new HypercubeGPUContext();
            await context.initialize();

            const descriptor: any = {
                name: 'Grid3DPow2',
                version: '7.2',
                faces: [{ name: 'phi', type: 'scalar', isSynchronized: false, isPingPong: false }],
                rules: [{ type: 'main', entryPoint: 'main' }],
                requirements: { ghostCells: 0, pingPong: false, is3D: true }
            };
            const config: any = {
                dimensions: { nx: 64, ny: 64, nz: 8 },
                chunks: { x: 1, y: 1, z: 1 },
                boundaries: { all: { role: 'wall' } },
                params: {},
                engine: 'Grid3DPow2'
            };

            const contract = new DataContract(descriptor);
            const vGrid = new VirtualGrid(config, descriptor, contract);
            const memLayout = new MemoryLayout(vGrid);

            // 64 * 64 = 4096 (exact power of 2 >= 4096) -> padded by +16 floats to break L1/L2 set aliasing
            expect(memLayout.sliceSize).toBe(4112);
            expect(memLayout.sliceSize % 16).toBe(0);

            // Verify 2D grid (nz=1) does NOT apply 3D anti-aliasing padding
            const vGrid2D = new VirtualGrid({ ...config, dimensions: { nx: 64, ny: 64, nz: 1 } }, { ...descriptor, requirements: { ghostCells: 0, pingPong: false, is3D: false } });
            expect(new MemoryLayout(vGrid2D).sliceSize).toBe(4096);

            // Verify UniformLayout exposes SLICE_SIZE matching WGSL struct member offset
            const uLayout = createUniformLayout(8, 16, 0);
            const reflect = new WgslReflect(uLayout.structWGSL);
            const uStruct = reflect.structs.find(s => s.name === 'Uniforms')!;
            const sliceMember = uStruct.members.find(m => m.name === 'sliceSize');
            expect(sliceMember).toBeDefined();
            expect((uLayout as any).SLICE_SIZE).toBe(sliceMember!.offset / 4);

            // Verify UniformStaging writes memLayout.sliceSize into Uniforms.sliceSize
            const parity = new ParityManager(contract);
            const buffer = new MasterBuffer(vGrid, parity, context);
            const staging = new UniformStaging(vGrid, buffer, parity);
            staging.updateStaging(0, descriptor.rules, contract.getFaceMappings());
            expect(staging.stagingBuffer![(uLayout as any).SLICE_SIZE]).toBe(4112);

            // Verify KernelCompiler getIndex3D uses uniforms.sliceSize
            const compiler = new KernelCompiler();
            const compiled = compiler.compile('K3D', '@compute @workgroup_size(4,4,4) fn main() {}', contract.getFaceMappings(), uLayout, [], [], { x: 4, y: 4, z: 4 }, true);
            expect(compiled.code).toContain('uniforms.sliceSize');

            staging.destroy();
            buffer.destroy();
        });

        it('should preserve 3D sliceSize padding in LogicalPartitionMapper.injectInner and extractInner when ghosts=0 and strideRow=nx', () => {
            const nx = 64, ny = 64, nz = 4;
            const sliceSize = 4112;
            const ctx = { nx, ny, nz, ghosts: 0, strideRow: 64, sliceSize };

            const logical = new Float32Array(nx * ny * nz);
            for (let z = 0; z < nz; z++) {
                logical[z * nx * ny + 5] = (z + 1) * 10;
            }

            const physical = new Float32Array(sliceSize * nz);
            LogicalPartitionMapper.injectInner(logical, physical, ctx);

            // Physical layout must place z=1 at offset 4112 + 5, NOT 4096 + 5
            expect(physical[0 * sliceSize + 5]).toBe(10);
            expect(physical[1 * sliceSize + 5]).toBe(20);
            expect(physical[2 * sliceSize + 5]).toBe(30);
            expect(physical[3 * sliceSize + 5]).toBe(40);
            expect(physical[4096 + 5]).toBe(0);

            const extracted = LogicalPartitionMapper.extractInner(physical, ctx);
            expect(extracted.length).toBe(nx * ny * nz);
            expect(extracted[0 * nx * ny + 5]).toBe(10);
            expect(extracted[1 * nx * ny + 5]).toBe(20);
            expect(extracted[2 * nx * ny + 5]).toBe(30);
            expect(extracted[3 * nx * ny + 5]).toBe(40);
        });
    });

    describe('P5 — Zero-GC GpuRenderer Uniforms & Custom 1D LUT Colormap', () => {
        it('should reuse the same Uint32Array across rasterize() calls and support custom 256-entry RGBA LUT', async () => {
            const source = `
                // @grid 8x8
                // @face u scalar pingpong sync
                // @rule main fn main
                @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {}
            `;
            const engine = await GpuCoreFactory.build('RendererP5', source);
            const writeSpy = vi.spyOn(engine.dispatcher.device.queue, 'writeBuffer');
            writeSpy.mockClear();

            await engine.dispatcher.rasterize('u');
            await engine.dispatcher.rasterize('u');

            const rasterCalls = writeSpy.mock.calls.filter(c => c[2] instanceof Uint32Array && (c[2] as Uint32Array).length === 12);
            expect(rasterCalls).toHaveLength(2);
            // Exact same TypedArray reference reused -> zero GC allocation per frame!
            expect(rasterCalls[0][2]).toBe(rasterCalls[1][2]);

            // Set custom 256-entry RGBA LUT
            const lut = new Uint8Array(256 * 4);
            for (let i = 0; i < 256; i++) {
                lut[i * 4 + 0] = i;
                lut[i * 4 + 1] = 255 - i;
                lut[i * 4 + 2] = 128;
                lut[i * 4 + 3] = 255;
            }
            (engine as any).setColorLut(lut);

            writeSpy.mockClear();
            await engine.dispatcher.rasterize('u');
            const lutRasterCall = writeSpy.mock.calls.find(c => c[2] instanceof Uint32Array && (c[2] as Uint32Array).length === 12);
            expect((lutRasterCall![2] as Uint32Array)[7]).toBe(4); // Custom LUT palette mode = 4

            const lutBuf = (engine.dispatcher.renderer as any).lutBuffer;
            expect(lutBuf).toBeDefined();
            const lutDestroySpy = vi.spyOn(lutBuf, 'destroy');

            engine.destroy();
            expect(lutDestroySpy).toHaveBeenCalledTimes(1);
        });
    });

    describe('P6 — Zero-Dependency Hot Compilation (no wgsl_reflect in hot bundle) + Fast Built-In Audit', () => {
        it('should not statically import wgsl_reflect in DirectiveScanner or KernelCompiler', () => {
            const rootDir = path.resolve(__dirname, '../../..');
            const scannerSrc = fs.readFileSync(path.join(rootDir, 'src/compiler/DirectiveScanner.ts'), 'utf-8');
            const compilerSrc = fs.readFileSync(path.join(rootDir, 'src/compiler/KernelCompiler.ts'), 'utf-8');

            expect(scannerSrc).not.toContain("from 'wgsl_reflect'");
            expect(compilerSrc).not.toContain("from 'wgsl_reflect'");
            expect(compilerSrc).not.toContain('WgslAudit');
        });

        it('should still catch binding collisions and duplicate function declarations via fast built-in audit', () => {
            const compiler = new KernelCompiler();
            const layout = createUniformLayout(8, 16, 0);
            const faces: any[] = [{ name: 'u', type: 'scalar', pointerOffset: 0, numSlots: 1, numComponents: 1 }];

            const collidingBindingSrc = `
                @group(0) @binding(0) var<storage, read_write> bad_collision: array<f32>;
                @compute @workgroup_size(8, 8, 1) fn main() {}
            `;
            expect(() => compiler.compile('BadBind', collidingBindingSrc, faces, layout)).toThrow(/Binding collision/i);

            const duplicateFnSrc = `
                fn helper() -> f32 { return 1.0; }
                fn helper() -> f32 { return 2.0; }
                @compute @workgroup_size(8, 8, 1) fn main() {}
            `;
            expect(() => compiler.compile('DupFn', duplicateFnSrc, faces, layout)).toThrow(/Duplicate function/i);
        });
    });
});
