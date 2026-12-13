import { describe, it, expect, vi } from 'vitest';
import fs from 'fs';
import path from 'path';
import { WgslReflect } from 'wgsl_reflect';
import {
    KernelCompiler,
    PipelineCache,
    createUniformLayout,
    GpuCoreFactory
} from '../../../src/index';

describe('Lot S1 — UX Polish (Line Remapping, Typed Accessors, Unified Engine Facade) & Out-of-Core Extraction (TDD)', () => {

    it('1. should expose headerLineCount and remap WebGPU shader compilation error lines back to user WGSL lines', async () => {
        const compiler = new KernelCompiler();
        const layout = createUniformLayout(8, 16);
        const faces: any[] = [{ name: 'u', type: 'scalar', pointerOffset: 0, numSlots: 1, numComponents: 1 }];
        const userSrc = `@compute @workgroup_size(8, 8, 1)\nfn main() {\n    let broken = unknown_var;\n}`;

        const compiled = compiler.compile('ErrTest', userSrc, faces, layout);
        expect(compiled.headerLineCount).toBeGreaterThan(10);
        // Line 1 of userSrc must start cleanly on its own line (col 1) at index headerLineCount
        expect(compiled.code.split('\n')[compiled.headerLineCount]).toBe('@compute @workgroup_size(8, 8, 1)');

        const reportedCompiledLine = compiled.headerLineCount + 3; // line 3 in userSrc!
        const fakeDevice: any = {
            createShaderModule: () => ({
                getCompilationInfo: async () => ({
                    messages: [{ type: 'error', lineNum: reportedCompiledLine, linePos: 18, message: "unresolved value 'unknown_var'" }]
                })
            }),
            createComputePipeline: vi.fn()
        };

        const cache = new PipelineCache();
        await expect(
            cache.getPipeline(fakeDevice, 'ErrTest', userSrc, faces, layout, [], [], { x: 8, y: 8, z: 1 }, false)
        ).rejects.toThrow(/line 3:18.*unresolved value 'unknown_var'/i);
    });

    it('2. should emit read_vec_<f>/write_vec_<f> for vec2/vec4 and extend read_bc_<f> to f16x2, f16x4, and u32', () => {
        const compiler = new KernelCompiler();
        const layout = createUniformLayout(8, 16);
        const faces: any[] = [
            { name: 'vel', type: 'vec2', isPingPong: true, requiresSync: true, pointerOffset: 0, numSlots: 2, numComponents: 2 },
            { name: 'ab', type: 'f16x2', isPingPong: true, requiresSync: true, pointerOffset: 2, numSlots: 2, numComponents: 1 },
            { name: 'mask', type: 'u32', isPingPong: false, requiresSync: false, pointerOffset: 4, numSlots: 1, numComponents: 1 }
        ];
        const src = `
            @compute @workgroup_size(8, 8, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                let v = read_vec_vel(id.x, id.y);
                write_vec_vel(id.x, id.y, v * 2.0);
                let n = read_bc_ab(i32(id.x) - 1, i32(id.y));
                let m = read_bc_mask(i32(id.x) + 1, i32(id.y));
                write_ab(id.x, id.y, n);
                write_mask(id.x, id.y, m);
            }
        `;
        const res = compiler.compile(
            'ErgonomicTyped', src, faces, layout, [], [], { x: 8, y: 8, z: 1 }, false, false, 'Simulation', 'main',
            { strideRow: 16, sliceSize: 256, strideFace: 256, ghosts: 0, nx: 16, ny: 16, nz: 1, isMonoChunk: true, boundaries: { all: { role: 'periodic' } } }
        );

        expect(res.code).toContain('fn read_vec_vel(x: u32, y: u32) -> vec2<f32>');
        expect(res.code).toContain('fn write_vec_vel(x: u32, y: u32, val: vec2<f32>)');
        expect(res.code).toContain('fn read_bc_ab(ix: i32, iy: i32) -> vec2<f32>');
        expect(res.code).toContain('fn read_bc_mask(ix: i32, iy: i32) -> u32');
        expect(() => new WgslReflect(res.code)).not.toThrow();
    });

    it('3. should expose unified high-level facade methods directly on GpuEngine', async () => {
        const src = `
            // @grid 8x8
            // @face u scalar pingpong sync
            // @rule main fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {}
        `;
        const engine = await GpuCoreFactory.build('UnifiedFacade', src);

        expect(typeof engine.writeFace).toBe('function');
        expect(typeof engine.readFace).toBe('function');
        expect(typeof engine.sumField).toBe('function');
        expect(typeof engine.rasterize).toBe('function');
        expect(typeof engine.render).toBe('function');
        expect(typeof engine.releaseHostMirror).toBe('function');
        expect(typeof engine.setColorLut).toBe('function');

        await engine.writeFace('u', new Float32Array(64).fill(2.0));
        const back = await engine.readFace('u');
        expect(back.length).toBe(64);
        engine.releaseHostMirror();
        expect(engine.buffer.hasHostMirror).toBe(false);

        engine.destroy();
    });

    it('4. should remove legacy objects from UniformLayout and extract mcp/ & dead files out of src/', () => {
        const rootDir = path.resolve(__dirname, '../../..');
        const layout = createUniformLayout(8, 16);
        expect(layout.structWGSL).not.toContain('GpuObject');
        expect(layout.structWGSL).not.toContain('objects');

        expect(fs.existsSync(path.join(rootDir, 'src/mcp'))).toBe(false);
        expect(fs.existsSync(path.join(rootDir, 'mcp/mcp_server.ts'))).toBe(true);
        expect(fs.existsSync(path.join(rootDir, 'src/memory/SharedMasterBuffer.ts'))).toBe(false);
        expect(fs.existsSync(path.join(rootDir, 'src/gpu/GpuErrorMapper.ts'))).toBe(false);
        expect(fs.existsSync(path.join(rootDir, 'src/infrastructure/PhysicalParam.ts'))).toBe(false);

        const ctxSrc = fs.readFileSync(path.join(rootDir, 'src/gpu/HypercubeGPUContext.ts'), 'utf-8');
        expect(ctxSrc).not.toContain('initAutoMock');
    });
});
