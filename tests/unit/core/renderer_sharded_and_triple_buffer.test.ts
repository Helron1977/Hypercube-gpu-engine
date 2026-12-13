import { describe, it, expect, vi } from 'vitest';
import fs from 'fs';
import path from 'path';
import { WgslReflect } from 'wgsl_reflect';
import {
    DirectiveScanner,
    KernelCompiler,
    createUniformLayout,
    GpuCoreFactory
} from '../../../src/index';

describe('Lot S5 — Bugfixes (Sharded/Typed Rasterizer, 3-Slot Triple-Buffering, Lazy Shapes, D2H Staging) (TDD)', () => {

    it('1. should parse // @face ... slots=3 (or triple) and preserve numSlots=3 in KernelCompiler (emitting _Old / _T2)', () => {
        const scanner = new DirectiveScanner();
        const src = `
            // @grid 16x16
            // @face u scalar slots=3
            // @face v scalar triple
            // @rule wave fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                let prev = read_u_Old(id.x, id.y);
                let curr = read_u_Now(id.x, id.y);
                write_u_Next(id.x, id.y, 2.0 * curr - prev);
            }
        `;
        const report = scanner.scan(src);
        expect(report.directives.faces[0].numSlots).toBe(3);
        expect(report.directives.faces[1].numSlots).toBe(3);

        const compiler = new KernelCompiler();
        const layout = createUniformLayout(8, 16);
        const faces: any[] = [
            { name: 'u', type: 'scalar', isPingPong: true, requiresSync: true, pointerOffset: 0, numSlots: 3, numComponents: 1 }
        ];
        const compiled = compiler.compile('Wave3Slot', src, faces, layout);
        expect(compiled.code).toContain('fn read_u_Old(x: u32, y: u32) -> f32');
        expect(compiled.code).toContain('fn read_u_T2(x: u32, y: u32) -> f32');
        expect(compiled.code).toContain('fn write_u_Next(x: u32, y: u32, val: f32)');
        expect(() => new WgslReflect(compiled.code)).not.toThrow();
    });

    it('2. should pass chunk originX/originY in sharded rasterize() and encode typed face format (f16x2/u32)', async () => {
        const src = `
            // @grid 16x16
            // @chunks 2x2
            // @colormap grayscale
            // @face ab f16x2 pingpong
            // @rule main fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {}
        `;
        const engine = await GpuCoreFactory.build('ShardedF16Raster', src, { storageMode: 'sharded' });
        const writeSpy = vi.spyOn(engine.dispatcher.device.queue, 'writeBuffer');
        writeSpy.mockClear();

        await engine.rasterize('ab', undefined, { component: 1 });

        // Capture each chunk's rasterize uniform snapshot (written to rasterUniformBuffer)
        const rasterUniformCalls = writeSpy.mock.calls.filter(c => c[2] instanceof Uint32Array && (c[2] as Uint32Array).length === 12);
        expect(rasterUniformCalls.length).toBeGreaterThanOrEqual(4);

        // Verify dataFormat bits in u[4] >> 16 encode f16_hi (code 2) for component=1 of f16x2
        const lastU = rasterUniformCalls[rasterUniformCalls.length - 1][2] as Uint32Array;
        expect(lastU[4] >>> 16).toBe(2);
        // Verify last chunk (1,1) has originX=8, originY=8 in u[2], u[3] (when strideChunk u[8] === 0)
        expect(lastU[8]).toBe(0);
        expect(lastU[2]).toBe(8);
        expect(lastU[3]).toBe(8);

        engine.destroy();
    });

    it('3. should allocate ShapeSubsystem VRAM lazily (0 GPU buffer created when no shapes are added)', async () => {
        const src = `
            // @grid 16x16
            // @face u scalar pingpong
            // @rule main fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {}
        `;
        const engine = await GpuCoreFactory.build('LazyShapeEngine', src);
        expect(engine.shapes.hasBuffer).toBe(false);

        engine.shapes.add({ type: 'circle', position: { x: 4, y: 4 }, dimensions: { w: 2, h: 2 }, propertyValue: 1.0 });
        engine.shapes.update();
        expect(engine.shapes.hasBuffer).toBe(true);

        engine.destroy();
    });

    it('4. should size D2H stagingBuffer per requested faces (not full VRAM), remove 50ms Dawn sleep, and remove VirtualObject dead code', async () => {
        const rootDir = path.resolve(__dirname, '../../..');
        const masterSrc = fs.readFileSync(path.join(rootDir, 'src/memory/MasterBuffer.ts'), 'utf-8');
        const typesSrc = fs.readFileSync(path.join(rootDir, 'src/infrastructure/types.ts'), 'utf-8');
        const gridSrc = fs.readFileSync(path.join(rootDir, 'src/topology/VirtualGrid.ts'), 'utf-8');

        expect(masterSrc).not.toContain('setTimeout');
        expect(typesSrc).not.toContain('VirtualObject');
        expect(gridSrc).not.toContain('getObjectsInChunk');

        // 8 faces on 64x64 -> total standardByteLength = 8 * 2 slots * 4096 * 4 = 262144 bytes
        // Reading ONLY 1 face ('f0') must allocate a staging buffer strictly smaller than total VRAM!
        const src = `
            // @grid 64x64
            // @face f0 scalar pingpong
            // @face f1 scalar pingpong
            // @face f2 scalar pingpong
            // @face f3 scalar pingpong
            // @face f4 scalar pingpong
            // @face f5 scalar pingpong
            // @face f6 scalar pingpong
            // @face f7 scalar pingpong
            // @rule main fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {}
        `;
        const engine = await GpuCoreFactory.build('CompactStagingTest', src);
        await engine.readFace('f0');
        expect(engine.buffer.hasStagingBuffer).toBe(true);
        // 1 face (2 slots * 64 * 64 * 4 = 32768 B) vs full buffer (262144 B)
        expect(engine.buffer.stagingBuffer.size).toBeLessThan(engine.buffer.layout.standardByteLength);

        engine.destroy();
    });
});
