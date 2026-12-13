import { describe, it, expect, vi } from 'vitest';
import { GpuCoreFactory } from '../../../src/index';

describe('Lot V8.1 — VRAM-First Memory (Lazy HostMirror & Lazy StagingBuffer) (TDD)', () => {
    const source = `
        // @grid 32x32
        // @face u scalar pingpong sync
        // @rule main fn main
        @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
        fn main(@builtin(global_invocation_id) id: vec3<u32>) {
            if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
            write_u(id.x, id.y, read_u(id.x, id.y) + 1.0);
        }
    `;

    it('should allocate ZERO CPU HostMemory and ZERO D2H stagingBuffer during pure GPU build + step + render', async () => {
        const engine = await GpuCoreFactory.build('VramFirstPureGpu', source);

        expect(engine.buffer.hasHostMirror).toBe(false);
        expect(engine.buffer.hasStagingBuffer).toBe(false);

        await engine.seed('u', 16, 16, 4, 1.0);
        await engine.step(4);
        await engine.dispatcher.rasterize('u');

        // Still zero CPU mirror and zero D2H staging buffer!
        expect(engine.buffer.hasHostMirror).toBe(false);
        expect(engine.buffer.hasStagingBuffer).toBe(false);

        engine.destroy();
    });

    it('should keep HostMemory unallocated on direct writeFace/readFace, materialize lazily only on rawBuffer access, and reclaim RAM + staging VRAM on releaseHostMirror()', async () => {
        const engine = await GpuCoreFactory.build('VramFirstLazyIo', source);
        expect(engine.buffer.hasHostMirror).toBe(false);

        const data = new Float32Array(32 * 32).fill(2.5);
        await engine.io.writeFace('u', data, undefined, true);
        // Direct writeFace uploads per-face via writeBuffer H2D without full-grid CPU mirror or D2H stagingBuffer
        expect(engine.buffer.hasHostMirror).toBe(false);
        expect(engine.buffer.hasStagingBuffer).toBe(false);

        // Direct readFace lazily allocates compact D2H stagingBuffer without materializing full-grid HostMemory
        const readBack = await engine.io.readFace('u');
        expect(engine.buffer.hasStagingBuffer).toBe(true);
        expect(engine.buffer.hasHostMirror).toBe(false);
        expect(readBack.length).toBe(32 * 32);
        expect(readBack[0]).toBe(2.5);

        // Explicit full-buffer host access materializes HostMemory lazily
        expect(engine.buffer.rawBuffer.byteLength).toBeGreaterThan(0);
        expect(engine.buffer.hasHostMirror).toBe(true);

        const stagingBuf = engine.buffer.stagingBuffer;
        const destroySpy = vi.spyOn(stagingBuf, 'destroy');

        // Reclaim CPU RAM mirror + GPU staging buffer
        engine.buffer.releaseHostMirror();
        expect(engine.buffer.hasHostMirror).toBe(false);
        expect(engine.buffer.hasStagingBuffer).toBe(false);
        expect(destroySpy).toHaveBeenCalledTimes(1);

        // Subsequent GPU steps + direct readFace continue working without re-allocating HostMemory
        await engine.step(2);
        expect(engine.buffer.hasHostMirror).toBe(false);
        const afterRelease = await engine.io.readFace('u');
        expect(afterRelease.length).toBe(32 * 32);
        expect(engine.buffer.hasHostMirror).toBe(false);

        engine.destroy();
    });
});
