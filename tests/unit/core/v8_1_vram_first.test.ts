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
        expect((engine.buffer as any).storage.hasStagingBuffer).toBe(false);

        await engine.seed('u', 16, 16, 4, 1.0);
        await engine.step(4);
        await engine.dispatcher.rasterize('u');

        // Still zero CPU mirror and zero D2H staging buffer!
        expect(engine.buffer.hasHostMirror).toBe(false);
        expect((engine.buffer as any).storage.hasStagingBuffer).toBe(false);

        engine.destroy();
    });

    it('should materialize HostMemory lazily on writeFace/readFace and reclaim RAM + staging VRAM on releaseHostMirror()', async () => {
        const engine = await GpuCoreFactory.build('VramFirstLazyIo', source);
        expect(engine.buffer.hasHostMirror).toBe(false);

        const data = new Float32Array(32 * 32).fill(2.5);
        await engine.io.writeFace('u', data, undefined, true);
        expect(engine.buffer.hasHostMirror).toBe(true);
        // writeFace uses writeBuffer H2D, should NOT allocate D2H stagingBuffer
        expect((engine.buffer as any).storage.hasStagingBuffer).toBe(false);

        // Readback lazily allocates D2H stagingBuffer
        const readBack = await engine.io.readFace('u');
        expect((engine.buffer as any).storage.hasStagingBuffer).toBe(true);
        expect(readBack.length).toBe(32 * 32);

        const stagingBuf = (engine.buffer as any).storage.stagingBuffer;
        const destroySpy = vi.spyOn(stagingBuf, 'destroy');

        // Reclaim CPU RAM mirror + GPU staging buffer
        engine.buffer.releaseHostMirror();
        expect(engine.buffer.hasHostMirror).toBe(false);
        expect((engine.buffer as any).storage.hasStagingBuffer).toBe(false);
        expect(destroySpy).toHaveBeenCalledTimes(1);

        // Subsequent GPU steps continue working seamlessly and future CPU access re-materializes cleanly
        await engine.step(2);
        expect(engine.buffer.hasHostMirror).toBe(false);
        const afterRelease = await engine.io.readFace('u');
        expect(afterRelease.length).toBe(32 * 32);
        expect(engine.buffer.hasHostMirror).toBe(true);

        engine.destroy();
    });
});
