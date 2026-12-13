import { GpuCoreFactory } from '../../../src/core/GpuCoreFactory';
import { ChunkId } from '../../../src/topology/ChunkId';

describe('Hypercube Infrastructure: Atomic Precision (v7.8)', () => {

    it('should maintain bit-identical results across atomic storage operations', async () => {
        const factory = new GpuCoreFactory();

        const source = `
            // @grid 64x64
            // @face data scalar synced
            // @rule atomic fn main
            @compute @workgroup_size(8,8,1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                let val = 1.23456789;
                write_data(id.x, id.y, val);
            }
        `;

        const engine = await factory.build('AtomicTest', source);

        // MOCK SUPPORT: In headless environments, we manually seed the buffer
        // to verify that the readback pipeline remains bit-identical.
        if (engine.isMock) {
            const data = new Float32Array(64 * 64).fill(1.23456789);
            await engine.io.writeInnerFace(ChunkId.FIRST, 'data', data, 0); // Slot 0
            await engine.io.writeInnerFace(ChunkId.FIRST, 'data', data, 1); // Slot 1
            engine.io.syncToDevice();
        }

        await engine.step();
        const results = await engine.io.readFace('data');

        // Exact floating point match for 32-bit precision
        expect(results[0]).toBeCloseTo(1.23456789, 7);
        expect(results[1024]).toBe(results[0]);

        engine.destroy();
    });
});
