import { describe, it, expect, vi } from 'vitest';
import {
    GpuCoreFactory,
    HypercubeGPUContext,
    DataContract,
    VirtualGrid,
    ParityManager,
    MasterBuffer
} from '../../../src/index';

describe('Lot V8.2 — Hybrid Auto-Selected Storage (Packed vs Sharded 1-GPUBuffer-per-Chunk) (TDD)', () => {
    const multiChunkSrc = `
        // @grid 16x16
        // @chunks 2x2
        // @ghosts 1
        // @boundary all periodic
        // @face u scalar pingpong sync
        // @rule adv fn main
        @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
        fn main(@builtin(global_invocation_id) id: vec3<u32>) {
            if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
            write_u(id.x, id.y, read_bc_u(i32(id.x) - 1, i32(id.y)));
        }
    `;

    it('should auto-select packed when total bytes fit in hardware limits, and sharded when exceeding maxStorageBufferBindingSize', async () => {
        const descriptor: any = {
            name: 'AutoShard',
            version: '8.0',
            faces: [{ name: 'u', type: 'scalar', isSynchronized: true, isPingPong: true }],
            rules: [{ type: 'main', entryPoint: 'main' }],
            requirements: { ghostCells: 1, pingPong: true, is3D: false }
        };
        const config: any = {
            dimensions: { nx: 64, ny: 64, nz: 1 },
            chunks: { x: 2, y: 2, z: 1 },
            boundaries: { all: { role: 'periodic' } },
            params: {},
            engine: 'AutoShard'
        };

        const contract = new DataContract(descriptor);
        const vGrid = new VirtualGrid(config, descriptor, contract);
        const parity = new ParityManager(contract);

        const makeMockDevice = (limitBytes: number): any => ({
            limits: { maxBufferSize: limitBytes, maxStorageBufferBindingSize: limitBytes },
            createBuffer: (desc: any) => ({ size: desc.size, destroy: vi.fn() }),
            queue: { writeBuffer: vi.fn(), submit: vi.fn(), onSubmittedWorkDone: async () => {} }
        });

        // Large limit -> packed
        const bigCtx = new HypercubeGPUContext();
        await bigCtx.initialize(makeMockDevice(100_000_000));
        const packedBuf = new MasterBuffer(vGrid, parity, bigCtx);
        expect(packedBuf.storageMode).toBe('packed');
        expect(packedBuf.getChunkBuffer(0).buffer).toBe(packedBuf.getChunkBuffer(1).buffer);
        expect(packedBuf.getChunkBuffer(1).offset).toBeGreaterThan(0);
        packedBuf.destroy();

        // Tight limit smaller than total standardByteLength but >= 1 chunk -> auto-selects sharded!
        const tightLimit = Math.floor(packedBuf.layout.standardByteLength * 0.6);
        const smallCtx = new HypercubeGPUContext();
        await smallCtx.initialize(makeMockDevice(tightLimit));
        const shardedBuf = new MasterBuffer(vGrid, parity, smallCtx);
        expect(shardedBuf.storageMode).toBe('sharded');
        expect(shardedBuf.getChunkBuffer(0).buffer).not.toBe(shardedBuf.getChunkBuffer(1).buffer);
        expect(shardedBuf.getChunkBuffer(0).offset).toBe(0);
        expect(shardedBuf.getChunkBuffer(1).offset).toBe(0);
        shardedBuf.destroy();
    });

    it('should support explicit storageMode: "sharded", bind distinct GPUBuffers per chunk, and destroy all shards', async () => {
        const engine = await GpuCoreFactory.build('ExplicitSharded', multiChunkSrc, {
            storageMode: 'sharded'
        } as any);

        expect(engine.buffer.storageMode).toBe('sharded');
        const slices = [0, 1, 2, 3].map(i => engine.buffer.getChunkBuffer(i));
        const uniqueBuffers = new Set(slices.map(s => s.buffer));
        expect(uniqueBuffers.size).toBe(4);
        slices.forEach(s => expect(s.offset).toBe(0));

        // Step & seed & read/write must run cleanly without errors in sharded mode
        await engine.io.writeFace('u', new Float32Array(16 * 16).fill(3.0), undefined, true);
        await engine.seed('u', 12, 12, 2, 1.0);
        await engine.step(2);
        const out = await engine.io.readFace('u');
        expect(out.length).toBe(16 * 16);

        const destroySpies = slices.map(s => vi.spyOn(s.buffer, 'destroy'));
        engine.destroy();
        destroySpies.forEach(spy => expect(spy).toHaveBeenCalledTimes(1));
    });
});
