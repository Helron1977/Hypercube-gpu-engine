import { describe, it, expect, vi } from 'vitest';
import { WgslReflect } from 'wgsl_reflect';
import {
    GpuCoreFactory,
    GpuBoundarySynchronizer,
    DataContract,
    VirtualGrid,
    ParityManager,
    MasterBuffer,
    UniformRing,
    GpuDispatcher,
    GpuEngine,
    HypercubeGPUContext
} from '../../../src/index';

function assertStageDisjointness(tasks: any[], label: string): void {
    for (const stage of [0, 1, 2]) {
        const stTasks = tasks.filter(t => t.stage === stage);
        const readSet = new Set<number>();
        const writeSet = new Set<number>();
        for (const t of stTasks) {
            for (let o = 0; o < t.countOuter; o++) {
                for (let i = 0; i < t.countInner; i++) {
                    const delta = o * t.strideOuter + i * t.strideInner;
                    const srcIdx = t.srcOffset + delta;
                    const dstIdx = t.dstOffset + delta;
                    expect(writeSet.has(dstIdx), `[${label}] stage ${stage}: write-write race at ${dstIdx}`).toBe(false);
                    writeSet.add(dstIdx);
                    readSet.add(srcIdx);
                }
            }
        }
        for (const dstIdx of writeSet) {
            expect(readSet.has(dstIdx), `[${label}] stage ${stage}: read-write race at ${dstIdx}`).toBe(false);
        }
    }
}

describe('Release v8.0 Hardening — Frequency Guard, 256-Thread Finalize, Chunked Readback & Lock Safety, Halo Disjointness (TDD)', () => {

    it('1. DataContract must validate workflow frequency at construction time (reject compute ping-pong and sync frequency > 1, allow reduce frequency > 1)', () => {
        const makeDescriptor = (faces: any[], workflow: any[], ghostCells: number = 0): any => ({
            name: 'FreqGuard',
            version: '8.0',
            faces,
            globals: [{ name: 'total', type: 'f32', count: 1 }],
            rules: [{ type: 'step', entryPoint: 'main', source: '' }],
            workflow,
            requirements: { ghostCells, pingPong: faces.some(f => f.isPingPong), is3D: false }
        });

        // Ping-pong + compute frequency: 2 -> MUST throw immediately in DataContract constructor
        expect(() => new DataContract(makeDescriptor(
            [{ name: 'u', type: 'scalar', isSynchronized: false, isPingPong: true }],
            [{ type: 'compute', name: 'c1', kernel: 'step', frequency: 2 }]
        ))).toThrow(/frequency/i);

        // sync with frequency: 2 -> MUST throw immediately at construction (would skip halo and leave stale ghosts)
        expect(() => new DataContract(makeDescriptor(
            [{ name: 'u', type: 'scalar', isSynchronized: true, isPingPong: true }],
            [
                { type: 'compute', name: 'c1', kernel: 'step' },
                { type: 'sync', name: 's1', frequency: 2 }
            ],
            1
        ))).toThrow(/frequency/i);

        // Non-positive or non-integer frequency -> MUST throw at construction
        expect(() => new DataContract(makeDescriptor(
            [{ name: 'u', type: 'scalar', isSynchronized: false, isPingPong: false }],
            [{ type: 'reduce', name: 'r1', face: 'u', targetGlobal: 'total', frequency: 0 }]
        ))).toThrow(/frequency/i);

        // Ping-pong + reduce frequency: 2 (and sync frequency: 1) -> MUST succeed
        expect(() => new DataContract(makeDescriptor(
            [{ name: 'u', type: 'scalar', isSynchronized: true, isPingPong: true }],
            [
                { type: 'compute', name: 'c1', kernel: 'step' },
                { type: 'sync', name: 's1' },
                { type: 'reduce', name: 'r1', face: 'u', targetGlobal: 'total', frequency: 2 }
            ],
            1
        ))).not.toThrow();

        // Non-ping-pong + compute frequency: 2 -> MUST succeed
        expect(() => new DataContract(makeDescriptor(
            [{ name: 'u', type: 'scalar', isSynchronized: false, isPingPong: false }],
            [{ type: 'compute', name: 'c1', kernel: 'step', frequency: 2 }]
        ))).not.toThrow();
    });

    it('2. FINALIZE_REDUCE_WGSL must use deterministic 256-thread workgroup tree reduction (no @workgroup_size(1) serial loop)', async () => {
        const context = new HypercubeGPUContext();
        await context.initialize();

        const descriptor: any = {
            name: 'ParallelFinalize',
            version: '8.0',
            faces: [{ name: 'u', type: 'scalar', isSynchronized: false, isPingPong: true }],
            globals: [{ name: 'total', type: 'f32', count: 1 }],
            rules: [{ type: 'step', entryPoint: 'main', source: '' }],
            workflow: [
                { type: 'compute', name: 'c1', kernel: 'step' },
                { type: 'reduce', name: 'sum_u', face: 'u', targetGlobal: 'total' }
            ],
            requirements: { ghostCells: 0, pingPong: true, is3D: false }
        };
        const config: any = {
            dimensions: { nx: 16, ny: 16, nz: 1 },
            chunks: { x: 1, y: 1, z: 1 },
            boundaries: { all: { role: 'wall' } },
            params: {},
            engine: 'ParallelFinalize'
        };
        const contract = new DataContract(descriptor);
        const vGrid = new VirtualGrid(config, descriptor, contract);
        const parity = new ParityManager(contract);
        const buffer = new MasterBuffer(vGrid, parity, context);
        const uniforms = new UniformRing(vGrid, buffer, parity, context.device);
        const dispatcher = new GpuDispatcher(vGrid, buffer, uniforms, parity, context);
        const engine = new GpuEngine(vGrid, buffer, dispatcher, parity, context);

        const modSpy = vi.spyOn(context.device, 'createShaderModule');
        modSpy.mockClear();

        await engine.use({ step: `@compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1) fn main() {}` });
        await engine.step(1);

        const finCall = modSpy.mock.calls.find(c => (c[0] as any).label === 'reduction_finalize_wgsl');
        expect(finCall).toBeDefined();
        const wgsl = (finCall![0] as any).code as string;
        expect(wgsl).toContain('@workgroup_size(256)');
        expect(wgsl).toContain('workgroupBarrier()');
        expect(wgsl).not.toContain('@workgroup_size(1)');
        expect(wgsl).not.toContain('atomic');
        expect(() => new WgslReflect(wgsl)).not.toThrow();

        engine.destroy();
    });

    it('3. readFaceDirect must stream chunk-by-chunk (1-chunk staging buffer) and always release stagingLock on submit failure', async () => {
        const src = `
            // @grid 32x32
            // @chunks 2x2
            // @ghosts 1
            // @face u scalar pingpong sync
            // @rule noop fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {}
        `;
        const engine = await GpuCoreFactory.build('ChunkedStaging', src, { storageMode: 'sharded' });
        const input = new Float32Array(32 * 32);
        for (let i = 0; i < input.length; i++) input[i] = i * 0.5 + 1;
        await engine.writeFace('u', input);

        // Verify staging buffer size equals ONE chunk face (strideFace * 4), NOT 4 * strideFace * 4
        const out = await engine.readFace('u');
        const oneChunkBytes = engine.buffer.strideFace * 4;
        expect(engine.buffer.stagingBuffer.size).toBe(oneChunkBytes);
        expect(engine.buffer.hasHostMirror).toBe(false);
        expect(out[0]).toBe(1);
        expect(out[32 * 32 - 1]).toBe(1023 * 0.5 + 1);

        // Simulate submit throwing inside readFaceDirect -> stagingLock must be released so subsequent readFace succeeds!
        const submitSpy = vi.spyOn(engine.dispatcher.device.queue, 'submit').mockImplementationOnce(() => {
            throw new Error('Simulated GPU submit failure');
        });
        await expect(engine.readFace('u')).rejects.toThrow('Simulated GPU submit failure');
        submitSpy.mockRestore();

        // Subsequent readFace must NOT deadlock!
        const recovered = await engine.readFace('u');
        expect(recovered[17 * 32 + 19]).toBe((17 * 32 + 19) * 0.5 + 1);

        // Same lock-release invariant on syncFacesToHost
        const submitSpy2 = vi.spyOn(engine.dispatcher.device.queue, 'submit').mockImplementationOnce(() => {
            throw new Error('Simulated sync submit failure');
        });
        await expect(engine.buffer.syncFacesToHost(['u'])).rejects.toThrow('Simulated sync submit failure');
        submitSpy2.mockRestore();
        await expect(engine.buffer.syncFacesToHost(['u'])).resolves.toBeUndefined();

        engine.destroy();
    });

    it('4. Halo SyncTasks must satisfy strict per-stage src/dst disjointness (zero read-write or write-write GPU race) across 2D mixed, 2D multi-chunk, and 3D multi-chunk', async () => {
        const cases = [
            {
                name: '2D_MixedCorners_PerFacePeriodic',
                src: `
                    // @grid 6x6
                    // @ghosts 1
                    // @boundary left wall
                    // @boundary right wall
                    // @boundary top periodic
                    // @boundary bottom periodic
                    // @boundary u left periodic
                    // @boundary u right periodic
                    // @face u scalar pingpong sync
                    // @face v scalar pingpong sync
                    // @rule noop fn main
                    @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1) fn main() {}
                `
            },
            {
                name: '2D_MultiChunk_2x2_Mixed',
                src: `
                    // @grid 16x16
                    // @chunks 2x2
                    // @ghosts 2
                    // @boundary left wall
                    // @boundary right wall
                    // @boundary top periodic
                    // @boundary bottom periodic
                    // @face u scalar pingpong sync
                    // @rule noop fn main
                    @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1) fn main() {}
                `
            },
            {
                name: '3D_MultiChunk_2x2x2',
                src: `
                    // @grid 8x8x8
                    // @chunks 2x2x2
                    // @ghosts 1
                    // @boundary all wall
                    // @boundary u front periodic
                    // @boundary u back periodic
                    // @face u scalar pingpong sync
                    // @rule noop fn main
                    @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, HYPERCUBE_WG_Z) fn main() {}
                `
            }
        ];

        for (const c of cases) {
            const engine = await GpuCoreFactory.build(c.name, c.src);
            const sync = new GpuBoundarySynchronizer({ device: engine.dispatcher.device, isInitialized: true } as any);
            const faces = engine.vGrid.dataContract.getFaceMappings()
                .filter(f => f.requiresSync)
                .map(f => ({ faceName: f.name, slot: engine.parityManager.getFaceIndices(f.name).read, component: 0 }));

            const tasks = (sync as any).buildSyncTasks(engine.vGrid, engine.buffer.layout, engine.vGrid.dataContract.ghostCells, faces, false);
            expect(tasks.length).toBeGreaterThan(0);
            assertStageDisjointness(tasks, c.name);

            sync.destroy();
            engine.destroy();
        }
    });

    it('5. Default sumField / workflow reduce kernel must use typed flat1d dispatch option (no magic WGSL comment protocol) with valid 256-thread WGSL', async () => {
        const src = `
            // @grid 64x64
            // @ghosts 0
            // @face u scalar pingpong
            // @rule noop fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1) fn main() {}
        `;
        const engine = await GpuCoreFactory.build('CoalescedSum1D', src);
        const modSpy = vi.spyOn(engine.dispatcher.device, 'createShaderModule');
        const redSpy = vi.spyOn(engine.dispatcher, 'reduce');
        modSpy.mockClear();
        redSpy.mockClear();

        await engine.sumField('u');

        expect(redSpy).toHaveBeenCalledWith(
            'Reduction',
            expect.any(String),
            1,
            expect.objectContaining({ mode: 'flat1d', elementsPerThread: 8 })
        );
        const redCall = modSpy.mock.calls.find(c => ((c[0] as any).code as string)?.includes('workgroupReduceSlot'));
        expect(redCall).toBeDefined();
        const wgsl = (redCall![0] as any).code as string;
        expect(wgsl).not.toContain('@hypercube_reduce_1d');
        expect(wgsl).toContain('const HYPERCUBE_WG_X: u32 = 256u;');
        expect(wgsl).toContain('array<f32, 256>');
        expect(wgsl).toContain('read_u(');
        expect(() => new WgslReflect(wgsl)).not.toThrow();

        engine.destroy();
    });
});
