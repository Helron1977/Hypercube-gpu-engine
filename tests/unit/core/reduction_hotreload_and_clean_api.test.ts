import { describe, it, expect, vi } from 'vitest';
import { WgslReflect } from 'wgsl_reflect';
import * as CoreApi from '../../../src/index';
import {
    DirectiveScanner,
    KernelCompiler,
    createUniformLayout,
    GpuCoreFactory,
    DataContract,
    VirtualGrid,
    ParityManager,
    MasterBuffer,
    UniformRing,
    GpuDispatcher,
    GpuEngine,
    HypercubeGPUContext
} from '../../../src/index';
import { WgslReductionBlock } from '../../../src/infrastructure/wgsl/WgslBlocks';

describe('Lot S6 — Critical Bugfixes (Reduction Isolation, Hot-Reload, targetGlobal, f32 CAS, Physical Corners, Per-Face BCs, Clean API) (TDD)', () => {

    it('1. Bug 1: sumField/reduceField at an odd tick must NEVER corrupt UniformRing stagingBuffer or parity slots', async () => {
        const src = `
            // @grid 16x16
            // @param alpha 0.25
            // @face u scalar pingpong
            // @rule main fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
                write_u(id.x, id.y, read_u(id.x, id.y) + get_params().alpha);
            }
        `;
        const engine = await GpuCoreFactory.build('ReductionIsolation', src);
        await engine.step(1); // odd tick = 1
        expect(engine.parityManager.currentTick).toBe(1);

        const ring = engine.dispatcher.uniforms;
        const snapshotBefore = new Uint32Array(ring.stagingBuffer!);
        const ringUniformBuf = ring.uniformBuffer;

        await engine.sumField('u');

        // 1. UniformRing stagingBuffer must be bit-for-bit untouched
        expect(Array.from(ring.stagingBuffer!)).toEqual(Array.from(snapshotBefore));
        // 2. Reduction must own its own isolated GPUBuffer (never write into UniformRing's buffer)
        const redUniformBuf = (engine.dispatcher.reductionPass as any).reductionUniformBuffer;
        expect(redUniformBuf).toBeDefined();
        expect(redUniformBuf).not.toBe(ringUniformBuf);

        engine.destroy();
    });

    it('2. Bug 2: engine.use() hot-reload with same rule name must invalidate pipelineRegistry and dispatch the new pipeline', async () => {
        const srcV1 = `
            // @grid 8x8
            // @face u scalar pingpong
            // @rule main fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
                write_u(id.x, id.y, 1.0);
            }
        `;
        const srcV2 = `
            // @grid 8x8
            // @face u scalar pingpong
            // @rule main fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
                write_u(id.x, id.y, 99.0);
            }
        `;

        const engine = await GpuCoreFactory.build('HotReloadTest', srcV1);
        await engine.step(1);
        const p1 = (engine.dispatcher as any).pipelineRegistry.get('main');
        expect(p1).toBeDefined();

        // Replace kernel under same rule name 'main'
        const createModSpy = vi.spyOn(engine.dispatcher.device, 'createShaderModule');
        createModSpy.mockClear();
        await engine.use({ main: srcV2 });
        await engine.step(1);

        const p2 = (engine.dispatcher as any).pipelineRegistry.get('main');
        expect(p2).toBeDefined();
        expect(p2.pipeline).not.toBe(p1.pipeline);
        expect(createModSpy).toHaveBeenCalledWith(expect.objectContaining({ code: expect.stringContaining('99.0') }));

        engine.destroy();
    });

    it('3. Bug 3: workflow reduce step must write targetGlobal (2-pass GPU-only for deterministic reduce, CPU fallback for custom CAS)', async () => {
        const context = new HypercubeGPUContext();
        await context.initialize();

        const descriptor: any = {
            name: 'WorkflowReduceTargetGlobal',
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
            dimensions: { nx: 8, ny: 8, nz: 1 },
            chunks: { x: 1, y: 1, z: 1 },
            boundaries: { all: { role: 'wall' } },
            params: {},
            engine: 'WorkflowReduceTargetGlobal'
        };

        const contract = new DataContract(descriptor);
        const vGrid = new VirtualGrid(config, descriptor, contract);
        const parity = new ParityManager(contract);
        const buffer = new MasterBuffer(vGrid, parity, context);
        const uniforms = new UniformRing(vGrid, buffer, parity, context.device);
        const dispatcher = new GpuDispatcher(vGrid, buffer, uniforms, parity, context);
        const engine = new GpuEngine(vGrid, buffer, dispatcher, parity, context);

        // (a) Default deterministic workflow reduce runs 2-pass GPU-only directly into gpuGlobalBuffer
        const prepGpuReduceSpy = vi.spyOn(dispatcher, 'prepareGpuReduce');
        const reduceCpuSpy = vi.spyOn(dispatcher, 'reduce').mockResolvedValue([42.5]);
        await engine.use({ step: `@compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1) fn main() {}` });
        await engine.step(1);
        expect(prepGpuReduceSpy).toHaveBeenCalledTimes(1);
        expect(reduceCpuSpy).toHaveBeenCalledTimes(0);

        // (b) Custom non-deterministic CAS reduce falls back to CPU readback and updates rawGlobalBuffer + gpuGlobalBuffer
        const writeSpy = vi.spyOn(context.device.queue, 'writeBuffer');
        writeSpy.mockClear();
        await engine.use({
            step: `@compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1) fn main() {}`,
            sum_u: `@compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1) fn main(@builtin(global_invocation_id) id: vec3<u32>) { atomicAdd_reduction(0u, read_u(id.x, id.y), 1.0); }`
        });
        await engine.step(1);

        expect(reduceCpuSpy).toHaveBeenCalledTimes(1);
        expect(engine.graph.lastReductionResults.get('total')).toEqual([42.5]);
        expect(new Float32Array(buffer.rawGlobalBuffer)[0]).toBeCloseTo(42.5, 5);
        expect(writeSpy).toHaveBeenCalledWith(buffer.gpuGlobalBuffer, 0, expect.any(Float32Array));

        engine.destroy();
    });

    it('4. Bug 4: WgslReductionBlock must accumulate in IEEE-754 f32 CAS (no i32 fixed-point scaling overflow)', () => {
        const block = new WgslReductionBlock(64);
        expect(block.code).toContain('atomicCompareExchangeWeak');
        expect(block.code).not.toContain('i32(val * scale)');
        expect(block.code).not.toContain('i32(_hc_reduce_sram[0u] * scale)');
        expect(() => new WgslReflect(block.code)).not.toThrow();
    });

    it('5. Point 5 & 6: per-face // @boundary directives and physical corner propagation in GpuBoundarySynchronizer', () => {
        const scanner = new DirectiveScanner();
        const src = `
            // @grid 8x8
            // @ghosts 1
            // @boundary all wall
            // @boundary rho all neumann 0.0
            // @boundary vel left dirichlet 2.0
            // @face vel scalar pingpong sync
            // @face rho scalar pingpong sync
        `;
        const report = scanner.scan(src);
        expect(report.directives.boundaries.all).toEqual({ role: 'wall' });
        expect(report.directives.boundaries.faces?.rho?.all).toEqual({ role: 'neumann', value: 0.0 });
        expect(report.directives.boundaries.faces?.vel?.left).toEqual({ role: 'dirichlet', value: 2.0 });

        // Verify WgslInlineBoundaryBlock emits distinct BCs for vel (wall -> factor=-1) vs rho (neumann -> bias)
        const compiler = new KernelCompiler();
        const layout = createUniformLayout(8, 16);
        const faces: any[] = [
            { name: 'vel', type: 'scalar', isPingPong: true, requiresSync: true, pointerOffset: 0, numSlots: 2, numComponents: 1 },
            { name: 'rho', type: 'scalar', isPingPong: true, requiresSync: true, pointerOffset: 2, numSlots: 2, numComponents: 1 }
        ];
        const codeSrc = `
            @compute @workgroup_size(8, 8, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                let a = read_bc_vel(i32(id.x) - 1, i32(id.y));
                let b = read_bc_rho(i32(id.x) - 1, i32(id.y));
                write_vel(id.x, id.y, a + b);
            }
        `;
        const compiled = compiler.compile('PerFaceBc', codeSrc, faces, layout, [], [], { x: 8, y: 8, z: 1 }, false, false, 'Simulation', 'main', {
            strideRow: 16, sliceSize: 128, strideFace: 128, ghosts: 0, nx: 8, ny: 8, nz: 1,
            isMonoChunk: true, boundaries: report.directives.boundaries
        });
        expect(compiled.code).toMatch(/fn read_bc_vel[\s\S]*?return 2\.0;/);
        expect(compiled.code).toMatch(/fn read_bc_rho[\s\S]*?bias = bias \+ f32\(-ix\) \* 0\.0;/);
        expect(() => new WgslReflect(compiled.code)).not.toThrow();
    });

    it('6. Point 7: KernelCompiler must ignore commented-out read4_/read_bc_ helpers (lexical, not source.includes)', () => {
        const compiler = new KernelCompiler();
        const layout = createUniformLayout(8, 16);
        const faces: any[] = [{ name: 'u', type: 'scalar', pointerOffset: 0, numSlots: 1, numComponents: 1 }];
        const src = `
            // Do not emit read4_u or write4_u or read_bc_u from comments!
            /* read4_u(0u, 0u); read_bc_u(0, 0); */
            @compute @workgroup_size(8, 8, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                write_u(id.x, id.y, read_u(id.x, id.y));
            }
        `;
        const res = compiler.compile('CommentFilter', src, faces, layout);
        expect(res.code).not.toContain('fn read4_u');
        expect(res.code).not.toContain('fn read_bc_u');
    });

    it('7. Clean V8 API: legacy aliases and dead fields must be completely removed', () => {
        expect((CoreApi as any).WorkflowManager).toBeUndefined();
        expect((CoreApi as any).UniformStaging).toBeUndefined();
        expect((CoreApi as any).TopologicalMapper).toBeUndefined();

        const layout = createUniformLayout(8, 16) as any;
        expect(layout.OBJECTS_START).toBeUndefined();
        expect(layout.OBJECTS_COUNT).toBeUndefined();
        expect(layout.OBJECT_SIZE).toBeUndefined();
        expect(layout.TOTAL_WORDS).toBeGreaterThan(0);

        expect((GpuEngine.prototype as any).ready).toBeUndefined();
        expect(Object.getOwnPropertyDescriptor(GpuEngine.prototype, 'workflow')).toBeUndefined();
        expect(Object.getOwnPropertyDescriptor(GpuEngine.prototype, 'paramManager')).toBeUndefined();
        expect((MasterBuffer.prototype as any).getChunkViews).toBeUndefined();
    });

    it('8. sumField runs 2-pass GPU finalize and reads back only 16 bytes (1 scalar total, never all workgroup partials)', async () => {
        const src = `
            // @grid 512x512
            // @face u scalar
            // @rule noop fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {}
        `;
        const engine = await GpuCoreFactory.build('SumFieldSingleTotal', src);
        const copySizes: number[] = [];
        const origCreateEnc = engine.dispatcher.device.createCommandEncoder.bind(engine.dispatcher.device);
        vi.spyOn(engine.dispatcher.device, 'createCommandEncoder').mockImplementation((desc?: any) => {
            const enc = origCreateEnc(desc);
            const origCopy = enc.copyBufferToBuffer.bind(enc);
            (enc as any).copyBufferToBuffer = (...args: any[]) => {
                copySizes.push(args[args.length - 1]);
                return (origCopy as any)(...args);
            };
            return enc;
        });

        await engine.sumField('u');
        // 512x512 = 128 workgroups -> 2048 bytes of partials; single-total readback MUST copy only 16 bytes!
        expect(copySizes).toEqual([16]);

        engine.destroy();
    });
});
