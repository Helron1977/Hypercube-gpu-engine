import { describe, it, expect, vi } from 'vitest';
import { WgslReflect } from 'wgsl_reflect';
import { GpuCoreFactory } from '../../../src/core/GpuCoreFactory';
import { KernelCompiler } from '../../../src/compiler/KernelCompiler';
import { PipelineCache } from '../../../src/compiler/PipelineCache';
import { createUniformLayout } from '../../../src/binding/UniformLayout';
import { DataContract } from '../../../src/infrastructure/DataContract';
import { VirtualGrid } from '../../../src/topology/VirtualGrid';
import { ParityManager } from '../../../src/infrastructure/ParityManager';
import { MasterBuffer } from '../../../src/memory/MasterBuffer';
import { HypercubeGPUContext } from '../../../src/gpu/HypercubeGPUContext';
import { GpuBoundarySynchronizer } from '../../../src/topology/GpuBoundarySynchronizer';
import { ShapeSubsystem } from '../../../src/core/ShapeSubsystem';
import { SessionManager } from '../../../src/mcp/SessionManager';
import { ChunkId } from '../../../src/topology/ChunkId';

describe('Lot 2 — Critical Bugfix Certification (TDD)', () => {

    describe('1. GpuIoSubsystem.readFace multi-face offset', () => {
        it('should read the 2nd and 3rd ping-pong faces without double physicalOffset', async () => {
            const source = `
                // @grid 4x4
                // @face u scalar pingpong sync
                // @face v scalar pingpong sync
                // @face w scalar pingpong sync
                // @rule main fn main
                @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {}
            `;
            const engine = await GpuCoreFactory.build('MultiFaceIO', source);

            await engine.io.writeFace('u', new Float32Array(16).fill(1.0), undefined, true);
            await engine.io.writeFace('v', new Float32Array(16).fill(2.5), undefined, true);
            await engine.io.writeFace('w', new Float32Array(16).fill(9.75), undefined, true);

            const u = await engine.io.readFace('u');
            const v = await engine.io.readFace('v');
            const w = await engine.io.readFace('w');

            expect(u[0]).toBe(1.0);
            expect(v[0]).toBe(2.5);
            expect(w[0]).toBe(9.75);

            engine.destroy();
        });
    });

    describe('2. MasterBuffer mixed standard + atomic faces', () => {
        it('should isolate standard and atomic face views in host memory without index collision', async () => {
            const context = new HypercubeGPUContext();
            await context.initialize();

            const descriptor: any = {
                name: 'MixedPipes',
                version: '7.2',
                faces: [
                    { name: 'u', type: 'scalar', isSynchronized: false, isPingPong: false },
                    { name: 'hits', type: 'atomic_i32', isSynchronized: false, isPingPong: false }
                ],
                rules: [{ type: 'main', entryPoint: 'main' }],
                requirements: { ghostCells: 0, pingPong: false, is3D: false }
            };
            const config: any = {
                dimensions: { nx: 4, ny: 4, nz: 1 },
                chunks: { x: 1, y: 1, z: 1 },
                boundaries: { all: { role: 'wall' } },
                params: {},
                engine: 'MixedPipes'
            };

            const contract = new DataContract(descriptor);
            const vGrid = new VirtualGrid(config, descriptor, contract);
            const parity = new ParityManager(contract);
            const buffer = new MasterBuffer(vGrid, parity, context);
            parity.refresh();

            const stdView = buffer.getFaceData(ChunkId.FIRST, 'u');
            const atomicView = buffer.getFaceData(ChunkId.FIRST, 'hits');

            expect(stdView.buffer).toBe(buffer.rawBuffer);
            expect(atomicView.buffer).toBe(buffer.rawAtomicBuffer);

            buffer.setFaceData(ChunkId.FIRST, 'u', new Float32Array(stdView.length).fill(3.5));
            buffer.setFaceData(ChunkId.FIRST, 'hits', new Float32Array(atomicView.length).fill(7.0));

            expect(buffer.getFaceData(ChunkId.FIRST, 'u')[0]).toBe(3.5);
            expect(buffer.getFaceData(ChunkId.FIRST, 'hits')[0]).toBe(7.0);

            buffer.destroy();
        });
    });

    describe('3. KernelCompiler atomic_f32, globals, and Reduction binding isolation', () => {
        it('should emit WgslAtomicBlock CAS helper for atomic_f32 faces', () => {
            const compiler = new KernelCompiler();
            const layout = createUniformLayout(8, 16, 0);
            const faces: any[] = [
                { name: 'energy', type: 'atomic_f32', pointerOffset: 0, numSlots: 1, numComponents: 1 }
            ];
            const src = `
                @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                    atomicAdd_energy(id.x, id.y, 1.5);
                }
            `;
            const res = compiler.compile('AtomicF32', src, faces, layout);
            expect(res.code).toContain('fn _hypercube_atomicAddF32(idx: u32, val: f32)');
            expect(res.code).toContain('atomicCompareExchangeWeak');
        });

        it('should emit WgslGlobalBlock accessors and global CAS helper when globals are used', () => {
            const compiler = new KernelCompiler();
            const layout = createUniformLayout(8, 16, 0);
            const faces: any[] = [
                { name: 'u', type: 'scalar', pointerOffset: 0, numSlots: 1, numComponents: 1 }
            ];
            const globals: any[] = [
                { name: 'total', type: 'atomic_f32', count: 1, byteOffset: 0 }
            ];
            const src = `
                @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                    let v = read_u(id.x, id.y);
                    atomicAdd_global_total(0u, v);
                }
            `;
            const res = compiler.compile('GlobalF32', src, faces, layout, globals);
            expect(res.code).toContain('fn atomicAdd_global_total(d: u32, val: f32)');
            expect(res.code).toContain('fn _hypercube_atomicAddF32_global(idx: u32, val: f32)');
        });

        it('should NOT cause binding (0, 1) collision in Reduction mode', () => {
            const compiler = new KernelCompiler();
            const layout = createUniformLayout(8, 16, 0);
            const faces: any[] = [
                { name: 'u', type: 'scalar', pointerOffset: 0, numSlots: 1, numComponents: 1 }
            ];
            const src = `
                @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                    let v = read_u(id.x, id.y);
                    atomicAdd_reduction(0u, v, uniforms.params[7u]);
                }
            `;
            const res = compiler.compile('SumReduce', src, faces, layout, [], [], { x: 8, y: 8, z: 1 }, false, false, 'Reduction');
            expect(res.audit.valid).toBe(true);
            expect(res.code).toContain('reduction_results');
            expect(res.code).not.toContain('sync_pipe');
        });
    });

    describe('4. UniformLayout zero-count WGSL parity', () => {
        it('should match WGSL struct member offsets even when paramsCount=0 and facesCount=0', () => {
            const layout = createUniformLayout(0, 0, 0);
            const reflect = new WgslReflect(layout.structWGSL);
            const uniformsStruct = reflect.structs.find(s => s.name === 'Uniforms')!;
            const getMemberIndex = (name: string) => uniformsStruct.members.find(m => m.name === name)!.offset / 4;

            expect(layout.PARAMS_START).toBe(getMemberIndex('params'));
            expect(layout.FACES_START).toBe(getMemberIndex('faces'));
            expect(layout.LEFT_ROLE).toBe(getMemberIndex('leftRole'));
            expect(layout.OFFSET_X).toBe(getMemberIndex('offsetX'));

            const layoutWithObj = createUniformLayout(0, 0, 2);
            const reflectObj = new WgslReflect(layoutWithObj.structWGSL);
            const objStruct = reflectObj.structs.find(s => s.name === 'Uniforms')!;
            expect(layoutWithObj.OBJECTS_START).toBe(objStruct.members.find(m => m.name === 'objects')!.offset / 4);
        });
    });

    describe('5. PipelineCache key uniqueness & rejection cleanup', () => {
        it('should distinguish workgroupSize.y/z and recover after a failed compilation', async () => {
            const cache = new PipelineCache();
            const layout = createUniformLayout(8, 16, 0);
            const faces: any[] = [{ name: 'u', type: 'scalar', pointerOffset: 0, numSlots: 1, numComponents: 1 }];
            const src = `@compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, HYPERCUBE_WG_Z) fn main() {}`;

            let shouldFail = true;
            const device: any = {
                createShaderModule: vi.fn(() => {
                    if (shouldFail) throw new Error('Simulated shader failure');
                    return { label: 'ok-shader' };
                }),
                createComputePipeline: vi.fn((desc: any) => ({
                    label: desc.label,
                    getBindGroupLayout: () => ({})
                }))
            };

            // First call fails -> must clear pending entry
            await expect(
                cache.getPipeline(device, 'TestRule', src, faces, layout, [], [], { x: 8, y: 8, z: 1 }, false)
            ).rejects.toThrow('Simulated shader failure');

            // Second call succeeds -> proves pending was cleaned
            shouldFail = false;
            const p1 = await cache.getPipeline(device, 'TestRule', src, faces, layout, [], [], { x: 8, y: 8, z: 1 }, false);
            const p2 = await cache.getPipeline(device, 'TestRule', src, faces, layout, [], [], { x: 8, y: 4, z: 2 }, true);

            expect(p1).not.toBe(p2);
            expect(cache.getPipelineSync('TestRule', src, { x: 8, y: 8, z: 1 }, 'Simulation', 'main', false)).toBe(p1);
            expect(cache.getPipelineSync('TestRule', src, { x: 8, y: 4, z: 2 }, 'Simulation', 'main', true)).toBe(p2);
        });
    });

    describe('6. GpuCoreFactory configOverrides.params & 3D directive detection', () => {
        it('should merge configOverrides.params over directive defaults and infer is3D from @grid', async () => {
            const source = `
                // @grid 8x8x4
                // @face phi scalar pingpong sync
                // @param alpha 0.1
                // @param beta 0.2
                // @rule main fn main
                @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, HYPERCUBE_WG_Z)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {}
            `;
            const engine = await GpuCoreFactory.build<Record<string, number>>('Factory3D', source, {
                params: { alpha: 0.99 }
            });

            expect(engine.vGrid.dataContract.requirements.is3D).toBe(true);
            expect(engine.params.alpha).toBe(0.99);
            expect(engine.params.beta).toBe(0.2);

            engine.destroy();
        });
    });

    describe('7. GpuShape WGSL struct stride === ShapeSubsystem stride (128 bytes)', () => {
        it('should align WGSL GpuShape stride to 128 bytes and destroy shapeBuffer on cleanup', async () => {
            const source = `
                // @grid 8x8
                // @face u scalar pingpong sync
                // @rule main fn main
                @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {}
            `;
            const engine = await GpuCoreFactory.build('ShapeStride', source);
            const device = engine.dispatcher.device;
            const shaderSpy = vi.spyOn(device, 'createShaderModule');

            engine.shapes.add({ type: 'circle', position: { x: 4, y: 4 }, dimensions: { w: 2, h: 2 }, propertyValue: 1.0 });
            await engine.dispatcher.rasterizeShapes('u');

            const shapeShaderCall = shaderSpy.mock.calls.find(c => (c[0] as any).code?.includes('struct GpuShape'));
            expect(shapeShaderCall).toBeDefined();

            const reflect = new WgslReflect((shapeShaderCall![0] as any).code);
            const gpuShapeStruct = reflect.structs.find(s => s.name === 'GpuShape')!;
            expect(gpuShapeStruct.size).toBe(128);

            const shapeBufDestroySpy = vi.spyOn(engine.shapes.gpuBuffer, 'destroy');
            engine.destroy();
            expect(shapeBufDestroySpy).toHaveBeenCalledTimes(1);
        });
    });

    describe('8. WorkflowManager reduce step', () => {
        it('should invoke dispatcher.reduce with valid WGSL source instead of face name', async () => {
            const context = new HypercubeGPUContext();
            await context.initialize();

            const descriptor: any = {
                name: 'ReduceWF',
                version: '7.2',
                faces: [{ name: 'u', type: 'scalar', isSynchronized: true, isPingPong: true }],
                rules: [{ type: 'step', entryPoint: 'main' }],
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
                engine: 'ReduceWF'
            };

            const factory = new GpuCoreFactory();
            const engine = await factory.build(config, descriptor, context);
            const stepWgsl = `@compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1) fn main() {}`;
            await engine.use({ step: stepWgsl });

            const reduceSpy = vi.spyOn(engine.dispatcher, 'reduce');
            await engine.step(1);

            expect(reduceSpy).toHaveBeenCalledTimes(1);
            const passedSource = reduceSpy.mock.calls[0][1];
            expect(passedSource).toContain('workgroupReduceAdd');
            expect(passedSource).toContain('read_u(');

            engine.destroy();
        });
    });

    describe('9. GpuBoundarySynchronizer parity, components & atomic pipe filtering', () => {
        it('should sync all components of vector faces, respect triple-buffering parity, and skip atomic faces', async () => {
            const context = new HypercubeGPUContext();
            await context.initialize();

            const descriptor: any = {
                name: 'SyncVecTriple',
                version: '7.2',
                faces: [
                    { name: 'vel', type: 'vector', isSynchronized: true, isPingPong: true, numSlots: 3, numComponents: 3 },
                    { name: 'hits', type: 'atomic_i32', isSynchronized: true, isPingPong: false }
                ],
                rules: [{ type: 'main', entryPoint: 'main' }],
                requirements: { ghostCells: 1, pingPong: true, is3D: false }
            };
            const config: any = {
                dimensions: { nx: 16, ny: 8, nz: 1 },
                chunks: { x: 2, y: 1, z: 1 },
                boundaries: { all: { role: 'wall' } },
                params: {},
                engine: 'SyncVecTriple'
            };

            const contract = new DataContract(descriptor);
            const vGrid = new VirtualGrid(config, descriptor, contract);
            const parity = new ParityManager(contract);
            const buffer = new MasterBuffer(vGrid, parity, context);
            parity.refresh();

            // Advance to tick 2 so slotWrite wraps to 0 (impossible with naive tick % 2!)
            parity.increment();
            parity.increment();
            expect(parity.getFaceIndices('vel').write).toBe(0);

            const writeSpy = vi.spyOn(context.device.queue, 'writeBuffer');
            const sync = new GpuBoundarySynchronizer(context);
            sync.syncAll(vGrid, buffer, parity, 'write');

            // 2 chunks: 2 shared joints + 6 outer wall boundaries = 8 faces * 3 components = 24 tasks
            const batchCall = writeSpy.mock.calls.find(c => c[2] instanceof Uint32Array);
            expect(batchCall).toBeDefined();
            const taskData = batchCall![2] as Uint32Array;
            expect(taskData.length / 8).toBe(24);

            // Offsets must use vel's 3 components (0, 1, 2) * strideFace, NOT atomic pipe
            const strideFace = buffer.layout.strideFace;
            const strideChunk = buffer.layout.strideChunkStandard;
            const dstOffsets = new Set<number>();
            for (let i = 0; i < taskData.length; i += 8) {
                dstOffsets.add(Math.floor((taskData[i + 1] % strideChunk) / strideFace));
            }
            expect(Array.from(dstOffsets).sort()).toEqual([0, 1, 2]);

            sync.destroy();
            buffer.destroy();
        });
    });

    describe('10. GpuDispatcher.seed ghosts & multi-chunk support', () => {
        it('should pass dataContract.requirements.ghosts and seed across all chunks', async () => {
            const source = `
                // @grid 16x8
                // @chunks 2x1
                // @ghosts 2
                // @face u scalar pingpong sync
                // @rule main fn main
                @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {}
            `;
            const engine = await GpuCoreFactory.build('SeedMultiChunk', source);
            const writeSpy = vi.spyOn(engine.dispatcher.device.queue, 'writeBuffer');
            const submitSpy = vi.spyOn(engine.dispatcher.device.queue, 'submit');
            writeSpy.mockClear();
            submitSpy.mockClear();

            await engine.seed('u', 8, 4, 3, 1.0);

            // 2 chunks * 2 slots = 4 dispatches
            expect(submitSpy).toHaveBeenCalledTimes(4);

            // Verify ghosts = 2 in 64-byte 3D-capable seed uniform header (index 3)
            const headerCalls = writeSpy.mock.calls.filter(c => c[2] instanceof Uint32Array && (c[2] as Uint32Array).length === 16);
            expect(headerCalls.length).toBe(4);
            expect((headerCalls[0][2] as Uint32Array)[3]).toBe(2);

            engine.destroy();
        });
    });

    describe('11. SessionManager topology normalization & step with params', () => {
        it('should apply topology {nx, ny, nz} on spawn and step with params without passing params as kernels', async () => {
            const sessions = new SessionManager();
            const source = `
                // @grid 4x4
                // @face u scalar pingpong sync
                // @param rate 0.1
                // @rule main fn main
                @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {}
            `;

            const session = await sessions.spawn(source, { nx: 16, ny: 12, nz: 1 });
            expect(session.engine.vGrid.dimensions).toEqual({ nx: 16, ny: 12, nz: 1 });

            // Stepping with both steps > 1 and params override must NOT throw "No kernels registered"
            await expect(sessions.step(session.id, 3, { rate: 0.5 })).resolves.toBeUndefined();
            expect(session.engine.parityManager.currentTick).toBe(3);

            sessions.destroy(session.id);
        });
    });
});
