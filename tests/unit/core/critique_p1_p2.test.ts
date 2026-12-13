import { describe, it, expect, vi } from 'vitest';
import fs from 'fs';
import path from 'path';
import {
    GpuCoreFactory,
    HypercubeGPUContext,
    DataContract,
    VirtualGrid,
    ParityManager,
    MasterBuffer,
    MemoryLayout,
    UniformRing,
    GpuBoundarySynchronizer
} from '../../../src/index';
import { WgslResourceBlock } from '../../../src/infrastructure/wgsl/WgslBlocks';

describe('Critique Point 2 + P1 (Batching) + P2 (Cached Halo Sync) — TDD', () => {

    describe('Critique 2.1 — Clean package dependencies & dead modules removed', () => {
        it('should not include unused docx dependency and should remove dead WebMcpAdapter & ObjectRasterizer', () => {
            const rootDir = path.resolve(__dirname, '../../..');
            const pkg = JSON.parse(fs.readFileSync(path.join(rootDir, 'package.json'), 'utf-8'));

            expect(pkg.dependencies?.docx).toBeUndefined();
            expect(pkg.devDependencies?.docx).toBeUndefined();
            expect(fs.existsSync(path.join(rootDir, 'src/infrastructure/WebMcpAdapter.ts'))).toBe(false);
            expect(fs.existsSync(path.join(rootDir, 'src/rasterization/ObjectRasterizer.ts'))).toBe(false);
        });

        it('should not emit unused var<private> x/y/z in WgslResourceBlock', () => {
            const block = new WgslResourceBlock(false, false);
            expect(block.code).not.toContain('var<private> x: u32');
            expect(block.code).not.toContain('var<private> y: u32');
            expect(block.code).not.toContain('var<private> z: u32');
        });
    });

    describe('Critique 2.2 — DataContract immutability (no in-place mutation by MemoryLayout)', () => {
        it('should compute per-pipe physicalOffset directly in DataContract without MemoryLayout mutation', () => {
            const descriptor: any = {
                name: 'ImmutableContract',
                version: '7.2',
                faces: [
                    { name: 'u', type: 'scalar', isSynchronized: true, isPingPong: true },
                    { name: 'hits', type: 'atomic_i32', isSynchronized: false, isPingPong: false },
                    { name: 'v', type: 'scalar', isSynchronized: false, isPingPong: false },
                    { name: 'energy', type: 'atomic_f32', isSynchronized: false, isPingPong: false }
                ],
                rules: [{ type: 'main', entryPoint: 'main' }],
                requirements: { ghostCells: 0, pingPong: true, is3D: false }
            };
            const config: any = {
                dimensions: { nx: 4, ny: 4, nz: 1 },
                chunks: { x: 1, y: 1, z: 1 },
                boundaries: { all: { role: 'wall' } },
                params: {},
                engine: 'ImmutableContract'
            };

            const contract = new DataContract(descriptor);
            const mappings = contract.getFaceMappings();

            // Pipe 0 (standard): u=0 (2 slots), v=2 (1 slot)
            // Pipe 1 (atomic): hits=0 (1 slot), energy=1 (1 slot)
            expect(mappings[0].physicalOffset).toBe(0);
            expect(mappings[1].physicalOffset).toBe(0);
            expect(mappings[2].physicalOffset).toBe(2);
            expect(mappings[3].physicalOffset).toBe(1);

            // Freeze mappings to prove MemoryLayout does NOT mutate them
            mappings.forEach(m => Object.freeze(m));
            const vGrid = new VirtualGrid(config, descriptor, contract);
            expect(() => new MemoryLayout(vGrid)).not.toThrow();

            // ParityManager must be accurate immediately without refresh()
            const parity = new ParityManager(contract);
            expect(parity.getFaceIndices('v').read).toBe(2);
            expect(parity.getFaceIndices('hits').read).toBe(0);
            expect(parity.getFaceIndices('energy').read).toBe(1);
        });
    });

    describe('Critique 2.3 — Dynamic maxRules guard in UniformRing (> 8 rules)', () => {
        it('should support contracts with more than 8 rules without stagingBuffer overflow', async () => {
            const context = new HypercubeGPUContext();
            await context.initialize();

            const rules = Array.from({ length: 12 }, (_, i) => ({
                type: `rule_${i}`,
                entryPoint: 'main',
                params: { k: i + 1 }
            }));
            const descriptor: any = {
                name: 'ManyRules',
                version: '7.2',
                faces: [{ name: 'u', type: 'scalar', isSynchronized: false, isPingPong: false }],
                rules,
                requirements: { ghostCells: 0, pingPong: false, is3D: false }
            };
            const config: any = {
                dimensions: { nx: 4, ny: 4, nz: 1 },
                chunks: { x: 2, y: 1, z: 1 },
                boundaries: { all: { role: 'wall' } },
                params: { k: 0 },
                engine: 'ManyRules'
            };

            const contract = new DataContract(descriptor);
            const vGrid = new VirtualGrid(config, descriptor, contract);
            const parity = new ParityManager(contract);
            const buffer = new MasterBuffer(vGrid, parity, context);
            const staging = new UniformRing(vGrid, buffer, parity);

            staging.ensureBuffers(context.device);
            staging.updateStaging(0, rules, contract.getFaceMappings());

            const layout = staging.getLayout();
            const strideU32 = staging.getBytesPerChunkAligned() / 4;
            const f32 = new Float32Array(staging.stagingBuffer!.buffer);

            // Rule 11 on chunk 0 must hold k = 12 (not out-of-bounds, not overwriting chunk 1 rule 0!)
            const chunk0Rule11Base = 11 * strideU32;
            const chunk1Rule0Base = 12 * strideU32;
            expect(f32[chunk0Rule11Base + layout.PARAMS_START]).toBe(12);
            expect(f32[chunk1Rule0Base + layout.PARAMS_START]).toBe(1);

            staging.destroy();
            buffer.destroy();
        });
    });

    describe('P1 — Multi-tick batching in a single CommandEncoder / queue.submit + dirty-flag uniforms', () => {
        it('should batch engine.step(16) into 1 CommandEncoder and 1 queue.submit, with 0 uniform writeBuffer on steady-state repeat', async () => {
            const source = `
                // @grid 16x16
                // @face u scalar pingpong sync
                // @param rate 0.1
                // @rule main fn main
                @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                    let p = get_params();
                    let v = read_u(id.x, id.y);
                    write_u(id.x, id.y, v + p.rate);
                }
            `;
            const engine = await GpuCoreFactory.build('BatchP1', source);
            const device = engine.dispatcher.device;

            const encoderSpy = vi.spyOn(device, 'createCommandEncoder');
            const submitSpy = vi.spyOn(device.queue, 'submit');
            const writeSpy = vi.spyOn(device.queue, 'writeBuffer');
            const bgSpy = vi.spyOn(device, 'createBindGroup');

            encoderSpy.mockClear();
            submitSpy.mockClear();
            writeSpy.mockClear();
            bgSpy.mockClear();

            // Batch 1: 16 steps -> 1 encoder, 1 submit, 1 uniform upload, 2 parity bindGroups
            await engine.step(16);
            expect(engine.parityManager.currentTick).toBe(16);
            expect(encoderSpy).toHaveBeenCalledTimes(1);
            expect(submitSpy).toHaveBeenCalledTimes(1);
            expect(writeSpy).toHaveBeenCalledTimes(1);
            expect(bgSpy).toHaveBeenCalledTimes(2);

            // Verify parity 0 and parity 1 bindGroups use DISTINCT uniform offsets
            const bg0Entries = (bgSpy.mock.calls[0][0] as any).entries;
            const bg1Entries = (bgSpy.mock.calls[1][0] as any).entries;
            const u0 = bg0Entries.find((e: any) => e.binding === 4).resource.offset;
            const u1 = bg1Entries.find((e: any) => e.binding === 4).resource.offset;
            expect(u0).not.toBe(u1);

            // Batch 2 (steady state, params unchanged): 16 steps -> 1 encoder, 1 submit, 0 writeBuffer, 0 createBindGroup!
            encoderSpy.mockClear();
            submitSpy.mockClear();
            writeSpy.mockClear();
            bgSpy.mockClear();

            await engine.step(16);
            expect(engine.parityManager.currentTick).toBe(32);
            expect(encoderSpy).toHaveBeenCalledTimes(1);
            expect(submitSpy).toHaveBeenCalledTimes(1);
            expect(writeSpy).toHaveBeenCalledTimes(0);
            expect(bgSpy).toHaveBeenCalledTimes(0);

            // Batch 3 (param mutated): triggers exactly 1 writeBuffer
            engine.params.rate = 0.5;
            await engine.step(8);
            expect(engine.parityManager.currentTick).toBe(40);
            expect(writeSpy).toHaveBeenCalledTimes(1);
            expect(submitSpy).toHaveBeenCalledTimes(2);

            engine.destroy();
        });

        it('should preserve per-tick uniform updates when shader reads uniforms.tick or uniforms.t', async () => {
            const source = `
                // @grid 8x8
                // @face u scalar pingpong sync
                // @rule main fn main
                @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                    let t = f32(uniforms.tick);
                    write_u(id.x, id.y, t);
                }
            `;
            const engine = await GpuCoreFactory.build('TickDependent', source);
            const writeSpy = vi.spyOn(engine.dispatcher.device.queue, 'writeBuffer');
            writeSpy.mockClear();

            await engine.step(4);
            expect(engine.parityManager.currentTick).toBe(4);
            expect(writeSpy).toHaveBeenCalledTimes(4);

            engine.destroy();
        });
    });

    describe('P2 — GpuBoundarySynchronizer per-parity buffer cache & shared CommandEncoder', () => {
        it('should record multi-chunk halo sync inside the SAME CommandEncoder and upload batch buffers at most once per parity', async () => {
            const source = `
                // @grid 16x8
                // @chunks 2x1
                // @ghosts 1
                // @face u scalar pingpong sync
                // @rule main fn main
                @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                    let v = read_u(id.x, id.y);
                    write_u(id.x, id.y, v);
                }
            `;
            const engine = await GpuCoreFactory.build('MultiChunkBatchP1P2', source, {
                boundaries: { all: { role: 'periodic' } }
            });
            const device = engine.dispatcher.device;

            const encoderSpy = vi.spyOn(device, 'createCommandEncoder');
            const submitSpy = vi.spyOn(device.queue, 'submit');
            const writeSpy = vi.spyOn(device.queue, 'writeBuffer');

            encoderSpy.mockClear();
            submitSpy.mockClear();
            writeSpy.mockClear();

            // 10 ticks on 2x1 chunks with ghosts=1:
            // Must use 1 CommandEncoder, 1 queue.submit!
            // writeBuffer = 1 (uniform ring) + 2 parities * 2 axial stages (X + Y) = 5 total!
            await engine.step(10);
            expect(engine.parityManager.currentTick).toBe(10);
            expect(encoderSpy).toHaveBeenCalledTimes(1);
            expect(submitSpy).toHaveBeenCalledTimes(1);
            expect(writeSpy).toHaveBeenCalledTimes(5);

            // Next 10 ticks in steady state: 1 CommandEncoder, 1 submit, 0 writeBuffer!
            encoderSpy.mockClear();
            submitSpy.mockClear();
            writeSpy.mockClear();

            await engine.step(10);
            expect(engine.parityManager.currentTick).toBe(20);
            expect(encoderSpy).toHaveBeenCalledTimes(1);
            expect(submitSpy).toHaveBeenCalledTimes(1);
            expect(writeSpy).toHaveBeenCalledTimes(0);

            engine.destroy();
        });

        it('should destroy all cached per-parity batch buffers on GpuBoundarySynchronizer.destroy()', async () => {
            const source = `
                // @grid 16x8
                // @chunks 2x1
                // @ghosts 1
                // @face u scalar pingpong sync
                // @rule main fn main
                @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {}
            `;
            const engine = await GpuCoreFactory.build('SyncMultiBufDestroy', source);
            const device = engine.dispatcher.device;
            const sync = new GpuBoundarySynchronizer({ device, isInitialized: true } as any);

            // Populate both parity 0 and parity 1 caches
            sync.syncAll(engine.vGrid, engine.buffer, engine.parityManager, 'write');
            engine.parityManager.increment();
            sync.syncAll(engine.vGrid, engine.buffer, engine.parityManager, 'write');

            const stagePlans: Map<string, any[][]> = (sync as any).stagePlans;
            expect(stagePlans.size).toBe(2);

            const allBufs = Array.from(stagePlans.values()).flat(2).map(b => b.batchBuf);
            expect(allBufs.length).toBeGreaterThanOrEqual(2);
            const destroySpies = allBufs.map(b => vi.spyOn(b, 'destroy'));
            sync.destroy();
            destroySpies.forEach(spy => expect(spy).toHaveBeenCalledTimes(1));

            engine.destroy();
        });
    });
});
