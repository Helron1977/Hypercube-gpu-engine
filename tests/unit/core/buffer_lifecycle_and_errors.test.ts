import { describe, it, expect, vi } from 'vitest';
import { GpuCoreFactory, HypercubeGPUContext, DataContract, VirtualGrid, ParityManager, MasterBuffer } from '../../../src/index';
import { GpuRenderer } from '../../../src/core/GpuRenderer';
import { GpuSeeder } from '../../../src/core/GpuSeeder';
import { GpuBoundarySynchronizer } from '../../../src/topology/GpuBoundarySynchronizer';

describe('Lot 3 — Dispatcher Decomposition, GPU Caching & VRAM Lifecycle (TDD)', () => {

    describe('1. GpuRenderer extraction, context.configure & bindGroup caching', () => {
        it('should expose GpuRenderer and cache rasterize bindGroup across calls', async () => {
            const source = `
                // @grid 8x8
                // @face u scalar pingpong sync
                // @rule main fn main
                @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {}
            `;
            const engine = await GpuCoreFactory.build('RendererCache', source);
            expect(engine.dispatcher.renderer).toBeInstanceOf(GpuRenderer);

            const bgSpy = vi.spyOn(engine.dispatcher.device, 'createBindGroup');
            bgSpy.mockClear();

            for (let i = 0; i < 5; i++) {
                await engine.dispatcher.rasterize('u');
            }

            expect(bgSpy).toHaveBeenCalledTimes(1);
            engine.destroy();
        });

        it('should configure canvas context once and cache blit bindGroup across frames', async () => {
            const source = `
                // @grid 8x8
                // @face u scalar pingpong sync
                // @rule main fn main
                @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {}
            `;
            const engine = await GpuCoreFactory.build('RenderBlitCache', source);
            const device: any = engine.dispatcher.device;

            // Equip mock device with render pipeline & sampler helpers
            device.createRenderPipeline = vi.fn(() => ({
                label: 'mock-render-pipeline',
                getBindGroupLayout: () => ({})
            }));
            device.createSampler = vi.fn(() => ({ label: 'mock-sampler' }));
            const origEncoder = device.createCommandEncoder.bind(device);
            device.createCommandEncoder = vi.fn(() => {
                const enc = origEncoder();
                enc.beginRenderPass = () => ({
                    setPipeline: () => {},
                    setBindGroup: () => {},
                    draw: () => {},
                    end: () => {}
                });
                return enc;
            });

            (navigator.gpu as any).getPreferredCanvasFormat = () => 'bgra8unorm';

            const configureSpy = vi.fn();
            const mockCanvas = {
                getContext: () => ({
                    configure: configureSpy,
                    getCurrentTexture: () => ({ createView: () => ({}) })
                })
            } as unknown as HTMLCanvasElement;

            const bgSpy = vi.spyOn(device, 'createBindGroup');
            bgSpy.mockClear();

            for (let f = 0; f < 5; f++) {
                await engine.dispatcher.render(mockCanvas);
            }

            expect(configureSpy).toHaveBeenCalledTimes(1);
            expect(bgSpy).toHaveBeenCalledTimes(1);
            engine.destroy();
        });
    });

    describe('2. GpuSeeder extraction & bindGroup caching', () => {
        it('should expose GpuSeeder and cache per-chunk bindGroups across seed() and rasterizeShapes() calls', async () => {
            const source = `
                // @grid 16x8
                // @chunks 2x1
                // @face u scalar pingpong sync
                // @rule main fn main
                @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {}
            `;
            const engine = await GpuCoreFactory.build('SeederCache', source);
            expect(engine.dispatcher.seeder).toBeInstanceOf(GpuSeeder);

            const bgSpy = vi.spyOn(engine.dispatcher.device, 'createBindGroup');
            bgSpy.mockClear();

            // 2 chunks * 2 slots -> 4 cached bindGroups total across 4 calls (zero recreation on calls 2..4)
            for (let i = 0; i < 4; i++) {
                await engine.seed('u', 4 + i, 4, 2, 1.0);
            }
            expect(bgSpy).toHaveBeenCalledTimes(4);

            bgSpy.mockClear();
            engine.shapes.add({ type: 'circle', position: { x: 4, y: 4 }, dimensions: { w: 2, h: 2 }, propertyValue: 1.0 });
            for (let i = 0; i < 4; i++) {
                await engine.dispatcher.rasterizeShapes('u');
            }
            // 2 chunks * 2 slots -> 4 cached bindGroups across 4 calls
            expect(bgSpy).toHaveBeenCalledTimes(4);

            engine.destroy();
        });
    });

    describe('3. GpuStorage lazy outputTexture, VRAM destroy, and conditional standard buffer', () => {
        it('should allocate outputTexture lazily and destroy it on engine.destroy()', async () => {
            const source = `
                // @grid 8x8
                // @face u scalar pingpong sync
                // @rule main fn main
                @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {}
            `;
            const context = new HypercubeGPUContext();
            await context.initialize();
            const texSpy = vi.spyOn(context.device, 'createTexture');
            texSpy.mockClear();

            const engine = await GpuCoreFactory.build('LazyTexture', source, {}, false, context);
            // Headless compute engine must NOT allocate a display texture upfront
            expect(texSpy).not.toHaveBeenCalled();

            // Accessing gpuOutputTexture (e.g. via rasterize) allocates it once
            const tex = engine.buffer.gpuOutputTexture;
            expect(texSpy).toHaveBeenCalledTimes(1);
            const destroySpy = vi.spyOn(tex, 'destroy');

            engine.destroy();
            expect(destroySpy).toHaveBeenCalledTimes(1);
        });

        it('should NOT allocate a 0-byte standard gpuBuffer when all faces are atomic', async () => {
            const context = new HypercubeGPUContext();
            await context.initialize();
            const bufSpy = vi.spyOn(context.device, 'createBuffer');
            bufSpy.mockClear();

            const descriptor: any = {
                name: 'AtomicOnly',
                version: '7.2',
                faces: [{ name: 'hits', type: 'atomic_i32', isSynchronized: false, isPingPong: false }],
                rules: [{ type: 'main', entryPoint: 'main' }],
                requirements: { ghostCells: 0, pingPong: false, is3D: false }
            };
            const config: any = {
                dimensions: { nx: 4, ny: 4, nz: 1 },
                chunks: { x: 1, y: 1, z: 1 },
                boundaries: { all: { role: 'wall' } },
                params: {},
                engine: 'AtomicOnly'
            };

            const contract = new DataContract(descriptor);
            const vGrid = new VirtualGrid(config, descriptor, contract);
            const parity = new ParityManager(contract);
            const buffer = new MasterBuffer(vGrid, parity, context);

            const zeroByteBuffers = bufSpy.mock.calls.filter(c => (c[0] as any).size === 0);
            expect(zeroByteBuffers).toHaveLength(0);
            expect(buffer.gpuAtomicBuffer).toBeDefined();

            buffer.destroy();
        });
    });

    describe('4. GpuBoundarySynchronizer bindGroup caching', () => {
        it('should reuse batch bindGroup across consecutive syncAll() ticks', async () => {
            const source = `
                // @grid 16x8
                // @chunks 2x1
                // @ghosts 1
                // @face u scalar pingpong sync
                // @rule main fn main
                @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {}
            `;
            const engine = await GpuCoreFactory.build('SyncBgCache', source);
            const device = engine.dispatcher.device;
            const bgSpy = vi.spyOn(device, 'createBindGroup');
            bgSpy.mockClear();

            const sync = new GpuBoundarySynchronizer({ device, isInitialized: true } as any);
            sync.syncAll(engine.vGrid, engine.buffer, engine.parityManager, 'write');
            const initialBgCount = bgSpy.mock.calls.length;
            expect(initialBgCount).toBeGreaterThan(0);

            for (let i = 0; i < 4; i++) {
                sync.syncAll(engine.vGrid, engine.buffer, engine.parityManager, 'write');
            }

            // Subsequent calls must reuse cached bindGroups (0 new createBindGroup calls)
            expect(bgSpy).toHaveBeenCalledTimes(initialBgCount);
            sync.destroy();
            engine.destroy();
        });
    });

    describe('5. 3D Workgroup Sizing in GpuDispatcher', () => {
        it('should select 3D workgroups (z > 1) when grid is 3D and hardware supports Z workgroups', async () => {
            const source = `
                // @grid 16x16x16
                // @face phi scalar pingpong sync
                // @rule main fn main
                @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, HYPERCUBE_WG_Z)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {}
            `;
            const context = new HypercubeGPUContext();
            await context.initialize();
            // Provide 3D-capable limits
            Object.defineProperty(context.device, 'limits', {
                value: {
                    minUniformBufferOffsetAlignment: 256,
                    maxStorageBufferBindingSize: 1073741824,
                    maxBufferSize: 1073741824,
                    maxComputeInvocationsPerWorkgroup: 256,
                    maxComputeWorkgroupSizeX: 16,
                    maxComputeWorkgroupSizeY: 16,
                    maxComputeWorkgroupSizeZ: 64
                },
                configurable: true
            });

            const engine = await GpuCoreFactory.build('Workgroup3D', source, {}, false, context);
            const wg = (engine.dispatcher as any).workgroupSize;
            expect(wg.z).toBeGreaterThan(1);
            expect(wg.x * wg.y * wg.z).toBeLessThanOrEqual(256);

            engine.destroy();
        });
    });

    describe('6. Zero hot-path console.log noise in non-debug mode', () => {
        it('should not spam console.log during build, step, and readFace when debug=false', async () => {
            const logSpy = vi.spyOn(console, 'log').mockImplementation(() => {});
            try {
                const source = `
                    // @grid 8x8
                    // @face u scalar pingpong sync
                    // @rule main fn main
                    @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
                    fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                        let v = read_u_Now(id.x, id.y);
                        write_u_Next(id.x, id.y, v);
                    }
                `;
                const engine = await GpuCoreFactory.build('QuietHotPath', source, {}, false);
                await engine.step(3);
                await engine.io.readFace('u');
                engine.destroy();

                expect(logSpy).not.toHaveBeenCalled();
            } finally {
                logSpy.mockRestore();
            }
        });
    });
});
