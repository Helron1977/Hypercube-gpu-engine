import { describe, it, expect, vi } from 'vitest';
import {
    DirectiveScanner,
    KernelCompiler,
    createUniformLayout,
    GpuCoreFactory,
    GpuBoundarySynchronizer,
    HypercubeGPUContext,
    MapConstructor
} from '../../../src/index';

describe('Core Completeness Certification — Automatic BCs, Hardware Limits, Seeder 3D/Multi-Chunk & Renderer 3D (TDD)', () => {

    describe('1. @boundary WGSL directives, BOUNDARY_* constants & MapConstructor bounds.all', () => {
        it('should parse // @boundary directives with roles, scalar/vector values, and factors', () => {
            const scanner = new DirectiveScanner();
            const source = `
                // @grid 16x16
                // @ghosts 1
                // @boundary left inflow 2.5, -1.0
                // @boundary right outflow
                // @boundary top wall -1.0
                // @boundary bottom symmetry
                // @boundary front absorbing 0.5
                // @boundary back dirichlet 10.0
            `;
            const report = scanner.scan(source);
            expect(report.directives.boundaries.left).toEqual({ role: 'inflow', value: [2.5, -1.0] });
            expect(report.directives.boundaries.right).toEqual({ role: 'outflow' });
            expect(report.directives.boundaries.top).toEqual({ role: 'wall', factor: -1.0 });
            expect(report.directives.boundaries.bottom).toEqual({ role: 'symmetry' });
            expect(report.directives.boundaries.front).toEqual({ role: 'absorbing', factor: 0.5 });
            expect(report.directives.boundaries.back).toEqual({ role: 'dirichlet', value: 10.0 });
        });

        it('should inject canonical BOUNDARY_* constants into compiled WGSL header', () => {
            const compiler = new KernelCompiler();
            const layout = createUniformLayout(8, 16, 0);
            const faces: any[] = [{ name: 'u', type: 'scalar', pointerOffset: 0, numSlots: 1, numComponents: 1 }];
            const res = compiler.compile('BoundaryConsts', '@compute @workgroup_size(8,8,1) fn main() {}', faces, layout);

            expect(res.code).toContain('const BOUNDARY_PERIODIC: u32 = 1u;');
            expect(res.code).toContain('const BOUNDARY_WALL: u32 = 2u;');
            expect(res.code).toContain('const BOUNDARY_INFLOW: u32 = 3u;');
            expect(res.code).toContain('const BOUNDARY_OUTFLOW: u32 = 4u;');
            expect(res.code).toContain('const BOUNDARY_SYMMETRY: u32 = 5u;');
            expect(res.code).toContain('const BOUNDARY_ABSORBING: u32 = 6u;');
            expect(res.code).toContain('const BOUNDARY_CLAMPED: u32 = 7u;');
            expect(res.code).toContain('const BOUNDARY_DIRICHLET: u32 = 8u;');
            expect(res.code).toContain('const BOUNDARY_NEUMANN: u32 = 9u;');
            expect(res.code).toContain('const BOUNDARY_MOVING_WALL: u32 = 10u;');
        });

        it('should respect bounds.all role in MapConstructor for non-periodic roles (e.g., neumann/outflow)', () => {
            const mc = new MapConstructor();
            const chunks = mc.buildMap({ nx: 8, ny: 8, nz: 1 }, { x: 1, y: 1, z: 1 }, { all: { role: 'outflow' } });
            const left = chunks[0].joints.find(j => j.face === 'left');
            const right = chunks[0].joints.find(j => j.face === 'right');
            const top = chunks[0].joints.find(j => j.face === 'top');
            const bottom = chunks[0].joints.find(j => j.face === 'bottom');
            expect(left?.role).toBe('outflow');
            expect(right?.role).toBe('outflow');
            expect(top?.role).toBe('outflow');
            expect(bottom?.role).toBe('outflow');
        });
    });

    describe('2. Automatic GPU Ghost-Cell Boundary Conditions & 1-Chunk Periodic in step()', () => {
        it('should generate affine (factor, bias) ghost-cell BC tasks for wall, dirichlet, outflow, symmetry, absorbing', async () => {
            const source = `
                // @grid 8x8
                // @ghosts 1
                // @boundary left dirichlet 10.0
                // @boundary right outflow
                // @boundary top wall
                // @boundary bottom absorbing 0.5
                // @face u scalar pingpong sync
                // @rule main fn main
                @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {}
            `;
            const engine = await GpuCoreFactory.build('AutoBcTasks', source);
            const sync = new GpuBoundarySynchronizer({ device: engine.dispatcher.device, isInitialized: true } as any);
            const tasks = (sync as any).buildSyncTasks(engine.vGrid, engine.buffer.layout, 1, [{ slot: 0, component: 0 }]);

            // 4 primary domain boundaries -> 4 disjoint BC tasks (left, right, top, bottom)
            expect(tasks.length).toBe(4);

            // Check affine parameters: dirichlet (factor=0, bias=10), outflow (factor=1, bias=0), wall (factor=-1, bias=0), absorbing (factor=0.5, bias=0)
            const byParams = tasks.map((t: any) => ({ factor: t.factor, bias: t.bias }));
            expect(byParams).toContainEqual({ factor: 0, bias: 10 });
            expect(byParams).toContainEqual({ factor: 1, bias: 0 });
            expect(byParams).toContainEqual({ factor: -1, bias: 0 });
            expect(byParams).toContainEqual({ factor: 0.5, bias: 0 });

            sync.destroy();
            engine.destroy();
        });

        it('should automatically invoke boundarySync on 1-chunk periodic grids during engine.step()', async () => {
            const source = `
                // @grid 8x8
                // @chunks 1x1
                // @ghosts 1
                // @boundary all periodic
                // @face u scalar pingpong sync
                // @rule main fn main
                @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                    write_u(id.x, id.y, read_u(id.x, id.y));
                }
            `;
            const engine = await GpuCoreFactory.build('SingleChunkPeriodicStep', source);
            const syncSpy = vi.spyOn(engine.dispatcher.boundarySync, 'syncAll');

            await engine.step(2);
            expect(syncSpy).toHaveBeenCalled();

            engine.destroy();
        });
    });

    describe('3. Hardware-Adaptive requiredLimits in HypercubeGPUContext', () => {
        it('should clamp requested requiredLimits safely to adapter.limits instead of hardcoding 128MB or 1GB', () => {
            const ctx = new HypercubeGPUContext();
            const smallAdapter: any = {
                limits: {
                    maxStorageBufferBindingSize: 268_435_456, // 256 MB iGPU
                    maxBufferSize: 536_870_912,
                    maxComputeWorkgroupStorageSize: 16384,
                    maxComputeInvocationsPerWorkgroup: 256,
                    maxComputeWorkgroupSizeX: 256,
                    maxComputeWorkgroupSizeY: 256,
                    maxComputeWorkgroupSizeZ: 64
                }
            };
            const bigAdapter: any = {
                limits: {
                    maxStorageBufferBindingSize: 4_294_967_296, // 4 GB RTX
                    maxBufferSize: 4_294_967_296,
                    maxComputeWorkgroupStorageSize: 32768,
                    maxComputeInvocationsPerWorkgroup: 1024,
                    maxComputeWorkgroupSizeX: 1024,
                    maxComputeWorkgroupSizeY: 1024,
                    maxComputeWorkgroupSizeZ: 64
                }
            };

            const smallReq = (ctx as any).buildOptimalLimits(smallAdapter);
            expect(smallReq.maxStorageBufferBindingSize).toBe(268_435_456);
            expect(smallReq.maxBufferSize).toBe(536_870_912);
            expect(smallReq.maxComputeInvocationsPerWorkgroup).toBe(256);

            const bigReq = (ctx as any).buildOptimalLimits(bigAdapter);
            expect(bigReq.maxStorageBufferBindingSize).toBeGreaterThan(134_217_728);
            expect(bigReq.maxStorageBufferBindingSize).toBeLessThanOrEqual(2_147_483_648);
            expect(bigReq.maxComputeInvocationsPerWorkgroup).toBe(1024);
            expect(bigReq.maxComputeWorkgroupStorageSize).toBe(32768);
        });
    });

    describe('4. GpuSeeder Multi-Chunk rasterizeShapes & 3D seed', () => {
        it('should dispatch rasterizeShapes across ALL chunks with per-chunk origins', async () => {
            const source = `
                // @grid 16x8
                // @chunks 2x1
                // @ghosts 1
                // @face u scalar pingpong sync
                // @rule main fn main
                @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {}
            `;
            const engine = await GpuCoreFactory.build('MultiChunkShapes', source);
            engine.shapes.add({ type: 'circle', position: { x: 12, y: 4 }, dimensions: { w: 2, h: 2 }, propertyValue: 1.0 });

            const submitSpy = vi.spyOn(engine.dispatcher.device.queue, 'submit');
            submitSpy.mockClear();

            await engine.dispatcher.rasterizeShapes('u');
            // 2 chunks * 2 pingpong slots = 4 dispatches (previously hardcoded to chunk 0 only -> 2 dispatches)
            // or batched into 1 submit with 4 passes -> check shapeBindGroups cache has 2 chunks!
            const bindGroups: Map<number, any> = (engine.dispatcher.seeder as any).shapeBindGroups;
            expect(bindGroups).toBeDefined();
            expect(bindGroups.size).toBe(2);

            engine.destroy();
        });
    });

    describe('5. GpuRenderer 3D sliceZ & component selection', () => {
        it('should encode sliceZ, sliceSize, and component faceOffset in rasterize() uniforms', async () => {
            const source = `
                // @grid 8x8x4
                // @face vel vec2 pingpong sync
                // @rule main fn main
                @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, HYPERCUBE_WG_Z)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {}
            `;
            const engine = await GpuCoreFactory.build('Render3DComp', source);
            const writeSpy = vi.spyOn(engine.dispatcher.device.queue, 'writeBuffer');
            writeSpy.mockClear();

            await engine.dispatcher.rasterize('vel', undefined, { sliceZ: 2, component: 1 });

            const rasterCall = writeSpy.mock.calls.find(c => c[2] instanceof Uint32Array && (c[2] as Uint32Array).length === 12);
            expect(rasterCall).toBeDefined();
            const u = rasterCall![2] as Uint32Array;
            const strideFace = engine.buffer.layout.strideFace;
            // component 1 offset must be baseSlot + 1 * strideFace
            expect(u[6]).toBe(engine.parityManager.getFaceIndices('vel').read * strideFace + strideFace);
            // sliceZ = 2, sliceSize = layout.sliceSize
            expect(u[9]).toBe(2);
            expect(u[10]).toBe(engine.buffer.layout.sliceSize);

            engine.destroy();
        });
    });
});
