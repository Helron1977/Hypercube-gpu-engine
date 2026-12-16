import { describe, it, expect, vi } from 'vitest';
import {
    KernelCompiler,
    createUniformLayout,
    GpuCoreFactory,
    HypercubeGPUContext
} from '../../../src/index';

function create3DMockDevice(dispatchCalls: Array<[number, number, number]>) {
    const store = new Map<any, Uint8Array>();
    return {
        createShaderModule: (desc: any) => ({ label: desc.label || 'mock-shader' }),
        createComputePipeline: (desc: any) => ({ getBindGroupLayout: () => ({}), label: desc.label || 'mock-pipeline' }),
        createComputePipelineAsync: async (desc: any) => ({ getBindGroupLayout: () => ({}), label: desc.label || 'mock-pipeline' }),
        createBuffer: (desc: { size: number; usage: number; label?: string }) => {
            const buf = {
                destroy: () => {},
                size: desc.size,
                usage: desc.usage,
                label: desc.label,
                getMappedRange: () => store.get(buf)!.buffer,
                unmap: () => {},
                mapAsync: () => Promise.resolve()
            };
            store.set(buf, new Uint8Array(desc.size));
            return buf;
        },
        createBindGroup: (desc: any) => ({ label: desc.label || 'mock-bg' }),
        queue: {
            writeBuffer: (buf: any, off: number, data: any) => {
                const s = store.get(buf);
                if (!s) return;
                const bytes = data instanceof ArrayBuffer
                    ? new Uint8Array(data)
                    : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
                s.set(bytes, off);
            },
            submit: vi.fn(),
            onSubmittedWorkDone: async () => {}
        },
        limits: {
            minUniformBufferOffsetAlignment: 256,
            minStorageBufferOffsetAlignment: 256,
            maxStorageBufferBindingSize: 1073741824,
            maxBufferSize: 1073741824,
            maxComputeInvocationsPerWorkgroup: 256,
            maxComputeWorkgroupSizeX: 256,
            maxComputeWorkgroupSizeY: 256,
            maxComputeWorkgroupSizeZ: 64
        },
        createCommandEncoder: () => ({
            beginComputePass: () => ({
                setPipeline: () => {},
                setBindGroup: () => {},
                dispatchWorkgroups: (x: number, y: number = 1, z: number = 1) => {
                    dispatchCalls.push([x, y, z]);
                },
                end: () => {}
            }),
            copyBufferToBuffer: (src: any, sOff: number, dst: any, dOff: number, size: number) => {
                const s = store.get(src), d = store.get(dst);
                if (s && d) d.set(s.subarray(sOff, sOff + size), dOff);
            },
            finish: () => ({})
        }),
        destroy: () => {}
    } as unknown as GPUDevice;
}

describe('P0-1: Per-Pipeline Declared @workgroup_size Dispatch Derivation', () => {
    it('should extract declared @workgroup_size from entry point (literals, constants, HYPERCUBE_WG_*)', () => {
        const compiler = new KernelCompiler();
        const layout = createUniformLayout(8, 16);
        const faces: any[] = [{ name: 'u', type: 'scalar', pointerOffset: 0, numSlots: 2, numComponents: 1 }];

        const r1 = compiler.compile('W1', `
            @compute @workgroup_size(8, 8, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) { write_u(id.x, id.y, id.z, 1.0); }
        `, faces, layout, [], [], { x: 8, y: 8, z: 4 }, true);
        expect(r1.metadata.workgroupSize).toEqual({ x: 8, y: 8, z: 1 });

        const r2 = compiler.compile('W2', `
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1u)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) { write_u(id.x, id.y, id.z, 1.0); }
        `, faces, layout, [], [], { x: 8, y: 8, z: 4 }, true);
        expect(r2.metadata.workgroupSize).toEqual({ x: 8, y: 8, z: 1 });

        const r3 = compiler.compile('W3', `
            const WG_XY: u32 = 4u;
            @workgroup_size(WG_XY, 8)
            @compute
            fn custom_entry(@builtin(global_invocation_id) id: vec3<u32>) { write_u(id.x, id.y, 1.0); }
        `, faces, layout, [], [], { x: 16, y: 16, z: 1 }, false, false, 'Simulation', 'custom_entry');
        expect(r3.metadata.workgroupSize).toEqual({ x: 4, y: 8, z: 1 });
    });

    it('should dispatch 3D kernel declaring @workgroup_size(8, 8, 1) across ALL Z slices when dispatcher default is X-coalesced 32x4x2', async () => {
        const calls: Array<[number, number, number]> = [];
        const ctx = new HypercubeGPUContext();
        await ctx.initialize(create3DMockDevice(calls));

        const source = `
            // @grid 16x16x16
            // @face u scalar pingpong sync
            // @rule fill fn main
            @compute @workgroup_size(8, 8, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny || id.z >= uniforms.nz) { return; }
                write_u(id.x, id.y, id.z, f32(id.z + 1u));
            }
        `;
        const engine = await GpuCoreFactory.build('Workgroup3DZ1', source, {}, false, ctx);
        expect(engine.dispatcher.workgroupSize).toEqual({ x: 32, y: 4, z: 2 });

        calls.length = 0;
        await engine.step(1);
        // Must dispatch ceil(16/8)=2, ceil(16/8)=2, ceil(16/1)=16 — NOT (2, 2, 4)!
        expect(calls).toEqual([[2, 2, 16]]);

        // dispatchOneShot must ALSO derive dispatch from shader's declared @workgroup_size
        calls.length = 0;
        await engine.executeTransient('probe', `
            @compute @workgroup_size(4, 4, 2)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny || id.z >= uniforms.nz) { return; }
                write_u_Now(id.x, id.y, id.z, 2.0);
            }
        `);
        expect(calls).toEqual([[4, 4, 8]]);

        engine.destroy();
    });

    it('should dispatch 2D kernel declaring hardcoded @workgroup_size(8, 8) using 8x8 even when dispatcher default is 16x16', async () => {
        const calls: Array<[number, number, number]> = [];
        const ctx = new HypercubeGPUContext();
        await ctx.initialize(create3DMockDevice(calls));

        const source = `
            // @grid 32x32
            // @face u scalar pingpong sync
            // @rule step fn main
            @compute @workgroup_size(8, 8)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
                write_u(id.x, id.y, 1.0);
            }
        `;
        const engine = await GpuCoreFactory.build('Workgroup2D8x8', source, {}, false, ctx);
        expect(engine.dispatcher.workgroupSize).toEqual({ x: 16, y: 16, z: 1 });

        calls.length = 0;
        await engine.step(1);
        // Must dispatch (4, 4, 1) — NOT (2, 2, 1)!
        expect(calls).toEqual([[4, 4, 1]]);

        engine.destroy();
    });

    it('should reject @workgroup_size exceeding device invocation or axis limits', async () => {
        const calls: Array<[number, number, number]> = [];
        const ctx = new HypercubeGPUContext();
        await ctx.initialize(create3DMockDevice(calls));

        const badSource = `
            // @grid 32x32
            // @face u scalar pingpong sync
            // @rule step fn main
            @compute @workgroup_size(32, 32, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                write_u(id.x, id.y, 1.0);
            }
        `;
        await expect(GpuCoreFactory.build('TooLargeWg', badSource, {}, false, ctx))
            .rejects.toThrow(/workgroup_size/i);
    });

    it('should scope usesGlobals and usesAtomics per entry point in multi-rule shaders (matching WebGPU auto layout)', () => {
        const compiler = new KernelCompiler();
        const layout = createUniformLayout(8, 16);
        const faces: any[] = [{ name: 'u', type: 'scalar', pointerOffset: 0, numSlots: 2, numComponents: 1 }];
        const globals: any[] = [{ name: 'probe', type: 'f32', count: 1, byteOffset: 0 }];
        const multiSrc = `
            @compute @workgroup_size(8, 8, 1)
            fn init_fn(@builtin(global_invocation_id) id: vec3<u32>) {
                write_u(id.x, id.y, 1.0);
            }
            @compute @workgroup_size(8, 8, 1)
            fn step_fn(@builtin(global_invocation_id) id: vec3<u32>) {
                let v = read_u(id.x, id.y);
                write_u(id.x, id.y, v);
                write_global_probe(0u, v);
            }
        `;
        const resInit = compiler.compile('init', multiSrc, faces, layout, globals, [], { x: 8, y: 8, z: 1 }, false, false, 'Simulation', 'init_fn');
        const resStep = compiler.compile('step', multiSrc, faces, layout, globals, [], { x: 8, y: 8, z: 1 }, false, false, 'Simulation', 'step_fn');

        expect(resInit.metadata.usesGlobals).toBe(false);
        expect(resStep.metadata.usesGlobals).toBe(true);
        // Both modules still contain control_pipe declaration so sibling function parses without WGSL error
        expect(resInit.code).toContain('control_pipe');
    });

    it('should fallback cleanly for 3D default workgroup when maxComputeInvocationsPerWorkgroup < 256 (128, 64, 32, 16, 4, 1)', async () => {
        const source = `
            // @grid 16x16x16
            // @face u scalar pingpong sync
            // @rule step fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, HYPERCUBE_WG_Z)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny || id.z >= uniforms.nz) { return; }
                write_u(id.x, id.y, id.z, 1.0);
            }
        `;
        for (const maxInv of [128, 64, 32, 16, 4, 1]) {
            const dev = create3DMockDevice([]) as any;
            dev.limits.maxComputeInvocationsPerWorkgroup = maxInv;
            dev.limits.maxComputeWorkgroupSizeX = Math.min(256, Math.max(4, maxInv));
            dev.limits.maxComputeWorkgroupSizeY = Math.min(256, Math.max(4, maxInv));
            dev.limits.maxComputeWorkgroupSizeZ = Math.min(64, Math.max(2, maxInv));
            const ctx = new HypercubeGPUContext();
            await ctx.initialize(dev);
            const eng = await GpuCoreFactory.build(`WgFallback_${maxInv}`, source, {}, false, ctx);
            const wg = eng.dispatcher.workgroupSize;
            expect(wg.x).toBeGreaterThanOrEqual(1);
            expect(wg.y).toBeGreaterThanOrEqual(1);
            expect(wg.z).toBeGreaterThanOrEqual(1);
            expect(wg.x * wg.y * wg.z).toBeLessThanOrEqual(maxInv);
            expect(wg.x).toBeLessThanOrEqual(dev.limits.maxComputeWorkgroupSizeX);
            expect(wg.y).toBeLessThanOrEqual(dev.limits.maxComputeWorkgroupSizeY);
            expect(wg.z).toBeLessThanOrEqual(dev.limits.maxComputeWorkgroupSizeZ);
            eng.destroy();
        }
    });

    it('should allow explicit config.workgroupSize override and reject overrides exceeding device limits', async () => {
        const calls: Array<[number, number, number]> = [];
        const ctx = new HypercubeGPUContext();
        await ctx.initialize(create3DMockDevice(calls));
        const source = `
            // @grid 16x16x16
            // @face u scalar pingpong sync
            // @rule step fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, HYPERCUBE_WG_Z)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny || id.z >= uniforms.nz) { return; }
                write_u(id.x, id.y, id.z, 1.0);
            }
        `;
        const eng = await GpuCoreFactory.build('WgOverride', source, { workgroupSize: { x: 8, y: 8, z: 4 } }, false, ctx);
        expect(eng.dispatcher.workgroupSize).toEqual({ x: 8, y: 8, z: 4 });
        calls.length = 0;
        await eng.step(1);
        expect(calls).toEqual([[2, 2, 4]]);
        eng.destroy();

        await expect(
            GpuCoreFactory.build('WgOverrideBad', source, { workgroupSize: { x: 32, y: 32, z: 2 } }, false, ctx)
        ).rejects.toThrow(/workgroupSize/i);
    });
});
