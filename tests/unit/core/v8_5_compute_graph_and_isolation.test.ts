import { describe, it, expect, vi } from 'vitest';
import fs from 'fs';
import path from 'path';
import {
    GpuCoreFactory,
    ComputeGraph,
    HypercubeGPUContext
} from '../../../src/index';

describe('Lot V8.5 — Compiled ComputeGraph & Strict Browser/Node Isolation (TDD)', () => {
    it('should compile both implicit rules[] and explicit workflow[] into a unified ComputeGraph and replay pre-resolved parity plans in 1 CommandEncoder', async () => {
        const source = `
            // @grid 16x16
            // @face u scalar pingpong sync
            // @rule step fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
                write_u(id.x, id.y, read_u(id.x, id.y) + 1.0);
            }
        `;
        const engine = await GpuCoreFactory.build('CompiledGraphTest', source);
        const graph = (engine.workflow as any).graph;
        expect(graph).toBeInstanceOf(ComputeGraph);

        const resolveSpy = vi.spyOn(engine.dispatcher.mapper, 'resolve');
        const encoderSpy = vi.spyOn(engine.dispatcher.device, 'createCommandEncoder');
        resolveSpy.mockClear();
        encoderSpy.mockClear();

        // Execute 20 ticks batched: parityPeriod = 2 -> mapper.resolve called only once per parity (2 times total, NOT 20!)
        await engine.step(20);
        expect(encoderSpy).toHaveBeenCalledTimes(1);
        expect(resolveSpy).toHaveBeenCalledTimes(2);

        // Next 20 ticks in steady state: pre-resolved plan is already cached -> 0 mapper.resolve calls!
        resolveSpy.mockClear();
        await engine.step(20);
        expect(resolveSpy).toHaveBeenCalledTimes(0);

        engine.destroy();
    });

    it('should support HypercubeGPUContext.fromDevice(device) for zero-coupling external GPUDevice injection', () => {
        const externalDevice: any = {
            limits: { maxBufferSize: 1024 },
            createBuffer: vi.fn(),
            queue: { writeBuffer: vi.fn(), submit: vi.fn() }
        };
        const ctx = HypercubeGPUContext.fromDevice(externalDevice);
        expect(ctx.isInitialized).toBe(true);
        expect(ctx.device).toBe(externalDevice);
        expect(ctx.isMock).toBe(false);
    });

    it('should not statically import node:module in HypercubeGPUContext (clean browser bundle)', () => {
        const rootDir = path.resolve(__dirname, '../../..');
        const ctxSrc = fs.readFileSync(path.join(rootDir, 'src/gpu/HypercubeGPUContext.ts'), 'utf-8');
        expect(ctxSrc).not.toContain("import('node:module')");
        expect(ctxSrc).not.toContain('import("node:module")');
    });
});
