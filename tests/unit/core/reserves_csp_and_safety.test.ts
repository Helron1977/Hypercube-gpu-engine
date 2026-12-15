import { describe, it, expect, vi } from 'vitest';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { KernelCompiler } from '../../../src/compiler/KernelCompiler';
import { DataContract } from '../../../src/infrastructure/DataContract';
import { createUniformLayout } from '../../../src/binding/UniformLayout';
import { HypercubeGPUContext } from '../../../src/gpu/HypercubeGPUContext';
import { SessionManager, MAX_MCP_STEPS, MAX_MCP_SUBMIT_CHUNK, MAX_MCP_SWEEP_SNAPSHOT_BYTES } from '../../../mcp/SessionManager';
import { ParityManager } from '../../../src/infrastructure/ParityManager';

describe('Core reserves: CSP-safe evalConstInt, step ceiling, and device.lost recovery', () => {
    it('KernelCompiler contains zero Function() or eval() calls (strict CSP compliance)', () => {
        const src = readFileSync(resolve(__dirname, '../../../src/compiler/KernelCompiler.ts'), 'utf8');
        expect(src).not.toMatch(/\bnew\s+Function\s*\(/);
        expect(src).not.toMatch(/\bFunction\s*\(/);
        expect(src).not.toMatch(/\beval\s*\(/);
    });

    it('parses arithmetic @workgroup_size expressions without Function/eval', () => {
        const wgsl = `
// @grid 32x32
// @ghosts 0
// @face u scalar
// @rule step fn main
const BASE: u32 = 4u;
const W_X: u32 = (BASE + 4u) * 2u;
const W_Y: u32 = 0x10u / 2u;

@compute @workgroup_size(W_X, W_Y - 4u, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
    write_u(id.x, id.y, 1.0);
}
`;
        const contract = new DataContract({
            name: 'CspTest',
            version: '8.0',
            faces: [{ name: 'u', type: 'scalar', isSynchronized: false, isPingPong: false, numSlots: 1 }],
            rules: [{ type: 'step', source: wgsl, entryPoint: 'main' }],
            requirements: { ghostCells: 0, pingPong: false }
        });
        const compiled = new KernelCompiler().compile(
            'CspTest',
            wgsl,
            contract.getFaceMappings(),
            createUniformLayout(1, 1),
            [],
            [],
            { x: 8, y: 8, z: 1 },
            false,
            false,
            'Simulation',
            'main'
        );
        expect(compiled.metadata.workgroupSize).toEqual({ x: 16, y: 4, z: 1 });
    });

    it('rejects excessive step counts (> MAX_MCP_STEPS) in SessionManager', async () => {
        expect(MAX_MCP_STEPS).toBeGreaterThanOrEqual(10_000);
        expect(MAX_MCP_STEPS).toBeLessThanOrEqual(500_000);

        const fakeEngine: any = {
            vGrid: { dataContract: { rules: [], getFace: () => ({ name: 'u', numComponents: 1 }) }, dimensions: { nx: 4, ny: 4, nz: 1 } },
            params: {},
            step: vi.fn(),
            verify: vi.fn(),
            destroy: vi.fn(),
            getRegisteredRuleNames: () => ['step']
        };
        const sm = new SessionManager();
        (sm as any).sessions.set('s1', { id: 's1', engine: fakeEngine, source: '', createdAt: Date.now() });

        await expect(sm.step('s1', 1e9)).rejects.toThrow(/MAX_MCP_STEPS|exceeds maximum/i);
        await expect(sm.step('s1', Number.NaN)).rejects.toThrow(/positive|finite/i);
        await expect(sm.verify('s1', { face: 'u', steps: 1e9 })).rejects.toThrow(/MAX_MCP_STEPS|exceeds maximum/i);
        await expect(sm.sweep('s1', { runs: [{ a: 1 }], steps: 1e9, metrics: { faces: ['u'] } })).rejects.toThrow(/MAX_MCP_STEPS|exceeds maximum/i);
        expect(fakeEngine.step).not.toHaveBeenCalled();
    });

    it('surfaces device.lost cleanly without hanging and resets broken context', async () => {
        let triggerLost!: (info: { reason: string; message: string }) => void;
        const lostPromise = new Promise<{ reason: string; message: string }>((r) => {
            triggerLost = r;
        });

        const mockDevice: any = {
            lost: lostPromise,
            limits: { minUniformBufferOffsetAlignment: 256, maxStorageBufferBindingSize: 1e9, maxBufferSize: 1e9 },
            destroy: vi.fn()
        };

        const ctx = new HypercubeGPUContext();
        await ctx.initialize(mockDevice);
        expect(ctx.isLost).toBe(false);

        const sm = new SessionManager(ctx);
        const neverEndingStep = new Promise<void>(() => {});
        const fakeEngine: any = {
            params: {},
            step: () => neverEndingStep,
            destroy: vi.fn()
        };
        (sm as any).sessions.set('s-lost', { id: 's-lost', engine: fakeEngine, source: '', createdAt: Date.now() });

        const stepPromise = sm.step('s-lost', 10);
        triggerLost({ reason: 'unknown', message: 'Simulated GPU TDR timeout' });

        await expect(stepPromise).rejects.toThrow(/GPU device lost|Simulated GPU TDR timeout/i);
        expect(ctx.isLost).toBe(true);
        expect(sm.list()).toEqual([]);
    });

    it('ParityManager.setTick restores exact tick and ping-pong parity slots', () => {
        const contract = new DataContract({
            name: 'ParityTest',
            version: '8.0',
            faces: [{ name: 'u', type: 'scalar', isSynchronized: true, isPingPong: true, numSlots: 2 }],
            rules: [],
            requirements: { ghostCells: 0, pingPong: true }
        });
        const pm = new ParityManager(contract);
        expect(pm.currentTick).toBe(0);
        expect(pm.getFaceIndices('u').slotRead).toBe(0);

        pm.setTick(25);
        expect(pm.currentTick).toBe(25);
        expect(pm.getFaceIndices('u').slotRead).toBe(1);
        expect(pm.getFaceIndices('u').slotWrite).toBe(0);

        pm.setTick(24);
        expect(pm.currentTick).toBe(24);
        expect(pm.getFaceIndices('u').slotRead).toBe(0);
    });

    it('chunks large step() calls into <= MAX_MCP_SUBMIT_CHUNK submissions and enforces wall-clock timeout', async () => {
        expect(MAX_MCP_SUBMIT_CHUNK).toBeGreaterThanOrEqual(32);
        expect(MAX_MCP_SUBMIT_CHUNK).toBeLessThanOrEqual(512);

        const submittedChunks: number[] = [];
        const fakeEngine: any = {
            params: {},
            step: vi.fn(async (n: number) => {
                submittedChunks.push(n);
            }),
            destroy: vi.fn()
        };
        const sm = new SessionManager();
        (sm as any).sessions.set('s-chunk', { id: 's-chunk', engine: fakeEngine, source: '', createdAt: Date.now() });

        await sm.step('s-chunk', MAX_MCP_SUBMIT_CHUNK * 2 + 17);
        expect(submittedChunks).toEqual([MAX_MCP_SUBMIT_CHUNK, MAX_MCP_SUBMIT_CHUNK, 17]);

        // Wall-clock deadline aborts long step calls cleanly
        const slowEngine: any = {
            params: {},
            step: vi.fn(async () => {
                await new Promise((r) => setTimeout(r, 25));
            }),
            destroy: vi.fn()
        };
        (sm as any).sessions.set('s-slow', { id: 's-slow', engine: slowEngine, source: '', createdAt: Date.now() });
        await expect(sm.step('s-slow', MAX_MCP_SUBMIT_CHUNK * 5, undefined, 30)).rejects.toThrow(/time budget|timeout/i);
    });

    it('rejects sweep snapshot exceeding MAX_MCP_SWEEP_SNAPSHOT_BYTES', async () => {
        expect(MAX_MCP_SWEEP_SNAPSHOT_BYTES).toBeGreaterThanOrEqual(16 * 1024 * 1024);
        const hugeEngine: any = {
            vGrid: {
                dimensions: { nx: 512, ny: 512, nz: 64 }, // 16M cells * 4B = 64 MiB * 2 faces = 128 MiB > cap
                dataContract: {
                    getFaceMappings: () => [
                        { name: 'a', numComponents: 1 },
                        { name: 'b', numComponents: 1 }
                    ],
                    getGlobalMappings: () => []
                }
            },
            params: {},
            getRegisteredRuleNames: () => ['init', 'step'],
            destroy: vi.fn()
        };
        const sm = new SessionManager();
        (sm as any).sessions.set('s-huge', { id: 's-huge', engine: hugeEngine, source: '', createdAt: Date.now() });
        await expect(
            sm.sweep('s-huge', { runs: [{ k: 1 }], steps: 5, metrics: { faces: ['a'] } })
        ).rejects.toThrow(/snapshot|MAX_MCP_SWEEP_SNAPSHOT_BYTES/i);
    });

    it('sweep rejects unknown or malformed metrics keys instead of silently returning empty metrics', async () => {
        const tinyEngine: any = {
            vGrid: {
                dimensions: { nx: 4, ny: 4, nz: 1 },
                dataContract: {
                    getFaceMappings: () => [{ name: 'u', numComponents: 1 }],
                    getGlobalMappings: () => []
                }
            },
            params: {},
            parityManager: { currentTick: 0, setTick: vi.fn() },
            getRegisteredRuleNames: () => ['init', 'step'],
            destroy: vi.fn()
        };
        const sm = new SessionManager();
        (sm as any).sessions.set('s-val', { id: 's-val', engine: tinyEngine, source: '', createdAt: Date.now() });

        await expect(
            sm.sweep('s-val', { runs: [{ k: 1 }], steps: 5, metrics: { face: 'u' } as any })
        ).rejects.toThrow(/unknown metrics key|faces|sums|globals|samples/i);

        await expect(
            sm.sweep('s-val', { runs: [{ k: 1 }], steps: 5, metrics: { faces: [{ face: 'u' }] } as any })
        ).rejects.toThrow(/metrics\.faces.*string/i);
    });
});
