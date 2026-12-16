import { describe, it, expect, afterAll } from 'vitest';
import { spawnSync } from 'node:child_process';
import { resolve } from 'node:path';
import { GpuCoreFactory } from '../../src/core/GpuCoreFactory';
import { HypercubeGPUContext } from '../../src/gpu/HypercubeGPUContext';
import { SessionManager } from '../../mcp/SessionManager';

const HEAT_2D_WGSL = `
// @grid 32x32
// @ghosts 0
// @boundary all periodic
// @face u scalar pingpong
// @global probe f32 2
// @param alpha 0.15
// @rule init fn init_heat
// @rule step fn step_heat

@compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
fn init_heat(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
    let cx = f32(uniforms.nx) * 0.5;
    let cy = f32(uniforms.ny) * 0.5;
    let dx = f32(id.x) - cx;
    let dy = f32(id.y) - cy;
    let val = select(0.5, 2.5, (dx * dx + dy * dy) < 9.0);
    write_u(id.x, id.y, val);
    if (id.x == 0u && id.y == 0u) {
        write_global_probe(0u, 0.0);
        write_global_probe(1u, 0.0);
    }
}

@compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
fn step_heat(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
    let ix = i32(id.x);
    let iy = i32(id.y);
    let c = read_u(id.x, id.y);
    let lap = read_bc_u(ix - 1, iy) + read_bc_u(ix + 1, iy)
            + read_bc_u(ix, iy - 1) + read_bc_u(ix, iy + 1) - 4.0 * c;
    let next = c + get_params().alpha * lap;
    write_u(id.x, id.y, next);
    if (id.x == 16u && id.y == 16u) {
        write_global_probe(0u, next);
        write_global_probe(1u, get_params().alpha);
    }
}
`;

const VOLUME_3D_WGZ1_WGSL = `
// @grid 16x16x12
// @ghosts 0
// @face u scalar
// @rule step fn fill_all

@compute @workgroup_size(8, 8, 1)
fn fill_all(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= uniforms.nx || id.y >= uniforms.ny || id.z >= uniforms.nz) { return; }
    write_u(id.x, id.y, id.z, 1.0);
}
`;

const isNativeGpu = process.env.HYPERCUBE_USE_NATIVE === 'true';

describe.skipIf(!isNativeGpu)('GPU Audit: verify divergence/conservation, 3D wgZ=1 full coverage, and sweep isolation', () => {
    let ctx: HypercubeGPUContext | null = null;
    const getCtx = async () => {
        if (!ctx) {
            ctx = new HypercubeGPUContext();
            await ctx.initialize();
        }
        return ctx;
    };

    afterAll(() => {
        ctx?.destroy();
        ctx = null;
    });

    it('verify() detects instability (divergence + explodedAtTick) at alpha=0.6 and stability + mass conservation at alpha=0.15', async () => {
        const c = await getCtx();

        // 1. Unstable explicit 2D diffusion: alpha = 0.6 > 0.25 -> explodes rapidly
        const unstable = await GpuCoreFactory.build('HeatUnstable', HEAT_2D_WGSL, { params: { alpha: 0.6 } }, false, c);
        try {
            await unstable.initialize('init');
            const vBad = await unstable.verify({ face: 'u', steps: 40, checkEvery: 1, maxAbs: 50 });
            expect(vBad.stable).toBe(false);
            expect(vBad.reason).toBe('divergence');
            expect(vBad.explodedAtTick).toBeDefined();
            expect(vBad.explodedAtTick!).toBeGreaterThan(vBad.startTick);
            expect(vBad.explodedAtTick!).toBeLessThanOrEqual(vBad.endTick);
            expect(vBad.stepsExecuted).toBeLessThan(40);
        } finally {
            unstable.destroy();
        }

        // 2. Stable periodic diffusion: alpha = 0.15 -> ok + mass drift ~ 0
        const stable = await GpuCoreFactory.build('HeatStable', HEAT_2D_WGSL, { params: { alpha: 0.15 } }, false, c);
        try {
            await stable.initialize('init');
            const vOk = await stable.verify({ face: 'u', steps: 60, checkEvery: 10, maxAbs: 10, conservationTol: 1e-5 });
            expect(vOk.stable).toBe(true);
            expect(vOk.reason).toBe('ok');
            expect(vOk.conservation?.conserved).toBe(true);
            expect(vOk.conservation!.relDrift).toBeLessThan(1e-5);
        } finally {
            stable.destroy();
        }
    });

    it('3D kernel declaring @workgroup_size(8, 8, 1) covers the entire 16x16x12 volume on real GPU', async () => {
        const c = await getCtx();
        const engine = await GpuCoreFactory.build('Vol3D', VOLUME_3D_WGZ1_WGSL, {}, false, c);
        try {
            await engine.step(1);
            const total = await engine.sumField('u');
            expect(total).toBe(16 * 16 * 12);
        } finally {
            engine.destroy();
        }
    });

    it('sweep() is repeatable, matches manual execution, and does not alter original simulation state', async () => {
        const c = await getCtx();
        const sm = new SessionManager(c);
        const session = await sm.spawn(HEAT_2D_WGSL);
        try {
            // Advance original session to an ODD tick (25 steps -> odd parity + non-zero global)
            await sm.step(session.id, 25);
            const tickBefore = session.engine.parityManager.currentTick;
            const slotReadBefore = session.engine.parityManager.getFaceIndices('u').slotRead;
            const stateBeforeSweep = new Float32Array(await session.engine.readFace('u'));
            const globalBeforeSweep = Array.from(await session.engine.readGlobal('probe'));
            const paramsBefore = { ...session.engine.params };

            const sweepOpts = {
                runs: [{ alpha: 0.05 }, { alpha: 0.20 }],
                steps: 31, // odd step count to verify parity is restored
                metrics: {
                    faces: ['u'],
                    sums: ['u'],
                    globals: ['probe'],
                    samples: [{ face: 'u', points: [{ x: 16, y: 16 }, { x: 0, y: 0 }] }]
                }
            };

            const s1 = await sm.sweep(session.id, sweepOpts);
            const s2 = await sm.sweep(session.id, sweepOpts);

            // 1. Two identical sweeps yield identical metrics
            expect(s1.results).toEqual(s2.results);

            // 2. Original simulation state, tick, parity, params, AND globals are completely unaltered
            const stateAfterSweep = await session.engine.readFace('u');
            const globalAfterSweep = Array.from(await session.engine.readGlobal('probe'));
            expect(session.engine.parityManager.currentTick).toBe(tickBefore);
            expect(session.engine.parityManager.getFaceIndices('u').slotRead).toBe(slotReadBefore);
            expect(session.engine.params.alpha).toBe(paramsBefore.alpha);
            expect(globalAfterSweep).toEqual(globalBeforeSweep);
            expect(stateAfterSweep.length).toBe(stateBeforeSweep.length);
            for (let i = 0; i < stateBeforeSweep.length; i++) {
                expect(stateAfterSweep[i]).toBe(stateBeforeSweep[i]);
            }

            // 3. Swept configuration matches manual execution
            const manual = await GpuCoreFactory.build('ManualRef', HEAT_2D_WGSL, { params: { alpha: 0.20 } }, false, c);
            try {
                await manual.initialize('init');
                await manual.step(31);
                const manualSum = await manual.sumField('u');
                const manualSamples = Array.from(await manual.samplePoints('u', [{ x: 16, y: 16 }, { x: 0, y: 0 }]));
                const sweptRun = s1.results[1];
                expect(sweptRun.metrics.sums!.u).toBeCloseTo(manualSum, 4);
                expect(sweptRun.metrics.samples![0].values[0]).toBeCloseTo(manualSamples[0], 5);
                expect(sweptRun.metrics.samples![0].values[1]).toBeCloseTo(manualSamples[1], 5);
            } finally {
                manual.destroy();
            }
        } finally {
            sm.destroy(session.id);
        }
    });

    it('MCP bundle stdout stays 100% clean JSON-RPC even when Dawn emits native WGSL validation errors', () => {
        const bundlePath = resolve(__dirname, '../../dist/mcp_bundle.min.mjs');
        const badShader = '// @grid 8x8\n// @face u scalar\n// @rule step fn main\n@compute @workgroup_size(8,8,1) fn main() { let x: u32 = broken_symbol; }';
        const input = [
            JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'initialize', params: { protocolVersion: '2024-11-05', capabilities: {}, clientInfo: { name: 'audit', version: '1.0' } } }),
            JSON.stringify({ jsonrpc: '2.0', id: 2, method: 'tools/list', params: {} }),
            JSON.stringify({ jsonrpc: '2.0', id: 3, method: 'tools/call', params: { name: 'hypercube_help', arguments: { topic: 'wgsl' } } }),
            JSON.stringify({ jsonrpc: '2.0', id: 4, method: 'tools/call', params: { name: 'hypercube_spawn', arguments: { shader: badShader } } }),
            JSON.stringify({ jsonrpc: '2.0', id: 5, method: 'tools/call', params: { name: 'hypercube_help', arguments: { topic: 'sweep' } } }),
            JSON.stringify({ jsonrpc: '2.0', id: 6, method: 'resources/list', params: {} }),
            JSON.stringify({ jsonrpc: '2.0', id: 7, method: 'resources/read', params: { uri: 'ui://hypercube/viewer.html' } }),
            JSON.stringify({ jsonrpc: '2.0', id: 8, method: 'tools/call', params: { name: 'hypercube_spawn', arguments: { shader: HEAT_2D_WGSL } } }),
            JSON.stringify({ jsonrpc: '2.0', id: 9, method: 'tools/call', params: { name: 'hypercube_render', arguments: {} } }),
            JSON.stringify({ jsonrpc: '2.0', id: 10, method: 'tools/call', params: { name: 'hypercube_help', arguments: { topic: 'protocol' } } })
        ].join('\n') + '\n';

        const res = spawnSync(process.execPath, [bundlePath], {
            input,
            encoding: 'utf8',
            timeout: 15000
        });

        expect(res.error).toBeUndefined();
        expect(res.status).toBe(0);

        const lines = (res.stdout || '').split(/\r?\n/).map(l => l.trim()).filter(Boolean);
        expect(lines.length).toBeGreaterThanOrEqual(9);
        const parsed = lines.map(l => JSON.parse(l)); // Throws if ANY non-JSON Dawn log leaked to stdout!

        // tools/list should stay compact and expose hypercube_help + MCP App viewer metadata
        const listRes = parsed.find(m => m.id === 2);
        const listJson = JSON.stringify(listRes.result.tools);
        expect(listJson.length).toBeLessThan(8000);
        expect(listRes.result.tools.some((t: any) => t.name === 'hypercube_help')).toBe(true);
        expect(listRes.result.tools.some((t: any) => t.name === 'hypercube_record')).toBe(true);
        const renderTool = listRes.result.tools.find((t: any) => t.name === 'hypercube_render');
        expect(renderTool?._meta?.ui?.resourceUri).toBe('ui://hypercube/viewer.html');
        const frameTool = listRes.result.tools.find((t: any) => t.name === 'hypercube_render_frame');
        expect(frameTool?._meta?.ui?.visibility).toEqual(['app']);

        // hypercube_help returns WGSL directive & accessor reference
        const helpRes = parsed.find(m => m.id === 3);
        expect(helpRes.result.content[0].text).toContain('// @grid');
        expect(helpRes.result.content[0].text).toContain('get_params()');

        // Bad WGSL returns structured MCP error (not crashing stdout)
        const errRes = parsed.find(m => m.id === 4);
        expect(errRes.result.isError).toBe(true);

        // hypercube_help('sweep') instructs reporting a range and ranking hypotheses by impact
        const sweepHelpRes = parsed.find(m => m.id === 5);
        const sweepHelpText = sweepHelpRes.result.content[0].text;
        expect(sweepHelpText).toMatch(/fourchette/i);
        expect(sweepHelpText).toMatch(/classe les hypothèses/i);

        // MCP App UI resource serves self-contained HTML with profile=mcp-app
        const resList = parsed.find(m => m.id === 6);
        expect(resList.result.resources[0].uri).toBe('ui://hypercube/viewer.html');
        expect(resList.result.resources[0].mimeType).toBe('text/html;profile=mcp-app');

        const resRead = parsed.find(m => m.id === 7);
        const viewerHtml: string = resRead.result.contents[0].text;
        expect(viewerHtml).toContain('<!DOCTYPE html>');
        expect(viewerHtml).toContain('<canvas');

        // hypercube_render returns compact text summary for LLM + structuredContent with base64 field for viewer UI
        const renderRes = parsed.find(m => m.id === 9);
        expect(renderRes.result.isError).toBeFalsy();
        const textSummary = JSON.parse(renderRes.result.content[0].text);
        expect(textSummary.data).toBeUndefined();
        expect(textSummary.viewSize).toBe('32x32');
        expect(renderRes.result.structuredContent.empty).toBe(false);
        expect(renderRes.result.structuredContent.data).toBeTypeOf('string');
        expect(renderRes.result.structuredContent.width).toBe(32);
        expect(renderRes.result.structuredContent.height).toBe(32);

        // hypercube_help('protocol') returns validation protocol (verify before regime, cite or 'non sourcé', stability vs precision, sampling frequency/window)
        const protoRes = parsed.find(m => m.id === 10);
        const protoText: string = protoRes.result.content[0].text;
        expect(protoText).toMatch(/verify/i);
        expect(protoText).toMatch(/non sourcé/i);
        expect(protoText).toMatch(/stabilité.*précision/i);
        expect(protoText).toMatch(/every/i);
    });

    it('mixed f32 and atomic_f32 globals compile and execute write/read/atomicAdd accurately on GPU', async () => {
        const c = await getCtx();
        const wgsl = `
// @grid 8x8
// @ghosts 0
// @face u scalar
// @global meta f32 1
// @global acc atomic_f32 1
// @rule init fn init_fn
// @rule step fn step_fn

@compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
fn init_fn(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
    write_u(id.x, id.y, 1.5);
    if (id.x == 0u && id.y == 0u) {
        write_global_meta(0u, 42.0);
        write_global_acc(0u, 0.0);
    }
}

@compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
fn step_fn(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
    let v = read_u(id.x, id.y);
    atomicAdd_global_acc(0u, v);
    if (id.x == 0u && id.y == 0u) {
        write_global_meta(0u, read_global_meta(0u) + 1.0);
    }
}
`;
        const engine = await GpuCoreFactory.build('MixedAtomicGlobals', wgsl, {}, false, c);
        try {
            await engine.initialize('init');
            await engine.step(2);
            const meta = await engine.readGlobal('meta');
            const acc = await engine.readGlobal('acc');
            expect(meta[0]).toBeCloseTo(44.0, 4);
            // atomic_f32 globals auto-clear at the start of each step: 8*8 = 64 cells * 1.5 = 96.0
            expect(acc[0]).toBeCloseTo(96.0, 2);
        } finally {
            engine.destroy();
        }
    });
});
