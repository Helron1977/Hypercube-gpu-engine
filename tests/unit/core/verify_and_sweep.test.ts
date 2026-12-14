import { describe, it, expect, afterEach } from 'vitest';
import { GpuCoreFactory } from '../../../src/index';
import { SessionManager, MAX_MCP_SWEEP_RUNS } from '../../../mcp/SessionManager';

describe('Core & MCP: Simulation Verification (verify) & Parameter Sweep (sweep)', () => {
    const sessions = new SessionManager();

    afterEach(() => {
        sessions.destroyAll();
    });

    it('verify: reports stable=true and conservation drift on healthy simulation', async () => {
        const shader = `
            // @grid 8x8
            // @face u scalar pingpong sync
            // @rule step fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
                write_u(id.x, id.y, read_u(id.x, id.y));
            }
        `;
        const eng = await GpuCoreFactory.build('VerifyHealthy', shader);
        await eng.writeFace('u', new Float32Array(64).fill(2.0));

        const res = await eng.verify({ face: 'u', steps: 10, checkEvery: 5, conservationTol: 1e-4 });
        expect(res.stable).toBe(true);
        expect(res.reason).toBe('ok');
        expect(res.stepsExecuted).toBe(10);
        expect(res.explodedAtTick).toBeUndefined();
        expect(res.stats.min).toBe(2);
        expect(res.stats.max).toBe(2);
        expect(res.stats.hasNaN).toBe(false);
        expect(res.conservation).toBeDefined();
        expect(res.conservation!.conserved).toBe(true);

        eng.destroy();
    });

    it('verify: detects NaN and divergence thresholds with explodedAtTick', async () => {
        const shader = `
            // @grid 4x4
            // @face u scalar pingpong sync
            // @rule step fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
                write_u(id.x, id.y, read_u(id.x, id.y));
            }
        `;
        const eng = await GpuCoreFactory.build('VerifyNaN', shader);
        const bad = new Float32Array(16).fill(1.0);
        bad[5] = Number.NaN;
        await eng.writeFace('u', bad);

        const resNaN = await eng.verify({ face: 'u', steps: 10, checkEvery: 1 });
        expect(resNaN.stable).toBe(false);
        expect(resNaN.reason).toBe('nan');
        expect(resNaN.stats.hasNaN).toBe(true);
        expect(resNaN.explodedAtTick).toBe(1);
        expect(resNaN.stepsExecuted).toBe(1);

        // Divergence threshold
        const big = new Float32Array(16).fill(500.0);
        await eng.writeFace('u', big);
        const resDiv = await eng.verify({ face: 'u', steps: 10, checkEvery: 2, maxAbs: 100 });
        expect(resDiv.stable).toBe(false);
        expect(resDiv.reason).toBe('divergence');
        expect(resDiv.stats.maxAbs).toBe(500);
        expect(resDiv.stepsExecuted).toBe(2);

        eng.destroy();
    });

    it('MCP verify: supports compareResolution 2-resolution convergence check using session source', async () => {
        const shader = `
            // @grid 8x8
            // @face u scalar pingpong sync
            // @param alpha 0.1
            // @rule init fn init_fn
            // @rule step fn step_fn
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn init_fn(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
                write_u(id.x, id.y, 1.0);
            }
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn step_fn(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
                write_u(id.x, id.y, read_u(id.x, id.y));
            }
        `;
        const session = await sessions.spawn(shader);
        const res = await sessions.verify(session.id, {
            face: 'u',
            steps: 4,
            compareResolution: { factor: 2, stepsMultiplier: 4, sampleGrid: 4 }
        });

        expect(res.stable).toBe(true);
        expect(res.convergence).toBeDefined();
        expect(res.convergence!.baseDims).toEqual({ nx: 8, ny: 8, nz: 1 });
        expect(res.convergence!.fineDims).toEqual({ nx: 16, ny: 16, nz: 1 });
        expect(res.convergence!.fineSteps).toBe(16);
        expect(res.convergence!.sampleCount).toBe(16);
        expect(res.convergence!.fineStable).toBe(true);
    });

    it('MCP sweep: expands Cartesian grid, returns compact scalars only, and enforces MAX_MCP_SWEEP_RUNS', async () => {
        const shader = `
            // @grid 8x8
            // @face u scalar pingpong sync
            // @param a 0.1
            // @param b 1.0
            // @global g f32 1
            // @rule init fn init_fn
            // @rule step fn step_fn
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn init_fn(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
                write_u(id.x, id.y, get_params().b);
            }
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn step_fn(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
                write_u(id.x, id.y, read_u(id.x, id.y));
            }
        `;
        const session = await sessions.spawn(shader);
        const out = await sessions.sweep(session.id, {
            grid: { a: [0.1, 0.2], b: [1.0, 2.0, 3.0] },
            steps: 5,
            metrics: {
                faces: ['u'],
                sums: ['u'],
                globals: ['g'],
                samples: [{ face: 'u', points: [{ x: 0, y: 0 }, { x: 4, y: 4 }] }]
            }
        });

        expect(out.runsCount).toBe(6);
        expect(out.stepsPerRun).toBe(5);
        expect(out.results.length).toBe(6);
        expect(out.results[0].params).toEqual({ a: 0.1, b: 1.0 });
        expect(out.results[0].stable).toBe(true);
        expect(out.results[0].metrics.faces?.u).toBeDefined();
        expect(out.results[0].metrics.sums?.u).toBeTypeOf('number');
        expect(out.results[0].metrics.globals?.g).toEqual([0]);
        expect(out.results[0].metrics.samples?.[0].values.length).toBe(2);
        // Never returns raw field buffers
        expect((out.results[0] as any).data).toBeUndefined();

        // Cap enforcement
        const huge = Array.from({ length: MAX_MCP_SWEEP_RUNS + 1 }, (_, i) => ({ a: i * 0.001 }));
        await expect(sessions.sweep(session.id, { runs: huge, steps: 1, metrics: { faces: ['u'] } }))
            .rejects.toThrow(/exceeds maximum/i);
    });

    it('MCP sweep: restores initial face snapshot automatically when no @rule init is present', async () => {
        const shader = `
            // @grid 4x4
            // @face u scalar pingpong sync
            // @param k 1.0
            // @rule step fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
                write_u(id.x, id.y, read_u(id.x, id.y));
            }
        `;
        const session = await sessions.spawn(shader);
        await sessions.writeFace(session.id, 'u', { values: Array.from({ length: 16 }, () => 7.0) });

        const out = await sessions.sweep(session.id, {
            runs: [{ k: 1.0 }, { k: 2.0 }],
            steps: 2,
            metrics: { faces: ['u'] }
        });
        expect(out.runsCount).toBe(2);
        expect(out.results[0].metrics.faces?.u.avg).toBe(7);
        expect(out.results[1].metrics.faces?.u.avg).toBe(7);
    });
});
