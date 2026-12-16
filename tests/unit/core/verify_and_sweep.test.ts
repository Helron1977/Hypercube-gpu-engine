import { describe, it, expect, afterEach } from 'vitest';
import { GpuCoreFactory, computeSweepSensitivity } from '../../../src/index';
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

    it('verify: reports steadyState.regime = steady on stationary field and transient on drifting field', async () => {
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
        const eng = await GpuCoreFactory.build('VerifySteady', shader);
        await eng.writeFace('u', new Float32Array(16).fill(3.0));

        const steadyRes = await eng.verify({ face: 'u', steps: 6, checkEvery: 2, steadyStateTol: 1e-4 });
        expect(steadyRes.steadyState).toBeDefined();
        expect(steadyRes.steadyState!.converged).toBe(true);
        expect(steadyRes.steadyState!.regime).toBe('steady');
        expect(steadyRes.steadyState!.windowRelL2Delta).toBe(0);
        expect(steadyRes.steadyState!.horizonRelL2Delta).toBe(0);
        expect(steadyRes.steadyState!.windowSteps).toBe(2);
        expect(steadyRes.steadyState!.horizonSteps).toBe(6);

        // Simulate a drifting field (transient) by injecting a growing value each readFace
        let callIdx = 0;
        const origRead = eng.readFace.bind(eng);
        (eng as any).readFace = async () => {
            callIdx++;
            return new Float32Array(16).fill(callIdx * 1.0);
        };
        const transRes = await eng.verify({ face: 'u', steps: 6, checkEvery: 2, checkConservation: false, steadyStateTol: 1e-3 });
        (eng as any).readFace = origRead;

        expect(transRes.steadyState).toBeDefined();
        expect(transRes.steadyState!.converged).toBe(false);
        expect(transRes.steadyState!.regime).toBe('transient');
        expect(transRes.steadyState!.windowRelL2Delta).toBeGreaterThan(0.1);
        expect(transRes.steadyState!.horizonRelL2Delta).toBeGreaterThan(0.5);
        expect(transRes.steadyState!.startAvg).toBe(1);
        expect(transRes.steadyState!.endAvg).toBe(4);
        expect(transRes.steadyState!.relAvgDelta).toBeGreaterThan(0.5);

        eng.destroy();
    });

    it('computeSweepSensitivity: ranks parameters by log-elasticity across ceteris-paribus slices despite unequal parameter spans', () => {
        // Reproduce Gray-Scott sweep where kill varies x1.13 (-81%) and feed varies x2.2 (+144%)
        // Elasticity: kill ~ -14.3, feed ~ +1.14 -> kill dominates by ~12.6x
        const mockResults = [
            { params: { feed: 0.025, kill: 0.055 }, stable: true, metrics: { sums: { v: 3357.15 } } },
            { params: { feed: 0.025, kill: 0.062 }, stable: true, metrics: { sums: { v: 620.62 } } },
            { params: { feed: 0.037, kill: 0.055 }, stable: true, metrics: { sums: { v: 7088.75 } } },
            { params: { feed: 0.037, kill: 0.062 }, stable: true, metrics: { sums: { v: 1200.58 } } },
            { params: { feed: 0.055, kill: 0.055 }, stable: true, metrics: { sums: { v: 8177.32 } } },
            { params: { feed: 0.055, kill: 0.062 }, stable: true, metrics: { sums: { v: 1526.91 } } }
        ];

        const sensitivity = computeSweepSensitivity(mockResults);
        expect(sensitivity.length).toBe(1);
        const s = sensitivity[0];
        expect(s.metric).toBe('sums.v');
        expect(s.range.min).toBeCloseTo(620.62, 2);
        expect(s.range.max).toBeCloseTo(8177.32, 2);
        expect(s.rankedParams.length).toBe(2);

        // kill must rank #1 with elasticity ~ -14.3
        expect(s.rankedParams[0].param).toBe('kill');
        expect(s.rankedParams[0].method).toBe('log');
        expect(s.rankedParams[0].slices).toBe(3);
        expect(s.rankedParams[0].elasticity!).toBeLessThan(-13.5);
        expect(s.rankedParams[0].elasticity!).toBeGreaterThan(-15.0);

        // feed must rank #2 with elasticity ~ +1.14
        expect(s.rankedParams[1].param).toBe('feed');
        expect(s.rankedParams[1].method).toBe('log');
        expect(s.rankedParams[1].slices).toBe(2);
        expect(s.rankedParams[1].elasticity!).toBeGreaterThan(1.0);
        expect(s.rankedParams[1].elasticity!).toBeLessThan(1.3);
        expect(s.rankedParams[0].absElasticity! / s.rankedParams[1].absElasticity!).toBeGreaterThan(10);
    });

    it('computeSweepSensitivity: returns undefined elasticity on symmetric zero-crossing or confounded multi-param runs', () => {
        const zeroCross = [
            { params: { a: -1.0 }, stable: true, metrics: { sums: { u: -5.0 } } },
            { params: { a: 1.0 }, stable: true, metrics: { sums: { u: 5.0 } } }
        ];
        const sZero = computeSweepSensitivity(zeroCross);
        expect(sZero[0].rankedParams[0].elasticity).toBeNull();
        expect(sZero[0].rankedParams[0].method).toBe('undefined');

        const confounded = [
            { params: { a: 1.0, b: 2.0 }, stable: true, metrics: { sums: { u: 10.0 } } },
            { params: { a: 2.0, b: 4.0 }, stable: true, metrics: { sums: { u: 20.0 } } }
        ];
        const sConf = computeSweepSensitivity(confounded);
        expect(sConf[0].rankedParams[0].slices).toBe(0);
        expect(sConf[0].rankedParams[0].elasticity).toBeNull();
    });

    it('MCP sweep: includes sensitivity summary with ranked elasticities in response', async () => {
        const shader = `
            // @grid 4x4
            // @face u scalar pingpong sync
            // @param a 1.0
            // @param b 2.0
            // @rule step fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
                write_u(id.x, id.y, read_u(id.x, id.y));
            }
        `;
        const session = await sessions.spawn(shader);
        const out = await sessions.sweep(session.id, {
            grid: { a: [1.0, 2.0], b: [2.0, 3.0] },
            steps: 1,
            metrics: { faces: ['u'], sums: ['u'] }
        });
        expect(out.sensitivity).toBeDefined();
        expect(Array.isArray(out.sensitivity)).toBe(true);
        expect(out.sensitivity.some(s => s.metric === 'sums.u')).toBe(true);
        expect(out.sensitivity.some(s => s.metric === 'faces.u.avg')).toBe(true);
    });

    it('verify: periodic vs transient across 4 mandatory cases (offset sinusoid, slow decay, incipient instability, traveling wave) + <2-period guard', async () => {
        const shader = `
            // @grid 16x1
            // @face u scalar pingpong sync
            // @rule step fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
                write_u(id.x, id.y, read_u(id.x, id.y));
            }
        `;
        const eng = await GpuCoreFactory.build('VerifyPeriodic4Cases', shader);
        const origRead = eng.readFace.bind(eng);

        // Case 1: Sustained sinusoid with large DC offset (u = 1.0 + 1e-3 * sin(w*t), >= 2 periods) -> periodic
        let t1 = 0;
        (eng as any).readFace = async () => {
            const val = 1.0 + 1e-3 * Math.sin(0.65 * t1);
            t1++;
            return new Float32Array(16).fill(val);
        };
        const resOffsetSin = await eng.verify({ face: 'u', steps: 24, checkEvery: 1, checkConservation: false, steadyStateTol: 1e-6, periodicTol: 0.1 });
        expect(resOffsetSin.steadyState!.regime).toBe('periodic');
        expect(resOffsetSin.steadyState!.converged).toBe(true);
        expect(resOffsetSin.steadyState!.meanCrossings!).toBeGreaterThanOrEqual(4);
        expect(resOffsetSin.steadyState!.maxAutocorrPeak!).toBeGreaterThanOrEqual(0.5);
        expect(resOffsetSin.steadyState!.growingFluctuations).toBe(false);

        // Case 2a: Slow exponential decay (<1% drop over window, spatially varying) -> MUST be transient
        let t2a = 0;
        (eng as any).readFace = async () => {
            const amp = 0.1 * Math.exp(-0.0004 * t2a);
            const arr = new Float32Array(16);
            for (let i = 0; i < 16; i++) arr[i] = 1.0 + amp * Math.cos((2 * Math.PI * i) / 16);
            t2a++;
            return arr;
        };
        const resSlowDecaySpatial = await eng.verify({ face: 'u', steps: 20, checkEvery: 1, checkConservation: false, steadyStateTol: 1e-6, periodicTol: 0.1 });
        expect(resSlowDecaySpatial.steadyState!.regime).toBe('transient');
        expect(resSlowDecaySpatial.steadyState!.converged).toBe(false);

        // Case 2b: Slow uniform exponential decay (<1% drop over window) -> MUST be transient
        let t2b = 0;
        (eng as any).readFace = async () => {
            const val = 1.0 + 0.1 * Math.exp(-0.0004 * t2b);
            t2b++;
            return new Float32Array(16).fill(val);
        };
        const resSlowDecayUniform = await eng.verify({ face: 'u', steps: 20, checkEvery: 1, checkConservation: false, steadyStateTol: 1e-6, periodicTol: 0.1 });
        expect(resSlowDecayUniform.steadyState!.regime).toBe('transient');
        expect(resSlowDecayUniform.steadyState!.converged).toBe(false);

        // Case 3: Incipient instability on offset field (fluctuations 1e-4 -> 1e-2 on mean=1; raw RMS stays ~1.0!) -> MUST be transient + growingFluctuations=true
        let t3 = 0;
        (eng as any).readFace = async () => {
            const amp = 1e-4 * Math.exp(0.2 * t3); // 1e-4 -> ~1.2e-2 over 24 steps
            const arr = new Float32Array(16);
            for (let i = 0; i < 16; i++) arr[i] = 1.0 + amp * Math.sin((2 * Math.PI * i) / 16 + 0.65 * t3);
            t3++;
            return arr;
        };
        const resInstab = await eng.verify({ face: 'u', steps: 24, checkEvery: 1, checkConservation: false, steadyStateTol: 1e-6, periodicTol: 0.1 });
        expect(resInstab.steadyState!.regime).toBe('transient');
        expect(resInstab.steadyState!.converged).toBe(false);
        expect(resInstab.steadyState!.growingFluctuations).toBe(true);

        // Case 4: Sustained traveling wave with offset (spatially changing field, >= 2 periods) -> periodic
        let t4 = 0;
        (eng as any).readFace = async () => {
            const arr = new Float32Array(16);
            for (let i = 0; i < 16; i++) arr[i] = 1.0 + 1e-3 * Math.sin((2 * Math.PI * i) / 16 - 0.65 * t4);
            t4++;
            return arr;
        };
        const resTravel = await eng.verify({ face: 'u', steps: 24, checkEvery: 1, checkConservation: false, steadyStateTol: 1e-6, periodicTol: 0.1 });
        expect(resTravel.steadyState!.regime).toBe('periodic');
        expect(resTravel.steadyState!.converged).toBe(true);
        expect(resTravel.steadyState!.meanCrossings!).toBeGreaterThanOrEqual(4);
        expect(resTravel.steadyState!.maxAutocorrPeak!).toBeGreaterThanOrEqual(0.5);

        // Case 5: Stationary white noise with offset (constant variance, many crossings, zero periodic coherence) -> MUST be 'stationary', NOT 'periodic'
        let seed = 0x12345678;
        const nextRand = () => {
            seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
            return (seed / 0xffffffff) * 2 - 1;
        };
        (eng as any).readFace = async () => {
            const arr = new Float32Array(16);
            for (let i = 0; i < 16; i++) arr[i] = 1.0 + 1e-3 * nextRand();
            return arr;
        };
        const resNoise = await eng.verify({ face: 'u', steps: 48, checkEvery: 1, checkConservation: false, steadyStateTol: 1e-6, periodicTol: 0.25 });
        expect(resNoise.steadyState!.regime).toBe('stationary');
        expect(resNoise.steadyState!.regime).not.toBe('periodic');
        expect(resNoise.steadyState!.converged).toBe(true);
        expect(resNoise.steadyState!.maxAutocorrPeak!).toBeLessThan(0.5);

        // Case 6: Sustained wave observed for < 2 periods -> MUST remain transient (phase-dependent window)
        let t5 = 0;
        (eng as any).readFace = async () => {
            const arr = new Float32Array(16);
            for (let i = 0; i < 16; i++) arr[i] = 1.0 + 1e-3 * Math.sin((2 * Math.PI * i) / 16 - 0.5 * t5);
            t5++;
            return arr;
        };
        const resShortWin = await eng.verify({ face: 'u', steps: 6, checkEvery: 1, checkConservation: false, steadyStateTol: 1e-6, periodicTol: 0.1 });
        (eng as any).readFace = origRead;
        expect(resShortWin.steadyState!.regime).toBe('transient');
        expect(resShortWin.steadyState!.converged).toBe(false);

        eng.destroy();
    });

    it('computeSweepSensitivity: ranks by uncertainty-weighted impact (|elasticity| * relUncertainty), marks user_assumption, and warns on extrapolation beyond tested span', () => {
        const mockResults = [
            { params: { feed: 0.025, kill: 0.055 }, stable: true, metrics: { sums: { v: 3357.15 } } },
            { params: { feed: 0.025, kill: 0.062 }, stable: true, metrics: { sums: { v: 620.62 } } },
            { params: { feed: 0.037, kill: 0.055 }, stable: true, metrics: { sums: { v: 7088.75 } } },
            { params: { feed: 0.037, kill: 0.062 }, stable: true, metrics: { sums: { v: 1200.58 } } },
            { params: { feed: 0.055, kill: 0.055 }, stable: true, metrics: { sums: { v: 8177.32 } } },
            { params: { feed: 0.055, kill: 0.062 }, stable: true, metrics: { sums: { v: 1526.91 } } }
        ];

        // feed in [0.025, 0.055] (half-span ~37.5%), relUncertainty=0.50 -> extrapolates beyond tested range!
        // kill in [0.055, 0.062] (half-span ~6.0%), relUncertainty=0.01 -> inside tested range.
        const sens = computeSweepSensitivity(mockResults, { feed: 0.50, kill: 0.01 });
        expect(sens[0].elasticityType).toBe('secant');
        expect(sens[0].rankingBasis).toBe('uncertainty_weighted');
        expect(sens[0].rankedParams[0].param).toBe('feed');
        expect(sens[0].rankedParams[0].relUncertainty).toBe(0.50);
        expect(sens[0].rankedParams[0].uncertaintySource).toBe('user_assumption');
        expect(sens[0].rankedParams[0].extrapolatesBeyondTestedRange).toBe(true);
        expect(sens[0].rankedParams[0].uncertaintyWarning).toMatch(/extrapolat/i);
        expect(sens[0].rankedParams[0].uncertaintyWeightedImpact!).toBeGreaterThan(0.5);
        expect(sens[0].rankedParams[1].param).toBe('kill');
        expect(sens[0].rankedParams[1].relUncertainty).toBe(0.01);
        expect(sens[0].rankedParams[1].uncertaintySource).toBe('user_assumption');
        expect(sens[0].rankedParams[1].extrapolatesBeyondTestedRange).toBe(false);
        expect(sens[0].rankedParams[1].uncertaintyWeightedImpact!).toBeLessThan(0.2);
    });

    it('MCP sweep: flags steady vs transient regime on runs and regimeSummary', async () => {
        const shader = `
            // @grid 4x4
            // @face u scalar pingpong sync
            // @param a 1.0
            // @rule step fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
                write_u(id.x, id.y, read_u(id.x, id.y));
            }
        `;
        const session = await sessions.spawn(shader);
        await sessions.writeFace(session.id, 'u', { values: Array.from({ length: 16 }, () => 5.0) });

        // 1. Stationary runs
        const steadyOut = await sessions.sweep(session.id, {
            runs: [{ a: 1.0 }, { a: 2.0 }],
            steps: 6,
            metrics: { faces: ['u'], sums: ['u'] }
        });
        expect(steadyOut.regimeSummary).toBeDefined();
        expect(steadyOut.regimeSummary!.allSteady).toBe(true);
        expect(steadyOut.regimeSummary!.steadyRuns).toBe(2);
        expect(steadyOut.regimeSummary!.transientRuns).toBe(0);
        expect(steadyOut.results[0].regime).toBe('steady');

        // 2. Transient runs (simulate drifting field between pre-tail and final read)
        const eng = session.engine;
        const origRead = eng.readFace.bind(eng);
        let readCount = 0;
        (eng as any).readFace = async () => {
            readCount++;
            return new Float32Array(16).fill(readCount * 2.0);
        };
        const transOut = await sessions.sweep(session.id, {
            runs: [{ a: 1.0 }, { a: 2.0 }],
            steps: 6,
            metrics: { faces: ['u'] }
        });
        (eng as any).readFace = origRead;

        expect(transOut.regimeSummary).toBeDefined();
        expect(transOut.regimeSummary!.allSteady).toBe(false);
        expect(transOut.regimeSummary!.transientRuns).toBe(2);
        expect(transOut.results[0].regime).toBe('transient');
        expect(transOut.regimeSummary!.note).toMatch(/transitoire|transient/i);
    });
});
