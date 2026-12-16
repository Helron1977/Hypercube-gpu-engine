import { describe, it, expect, afterEach } from 'vitest';
import { GpuCoreFactory, HypercubeGPUContext } from '../../../src/index';
import { SessionManager, MAX_MCP_WRITE_BYTES, DEFAULT_MCP_READ_MAX_BYTES, MAX_MCP_RECORD_SAMPLES } from '../../../mcp/SessionManager';

describe('P0-2, P1, P2: Engine Facade (readGlobal, samplePoints, canBatch) & MCP SessionManager', () => {
    const sessions = new SessionManager();

    afterEach(() => {
        sessions.destroyAll();
    });

    it('P1: GpuEngine exposes readGlobal, samplePoints (packed & sharded 3D, zero host mirror), and canBatch', async () => {
        const src = `
            // @grid 8x8x8
            // @chunks 2x2x2
            // @ghosts 1
            // @face u scalar pingpong sync
            // @global probe f32 2
            // @rule step fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, HYPERCUBE_WG_Z)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny || id.z >= uniforms.nz) { return; }
                write_u(id.x, id.y, id.z, read_u(id.x, id.y, id.z));
            }
        `;
        const engine = await GpuCoreFactory.build('FacadeTest3D', src, { storageMode: 'sharded' });
        expect(engine.canBatch).toBe(true);

        const data = new Float32Array(8 * 8 * 8);
        for (let z = 0; z < 8; z++) {
            for (let y = 0; y < 8; y++) {
                for (let x = 0; x < 8; x++) {
                    data[z * 64 + y * 8 + x] = z * 100 + y * 10 + x;
                }
            }
        }
        await engine.writeFace('u', data);
        expect(engine.buffer.hasHostMirror).toBe(false);

        const sampled = await engine.samplePoints('u', [
            { x: 0, y: 0, z: 0 },
            { x: 5, y: 3, z: 7 },
            { x: 7, y: 7, z: 7 }
        ]);
        expect(Array.from(sampled)).toEqual([0, 735, 777]);
        expect(engine.buffer.hasHostMirror).toBe(false);

        await expect(engine.samplePoints('u', [{ x: 8, y: 0, z: 0 }])).rejects.toThrow(/out of bounds/i);

        const g = await engine.readGlobal('probe');
        expect(g.length).toBe(2);

        engine.destroy();
    });

    it('P0-2: MCP spawn auto-runs @rule init (preserving batched=true) and supports explicit init', async () => {
        const shader = `
            // @grid 8x8
            // @face u scalar pingpong sync
            // @param amp 2.5
            // @rule init fn init_field
            // @rule step fn step_field
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn init_field(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
                write_u(id.x, id.y, get_params().amp);
            }
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn step_field(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
                write_u(id.x, id.y, read_u(id.x, id.y));
            }
        `;
        const session = await sessions.spawn(shader);
        const info = sessions.info(session.id);

        // Auto-init ran once at spawn (tick = 1) while keeping full batching enabled (no uniforms.tick)
        expect(info.tick).toBe(1);
        expect(info.batched).toBe(true);
        expect(info.rules).toEqual(['init', 'step']);

        // Explicit re-init advances tick
        await sessions.init(session.id, 'init', { amp: 5.0 });
        expect(sessions.info(session.id).tick).toBe(2);

        // Unknown init rule throws clear error
        await expect(sessions.init(session.id, 'nonexistent')).rejects.toThrow(/nonexistent/i);
    });

    it('P0-2: MCP writeFace validates length, bounds, and supports values[] and Base64', async () => {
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
        const session = await sessions.spawn(shader);
        const vals = Array.from({ length: 16 }, (_, i) => i + 1);

        // Write via values array
        await sessions.writeFace(session.id, 'u', { values: vals });
        const s1 = await sessions.sample(session.id, 'u', [{ x: 0, y: 0 }, { x: 3, y: 3 }]);
        expect(s1.values).toEqual([1, 16]);

        // Write via Base64
        const f32 = new Float32Array(vals.map(v => v * 10));
        const b64 = Buffer.from(f32.buffer).toString('base64');
        await sessions.writeFace(session.id, 'u', { data: b64 });
        const s2 = await sessions.sample(session.id, 'u', [{ x: 1, y: 0 }, { x: 3, y: 3 }]);
        expect(s2.values).toEqual([20, 160]);

        // Validation errors
        await expect(sessions.writeFace(session.id, 'u', {})).rejects.toThrow(/data.*values|values.*data/i);
        await expect(sessions.writeFace(session.id, 'u', { values: [1, 2, 3] })).rejects.toThrow(/Expected 16/i);
        await expect(sessions.writeFace(session.id, 'u', { data: 'A'.repeat(Math.ceil((MAX_MCP_WRITE_BYTES + 16) * 4 / 3)) })).rejects.toThrow(/exceeds maximum/i);
        await expect(sessions.writeFace(session.id, 'u', { data: Buffer.from(new Uint8Array(5)).toString('base64') })).rejects.toThrow(/multiple of 4/i);
    });

    it('P1: MCP readFace defaults to stats-only (includeData=false), supports region/stride, and enforces maxBytes cap', async () => {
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
        const session = await sessions.spawn(shader);
        const vals = Array.from({ length: 64 }, (_, i) => i);
        await sessions.writeFace(session.id, 'u', { values: vals });

        // Default: includeData is false -> NO base64 payload returned
        const statsOnly = await sessions.readFace(session.id, 'u');
        expect(statsOnly.data).toBeUndefined();
        expect(statsOnly.stats.min).toBe(0);
        expect(statsOnly.stats.max).toBe(63);
        expect(statsOnly.stats.count).toBe(64);

        // With region + stride + includeData: true
        const sub = await sessions.readFace(session.id, 'u', {
            includeData: true,
            region: { x: 2, y: 2, nx: 4, ny: 4 },
            stride: 2
        });
        expect(sub.data).toBeDefined();
        expect(sub.shape).toEqual({ nx: 2, ny: 2, nz: 1 });
        expect(sub.byteLength).toBe(16);
        const decoded = new Float32Array(Buffer.from(sub.data!, 'base64').buffer, Buffer.from(sub.data!, 'base64').byteOffset, 4);
        // (2,2)=18, (4,2)=20, (2,4)=34, (4,4)=36
        expect(Array.from(decoded)).toEqual([18, 20, 34, 36]);

        // Cap enforcement
        await expect(sessions.readFace(session.id, 'u', { includeData: true, maxBytes: 16 })).rejects.toThrow(/exceeds maxBytes/i);
        expect(DEFAULT_MCP_READ_MAX_BYTES).toBeGreaterThan(0);
    });

    it('P1 & P2: MCP readGlobal works and spawn error remaps WGSL line numbers into user source', async () => {
        const shader = `
            // @grid 4x4
            // @face u scalar pingpong sync
            // @global total f32 2
            // @rule step fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
                write_u(id.x, id.y, read_u(id.x, id.y));
            }
        `;
        const session = await sessions.spawn(shader);
        const gRes = await sessions.readGlobal(session.id, 'total');
        expect(gRes.global).toBe('total');
        expect(gRes.count).toBe(2);
        expect(gRes.values).toEqual([0, 0]);
        await expect(sessions.readGlobal(session.id, 'missing')).rejects.toThrow(/missing/i);

        // Verify WGSL compilation line remapping surfaces in spawn error
        const mockWithCompileErr = {
            ...(navigator.gpu as any),
            createShaderModule: (desc: any) => ({
                label: desc.label,
                getCompilationInfo: async () => {
                    const lines = (desc.code as string).split('\n');
                    const badIdx = lines.findIndex(l => l.includes('BROKEN_TOKEN'));
                    return {
                        messages: [{ type: 'error', lineNum: badIdx + 1, linePos: 5, message: "unresolved identifier 'BROKEN_TOKEN'" }]
                    };
                }
            }),
            createComputePipeline: () => ({ getBindGroupLayout: () => ({}) }),
            createBuffer: (d: any) => ({ size: d.size, destroy: () => {}, mapAsync: async () => {}, getMappedRange: () => new ArrayBuffer(d.size), unmap: () => {} }),
            createBindGroup: () => ({}),
            queue: { writeBuffer: () => {}, submit: () => {}, onSubmittedWorkDone: async () => {} },
            limits: { minUniformBufferOffsetAlignment: 256, maxBufferSize: 1e9, maxStorageBufferBindingSize: 1e9, maxComputeInvocationsPerWorkgroup: 256, maxComputeWorkgroupSizeX: 256, maxComputeWorkgroupSizeY: 256, maxComputeWorkgroupSizeZ: 64 },
            createCommandEncoder: () => ({ beginComputePass: () => ({ setPipeline: () => {}, setBindGroup: () => {}, dispatchWorkgroups: () => {}, end: () => {} }), finish: () => ({}) })
        };
        const ctx = new HypercubeGPUContext();
        await ctx.initialize(mockWithCompileErr);

        const brokenShader = [
            '// @grid 4x4',
            '// @face u scalar pingpong sync',
            '// @rule step fn main',
            '@compute @workgroup_size(4, 4, 1)',
            'fn main(@builtin(global_invocation_id) id: vec3<u32>) {',
            '    let x = BROKEN_TOKEN;',
            '}'
        ].join('\n');

        let caught: any;
        try {
            await GpuCoreFactory.build('BrokenLineTest', brokenShader, {}, false, ctx);
        } catch (e) {
            caught = e;
        }
        expect(caught).toBeDefined();
        expect(caught.message).toContain('line 6:5');
        expect(caught.message).toContain('BROKEN_TOKEN');
        expect(caught.wgslDiagnostics?.[0]).toMatchObject({ rule: 'step', line: 6, column: 5 });
    });

    it('MCP record: records time series, amplitude, period, and autocorrelation in one call (periodic signal vs white noise + validation)', async () => {
        const shader = `
            // @grid 4x4
            // @face u scalar pingpong sync
            // @global force f32 2
            // @rule step fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
                write_u(id.x, id.y, read_u(id.x, id.y));
            }
        `;
        const session = await sessions.spawn(shader);
        const eng = session.engine;

        // 1. Periodic global signal: period = 200 steps, amplitude = 0.02, offset = 0.05
        const origReadGlobal = eng.readGlobal.bind(eng);
        (eng as any).readGlobal = async () => {
            const t = eng.parityManager.currentTick;
            return new Float32Array([0.05, 0.05 + 0.02 * Math.sin((2 * Math.PI * t) / 200)]);
        };

        const rec = await sessions.record(session.id, {
            samples: 61,
            every: 10,
            global: { name: 'force', index: 1 }
        });
        expect(rec.target).toBe('global:force[1]');
        expect(rec.samplesCount).toBe(61);
        expect(rec.every).toBe(10);
        expect(rec.windowSteps).toBe(600);
        expect(rec.ticks.length).toBe(61);
        expect(rec.values.length).toBe(61);
        expect(rec.stats.mean).toBeCloseTo(0.05, 3);
        expect(rec.stats.amplitude).toBeCloseTo(0.02, 3);
        expect(rec.oscillation.periodic).toBe(true);
        expect(rec.oscillation.periodSteps!).toBeGreaterThan(195);
        expect(rec.oscillation.periodSteps!).toBeLessThan(205);
        expect(rec.oscillation.frequencyPerStep!).toBeCloseTo(0.005, 4);
        expect(rec.oscillation.cyclesObserved).toBeCloseTo(3.0, 1);
        expect(rec.oscillation.maxAutocorrPeak).toBeGreaterThanOrEqual(0.8);

        // 2. White noise signal MUST NOT be flagged periodic
        let seed = 0x12345678;
        const nextRand = () => {
            seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
            return (seed / 0xffffffff) * 2 - 1;
        };
        (eng as any).readGlobal = async () => new Float32Array([0, nextRand() * 0.01]);
        const noiseRec = await sessions.record(session.id, {
            samples: 40,
            every: 10,
            global: { name: 'force', index: 1 }
        });
        (eng as any).readGlobal = origReadGlobal;
        expect(noiseRec.oscillation.periodic).toBe(false);
        expect(noiseRec.oscillation.maxAutocorrPeak).toBeLessThan(0.5);

        // 3. Validation errors (zero/multiple targets & sample cap)
        await expect(sessions.record(session.id, { samples: 10, every: 1 })).rejects.toThrow(/exactly one/i);
        await expect(sessions.record(session.id, { samples: 10, every: 1, sum: 'u', faceAvg: 'u' })).rejects.toThrow(/exactly one/i);
        await expect(sessions.record(session.id, { samples: MAX_MCP_RECORD_SAMPLES + 1, every: 1, sum: 'u' })).rejects.toThrow(/exceeds maximum/i);
    });
});
