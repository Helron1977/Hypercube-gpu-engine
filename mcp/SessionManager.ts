import { GpuEngine } from '../src/core/GpuEngine.js';
import { GpuCoreFactory } from '../src/core/GpuCoreFactory.js';
import { HypercubeGPUContext } from '../src/gpu/HypercubeGPUContext.js';
import { IGpuContext } from '../src/infrastructure/types.js';
import { VerifyOptions, VerifyResult, FieldNumericStats, computeFieldNumericStats, classifyStability } from '../src/core/SimulationVerifier.js';
import * as crypto from 'node:crypto';

export const MAX_MCP_WRITE_BYTES = 16 * 1024 * 1024; // 16 MiB (4M float32)
export const DEFAULT_MCP_READ_MAX_BYTES = 65_536;    // 64 KiB (16,384 float32)
export const HARD_MCP_READ_MAX_BYTES = 262_144;      // 256 KiB hard ceiling
export const MAX_MCP_SAMPLE_POINTS = 256;
export const MAX_MCP_SWEEP_RUNS = 128;

export interface McpVerifyOptions extends Omit<VerifyOptions, 'compareResolution'> {
    compareResolution?: {
        factor?: number;
        stepsMultiplier?: number;
        sampleGrid?: number;
        initRule?: string;
        params?: Record<string, number>;
    };
}

export interface McpSweepSampleSpec {
    face: string;
    points: Array<{ x: number; y: number; z?: number }>;
    component?: number;
}

export interface McpSweepOptions {
    runs?: Array<Record<string, number>>;
    grid?: Record<string, number[]>;
    steps: number;
    initRule?: string;
    metrics: {
        faces?: string[];
        sums?: string[];
        globals?: string[];
        samples?: McpSweepSampleSpec[];
        maxAbs?: number;
    };
}

export interface McpSweepRunResult {
    params: Record<string, number>;
    stable: boolean;
    metrics: {
        faces?: Record<string, FieldNumericStats>;
        sums?: Record<string, number>;
        globals?: Record<string, number[]>;
        samples?: Array<{ face: string; component: number; values: number[] }>;
    };
}

export interface McpSweepResult {
    runsCount: number;
    stepsPerRun: number;
    results: McpSweepRunResult[];
}

export interface EngineSession {
    id: string;
    engine: GpuEngine;
    createdAt: number;
    source: string;
}

export interface McpRegionSpec {
    x?: number;
    y?: number;
    z?: number;
    nx?: number;
    ny?: number;
    nz?: number;
}

export type McpStrideSpec = number | { x?: number; y?: number; z?: number };

export interface McpWriteFacePayload {
    data?: string;
    values?: number[];
    component?: number;
    fillAllSlots?: boolean;
}

export interface McpReadFaceOptions {
    includeData?: boolean;
    component?: number;
    region?: McpRegionSpec;
    stride?: McpStrideSpec;
    maxBytes?: number;
}

export interface McpReadFaceResult {
    face: string;
    component: number;
    dimensions: { nx: number; ny: number; nz: number };
    origin: { x: number; y: number; z: number };
    shape: { nx: number; ny: number; nz: number };
    stride: { x: number; y: number; z: number };
    stats: { min: number; max: number; avg: number; hasNaN: boolean; count: number };
    data?: string;
    dataEncoding?: 'base64-f32';
    byteLength?: number;
}

export class SessionManager {
    private sessions = new Map<string, EngineSession>();
    private sharedContext?: IGpuContext;

    constructor(context?: IGpuContext) {
        this.sharedContext = context;
    }

    private async ensureContext(): Promise<IGpuContext> {
        if (!this.sharedContext) {
            const ctx = new HypercubeGPUContext();
            await ctx.initialize();
            this.sharedContext = ctx;
        } else if (!this.sharedContext.isInitialized) {
            await this.sharedContext.initialize();
        }
        return this.sharedContext;
    }

    async spawn(source: string, configOverrides: any = {}, options: { autoInit?: boolean } = {}): Promise<EngineSession> {
        const id = crypto.randomUUID();
        const normalizedOverrides = this.normalizeOverrides(configOverrides);
        const context = await this.ensureContext();
        const engine = await GpuCoreFactory.build(`session-${id.substring(0, 8)}`, source, normalizedOverrides, false, context);

        if (options.autoInit !== false) {
            const initRule = engine.vGrid.dataContract.rules.find(r => r.type.toLowerCase() === 'init');
            if (initRule) {
                await engine.initialize(initRule.type, undefined, true);
            }
        }

        const session: EngineSession = { id, engine, source, createdAt: Date.now() };
        this.sessions.set(id, session);
        return session;
    }

    private requireSession(id: string): EngineSession {
        const session = this.sessions.get(id);
        if (!session) throw new Error(`Engine not found: ${id}`);
        return session;
    }

    async init(id: string, ruleName: string = 'init', params?: Record<string, any>): Promise<void> {
        const session = this.requireSession(id);
        if (params && Object.keys(params).length > 0) {
            Object.assign(session.engine.params, params);
        }
        await session.engine.initialize(ruleName, params, true);
    }

    async step(id: string, steps: number = 1, params?: Record<string, any>): Promise<void> {
        const session = this.requireSession(id);
        const count = Math.max(1, Math.floor(steps));
        if (params && Object.keys(params).length > 0) {
            Object.assign(session.engine.params, params);
        }
        await session.engine.step(count);
    }

    async writeFace(id: string, faceName: string, payload: McpWriteFacePayload): Promise<{ face: string; component: number; count: number; fillAllSlots: boolean }> {
        const session = this.requireSession(id);
        const face = session.engine.vGrid.dataContract.getFace(faceName);
        if (!face) throw new Error(`Unknown face '${faceName}'.`);

        const component = payload.component ?? 0;
        if (!Number.isInteger(component) || component < 0 || component >= face.numComponents) {
            throw new Error(`Component ${component} out of bounds for face '${faceName}' (numComponents=${face.numComponents}).`);
        }

        const hasData = payload.data !== undefined;
        const hasValues = payload.values !== undefined;
        if (hasData === hasValues) {
            throw new Error(`write_face requires exactly one of 'data' (base64 f32) or 'values' (number[]).`);
        }

        const { nx, ny, nz } = session.engine.vGrid.dimensions;
        const realNz = nz || 1;
        const expected = nx * ny * realNz;
        const expectedBytes = expected * 4;
        if (expectedBytes > MAX_MCP_WRITE_BYTES) {
            throw new Error(`Face '${faceName}' (${expectedBytes} bytes) exceeds maximum MCP write payload (${MAX_MCP_WRITE_BYTES} bytes). Initialize via @rule init on GPU instead.`);
        }

        let arr: Float32Array;
        if (hasData) {
            const b64 = payload.data!;
            if (typeof b64 !== 'string') throw new Error(`'data' must be a Base64 string.`);
            const maxB64Len = Math.ceil(MAX_MCP_WRITE_BYTES * 4 / 3) + 4;
            if (b64.length > maxB64Len) {
                throw new Error(`Base64 payload exceeds maximum allowed size (${MAX_MCP_WRITE_BYTES} bytes).`);
            }
            const buf = Buffer.from(b64, 'base64');
            if (buf.byteLength > MAX_MCP_WRITE_BYTES) {
                throw new Error(`Decoded payload (${buf.byteLength} bytes) exceeds maximum allowed size (${MAX_MCP_WRITE_BYTES} bytes).`);
            }
            if (buf.byteLength % 4 !== 0) {
                throw new Error(`Decoded Base64 byte length (${buf.byteLength}) must be a multiple of 4 (Float32Array).`);
            }
            const aligned = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
            arr = new Float32Array(aligned);
        } else {
            const vals = payload.values!;
            if (!Array.isArray(vals)) throw new Error(`'values' must be an array of numbers.`);
            if (vals.length * 4 > MAX_MCP_WRITE_BYTES) {
                throw new Error(`values length (${vals.length}) exceeds maximum allowed size (${MAX_MCP_WRITE_BYTES / 4} floats).`);
            }
            arr = Float32Array.from(vals);
        }

        if (arr.length !== expected) {
            throw new Error(`Length mismatch for face '${faceName}' (${nx}x${ny}x${realNz}): Expected ${expected} floats (${expectedBytes} bytes), got ${arr.length}.`);
        }

        const fillAllSlots = payload.fillAllSlots !== false;
        await session.engine.writeFace(faceName, arr, undefined, fillAllSlots, component);
        return { face: faceName, component, count: arr.length, fillAllSlots };
    }

    async readFace(id: string, faceName: string, options: McpReadFaceOptions = {}): Promise<McpReadFaceResult> {
        const session = this.requireSession(id);
        const component = options.component ?? 0;
        const includeData = options.includeData === true;
        const raw = await session.engine.readFace(faceName, undefined, component);

        const dims = session.engine.vGrid.dimensions;
        const gNx = dims.nx, gNy = dims.ny, gNz = dims.nz || 1;

        const r = options.region || {};
        const ox = Math.max(0, Math.min(gNx - 1, Math.trunc(r.x ?? 0)));
        const oy = Math.max(0, Math.min(gNy - 1, Math.trunc(r.y ?? 0)));
        const oz = Math.max(0, Math.min(gNz - 1, Math.trunc(r.z ?? 0)));
        const rNx = Math.max(1, Math.min(gNx - ox, Math.trunc(r.nx ?? (gNx - ox))));
        const rNy = Math.max(1, Math.min(gNy - oy, Math.trunc(r.ny ?? (gNy - oy))));
        const rNz = Math.max(1, Math.min(gNz - oz, Math.trunc(r.nz ?? (gNz - oz))));

        const sSpec = options.stride;
        const sx = Math.max(1, Math.trunc(typeof sSpec === 'number' ? sSpec : (sSpec?.x ?? 1)));
        const sy = Math.max(1, Math.trunc(typeof sSpec === 'number' ? sSpec : (sSpec?.y ?? 1)));
        const sz = Math.max(1, Math.trunc(typeof sSpec === 'number' ? sSpec : (sSpec?.z ?? 1)));

        const outNx = Math.ceil(rNx / sx);
        const outNy = Math.ceil(rNy / sy);
        const outNz = Math.ceil(rNz / sz);
        const count = outNx * outNy * outNz;

        const requestedCap = options.maxBytes !== undefined ? Math.max(4, Math.trunc(options.maxBytes)) : DEFAULT_MCP_READ_MAX_BYTES;
        const effectiveCap = Math.min(requestedCap, HARD_MCP_READ_MAX_BYTES);
        const byteLength = count * 4;
        if (includeData && byteLength > effectiveCap) {
            throw new Error(
                `Requested data size (${byteLength} bytes, ${count} floats) exceeds maxBytes cap (${effectiveCap} bytes). Use 'region', 'stride', or 'hypercube_sample' to read selectively.`
            );
        }

        const out = includeData ? new Float32Array(count) : null;
        let min = Infinity, max = -Infinity, sum = 0, hasNaN = false, cursor = 0;

        if (ox === 0 && oy === 0 && oz === 0 && rNx === gNx && rNy === gNy && rNz === gNz && sx === 1 && sy === 1 && sz === 1) {
            for (let i = 0; i < raw.length; i++) {
                const v = raw[i];
                if (Number.isNaN(v)) { hasNaN = true; }
                else { if (v < min) min = v; if (v > max) max = v; sum += v; }
            }
            if (out) out.set(raw);
        } else {
            const sliceSize = gNx * gNy;
            for (let dz = 0; dz < rNz; dz += sz) {
                const zOff = (oz + dz) * sliceSize;
                for (let dy = 0; dy < rNy; dy += sy) {
                    const rowOff = zOff + (oy + dy) * gNx;
                    for (let dx = 0; dx < rNx; dx += sx) {
                        const v = raw[rowOff + ox + dx];
                        if (Number.isNaN(v)) { hasNaN = true; }
                        else { if (v < min) min = v; if (v > max) max = v; sum += v; }
                        if (out) out[cursor] = v;
                        cursor++;
                    }
                }
            }
        }

        const res: McpReadFaceResult = {
            face: faceName,
            component,
            dimensions: { nx: gNx, ny: gNy, nz: gNz },
            origin: { x: ox, y: oy, z: oz },
            shape: { nx: outNx, ny: outNy, nz: outNz },
            stride: { x: sx, y: sy, z: sz },
            stats: {
                min: min === Infinity ? 0 : min,
                max: max === -Infinity ? 0 : max,
                avg: count > 0 ? sum / count : 0,
                hasNaN,
                count
            }
        };

        if (out) {
            res.data = Buffer.from(out.buffer, out.byteOffset, out.byteLength).toString('base64');
            res.dataEncoding = 'base64-f32';
            res.byteLength = byteLength;
        }
        return res;
    }

    async readGlobal(id: string, globalName: string): Promise<{ global: string; type: string; count: number; values: number[] }> {
        const session = this.requireSession(id);
        const mapping = session.engine.vGrid.dataContract.getGlobal(globalName);
        if (!mapping) throw new Error(`Unknown global '${globalName}'.`);
        const data = await session.engine.readGlobal(globalName);
        return {
            global: globalName,
            type: mapping.type,
            count: mapping.count,
            values: Array.from(data)
        };
    }

    async sample(
        id: string,
        faceName: string,
        points: Array<{ x: number; y: number; z?: number }>,
        component: number = 0
    ): Promise<{ face: string; component: number; points: Array<{ x: number; y: number; z: number }>; values: number[] }> {
        const session = this.requireSession(id);
        if (!Array.isArray(points) || points.length === 0) {
            throw new Error(`sample requires a non-empty 'points' array.`);
        }
        if (points.length > MAX_MCP_SAMPLE_POINTS) {
            throw new Error(`sample supports at most ${MAX_MCP_SAMPLE_POINTS} points per call (got ${points.length}).`);
        }
        const normalized = points.map(p => ({ x: p.x, y: p.y, z: p.z ?? 0 }));
        const values = await session.engine.samplePoints(faceName, normalized, component);
        return {
            face: faceName,
            component,
            points: normalized,
            values: Array.from(values)
        };
    }

    async verify(id: string, options: McpVerifyOptions): Promise<VerifyResult> {
        const session = this.requireSession(id);
        const { compareResolution, ...rest } = options;
        const fullOpts: VerifyOptions = {
            ...rest,
            ...(compareResolution ? { compareResolution: { ...compareResolution, source: session.source } } : {})
        };
        return session.engine.verify(fullOpts);
    }

    async sweep(id: string, options: McpSweepOptions): Promise<McpSweepResult> {
        const session = this.requireSession(id);
        const eng = session.engine;

        const configs = this.expandSweepConfigs(options.runs, options.grid);
        if (configs.length === 0) throw new Error(`sweep requires non-empty 'runs' or 'grid'.`);
        if (configs.length > MAX_MCP_SWEEP_RUNS) {
            throw new Error(`sweep configuration count (${configs.length}) exceeds maximum (${MAX_MCP_SWEEP_RUNS}).`);
        }

        const steps = Math.max(1, Math.trunc(options.steps));
        const maxAbsLimit = options.metrics?.maxAbs ?? 1e6;
        const mFaces = options.metrics?.faces || [];
        const mSums = options.metrics?.sums || [];
        const mGlobals = options.metrics?.globals || [];
        const mSamples = options.metrics?.samples || [];

        const registeredRules = eng.getRegisteredRuleNames();
        const reqInit = options.initRule || 'init';
        const useInitRule = registeredRules.includes(reqInit);
        if (options.initRule && !useInitRule) {
            throw new Error(`sweep initRule '${options.initRule}' not found. Available rules: ${registeredRules.join(', ')}.`);
        }

        // Snapshot all faces if no init rule exists so every run starts from identical initial state
        const initialSnapshots: Array<{ face: string; component: number; data: Float32Array }> = [];
        if (!useInitRule) {
            for (const f of eng.vGrid.dataContract.getFaceMappings()) {
                for (let c = 0; c < f.numComponents; c++) {
                    initialSnapshots.push({ face: f.name, component: c, data: await eng.readFace(f.name, undefined, c) });
                }
            }
        }

        const savedParams = { ...eng.params };
        const results: McpSweepRunResult[] = [];
        try {
            for (const cfg of configs) {
                Object.assign(eng.params, savedParams, cfg);
                if (useInitRule) {
                    await eng.initialize(reqInit, cfg, true);
                } else {
                    for (const snap of initialSnapshots) {
                        await eng.writeFace(snap.face, snap.data, undefined, true, snap.component);
                    }
                }

                await eng.step(steps);

                let stable = true;
                const metricsOut: McpSweepRunResult['metrics'] = {};

                if (mFaces.length > 0) {
                    metricsOut.faces = {};
                    for (const fName of mFaces) {
                        const st = computeFieldNumericStats(await eng.readFace(fName));
                        metricsOut.faces[fName] = st;
                        if (classifyStability(st, maxAbsLimit) !== 'ok') stable = false;
                    }
                }
                if (mSums.length > 0) {
                    metricsOut.sums = {};
                    for (const fName of mSums) {
                        const s = await eng.sumField(fName);
                        metricsOut.sums[fName] = s;
                        if (!Number.isFinite(s)) stable = false;
                    }
                }
                if (mGlobals.length > 0) {
                    metricsOut.globals = {};
                    for (const gName of mGlobals) {
                        const vals = Array.from(await eng.readGlobal(gName));
                        metricsOut.globals[gName] = vals;
                        if (vals.some(v => !Number.isFinite(v))) stable = false;
                    }
                }
                if (mSamples.length > 0) {
                    metricsOut.samples = [];
                    for (const spec of mSamples) {
                        const comp = spec.component ?? 0;
                        const vals = Array.from(await eng.samplePoints(spec.face, spec.points, comp));
                        metricsOut.samples.push({ face: spec.face, component: comp, values: vals });
                        if (vals.some(v => !Number.isFinite(v) || Math.abs(v) > maxAbsLimit)) stable = false;
                    }
                }

                results.push({ params: { ...cfg }, stable, metrics: metricsOut });
            }
        } finally {
            Object.assign(eng.params, savedParams);
        }

        return { runsCount: results.length, stepsPerRun: steps, results };
    }

    private expandSweepConfigs(runs?: Array<Record<string, number>>, grid?: Record<string, number[]>): Array<Record<string, number>> {
        if (runs && grid) throw new Error(`sweep accepts either 'runs' or 'grid', not both.`);
        if (runs) return runs;
        if (!grid) return [];
        const keys = Object.keys(grid);
        if (keys.length === 0) return [];
        let total = 1;
        for (const k of keys) {
            if (!Array.isArray(grid[k]) || grid[k].length === 0) {
                throw new Error(`sweep grid parameter '${k}' must be a non-empty array of numbers.`);
            }
            total *= grid[k].length;
            if (total > MAX_MCP_SWEEP_RUNS) {
                throw new Error(`sweep Cartesian grid size (${total}+) exceeds maximum (${MAX_MCP_SWEEP_RUNS}).`);
            }
        }
        let acc: Array<Record<string, number>> = [{}];
        for (const k of keys) {
            const next: Array<Record<string, number>> = [];
            for (const base of acc) {
                for (const val of grid[k]) next.push({ ...base, [k]: val });
            }
            acc = next;
        }
        return acc;
    }

    info(id: string) {
        const session = this.requireSession(id);
        const eng = session.engine;
        const dc = eng.vGrid.dataContract;
        return {
            id: session.id,
            tick: eng.parityManager.currentTick,
            batched: eng.canBatch,
            storageMode: eng.buffer.storageMode,
            topology: eng.vGrid.config.dimensions,
            chunks: eng.vGrid.config.chunks,
            ghosts: dc.ghostCells,
            faces: dc.getFaceMappings().map(f => ({
                name: f.name,
                type: f.type,
                numSlots: f.numSlots,
                numComponents: f.numComponents,
                isPingPong: f.isPingPong
            })),
            globals: dc.getGlobalMappings().map(g => ({ name: g.name, type: g.type, count: g.count })),
            rules: dc.rules.map(r => r.type),
            params: { ...eng.params },
            report: eng.sourceReport,
            createdAt: session.createdAt
        };
    }

    private normalizeOverrides(overrides: any): any {
        if (!overrides || typeof overrides !== 'object') return {};
        if (!overrides.dimensions && (overrides.nx !== undefined || overrides.ny !== undefined || overrides.nz !== undefined)) {
            return {
                ...overrides,
                dimensions: {
                    nx: overrides.nx,
                    ny: overrides.ny,
                    nz: overrides.nz ?? 1
                }
            };
        }
        return overrides;
    }

    get(id: string): EngineSession | undefined {
        return this.sessions.get(id);
    }

    list() {
        return Array.from(this.sessions.values()).map(s => {
            const report = s.engine.sourceReport;
            return {
                id: s.id,
                name: s.engine.vGrid.dataContract.name || 'Unnamed',
                dimensions: report?.directives?.grid || 'Dynamic',
                tick: s.engine.parityManager.currentTick,
                batched: s.engine.canBatch,
                createdAt: s.createdAt
            };
        });
    }

    destroy(id: string): boolean {
        const session = this.sessions.get(id);
        if (session) {
            session.engine.destroy();
            this.sessions.delete(id);
            return true;
        }
        return false;
    }

    destroyAll() {
        for (const id of this.sessions.keys()) {
            this.destroy(id);
        }
    }
}
