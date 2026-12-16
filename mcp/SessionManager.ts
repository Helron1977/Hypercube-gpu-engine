import { GpuEngine } from '../src/core/GpuEngine.js';
import { GpuCoreFactory } from '../src/core/GpuCoreFactory.js';
import { HypercubeGPUContext } from '../src/gpu/HypercubeGPUContext.js';
import { MAX_SAMPLE_POINTS } from '../src/memory/MasterBuffer.js';
import { IGpuContext } from '../src/infrastructure/types.js';
import { VerifyOptions, VerifyResult, FieldNumericStats, MetricSensitivitySummary, computeFieldNumericStats, computeFieldDiffMetrics, classifyStability, computeSweepSensitivity } from '../src/core/SimulationVerifier.js';
import { extractParamsMeta, generateStandaloneHtml, ParamSliderMeta } from './render_html.js';
import * as crypto from 'node:crypto';
import * as fs from 'node:fs';
import * as path from 'node:path';
import { fileURLToPath } from 'node:url';

export const MAX_MCP_WRITE_BYTES = 16 * 1024 * 1024; // 16 MiB (4M float32)
export const DEFAULT_MCP_READ_MAX_BYTES = 65_536;    // 64 KiB (16,384 float32)
export const HARD_MCP_READ_MAX_BYTES = 262_144;      // 256 KiB hard ceiling
export const MAX_MCP_SAMPLE_POINTS = MAX_SAMPLE_POINTS;
export const MAX_MCP_SWEEP_RUNS = 128;
export const MAX_MCP_STEPS = 100_000;
export const MAX_MCP_SUBMIT_CHUNK = 256;
export const MAX_MCP_CALL_TIME_MS = 45_000;
export const HARD_MCP_CALL_TIME_MS = 60_000;
export const MAX_MCP_SWEEP_SNAPSHOT_BYTES = 64 * 1024 * 1024; // 64 MiB
export const MAX_MCP_RENDER_DIM = 256;
export const MAX_MCP_RECORD_SAMPLES = 256;

export interface McpRenderFrameOptions {
    faceName?: string;
    component?: number;
    sliceZ?: number;
    steps?: number;
    initRule?: string;
    params?: Record<string, number>;
    colormap?: string;
    maxDim?: number;
    verify?: boolean;
}

export interface McpRenderFrameResult {
    empty: boolean;
    engineId?: string;
    face?: string;
    faces?: string[];
    component?: number;
    sliceZ?: number;
    dimensions?: { nx: number; ny: number; nz: number };
    width?: number;
    height?: number;
    stride?: number;
    tick?: number;
    batched?: boolean;
    storageMode?: string;
    colormap?: string;
    stats?: FieldNumericStats;
    params?: Record<string, number>;
    paramsMeta: Record<string, ParamSliderMeta>;
    hasInit?: boolean;
    data?: string;
    sessions: Array<{ id: string; name: string; tick: number }>;
    verify?: { stable: boolean; reason: string; explodedAtTick?: number; conservation?: { relDrift: number } };
}

export interface McpExportHtmlOptions {
    faceName?: string;
    title?: string;
    colormap?: string;
    stepsPerFrame?: number;
    disclaimer?: string;
    outputPath?: string;
    mode?: 'standalone' | 'cdn';
    coreImportUrl?: string;
}

export interface McpExportHtmlResult {
    path?: string;
    html?: string;
    bytes: number;
    standalone: boolean;
    face: string;
    params: string[];
}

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
    timeoutMs?: number;
    steadyStateTol?: number;
    paramUncertainties?: Record<string, number>;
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
    regime?: 'steady' | 'transient';
    tailRelDelta?: number;
    metrics: {
        faces?: Record<string, FieldNumericStats>;
        sums?: Record<string, number>;
        globals?: Record<string, number[]>;
        samples?: Array<{ face: string; component: number; values: number[] }>;
    };
}

export interface McpSweepRegimeSummary {
    steadyRuns: number;
    transientRuns: number;
    allSteady: boolean;
    tailSteps: number;
    tol: number;
    note?: string;
}

export interface McpSweepResult {
    runsCount: number;
    stepsPerRun: number;
    results: McpSweepRunResult[];
    sensitivity: MetricSensitivitySummary[];
    regimeSummary?: McpSweepRegimeSummary;
}

export interface McpRecordOptions {
    samples: number;
    every: number;
    sample?: { face: string; x: number; y: number; z?: number; component?: number };
    global?: { name: string; index?: number };
    sum?: string;
    faceAvg?: string;
    params?: Record<string, number>;
    timeoutMs?: number;
}

export interface McpRecordResult {
    target: string;
    every: number;
    samplesCount: number;
    windowSteps: number;
    startTick: number;
    endTick: number;
    ticks: number[];
    values: number[];
    stats: {
        min: number;
        max: number;
        mean: number;
        std: number;
        amplitude: number;
        peakToPeak: number;
    };
    oscillation: {
        crossingsDown: number;
        crossingsUp: number;
        cyclesObserved: number;
        periodSteps: number | null;
        frequencyPerStep: number | null;
        maxAutocorrPeak: number;
        periodic: boolean;
    };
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
        if (!source || typeof source !== 'string' || source.trim().length === 0) {
            throw new Error(`shader must be a non-empty WGSL source string with '// @grid NxM', '// @face <name> scalar [pingpong]', and '// @rule <name> fn <entryPoint>' directives.`);
        }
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

    private validateSteps(steps: number, label: string = 'steps', allowZero: boolean = false): number {
        if (typeof steps !== 'number' || !Number.isFinite(steps)) {
            throw new Error(`${label} must be a finite positive integer (got ${steps}).`);
        }
        const count = Math.trunc(steps);
        const minVal = allowZero ? 0 : 1;
        if (count < minVal) {
            throw new Error(`${label} must be >= ${minVal} (got ${steps}).`);
        }
        if (count > MAX_MCP_STEPS) {
            throw new Error(`${label} (${count}) exceeds maximum allowed per call (MAX_MCP_STEPS=${MAX_MCP_STEPS}). Split into smaller batches or increase dt within CFL stability limits.`);
        }
        return count;
    }

    private handleDeviceLoss(reason: string): never {
        for (const s of this.sessions.values()) {
            try { s.engine.destroy(); } catch { /* ignore on lost device */ }
        }
        this.sessions.clear();
        this.sharedContext = undefined;
        throw new Error(`GPU device lost (${reason}). All active sessions were cleared; check shader for infinite loops or GPU timeout (TDR) and call hypercube_spawn again to recover.`);
    }

    private async withDeviceGuard<T>(fn: () => Promise<T>): Promise<T> {
        const ctx = this.sharedContext;
        if (ctx?.isLost) {
            this.handleDeviceLoss(ctx.lostMessage || 'unknown');
        }
        const lostP = ctx?.lostPromise;
        if (!lostP) return fn();

        let settled = false;
        const guard = lostP.then((info) => {
            if (!settled) this.handleDeviceLoss(`${info.reason}: ${info.message}`);
            return undefined as never;
        });

        try {
            const res = await Promise.race([fn(), guard]);
            settled = true;
            return res;
        } catch (err) {
            settled = true;
            if (ctx?.isLost) {
                this.handleDeviceLoss(ctx.lostMessage || (err instanceof Error ? err.message : String(err)));
            }
            throw err;
        }
    }

    async init(id: string, ruleName: string = 'init', params?: Record<string, any>): Promise<void> {
        const session = this.requireSession(id);
        if (params && Object.keys(params).length > 0) {
            Object.assign(session.engine.params, params);
        }
        await this.withDeviceGuard(() => session.engine.initialize(ruleName, params, true));
    }

    private resolveTimeoutMs(timeoutMs?: number): number {
        if (timeoutMs === undefined) return MAX_MCP_CALL_TIME_MS;
        if (!Number.isFinite(timeoutMs) || timeoutMs <= 0) {
            throw new Error(`timeoutMs must be a positive finite number (got ${timeoutMs}).`);
        }
        return Math.min(timeoutMs, HARD_MCP_CALL_TIME_MS);
    }

    private async stepChunked(eng: GpuEngine, count: number, deadline: number, label: string): Promise<void> {
        let remaining = count;
        while (remaining > 0) {
            if (performance.now() > deadline) {
                throw new Error(`${label} exceeded wall-clock time budget (${count - remaining}/${count} steps completed). Reduce steps, grid size, or split the call.`);
            }
            const chunk = Math.min(MAX_MCP_SUBMIT_CHUNK, remaining);
            await this.withDeviceGuard(() => eng.step(chunk));
            remaining -= chunk;
        }
    }

    async step(id: string, steps: number = 1, params?: Record<string, any>, timeoutMs?: number): Promise<void> {
        const session = this.requireSession(id);
        const count = this.validateSteps(steps, 'steps', false);
        const deadline = performance.now() + this.resolveTimeoutMs(timeoutMs);
        if (params && Object.keys(params).length > 0) {
            Object.assign(session.engine.params, params);
        }
        await this.stepChunked(session.engine, count, deadline, 'step');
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
        const steps = this.validateSteps(options.steps, 'verify.steps', true);
        const { compareResolution, ...rest } = options;
        const fullOpts: VerifyOptions = {
            ...rest,
            steps,
            ...(compareResolution ? { compareResolution: { ...compareResolution, source: session.source } } : {})
        };
        return this.withDeviceGuard(() => session.engine.verify(fullOpts));
    }

    async sweep(id: string, options: McpSweepOptions): Promise<McpSweepResult> {
        const session = this.requireSession(id);
        const eng = session.engine;

        const configs = this.expandSweepConfigs(options.runs, options.grid);
        if (configs.length === 0) throw new Error(`sweep requires non-empty 'runs' or 'grid'.`);
        if (configs.length > MAX_MCP_SWEEP_RUNS) {
            throw new Error(`sweep configuration count (${configs.length}) exceeds maximum (${MAX_MCP_SWEEP_RUNS}).`);
        }

        const steps = this.validateSteps(options.steps, 'sweep.steps', false);
        const deadline = performance.now() + this.resolveTimeoutMs(options.timeoutMs);
        const rawMetrics: any = options.metrics;
        if (!rawMetrics || typeof rawMetrics !== 'object' || Array.isArray(rawMetrics)) {
            throw new Error(`sweep 'metrics' must be an object with optional keys: faces (string[]), sums (string[]), globals (string[]), samples ([{ face, points: [{x,y,z?}], component? }]), maxAbs (number).`);
        }
        const allowedMetricKeys = new Set(['faces', 'sums', 'globals', 'samples', 'maxAbs']);
        for (const k of Object.keys(rawMetrics)) {
            if (!allowedMetricKeys.has(k)) {
                throw new Error(`sweep unknown metrics key '${k}'. Allowed keys: faces (string[]), sums (string[]), globals (string[]), samples ([{ face, points, component? }]), maxAbs (number).`);
            }
        }
        const validateStrArray = (arr: any, field: string): string[] => {
            if (arr === undefined) return [];
            if (!Array.isArray(arr) || !arr.every((v: any) => typeof v === 'string' && v.length > 0)) {
                throw new Error(`sweep metrics.${field} must be an array of non-empty strings (e.g. ["rho"]).`);
            }
            return arr;
        };
        const maxAbsLimit = rawMetrics.maxAbs ?? 1e6;
        const mFaces = validateStrArray(rawMetrics.faces, 'faces');
        const mSums = validateStrArray(rawMetrics.sums, 'sums');
        const mGlobals = validateStrArray(rawMetrics.globals, 'globals');
        const mSamples = rawMetrics.samples ?? [];
        if (!Array.isArray(mSamples) || !mSamples.every((s: any) => s && typeof s.face === 'string' && Array.isArray(s.points))) {
            throw new Error(`sweep metrics.samples must be an array of { face: string, points: [{ x, y, z? }], component?: number }.`);
        }

        const registeredRules = eng.getRegisteredRuleNames();
        const reqInit = options.initRule || 'init';
        const useInitRule = registeredRules.includes(reqInit);
        if (options.initRule && !useInitRule) {
            throw new Error(`sweep initRule '${options.initRule}' not found. Available rules: ${registeredRules.join(', ')}.`);
        }

        const dims = eng.vGrid.dimensions;
        const cells = dims.nx * dims.ny * (dims.nz || 1);
        const faceMappings = eng.vGrid.dataContract.getFaceMappings();
        const totalSnapshotBytes = faceMappings.reduce((acc, f) => acc + f.numComponents * cells * 4, 0);
        if (totalSnapshotBytes > MAX_MCP_SWEEP_SNAPSHOT_BYTES) {
            throw new Error(
                `sweep state snapshot size (${totalSnapshotBytes} bytes) exceeds MAX_MCP_SWEEP_SNAPSHOT_BYTES (${MAX_MCP_SWEEP_SNAPSHOT_BYTES} bytes). Use a smaller grid for parametric sweeps.`
            );
        }

        // Snapshot tick/parity, params, all faces, and all globals so original simulation state is fully restored
        const savedTick = eng.parityManager.currentTick;
        const savedParams = { ...eng.params };
        const initialSnapshots: Array<{ face: string; component: number; data: Float32Array }> = [];
        for (const f of faceMappings) {
            for (let c = 0; c < f.numComponents; c++) {
                initialSnapshots.push({
                    face: f.name,
                    component: c,
                    data: new Float32Array(await this.withDeviceGuard(() => eng.readFace(f.name, undefined, c)))
                });
            }
        }
        const globalMappings = eng.vGrid.dataContract.getGlobalMappings();
        const initialGlobals: Array<{ name: string; data: Uint8Array }> = [];
        for (const g of globalMappings) {
            const raw = await this.withDeviceGuard(() => eng.readGlobal(g.name));
            initialGlobals.push({
                name: g.name,
                data: new Uint8Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength))
            });
        }

        const results: McpSweepRunResult[] = [];
        const steadyStateTol = options.steadyStateTol ?? 1e-4;
        const canCheckRegime = steps >= 2 && (mFaces.length > 0 || mSums.length > 0);
        const tailSteps = canCheckRegime ? Math.max(1, Math.min(256, Math.floor(steps / 10))) : 0;
        let steadyRuns = 0;
        let transientRuns = 0;

        try {
            for (const cfg of configs) {
                if (performance.now() > deadline) {
                    throw new Error(`sweep exceeded wall-clock time budget (${results.length}/${configs.length} runs completed). Reduce runs or steps.`);
                }
                Object.assign(eng.params, savedParams, cfg);
                if (useInitRule) {
                    eng.parityManager.setTick(0);
                    await this.withDeviceGuard(() => eng.initialize(reqInit, cfg, true));
                } else {
                    eng.parityManager.setTick(savedTick);
                    for (const snap of initialSnapshots) {
                        await this.withDeviceGuard(() => eng.writeFace(snap.face, snap.data, undefined, true, snap.component));
                    }
                    if (eng.buffer.gpuGlobalBuffer) {
                        for (const gs of initialGlobals) {
                            eng.writeGlobal(gs.name, gs.data);
                        }
                    }
                }

                let preTailField: Float32Array | null = null;
                let preTailSum: number | null = null;
                if (canCheckRegime) {
                    await this.stepChunked(eng, steps - tailSteps, deadline, 'sweep');
                    if (mFaces.length > 0) {
                        preTailField = new Float32Array(await this.withDeviceGuard(() => eng.readFace(mFaces[0])));
                    } else if (mSums.length > 0) {
                        preTailSum = await this.withDeviceGuard(() => eng.sumField(mSums[0]));
                    }
                    await this.stepChunked(eng, tailSteps, deadline, 'sweep');
                } else {
                    await this.stepChunked(eng, steps, deadline, 'sweep');
                }

                let stable = true;
                let regime: 'steady' | 'transient' | undefined;
                let tailRelDelta: number | undefined;
                const metricsOut: McpSweepRunResult['metrics'] = {};

                if (mFaces.length > 0) {
                    metricsOut.faces = {};
                    for (let i = 0; i < mFaces.length; i++) {
                        const fName = mFaces[i];
                        const rawFace = await this.withDeviceGuard(() => eng.readFace(fName));
                        const st = computeFieldNumericStats(rawFace);
                        metricsOut.faces[fName] = st;
                        if (classifyStability(st, maxAbsLimit) !== 'ok') stable = false;
                        if (i === 0 && preTailField) {
                            tailRelDelta = computeFieldDiffMetrics(preTailField, rawFace).relL2Delta;
                            regime = Number.isFinite(tailRelDelta) && tailRelDelta <= steadyStateTol ? 'steady' : 'transient';
                        }
                    }
                }
                if (mSums.length > 0) {
                    metricsOut.sums = {};
                    for (let i = 0; i < mSums.length; i++) {
                        const fName = mSums[i];
                        const s = await this.withDeviceGuard(() => eng.sumField(fName));
                        metricsOut.sums[fName] = s;
                        if (!Number.isFinite(s)) stable = false;
                        if (i === 0 && preTailSum !== null && regime === undefined) {
                            const denom = Math.max(Math.abs(preTailSum), Math.abs(s), 1e-12);
                            tailRelDelta = Math.abs(s - preTailSum) / denom;
                            regime = Number.isFinite(tailRelDelta) && tailRelDelta <= steadyStateTol ? 'steady' : 'transient';
                        }
                    }
                }
                if (mGlobals.length > 0) {
                    metricsOut.globals = {};
                    for (const gName of mGlobals) {
                        const vals = Array.from(await this.withDeviceGuard(() => eng.readGlobal(gName)));
                        metricsOut.globals[gName] = vals;
                        if (vals.some(v => !Number.isFinite(v))) stable = false;
                    }
                }
                if (mSamples.length > 0) {
                    metricsOut.samples = [];
                    for (const spec of mSamples) {
                        const comp = spec.component ?? 0;
                        const vals = Array.from(await this.withDeviceGuard(() => eng.samplePoints(spec.face, spec.points, comp)));
                        metricsOut.samples.push({ face: spec.face, component: comp, values: vals });
                        if (vals.some(v => !Number.isFinite(v) || Math.abs(v) > maxAbsLimit)) stable = false;
                    }
                }

                if (regime === 'steady') steadyRuns++;
                else if (regime === 'transient') transientRuns++;

                results.push({
                    params: { ...cfg },
                    stable,
                    ...(regime !== undefined ? { regime, tailRelDelta } : {}),
                    metrics: metricsOut
                });
            }
        } finally {
            Object.assign(eng.params, savedParams);
            eng.parityManager.setTick(savedTick);
            if (!this.sharedContext?.isLost) {
                for (const snap of initialSnapshots) {
                    try {
                        await eng.writeFace(snap.face, snap.data, undefined, true, snap.component);
                    } catch { /* ignore restore error if device was lost */ }
                }
                if (eng.buffer.gpuGlobalBuffer) {
                    for (const gs of initialGlobals) {
                        try {
                            eng.writeGlobal(gs.name, gs.data);
                        } catch { /* ignore restore error if device was lost */ }
                    }
                }
            }
        }

        const regimeSummary: McpSweepRegimeSummary | undefined = canCheckRegime
            ? {
                steadyRuns,
                transientRuns,
                allSteady: transientRuns === 0 && steadyRuns > 0,
                tailSteps,
                tol: steadyStateTol,
                ...(transientRuns > 0
                    ? { note: `${transientRuns}/${results.length} run(s) still transient at step ${steps} (tail=${tailSteps} steps): secant elasticities reflect a transient state, not equilibrium.` }
                    : {})
            }
            : undefined;

        return {
            runsCount: results.length,
            stepsPerRun: steps,
            results,
            sensitivity: computeSweepSensitivity(results, options.paramUncertainties),
            ...(regimeSummary ? { regimeSummary } : {})
        };
    }

    async record(id: string, options: McpRecordOptions): Promise<McpRecordResult> {
        const session = this.requireSession(id);
        const eng = session.engine;

        const samples = Math.trunc(options.samples);
        if (!Number.isFinite(options.samples) || samples < 2) {
            throw new Error(`record 'samples' must be an integer >= 2 (got ${options.samples}).`);
        }
        if (samples > MAX_MCP_RECORD_SAMPLES) {
            throw new Error(`record 'samples' (${samples}) exceeds maximum (${MAX_MCP_RECORD_SAMPLES}).`);
        }
        const every = this.validateSteps(options.every, 'record.every', false);
        const windowSteps = (samples - 1) * every;
        if (windowSteps > MAX_MCP_STEPS) {
            throw new Error(`record total steps (${windowSteps}) exceeds MAX_MCP_STEPS (${MAX_MCP_STEPS}).`);
        }

        const targetKinds = [
            options.sample !== undefined ? 'sample' : null,
            options.global !== undefined ? 'global' : null,
            options.sum !== undefined ? 'sum' : null,
            options.faceAvg !== undefined ? 'faceAvg' : null
        ].filter(Boolean);
        if (targetKinds.length !== 1) {
            throw new Error(`record requires exactly one target among 'sample', 'global', 'sum', or 'faceAvg'.`);
        }

        let targetLabel = '';
        let readScalar: () => Promise<number>;
        if (options.sample) {
            const s = options.sample;
            const comp = s.component ?? 0;
            const pt = { x: Math.trunc(s.x), y: Math.trunc(s.y), z: Math.trunc(s.z ?? 0) };
            targetLabel = `sample:${s.face}(${pt.x},${pt.y},${pt.z})`;
            readScalar = async () => (await this.withDeviceGuard(() => eng.samplePoints(s.face, [pt], comp)))[0];
        } else if (options.global) {
            const g = options.global;
            const idx = Math.max(0, Math.trunc(g.index ?? 0));
            const mapping = eng.vGrid.dataContract.getGlobal(g.name);
            if (!mapping) throw new Error(`Unknown global '${g.name}'.`);
            if (idx >= mapping.count) {
                throw new Error(`Global '${g.name}' index ${idx} out of bounds (count=${mapping.count}).`);
            }
            targetLabel = `global:${g.name}[${idx}]`;
            readScalar = async () => (await this.withDeviceGuard(() => eng.readGlobal(g.name)))[idx];
        } else if (options.sum) {
            const fName = options.sum;
            eng.io.validateFace(fName);
            targetLabel = `sum:${fName}`;
            readScalar = async () => this.withDeviceGuard(() => eng.sumField(fName));
        } else {
            const fName = options.faceAvg!;
            eng.io.validateFace(fName);
            targetLabel = `faceAvg:${fName}`;
            readScalar = async () => {
                const raw = await this.withDeviceGuard(() => eng.readFace(fName));
                return computeFieldNumericStats(raw).avg;
            };
        }

        if (options.params && Object.keys(options.params).length > 0) {
            Object.assign(eng.params, options.params);
        }

        const deadline = performance.now() + this.resolveTimeoutMs(options.timeoutMs);
        const ticks: number[] = [];
        const values: number[] = [];

        const startTick = eng.parityManager.currentTick;
        ticks.push(startTick);
        values.push(await readScalar());

        for (let i = 1; i < samples; i++) {
            if (performance.now() > deadline) {
                throw new Error(`record exceeded wall-clock time budget (${i}/${samples} samples recorded).`);
            }
            await this.stepChunked(eng, every, deadline, 'record');
            ticks.push(eng.parityManager.currentTick);
            values.push(await readScalar());
        }
        const endTick = eng.parityManager.currentTick;

        let min = Infinity;
        let max = -Infinity;
        let sum = 0;
        let finiteCount = 0;
        for (const v of values) {
            if (!Number.isFinite(v)) continue;
            if (v < min) min = v;
            if (v > max) max = v;
            sum += v;
            finiteCount++;
        }
        const mean = finiteCount > 0 ? sum / finiteCount : 0;
        let sq = 0;
        for (const v of values) {
            if (!Number.isFinite(v)) continue;
            const d = v - mean;
            sq += d * d;
        }
        const std = finiteCount > 0 ? Math.sqrt(sq / finiteCount) : 0;
        if (min === Infinity) { min = 0; max = 0; }
        const peakToPeak = max - min;
        const amplitude = 0.5 * peakToPeak;

        // Interpolated mean-crossings for period estimation
        const downCrossings: number[] = [];
        const upCrossings: number[] = [];
        for (let i = 1; i < values.length; i++) {
            const y0 = values[i - 1] - mean;
            const y1 = values[i] - mean;
            if (!Number.isFinite(y0) || !Number.isFinite(y1)) continue;
            if (y0 > 0 && y1 <= 0) {
                const frac = y0 / (y0 - y1);
                downCrossings.push(ticks[i - 1] + frac * (ticks[i] - ticks[i - 1]));
            } else if (y0 < 0 && y1 >= 0) {
                const frac = -y0 / (y1 - y0);
                upCrossings.push(ticks[i - 1] + frac * (ticks[i] - ticks[i - 1]));
            }
        }

        const meanSpacing = (xs: number[]): number | null => {
            if (xs.length < 2) return null;
            let total = 0;
            for (let i = 1; i < xs.length; i++) total += xs[i] - xs[i - 1];
            return total / (xs.length - 1);
        };
        const periodSteps = meanSpacing(downCrossings) ?? meanSpacing(upCrossings);
        const frequencyPerStep = periodSteps && periodSteps > 0 ? 1 / periodSteps : null;
        const cyclesObserved = periodSteps && periodSteps > 0 ? windowSteps / periodSteps : 0;

        // Pearson lag-autocorrelation peak after first negative lobe (rejects white noise)
        let maxAutocorrPeak = 0;
        const maxLag = Math.floor(values.length / 2);
        if (maxLag >= 2 && std > 1e-12) {
            let seenNeg = false;
            for (let lag = 1; lag <= maxLag; lag++) {
                let num = 0, denA = 0, denB = 0;
                const lim = values.length - lag;
                for (let k = 0; k < lim; k++) {
                    const a = values[k] - mean;
                    const b = values[k + lag] - mean;
                    if (!Number.isFinite(a) || !Number.isFinite(b)) continue;
                    num += a * b;
                    denA += a * a;
                    denB += b * b;
                }
                const denom = Math.sqrt(denA * denB);
                if (denom <= 1e-24) continue;
                const r = num / denom;
                if (!seenNeg) {
                    if (r < 0) seenNeg = true;
                } else if (r > maxAutocorrPeak) {
                    maxAutocorrPeak = r;
                }
            }
        }

        const periodic = periodSteps !== null && maxAutocorrPeak >= 0.5 && cyclesObserved >= 1.5;

        return {
            target: targetLabel,
            every,
            samplesCount: values.length,
            windowSteps,
            startTick,
            endTick,
            ticks,
            values,
            stats: { min, max, mean, std, amplitude, peakToPeak },
            oscillation: {
                crossingsDown: downCrossings.length,
                crossingsUp: upCrossings.length,
                cyclesObserved,
                periodSteps,
                frequencyPerStep,
                maxAutocorrPeak,
                periodic
            }
        };
    }

    async renderFrame(id?: string, options: McpRenderFrameOptions = {}): Promise<McpRenderFrameResult> {
        const sessionSummaries = Array.from(this.sessions.values()).map(s => ({
            id: s.id,
            name: s.engine.vGrid.dataContract.name || 'Unnamed',
            tick: s.engine.parityManager.currentTick
        }));

        const targetId = id || sessionSummaries[sessionSummaries.length - 1]?.id;
        if (!targetId || !this.sessions.has(targetId)) {
            return { empty: true, paramsMeta: {}, sessions: sessionSummaries };
        }
        const session = this.requireSession(targetId);
        const eng = session.engine;
        const dc = eng.vGrid.dataContract;
        const faces = dc.getFaceMappings().map(f => f.name);
        const faceName = options.faceName && faces.includes(options.faceName) ? options.faceName : faces[0];
        if (!faceName) throw new Error(`Session '${targetId}' has no declared faces.`);

        if (options.params && Object.keys(options.params).length > 0) {
            Object.assign(eng.params, options.params);
        }
        if (options.initRule) {
            await this.init(targetId, options.initRule, options.params);
        }
        if (options.steps !== undefined && options.steps > 0) {
            const count = this.validateSteps(options.steps, 'steps', false);
            const deadline = performance.now() + MAX_MCP_CALL_TIME_MS;
            await this.stepChunked(eng, count, deadline, 'renderFrame');
        }

        let verifyOut: McpRenderFrameResult['verify'];
        if (options.verify) {
            const vRes = await this.verify(targetId, { face: faceName, steps: 20, checkEvery: 5 });
            verifyOut = {
                stable: vRes.stable,
                reason: vRes.reason,
                ...(vRes.explodedAtTick !== undefined ? { explodedAtTick: vRes.explodedAtTick } : {}),
                ...(vRes.conservation ? { conservation: { relDrift: vRes.conservation.relDrift } } : {})
            };
        }

        const component = options.component ?? 0;
        const raw = await this.withDeviceGuard(() => eng.readFace(faceName, undefined, component));
        const dims = eng.vGrid.dimensions;
        const nx = dims.nx, ny = dims.ny, nz = dims.nz || 1;
        const sliceZ = nz > 1 ? Math.max(0, Math.min(nz - 1, Math.trunc(options.sliceZ ?? Math.floor(nz / 2)))) : 0;
        const maxDim = Math.max(16, Math.min(MAX_MCP_RENDER_DIM, Math.trunc(options.maxDim ?? MAX_MCP_RENDER_DIM)));
        const stride = Math.max(1, Math.ceil(Math.max(nx, ny) / maxDim));
        const width = Math.ceil(nx / stride);
        const height = Math.ceil(ny / stride);

        const slice = new Float32Array(width * height);
        const zBase = sliceZ * nx * ny;
        let cursor = 0;
        for (let y = 0; y < ny; y += stride) {
            const rowBase = zBase + y * nx;
            for (let x = 0; x < nx; x += stride) {
                slice[cursor++] = raw[rowBase + x];
            }
        }

        const stats = computeFieldNumericStats(slice);
        const paramsMeta = extractParamsMeta(eng.sourceReport?.directives?.params || {}, { ...eng.params });
        const colormap = options.colormap || dc.colormap || 'default';
        const hasInit = dc.rules.some(r => r.type.toLowerCase() === 'init');

        return {
            empty: false,
            engineId: targetId,
            face: faceName,
            faces,
            component,
            sliceZ,
            dimensions: { nx, ny, nz },
            width,
            height,
            stride,
            tick: eng.parityManager.currentTick,
            batched: eng.canBatch,
            storageMode: eng.buffer.storageMode,
            colormap,
            stats,
            params: { ...eng.params },
            paramsMeta,
            hasInit,
            data: Buffer.from(slice.buffer, slice.byteOffset, slice.byteLength).toString('base64'),
            sessions: sessionSummaries.map(s => s.id === targetId ? { ...s, tick: eng.parityManager.currentTick } : s),
            ...(verifyOut ? { verify: verifyOut } : {})
        };
    }

    async exportHtml(id: string, options: McpExportHtmlOptions = {}): Promise<McpExportHtmlResult> {
        const session = this.requireSession(id);
        const eng = session.engine;
        const dc = eng.vGrid.dataContract;
        const faces = dc.getFaceMappings().map(f => f.name);
        const faceName = options.faceName || faces[0] || 'u';
        if (!dc.getFace(faceName)) throw new Error(`Unknown face '${faceName}'.`);

        const wantStandalone = options.mode === 'standalone' || (options.mode !== 'cdn' && !!options.outputPath);
        let coreBundleCode: string | undefined;
        if (wantStandalone) {
            const here = path.dirname(fileURLToPath(import.meta.url));
            const candidates = [
                path.resolve(here, 'hypercube-gpu-core.umd.cjs'),
                path.resolve(here, '../dist/hypercube-gpu-core.umd.cjs'),
                path.resolve(process.cwd(), 'dist/hypercube-gpu-core.umd.cjs')
            ];
            const found = candidates.find(p => fs.existsSync(p));
            if (!found) {
                throw new Error(`Standalone core bundle 'dist/hypercube-gpu-core.umd.cjs' not found. Run 'npm run build' first or use mode='cdn'.`);
            }
            coreBundleCode = fs.readFileSync(found, 'utf8');
        }

        const html = generateStandaloneHtml({
            title: options.title || dc.name || 'Hypercube Simulation',
            wgsl: session.source,
            face: faceName,
            colormap: options.colormap || dc.colormap,
            stepsPerFrame: options.stepsPerFrame,
            disclaimer: options.disclaimer,
            coreBundleCode,
            coreImportUrl: options.coreImportUrl,
            initialParams: { ...eng.params }
        });
        const bytes = Buffer.byteLength(html, 'utf8');
        const params = Object.keys(eng.sourceReport?.directives?.params || {});

        if (options.outputPath) {
            const resolved = path.resolve(options.outputPath);
            if (!resolved.toLowerCase().endsWith('.html') && !resolved.toLowerCase().endsWith('.htm')) {
                throw new Error(`outputPath must end with .html or .htm (got '${options.outputPath}').`);
            }
            fs.mkdirSync(path.dirname(resolved), { recursive: true });
            fs.writeFileSync(resolved, html, 'utf8');
            return { path: resolved, bytes, standalone: !!coreBundleCode, face: faceName, params };
        }

        return { html, bytes, standalone: !!coreBundleCode, face: faceName, params };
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
            report: eng.sourceReport ? {
                ...eng.sourceReport,
                usedFaces: Array.from(eng.sourceReport.usedFaces),
                usedGlobals: Array.from(eng.sourceReport.usedGlobals),
                usedVec4Faces: Array.from(eng.sourceReport.usedVec4Faces),
                usedInlineBcFaces: Array.from(eng.sourceReport.usedInlineBcFaces),
                usedParityFaces: Array.from(eng.sourceReport.usedParityFaces)
            } : undefined,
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

    shutdown() {
        this.destroyAll();
        if (this.sharedContext) {
            try { this.sharedContext.destroy?.(); } catch { /* ignore */ }
            this.sharedContext = undefined;
        }
    }
}
