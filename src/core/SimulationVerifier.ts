import { HypercubeConfig, IGpuContext } from '../infrastructure/types';
import type { GpuEngine } from './GpuEngine';

export interface FieldNumericStats {
    min: number;
    max: number;
    avg: number;
    maxAbs: number;
    hasNaN: boolean;
    hasInf: boolean;
    count: number;
}

export interface VerifyResolutionOptions {
    source: string;
    factor?: number;
    stepsMultiplier?: number;
    sampleGrid?: number;
    initRule?: string;
    params?: Record<string, number>;
}

export interface VerifyOptions {
    face: string;
    steps: number;
    component?: number;
    checkEvery?: number;
    maxAbs?: number;
    checkConservation?: boolean;
    conservedFace?: string;
    conservedGlobal?: string;
    conservationTol?: number;
    compareResolution?: VerifyResolutionOptions;
}

export interface VerifyResult {
    face: string;
    stable: boolean;
    reason: 'ok' | 'nan' | 'inf' | 'divergence';
    stepsRequested: number;
    stepsExecuted: number;
    startTick: number;
    endTick: number;
    explodedAtTick?: number;
    stats: FieldNumericStats;
    conservation?: {
        target: string;
        initial: number;
        final: number;
        absDrift: number;
        relDrift: number;
        conserved?: boolean;
    };
    convergence?: {
        baseDims: { nx: number; ny: number; nz: number };
        fineDims: { nx: number; ny: number; nz: number };
        fineSteps: number;
        sampleCount: number;
        l2Diff: number;
        maxDiff: number;
        meanDiff: number;
        fineStable: boolean;
    };
}

export type FineEngineBuilder = (
    name: string,
    source: string,
    overrides: Partial<HypercubeConfig>,
    context: IGpuContext
) => Promise<GpuEngine>;

export function computeFieldNumericStats(data: Float32Array | number[]): FieldNumericStats {
    let min = Infinity, max = -Infinity, maxAbs = 0, sum = 0, finiteCount = 0;
    let hasNaN = false, hasInf = false;
    for (let i = 0; i < data.length; i++) {
        const v = data[i];
        if (Number.isNaN(v)) { hasNaN = true; continue; }
        if (!Number.isFinite(v)) { hasInf = true; continue; }
        if (v < min) min = v;
        if (v > max) max = v;
        const a = Math.abs(v);
        if (a > maxAbs) maxAbs = a;
        sum += v;
        finiteCount++;
    }
    return {
        min: min === Infinity ? 0 : min,
        max: max === -Infinity ? 0 : max,
        avg: finiteCount > 0 ? sum / finiteCount : 0,
        maxAbs,
        hasNaN,
        hasInf,
        count: data.length
    };
}

export function classifyStability(stats: FieldNumericStats, maxAbsLimit: number): 'ok' | 'nan' | 'inf' | 'divergence' {
    if (stats.hasNaN) return 'nan';
    if (stats.hasInf) return 'inf';
    if (stats.maxAbs > maxAbsLimit) return 'divergence';
    return 'ok';
}

export class SimulationVerifier {
    private static fineBuilder: FineEngineBuilder | null = null;

    public static registerFineBuilder(builder: FineEngineBuilder): void {
        this.fineBuilder = builder;
    }

    public static async verify(engine: GpuEngine, context: IGpuContext, options: VerifyOptions): Promise<VerifyResult> {
        const face = options.face;
        engine.io.validateFace(face);

        const steps = Math.max(0, Math.trunc(options.steps));
        const component = options.component ?? 0;
        const maxAbsLimit = options.maxAbs ?? 1e6;
        const checkEvery = Math.max(1, Math.trunc(options.checkEvery ?? Math.min(10, Math.max(1, Math.ceil(steps / 10)))));
        const checkConservation = options.checkConservation !== false;
        const conservedGlobal = options.conservedGlobal;
        const conservedFace = options.conservedFace || face;

        const readConserved = async (): Promise<number> => {
            if (conservedGlobal) {
                const g = await engine.readGlobal(conservedGlobal);
                return g[0] ?? 0;
            }
            return engine.sumField(conservedFace);
        };

        const startTick = engine.parityManager.currentTick;
        const initialQ = checkConservation ? await readConserved() : 0;

        let stepsExecuted = 0;
        let reason: 'ok' | 'nan' | 'inf' | 'divergence' = 'ok';
        let explodedAtTick: number | undefined;
        let stats: FieldNumericStats = computeFieldNumericStats(await engine.readFace(face, undefined, component));

        if (steps === 0) {
            reason = classifyStability(stats, maxAbsLimit);
            if (reason !== 'ok') explodedAtTick = engine.parityManager.currentTick;
        } else {
            while (stepsExecuted < steps) {
                const chunk = Math.min(checkEvery, steps - stepsExecuted);
                await engine.step(chunk);
                stepsExecuted += chunk;
                stats = computeFieldNumericStats(await engine.readFace(face, undefined, component));
                reason = classifyStability(stats, maxAbsLimit);
                if (reason !== 'ok') {
                    explodedAtTick = engine.parityManager.currentTick;
                    break;
                }
            }
        }

        const endTick = engine.parityManager.currentTick;
        const stable = reason === 'ok';

        let conservation: VerifyResult['conservation'];
        if (checkConservation) {
            const finalQ = await readConserved();
            const absDrift = Math.abs(finalQ - initialQ);
            const relDrift = Math.abs(initialQ) > 1e-12 ? absDrift / Math.abs(initialQ) : absDrift;
            conservation = {
                target: conservedGlobal ? `global:${conservedGlobal}` : `face:${conservedFace}`,
                initial: initialQ,
                final: finalQ,
                absDrift,
                relDrift,
                ...(options.conservationTol !== undefined ? { conserved: Number.isFinite(relDrift) && relDrift <= options.conservationTol } : {})
            };
        }

        let convergence: VerifyResult['convergence'];
        if (options.compareResolution && stable) {
            if (!this.fineBuilder) {
                throw new Error('[SimulationVerifier] Fine-resolution builder is not registered.');
            }
            const cr = options.compareResolution;
            const factor = Math.max(2, Math.trunc(cr.factor ?? 2));
            const stepsMultiplier = Math.max(1, Math.trunc(cr.stepsMultiplier ?? 4));
            const sampleGrid = Math.max(2, Math.min(8, Math.trunc(cr.sampleGrid ?? 4)));
            const baseDims = {
                nx: engine.vGrid.dimensions.nx,
                ny: engine.vGrid.dimensions.ny,
                nz: engine.vGrid.dimensions.nz || 1
            };
            const is3D = baseDims.nz > 1;
            const fineDims = {
                nx: baseDims.nx * factor,
                ny: baseDims.ny * factor,
                nz: is3D ? baseDims.nz * factor : 1
            };
            const fineSteps = Math.max(1, steps * stepsMultiplier);

            const fineParams = { ...engine.params, ...(cr.params || {}) };
            const fineEngine = await this.fineBuilder(
                `verify_fine_${factor}x`,
                cr.source,
                { dimensions: fineDims, chunks: engine.vGrid.config.chunks, params: fineParams },
                context
            );
            try {
                const initRule = cr.initRule || fineEngine.vGrid.dataContract.rules.find(r => r.type.toLowerCase() === 'init')?.type;
                if (initRule && fineEngine.getRegisteredRuleNames().includes(initRule)) {
                    await fineEngine.initialize(initRule, fineParams, true);
                }
                await fineEngine.step(fineSteps);
                const fineStats = computeFieldNumericStats(await fineEngine.readFace(face, undefined, component));
                const fineStable = classifyStability(fineStats, maxAbsLimit) === 'ok';

                const basePts: Array<{ x: number; y: number; z: number }> = [];
                const finePts: Array<{ x: number; y: number; z: number }> = [];
                const zCount = is3D ? Math.min(sampleGrid, 4) : 1;
                for (let kz = 0; kz < zCount; kz++) {
                    const bz = is3D ? Math.min(baseDims.nz - 1, Math.floor(((kz + 0.5) / zCount) * baseDims.nz)) : 0;
                    const fz = is3D ? Math.min(fineDims.nz - 1, bz * factor) : 0;
                    for (let ky = 0; ky < sampleGrid; ky++) {
                        const by = Math.min(baseDims.ny - 1, Math.floor(((ky + 0.5) / sampleGrid) * baseDims.ny));
                        const fy = Math.min(fineDims.ny - 1, by * factor);
                        for (let kx = 0; kx < sampleGrid; kx++) {
                            const bx = Math.min(baseDims.nx - 1, Math.floor(((kx + 0.5) / sampleGrid) * baseDims.nx));
                            const fx = Math.min(fineDims.nx - 1, bx * factor);
                            basePts.push({ x: bx, y: by, z: bz });
                            finePts.push({ x: fx, y: fy, z: fz });
                        }
                    }
                }

                const baseSamples = await engine.samplePoints(face, basePts, component);
                const fineSamples = await fineEngine.samplePoints(face, finePts, component);

                let sqSum = 0, maxDiff = 0;
                for (let i = 0; i < baseSamples.length; i++) {
                    const d = Math.abs(fineSamples[i] - baseSamples[i]);
                    sqSum += d * d;
                    if (d > maxDiff) maxDiff = d;
                }
                convergence = {
                    baseDims,
                    fineDims,
                    fineSteps,
                    sampleCount: baseSamples.length,
                    l2Diff: Math.sqrt(sqSum / Math.max(1, baseSamples.length)),
                    maxDiff,
                    meanDiff: Math.abs(fineStats.avg - stats.avg),
                    fineStable
                };
            } finally {
                fineEngine.destroy();
            }
        }

        return {
            face,
            stable,
            reason,
            stepsRequested: steps,
            stepsExecuted,
            startTick,
            endTick,
            ...(explodedAtTick !== undefined ? { explodedAtTick } : {}),
            stats,
            ...(conservation ? { conservation } : {}),
            ...(convergence ? { convergence } : {})
        };
    }
}
