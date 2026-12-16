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

export interface SteadyStateReport {
    converged: boolean;
    regime: 'steady' | 'periodic' | 'stationary' | 'transient';
    tol: number;
    periodicTol: number;
    checkpoints: number;
    windowSteps: number;
    windowRelL2Delta: number;
    windowMaxDelta: number;
    horizonSteps: number;
    horizonRelL2Delta: number;
    horizonMaxDelta: number;
    startAvg: number;
    endAvg: number;
    relAvgDelta: number;
    growingFluctuations: boolean;
    meanCrossings: number;
    maxAutocorrPeak?: number;
    fluctStdDrift?: number;
    probeStdDrift?: number;
}

export interface ParameterElasticity {
    param: string;
    paramMin: number;
    paramMax: number;
    paramRatio: number | null;
    testedHalfSpan: number | null;
    elasticity: number | null;
    absElasticity: number | null;
    minElasticity: number | null;
    maxElasticity: number | null;
    slices: number;
    method: 'log' | 'arc' | 'undefined';
    relUncertainty?: number;
    uncertaintySource?: 'user_assumption';
    extrapolatesBeyondTestedRange?: boolean;
    uncertaintyWarning?: string;
    uncertaintyWeightedImpact?: number | null;
}

export interface MetricSensitivitySummary {
    metric: string;
    elasticityType: 'secant';
    rankingBasis: 'uncertainty_weighted' | 'elasticity';
    range: { min: number; max: number };
    rankedParams: ParameterElasticity[];
}

export interface SweepRunLike {
    params: Record<string, number>;
    stable: boolean;
    metrics: {
        faces?: Record<string, FieldNumericStats>;
        sums?: Record<string, number>;
        globals?: Record<string, number[]>;
        samples?: Array<{ face: string; component: number; values: number[] }>;
    };
}

export interface VerifyOptions {
    face: string;
    steps: number;
    component?: number;
    checkEvery?: number;
    maxAbs?: number;
    steadyStateTol?: number;
    periodicTol?: number;
    probePoint?: { x: number; y: number; z?: number };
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
    steadyState?: SteadyStateReport;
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

export function computeFieldDiffMetrics(a: Float32Array, b: Float32Array): { relL2Delta: number; maxDelta: number } {
    const n = Math.min(a.length, b.length);
    let sqDiff = 0;
    let sqNormB = 0;
    let maxDelta = 0;
    for (let i = 0; i < n; i++) {
        const d = b[i] - a[i];
        const ad = Math.abs(d);
        if (ad > maxDelta) maxDelta = ad;
        sqDiff += d * d;
        sqNormB += b[i] * b[i];
    }
    const relL2Delta = sqNormB > 1e-24
        ? Math.sqrt(sqDiff / sqNormB)
        : Math.sqrt(sqDiff / Math.max(1, n));
    return { relL2Delta, maxDelta };
}

function computeFieldFluctStd(data: Float32Array, mean: number): number {
    let sq = 0;
    let finiteCount = 0;
    for (let i = 0; i < data.length; i++) {
        const v = data[i];
        if (!Number.isFinite(v)) continue;
        const d = v - mean;
        sq += d * d;
        finiteCount++;
    }
    return finiteCount > 0 ? Math.sqrt(sq / finiteCount) : 0;
}

function computeSeriesStd(values: number[]): { mean: number; std: number } {
    if (values.length === 0) return { mean: 0, std: 0 };
    let sum = 0;
    for (let i = 0; i < values.length; i++) sum += values[i];
    const mean = sum / values.length;
    let sq = 0;
    for (let i = 0; i < values.length; i++) {
        const d = values[i] - mean;
        sq += d * d;
    }
    return { mean, std: Math.sqrt(sq / values.length) };
}

function countMeanCrossings(values: number[], mean: number, std: number): number {
    if (values.length < 2 || std <= 1e-12) return 0;
    const eps = std * 1e-6;
    let lastSign = 0;
    let crossings = 0;
    for (let i = 0; i < values.length; i++) {
        const d = values[i] - mean;
        const sign = d > eps ? 1 : (d < -eps ? -1 : 0);
        if (sign !== 0) {
            if (lastSign !== 0 && sign !== lastSign) crossings++;
            lastSign = sign;
        }
    }
    return crossings;
}

function isMonotonicSeries(values: number[], scale: number): boolean {
    if (values.length < 3) return false;
    const eps = Math.max(scale * 1e-9, 1e-15);
    let pos = 0;
    let neg = 0;
    for (let i = 1; i < values.length; i++) {
        const d = values[i] - values[i - 1];
        if (d > eps) pos++;
        else if (d < -eps) neg++;
    }
    const active = pos + neg;
    if (active < 2) return false;
    return Math.max(pos, neg) / active >= 0.85;
}

function computeMaxAutocorrPeak(values: number[], mean: number): number {
    const n = values.length;
    const maxLag = Math.floor(n / 2);
    if (maxLag < 2) return 0;

    let seenNegativeLobe = false;
    let maxPeak = 0;
    for (let lag = 1; lag <= maxLag; lag++) {
        let num = 0;
        let denA = 0;
        let denB = 0;
        const limit = n - lag;
        for (let k = 0; k < limit; k++) {
            const a = values[k] - mean;
            const b = values[k + lag] - mean;
            num += a * b;
            denA += a * a;
            denB += b * b;
        }
        const denom = Math.sqrt(denA * denB);
        if (denom <= 1e-24) continue;
        const r = num / denom;
        if (!seenNegativeLobe) {
            if (r < 0) seenNegativeLobe = true;
        } else if (r > maxPeak) {
            maxPeak = r;
        }
    }
    return maxPeak;
}

function extractRunScalarMetrics(run: SweepRunLike): Record<string, number> {
    const out: Record<string, number> = {};
    if (run.metrics.sums) {
        for (const [k, v] of Object.entries(run.metrics.sums)) {
            if (Number.isFinite(v)) out[`sums.${k}`] = v;
        }
    }
    if (run.metrics.faces) {
        for (const [k, st] of Object.entries(run.metrics.faces)) {
            if (Number.isFinite(st.avg)) out[`faces.${k}.avg`] = st.avg;
        }
    }
    if (run.metrics.globals) {
        for (const [k, vals] of Object.entries(run.metrics.globals)) {
            for (let i = 0; i < vals.length; i++) {
                if (Number.isFinite(vals[i])) out[`globals.${k}[${i}]`] = vals[i];
            }
        }
    }
    if (run.metrics.samples) {
        for (const s of run.metrics.samples) {
            for (let i = 0; i < s.values.length; i++) {
                if (Number.isFinite(s.values[i])) out[`samples.${s.face}[${i}]`] = s.values[i];
            }
        }
    }
    return out;
}

export function computeSweepSensitivity(
    results: SweepRunLike[],
    paramUncertainties?: Record<string, number>
): MetricSensitivitySummary[] {
    const stableRuns = results.filter(r => r.stable);
    if (stableRuns.length === 0) return [];

    const extracted = stableRuns.map(r => ({ params: r.params, scalars: extractRunScalarMetrics(r) }));

    const allParamNames = new Set<string>();
    const allMetricNames = new Set<string>();
    for (const row of extracted) {
        for (const p of Object.keys(row.params)) allParamNames.add(p);
        for (const m of Object.keys(row.scalars)) allMetricNames.add(m);
    }

    const variedParams = Array.from(allParamNames).filter(p => {
        const vals = new Set<number>();
        for (const row of extracted) {
            const v = row.params[p];
            if (Number.isFinite(v)) vals.add(v);
        }
        return vals.size >= 2;
    }).sort();

    const hasUncertainties = !!paramUncertainties && variedParams.some(p => {
        const u = paramUncertainties[p];
        return typeof u === 'number' && Number.isFinite(u) && u > 0;
    });
    const rankingBasis: 'uncertainty_weighted' | 'elasticity' = hasUncertainties ? 'uncertainty_weighted' : 'elasticity';

    const summaries: MetricSensitivitySummary[] = [];
    for (const metric of Array.from(allMetricNames)) {
        const validRows = extracted.filter(row => Number.isFinite(row.scalars[metric]));
        if (validRows.length === 0) continue;

        let minVal = Infinity;
        let maxVal = -Infinity;
        for (const row of validRows) {
            const v = row.scalars[metric];
            if (v < minVal) minVal = v;
            if (v > maxVal) maxVal = v;
        }

        const rankedParams: ParameterElasticity[] = variedParams.map(param => {
            const pVals = validRows.map(r => r.params[param]).filter(Number.isFinite);
            const paramMin = Math.min(...pVals);
            const paramMax = Math.max(...pVals);
            const paramRatio = paramMin > 0 && paramMax > 0 ? paramMax / paramMin : null;
            const pMidAbs = Math.abs(0.5 * (paramMin + paramMax));
            const testedHalfSpan = pMidAbs > 1e-12 ? (0.5 * (paramMax - paramMin)) / pMidAbs : null;
            const rawU = paramUncertainties?.[param];
            const relUncertainty = (typeof rawU === 'number' && Number.isFinite(rawU) && rawU > 0) ? rawU : undefined;
            const extrapolatesBeyondTestedRange = relUncertainty !== undefined
                ? (testedHalfSpan !== null ? relUncertainty > testedHalfSpan + 1e-12 : true)
                : undefined;
            const uncertaintyWarning = extrapolatesBeyondTestedRange
                ? `User-assumed relative uncertainty (${(relUncertainty! * 100).toFixed(1)}%) exceeds tested half-span (${testedHalfSpan !== null ? (testedHalfSpan * 100).toFixed(1) + '%' : 'n/a'}); linear extrapolation of secant elasticity may be unreliable.`
                : undefined;
            const uncertaintyMeta = relUncertainty !== undefined
                ? {
                    relUncertainty,
                    uncertaintySource: 'user_assumption' as const,
                    extrapolatesBeyondTestedRange,
                    ...(uncertaintyWarning ? { uncertaintyWarning } : {})
                }
                : {};

            const otherParams = Array.from(allParamNames).filter(k => k !== param).sort();
            const sliceMap = new Map<string, Array<{ p: number; y: number }>>();
            for (const row of validRows) {
                const pVal = row.params[param];
                if (!Number.isFinite(pVal)) continue;
                const key = otherParams.map(k => `${k}=${row.params[k]}`).join('|');
                let list = sliceMap.get(key);
                if (!list) {
                    list = [];
                    sliceMap.set(key, list);
                }
                list.push({ p: pVal, y: row.scalars[metric] });
            }

            let matchedSlices = 0;
            const elasticities: number[] = [];
            let usedArc = false;
            let usedLog = false;

            for (const pts of sliceMap.values()) {
                pts.sort((a, b) => a.p - b.p);
                const first = pts[0];
                const last = pts[pts.length - 1];
                if (pts.length < 2 || first.p === last.p) continue;
                matchedSlices++;

                const p1 = first.p, p2 = last.p;
                const y1 = first.y, y2 = last.y;
                if (p1 * p2 > 0 && y1 * y2 > 0) {
                    const e = Math.log(y2 / y1) / Math.log(p2 / p1);
                    if (Number.isFinite(e)) {
                        elasticities.push(e);
                        usedLog = true;
                    }
                } else {
                    const pMid = (p1 + p2) * 0.5;
                    const yMid = (y1 + y2) * 0.5;
                    if (Math.abs(pMid) > 1e-12 && Math.abs(yMid) > 1e-12) {
                        const e = ((y2 - y1) / yMid) / ((p2 - p1) / pMid);
                        if (Number.isFinite(e)) {
                            elasticities.push(e);
                            usedArc = true;
                        }
                    }
                }
            }

            if (elasticities.length === 0) {
                return {
                    param,
                    paramMin,
                    paramMax,
                    paramRatio,
                    testedHalfSpan,
                    elasticity: null,
                    absElasticity: null,
                    minElasticity: null,
                    maxElasticity: null,
                    slices: matchedSlices,
                    method: 'undefined' as const,
                    ...uncertaintyMeta,
                    ...(relUncertainty !== undefined ? { uncertaintyWeightedImpact: null } : {})
                };
            }

            const meanE = elasticities.reduce((a, b) => a + b, 0) / elasticities.length;
            const absE = Math.abs(meanE);
            return {
                param,
                paramMin,
                paramMax,
                paramRatio,
                testedHalfSpan,
                elasticity: meanE,
                absElasticity: absE,
                minElasticity: Math.min(...elasticities),
                maxElasticity: Math.max(...elasticities),
                slices: matchedSlices,
                method: usedArc ? 'arc' as const : (usedLog ? 'log' as const : 'undefined' as const),
                ...uncertaintyMeta,
                ...(relUncertainty !== undefined ? { uncertaintyWeightedImpact: absE * relUncertainty } : {})
            };
        });

        rankedParams.sort((a, b) => {
            const scoreA = rankingBasis === 'uncertainty_weighted' ? (a.uncertaintyWeightedImpact ?? null) : a.absElasticity;
            const scoreB = rankingBasis === 'uncertainty_weighted' ? (b.uncertaintyWeightedImpact ?? null) : b.absElasticity;
            if (scoreA === null && scoreB === null) {
                if (a.absElasticity === null && b.absElasticity === null) return a.param.localeCompare(b.param);
                if (a.absElasticity === null) return 1;
                if (b.absElasticity === null) return -1;
                return b.absElasticity - a.absElasticity;
            }
            if (scoreA === null) return 1;
            if (scoreB === null) return -1;
            return scoreB - scoreA;
        });

        summaries.push({
            metric,
            elasticityType: 'secant',
            rankingBasis,
            range: { min: minVal, max: maxVal },
            rankedParams
        });
    }

    return summaries;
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
        const steadyStateTol = options.steadyStateTol ?? 1e-4;
        const periodicTol = options.periodicTol ?? 0.05;

        let stepsExecuted = 0;
        let reason: 'ok' | 'nan' | 'inf' | 'divergence' = 'ok';
        let explodedAtTick: number | undefined;
        let curField = await engine.readFace(face, undefined, component);
        const initialField = new Float32Array(curField);
        let stats: FieldNumericStats = computeFieldNumericStats(curField);
        const initialAvg = stats.avg;

        const dims = engine.vGrid.dimensions;
        const fieldLen = curField.length;
        const probeIndices: number[] = (() => {
            if (options.probePoint && fieldLen > 0) {
                const px = Math.max(0, Math.min(dims.nx - 1, Math.trunc(options.probePoint.x)));
                const py = Math.max(0, Math.min(dims.ny - 1, Math.trunc(options.probePoint.y)));
                const pz = Math.max(0, Math.min((dims.nz || 1) - 1, Math.trunc(options.probePoint.z ?? 0)));
                const idx = pz * dims.nx * dims.ny + py * dims.nx + px;
                return [Math.min(fieldLen - 1, Math.max(0, idx))];
            }
            if (fieldLen === 0) return [];
            const set = new Set<number>([
                Math.min(fieldLen - 1, Math.floor(fieldLen * 0.23)),
                Math.min(fieldLen - 1, Math.floor(fieldLen * 0.50)),
                Math.min(fieldLen - 1, Math.floor(fieldLen * 0.77))
            ]);
            return Array.from(set);
        })();
        const sampleProbes = (arr: Float32Array): number[] => probeIndices.map(i => arr[i] ?? 0);

        const scalarSeries: Array<{ avg: number; fluctStd: number; probes: number[] }> = [
            { avg: stats.avg, fluctStd: computeFieldFluctStd(curField, stats.avg), probes: sampleProbes(curField) }
        ];
        let prevField: Float32Array = initialField;
        let prevTick = startTick;

        if (steps === 0) {
            reason = classifyStability(stats, maxAbsLimit);
            if (reason !== 'ok') explodedAtTick = engine.parityManager.currentTick;
        } else {
            while (stepsExecuted < steps) {
                prevField = curField;
                prevTick = engine.parityManager.currentTick;
                const chunk = Math.min(checkEvery, steps - stepsExecuted);
                await engine.step(chunk);
                stepsExecuted += chunk;
                curField = await engine.readFace(face, undefined, component);
                stats = computeFieldNumericStats(curField);
                scalarSeries.push({
                    avg: stats.avg,
                    fluctStd: computeFieldFluctStd(curField, stats.avg),
                    probes: sampleProbes(curField)
                });
                reason = classifyStability(stats, maxAbsLimit);
                if (reason !== 'ok') {
                    explodedAtTick = engine.parityManager.currentTick;
                    break;
                }
            }
        }

        const endTick = engine.parityManager.currentTick;
        const stable = reason === 'ok';

        let steadyState: SteadyStateReport | undefined;
        if (stable && stepsExecuted > 0) {
            const windowDiff = computeFieldDiffMetrics(prevField, curField);
            const horizonDiff = computeFieldDiffMetrics(initialField, curField);
            const denomAvg = Math.max(Math.abs(initialAvg), Math.abs(stats.avg), 1e-12);
            const relAvgDelta = Math.abs(stats.avg - initialAvg) / denomAvg;

            const evalSeries = scalarSeries.length >= 7 ? scalarSeries.slice(1) : scalarSeries;
            const mid = Math.floor(evalSeries.length / 2);
            const h1 = evalSeries.slice(0, mid);
            const h2 = evalSeries.slice(mid);

            let fluctStdDrift: number | undefined;
            let probeStdDrift: number | undefined;
            let maxAutocorrPeak: number | undefined;
            let meanCrossings = 0;
            let growingFluctuations = false;
            let secondOrderStationary = false;
            let periodicConfirmed = false;

            if (evalSeries.length >= 2) {
                const f1 = h1.length > 0 ? h1.reduce((s, x) => s + x.fluctStd, 0) / h1.length : evalSeries[0].fluctStd;
                const f2 = h2.length > 0 ? h2.reduce((s, x) => s + x.fluctStd, 0) / h2.length : evalSeries[evalSeries.length - 1].fluctStd;
                const fMax = Math.max(f1, f2);
                const hasSpatialFluct = fMax > 1e-12;
                if (hasSpatialFluct) {
                    fluctStdDrift = Math.abs(f2 - f1) / fMax;
                    if ((f1 > 1e-12 && f2 > f1 * 1.20) || (f1 <= 1e-12 && f2 > 1e-9)) {
                        growingFluctuations = true;
                    }
                }

                // Select active probe with largest temporal standard deviation
                let bestProbeVals: number[] = [];
                let bestProbeAll = { mean: 0, std: 0 };
                for (let p = 0; p < probeIndices.length; p++) {
                    const vals = evalSeries.map(x => x.probes[p]);
                    const st = computeSeriesStd(vals);
                    if (st.std >= bestProbeAll.std) {
                        bestProbeAll = st;
                        bestProbeVals = vals;
                    }
                }

                if (bestProbeVals.length >= 4 && bestProbeAll.std > 1e-12) {
                    const pH1 = computeSeriesStd(bestProbeVals.slice(0, mid));
                    const pH2 = computeSeriesStd(bestProbeVals.slice(mid));
                    const pStdMax = Math.max(pH1.std, pH2.std);
                    if (pStdMax > 1e-12) {
                        probeStdDrift = Math.abs(pH2.std - pH1.std) / pStdMax;
                        if (pH1.std > 1e-12 && pH2.std > pH1.std * 1.20) {
                            growingFluctuations = true;
                        }
                    }
                    meanCrossings = countMeanCrossings(bestProbeVals, bestProbeAll.mean, bestProbeAll.std);
                    maxAutocorrPeak = computeMaxAutocorrPeak(bestProbeVals, bestProbeAll.mean);

                    // Require >= 6 checkpoints and >= 4 mean crossings (~2 full periods), non-monotonic,
                    // no growing fluctuations, and stable 2nd-order fluctuation envelope (both probe & spatial std)
                    const spatialStdVals = evalSeries.map(x => x.fluctStd);
                    const spatialStdMonotonic = hasSpatialFluct && isMonotonicSeries(spatialStdVals, fMax);
                    const probeMonotonic = isMonotonicSeries(bestProbeVals, bestProbeAll.std);
                    const probeMeanDriftNorm = Math.abs(pH2.mean - pH1.mean) / bestProbeAll.std;

                    if (
                        evalSeries.length >= 6 &&
                        meanCrossings >= 4 &&
                        !growingFluctuations &&
                        !probeMonotonic &&
                        !spatialStdMonotonic &&
                        probeStdDrift !== undefined && probeStdDrift <= periodicTol &&
                        probeMeanDriftNorm <= 0.35 &&
                        (!hasSpatialFluct || (fluctStdDrift !== undefined && fluctStdDrift <= periodicTol))
                    ) {
                        secondOrderStationary = true;
                        // Distinguish coherent periodicity from stationary broadband/white noise via lag autocorrelation peak
                        if (maxAutocorrPeak >= 0.5) {
                            periodicConfirmed = true;
                        }
                    }
                }
            }

            const fieldSteady = Number.isFinite(windowDiff.relL2Delta)
                && windowDiff.relL2Delta <= steadyStateTol
                && !growingFluctuations;

            const regime: 'steady' | 'periodic' | 'stationary' | 'transient' = fieldSteady
                ? 'steady'
                : (periodicConfirmed ? 'periodic' : (secondOrderStationary ? 'stationary' : 'transient'));

            steadyState = {
                converged: fieldSteady || secondOrderStationary,
                regime,
                tol: steadyStateTol,
                periodicTol,
                checkpoints: scalarSeries.length,
                windowSteps: Math.max(1, endTick - prevTick),
                windowRelL2Delta: windowDiff.relL2Delta,
                windowMaxDelta: windowDiff.maxDelta,
                horizonSteps: stepsExecuted,
                horizonRelL2Delta: horizonDiff.relL2Delta,
                horizonMaxDelta: horizonDiff.maxDelta,
                startAvg: initialAvg,
                endAvg: stats.avg,
                relAvgDelta,
                growingFluctuations,
                meanCrossings,
                ...(maxAutocorrPeak !== undefined ? { maxAutocorrPeak } : {}),
                ...(fluctStdDrift !== undefined ? { fluctStdDrift } : {}),
                ...(probeStdDrift !== undefined ? { probeStdDrift } : {})
            };
        }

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
            ...(steadyState ? { steadyState } : {}),
            ...(conservation ? { conservation } : {}),
            ...(convergence ? { convergence } : {})
        };
    }
}
