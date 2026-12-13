import { IVirtualGrid, IBoundarySynchronizer, ChunkId } from './VirtualGrid';
import { MasterBuffer } from '../memory/MasterBuffer';
import { ParityManager } from '../infrastructure/ParityManager';
import { IGpuContext, BoundarySide } from '../infrastructure/types';

interface SyncTask {
    stage: 0 | 1 | 2;
    srcChunk: number; dstChunk: number;
    srcOffset: number; dstOffset: number;
    countInner: number; strideInner: number;
    countOuter: number; strideOuter: number;
    factor: number; bias: number;
}

interface SyncFaceTarget {
    faceName?: string;
    slot: number;
    component: number;
}

interface StageDispatch {
    sameBuffer: boolean;
    bindGroup: GPUBindGroup;
    batchBuf: GPUBuffer;
    taskCount: number;
}

const MAX_DISPATCH_X = 65535;
const AXIAL_FACES: Array<{ face: 'left' | 'right' | 'top' | 'bottom' | 'front' | 'back'; dx: number; dy: number; dz: number; stage: 0 | 1 | 2 }> = [
    { face: 'left',   dx: -1, dy:  0, dz:  0, stage: 0 },
    { face: 'right',  dx:  1, dy:  0, dz:  0, stage: 0 },
    { face: 'top',    dx:  0, dy: -1, dz:  0, stage: 1 },
    { face: 'bottom', dx:  0, dy:  1, dz:  0, stage: 1 },
    { face: 'front',  dx:  0, dy:  0, dz: -1, stage: 2 },
    { face: 'back',   dx:  0, dy:  0, dz:  1, stage: 2 }
];

const buildSyncWgsl = (sharded: boolean): string => `
struct SyncParams {
    srcOffset: u32, dstOffset: u32, countInner: u32, strideInner: u32,
    countOuter: u32, strideOuter: u32, factor: f32, bias: f32,
};
${sharded
    ? `@group(0) @binding(0) var<storage, read> srcData: array<f32>;\n@group(0) @binding(1) var<storage, read_write> dstData: array<f32>;`
    : `@group(0) @binding(0) var<storage, read_write> data: array<f32>;`}
@group(0) @binding(2) var<storage, read> batch: array<SyncParams>;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wg: vec3<u32>) {
    let idx = wg.y * ${MAX_DISPATCH_X}u + wg.x;
    if (idx >= arrayLength(&batch)) { return; }
    let p = batch[idx];
    let total = p.countInner * p.countOuter;
    for (var i = lid.x; i < total; i = i + 64u) {
        let delta = (i / p.countInner) * p.strideOuter + (i % p.countInner) * p.strideInner;
        ${sharded ? 'dstData' : 'data'}[p.dstOffset + delta] = ${sharded ? 'srcData' : 'data'}[p.srcOffset + delta] * p.factor + p.bias;
    }
}`;

export class GpuBoundarySynchronizer implements IBoundarySynchronizer {
    private device: GPUDevice;
    private pipeline?: GPUComputePipeline;
    private shardedPipeline?: GPUComputePipeline;
    private stagePlans: Map<string, StageDispatch[][]> = new Map();
    private cachedTopologyKey: string = '';
    private cachedDataBuffer?: GPUBuffer;

    constructor(private context: IGpuContext) {
        if (!context || !context.isInitialized) throw new Error('GpuBoundarySynchronizer: Valid IGpuContext must be provided.');
        this.device = context.device;
    }

    private get batchBuffer(): GPUBuffer | undefined {
        for (const stages of this.stagePlans.values()) {
            for (const list of stages) if (list.length > 0) return list[0].batchBuf;
        }
        return undefined;
    }

    private ensureInitialized(): void {
        if (this.pipeline || typeof this.device.createComputePipeline !== 'function') return;
        const mk = (sharded: boolean, label: string) => this.device.createComputePipeline({
            layout: 'auto', label,
            compute: { module: this.device.createShaderModule({ code: buildSyncWgsl(sharded), label: `${label}_Shader` }), entryPoint: 'main' }
        });
        this.pipeline = mk(false, 'GpuBoundarySynchronizer_Pipeline');
        this.shardedPipeline = mk(true, 'GpuBoundarySynchronizer_ShardedPipeline');
    }

    private uploadTasks(tasks: SyncTask[], label: string): GPUBuffer {
        const buf = this.device.createBuffer({
            size: Math.ceil((tasks.length * 32) / 256) * 256,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, label
        });
        const raw = new ArrayBuffer(tasks.length * 32);
        const u32 = new Uint32Array(raw), f32 = new Float32Array(raw);
        for (let i = 0; i < tasks.length; i++) {
            const t = tasks[i], b = i * 8;
            u32[b] = t.srcOffset; u32[b + 1] = t.dstOffset; u32[b + 2] = t.countInner; u32[b + 3] = t.strideInner;
            u32[b + 4] = t.countOuter; u32[b + 5] = t.strideOuter; f32[b + 6] = t.factor; f32[b + 7] = t.bias;
        }
        this.device.queue.writeBuffer(buf, 0, u32);
        return buf;
    }

    public syncAll(vGrid: IVirtualGrid, buffer: MasterBuffer, parityManager: ParityManager, target: 'read' | 'write', encoder?: GPUCommandEncoder): void {
        this.ensureInitialized();
        if (!this.pipeline) return;
        const padding = vGrid.dataContract.ghostCells;
        if (padding === 0 || !vGrid.chunks?.length || !vGrid.dimensions) return;

        const fallbackSf = (buffer as any).strideFace || Math.pow(vGrid.dimensions.nx + 2 * padding, 2);
        const layout = buffer.layout || {
            strideRow: Math.floor(Math.sqrt(fallbackSf)), sliceSize: fallbackSf,
            strideFace: fallbackSf, strideChunkStandard: buffer.totalSlotsPerChunk * fallbackSf
        };

        const targets: SyncFaceTarget[] = [];
        for (const face of vGrid.dataContract.getFaceMappings()) {
            if (!face.requiresSync || (face.type || 'scalar').startsWith('atomic')) continue;
            const idx = parityManager.getFaceIndices(face.name);
            const base = target === 'read' ? idx.read : idx.write;
            for (let c = 0; c < (face.numComponents || 1); c++) targets.push({ faceName: face.name, slot: base + c, component: c });
        }
        if (targets.length === 0) return;

        const isSharded = buffer.storageMode === 'sharded';
        const topoKey = `${isSharded ? 'S' : 'P'}_${vGrid.chunks.length}_${vGrid.dimensions.nx}_${vGrid.dimensions.ny}_${vGrid.dimensions.nz}_${padding}_${layout.strideRow}_${layout.sliceSize}_${layout.strideFace}_${layout.strideChunkStandard}_${JSON.stringify(vGrid.config?.boundaries || {})}`;
        if (topoKey !== this.cachedTopologyKey || buffer.gpuBuffer !== this.cachedDataBuffer) {
            this.clearBatchCaches();
            this.cachedTopologyKey = topoKey;
            this.cachedDataBuffer = buffer.gpuBuffer;
        }

        const slotKey = targets.map(t => `${t.faceName || ''}:${t.slot}:${t.component}`).join(',');
        let stages = this.stagePlans.get(slotKey);
        if (!stages) {
            const allTasks = this.buildSyncTasks(vGrid, layout, padding, targets, isSharded);
            stages = [[], [], []];
            for (const stageIdx of [0, 1, 2] as const) {
                const stTasks = allTasks.filter(t => t.stage === stageIdx);
                if (stTasks.length === 0) continue;

                if (isSharded) {
                    const grouped = new Map<string, SyncTask[]>();
                    for (const t of stTasks) {
                        const k = `${t.srcChunk}_${t.dstChunk}`;
                        (grouped.get(k) || (grouped.set(k, []), grouped.get(k)!)).push(t);
                    }
                    const dispatches: StageDispatch[] = [];
                    for (const [k, tasks] of grouped) {
                        const same = tasks[0].srcChunk === tasks[0].dstChunk;
                        const batchBuf = this.uploadTasks(tasks, `halo_s${stageIdx}_${slotKey}_${k}`);
                        const dstBuf = buffer.getChunkBuffer(tasks[0].dstChunk).buffer;
                        const bindGroup = same
                            ? this.device.createBindGroup({ layout: this.pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: dstBuf } }, { binding: 2, resource: { buffer: batchBuf } }] })
                            : this.device.createBindGroup({ layout: this.shardedPipeline!.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: buffer.getChunkBuffer(tasks[0].srcChunk).buffer } }, { binding: 1, resource: { buffer: dstBuf } }, { binding: 2, resource: { buffer: batchBuf } }] });
                        dispatches.push({ sameBuffer: same, bindGroup, batchBuf, taskCount: tasks.length });
                    }
                    // Group by pipeline type to minimize setPipeline switches within the pass
                    dispatches.sort((a, b) => Number(b.sameBuffer) - Number(a.sameBuffer));
                    stages[stageIdx] = dispatches;
                } else {
                    const batchBuf = this.uploadTasks(stTasks, `halo_s${stageIdx}_${slotKey}`);
                    const bindGroup = this.device.createBindGroup({
                        layout: this.pipeline.getBindGroupLayout(0),
                        entries: [{ binding: 0, resource: { buffer: buffer.gpuBuffer } }, { binding: 2, resource: { buffer: batchBuf } }]
                    });
                    stages[stageIdx].push({ sameBuffer: true, bindGroup, batchBuf, taskCount: stTasks.length });
                }
            }
            this.stagePlans.set(slotKey, stages);
        }

        const nonEmpty = stages.filter(s => s.length > 0);
        if (nonEmpty.length === 0) return;

        const enc = encoder || this.device.createCommandEncoder({ label: 'halo_sync_encoder' });
        for (let sIdx = 0; sIdx < nonEmpty.length; sIdx++) {
            const pass = enc.beginComputePass({ label: `halo_sync_${slotKey}_s${sIdx}` });
            let activePipe: GPUComputePipeline | null = null;
            for (const b of nonEmpty[sIdx]) {
                const pipe = b.sameBuffer ? this.pipeline : this.shardedPipeline!;
                if (pipe !== activePipe) { pass.setPipeline(pipe); activePipe = pipe; }
                pass.setBindGroup(0, b.bindGroup);
                pass.dispatchWorkgroups(Math.min(MAX_DISPATCH_X, b.taskCount), Math.ceil(b.taskCount / MAX_DISPATCH_X), 1);
            }
            pass.end();
        }
        if (!encoder) this.device.queue.submit([enc.finish()]);
    }

    /**
     * Unified sequential axial halo exchange (X -> Y -> Z):
     *   Stage 0 (X): all X joints, X periodic (incl. per-face), and X physical BCs over interior Y, Z.
     *   Stage 1 (Y): all Y joints, Y periodic (incl. per-face), and Y physical BCs over fullX = [0..nx+2*pad),
     *                automatically propagating all X ghosts into all 4 XY corners for ANY mixed BC combination.
     *   Stage 2 (Z): in 3D, all Z transfers over fullXY = [0..nx+2*pad) x [0..ny+2*pad),
     *                automatically propagating XY ghosts & corners into all 12 edges and 8 3D corners.
     */
    private buildSyncTasks(
        vGrid: IVirtualGrid,
        layout: { strideRow: number; sliceSize: number; strideFace: number; strideChunkStandard: number },
        pad: number,
        targets: Array<number | SyncFaceTarget>,
        sharded: boolean = false
    ): SyncTask[] {
        const tasks: SyncTask[] = [];
        const { strideRow: sr, sliceSize: ss, strideFace: sf, strideChunkStandard: sc } = layout;
        const list: SyncFaceTarget[] = targets.map(t => typeof t === 'number' ? { slot: t, component: 0 } : t);
        const is3D = vGrid.dimensions.nz > 1;
        const bounds: Record<string, any> = vGrid.config?.boundaries || {};
        const { x: cxCount, y: cyCount, z: czCountRaw } = vGrid.chunkLayout || { x: 1, y: 1, z: 1 };
        const czCount = czCountRaw || 1;
        const idxById = new Map(vGrid.chunks.map((c, i) => [c.id, i]));
        const wrap = (v: number, m: number) => (v + m) % m;

        const sideFor = (faceName: string | undefined, side: string): BoundarySide => {
            const fb = faceName ? bounds.faces?.[faceName] : undefined;
            return fb?.[side] || fb?.all || bounds[side] || bounds.all || { role: 'wall' };
        };
        const sideVal = (s: BoundarySide | undefined, c: number) =>
            !s || s.value === undefined ? 0 : (Array.isArray(s.value) ? (s.value[c] ?? s.value[0] ?? 0) : s.value);

        const activeFaces = is3D ? AXIAL_FACES : AXIAL_FACES.slice(0, 4);

        for (let i = 0; i < vGrid.chunks.length; i++) {
            const ch = vGrid.chunks[i];
            const myBase = sharded ? 0 : i * sc;
            const myNx = ch.localDimensions?.nx ?? Math.floor(vGrid.dimensions.nx / cxCount);
            const myNy = ch.localDimensions?.ny ?? Math.floor(vGrid.dimensions.ny / cyCount);
            const myNz = is3D ? (ch.localDimensions?.nz ?? Math.floor(vGrid.dimensions.nz / czCount)) : 1;
            const fullX = myNx + 2 * pad;
            const fullY = myNy + 2 * pad;
            const zInt = is3D ? pad : 0;
            const zLen = is3D ? myNz : 1;

            for (const { face, dx, dy, dz, stage } of activeFaces) {
                const ncx = ch.x + dx, ncy = ch.y + dy, ncz = (ch.z || 0) + dz;
                const isInternalJoint = ncx >= 0 && ncx < cxCount && ncy >= 0 && ncy < cyCount && ncz >= 0 && ncz < czCount;
                const nDir = dx || dy || dz;
                const nExt = dx ? myNx : dy ? myNy : myNz;

                const planeOff = (n: number) =>
                    dz ? (n * ss)
                    : dy ? (zInt * ss + n * sr)
                    : (zInt * ss + pad * sr + n);
                const countInner = dz ? fullX : dy ? fullX : myNy;
                const strideInner = dz || dy ? 1 : sr;
                const countOuter = dz ? fullY : zLen;
                const strideOuter = dz ? sr : ss;

                for (const { faceName, slot, component } of list) {
                    const mF = myBase + slot * sf;
                    const side = isInternalJoint ? undefined : sideFor(faceName, face);
                    const isPeriodic = !isInternalJoint && side!.role === 'periodic';

                    if (isInternalJoint || isPeriodic) {
                        const nbId = ChunkId.from(wrap(ncx, cxCount), wrap(ncy, cyCount), wrap(ncz, czCount));
                        const nbIdx = idxById.get(nbId);
                        if (nbIdx === undefined) continue;
                        const nb = vGrid.chunks[nbIdx];
                        const theirBase = sharded ? 0 : nbIdx * sc;
                        const tF = theirBase + slot * sf;
                        const nbExt = dx ? (nb.localDimensions?.nx ?? myNx)
                            : dy ? (nb.localDimensions?.ny ?? myNy)
                            : (nb.localDimensions?.nz ?? myNz);

                        for (let k = 0; k < pad; k++) {
                            const srcN = nDir < 0 ? (nbExt + k) : (pad + k);
                            const dstN = nDir < 0 ? k : (nExt + pad + k);
                            tasks.push({
                                stage, srcChunk: nbIdx, dstChunk: i,
                                srcOffset: tF + planeOff(srcN), dstOffset: mF + planeOff(dstN),
                                countInner, strideInner, countOuter, strideOuter,
                                factor: 1.0, bias: 0.0
                            });
                        }
                        continue;
                    }

                    // Physical outer domain boundary condition
                    const role = side!.role || 'wall';
                    const val = sideVal(side, component);
                    for (let k = 0; k < pad; k++) {
                        const dstN = nDir < 0 ? pad - 1 - k : nExt + pad + k;
                        const edgeN = nDir < 0 ? pad : nExt + pad - 1;
                        const mirrorN = nDir < 0 ? Math.min(nExt + pad - 1, pad + k) : Math.max(pad, nExt + pad - 1 - k);

                        let srcN = edgeN, factor = 1.0, bias = 0.0;
                        if (role === 'dirichlet' || role === 'inflow' || role === 'moving_wall') { srcN = dstN; factor = 0.0; bias = val; }
                        else if (role === 'neumann') { bias = (k + 1) * val; }
                        else if (role === 'outflow' || role === 'clamped') { /* edge copy */ }
                        else if (role === 'symmetry') { srcN = mirrorN; factor = side!.factor ?? 1.0; }
                        else if (role === 'absorbing') { factor = side!.factor ?? 0.0; bias = val; }
                        else { srcN = mirrorN; factor = side!.factor ?? -1.0; bias = 2.0 * val; }

                        tasks.push({
                            stage, srcChunk: i, dstChunk: i,
                            srcOffset: mF + planeOff(srcN), dstOffset: mF + planeOff(dstN),
                            countInner, strideInner, countOuter, strideOuter,
                            factor, bias
                        });
                    }
                }
            }
        }
        return tasks;
    }

    private clearBatchCaches(): void {
        for (const stages of this.stagePlans.values()) {
            for (const list of stages) for (const b of list) b.batchBuf.destroy();
        }
        this.stagePlans.clear();
    }

    public destroy(): void {
        this.clearBatchCaches();
        this.cachedTopologyKey = '';
        this.cachedDataBuffer = undefined;
        this.pipeline = undefined;
        this.shardedPipeline = undefined;
    }
}
