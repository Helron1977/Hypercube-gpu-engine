import { IVirtualGrid, IBoundarySynchronizer, faceToDelta } from './VirtualGrid';
import { MasterBuffer } from '../memory/MasterBuffer';
import { ParityManager } from '../infrastructure/ParityManager';
import { IGpuContext, BoundarySide } from '../infrastructure/types';

interface SyncTask {
    srcChunk: number; dstChunk: number;
    srcOffset: number; dstOffset: number;
    countInner: number; strideInner: number;
    countOuter: number; strideOuter: number;
    factor: number; bias: number;
}

interface ShardedPairBatch {
    sameBuffer: boolean;
    bindGroup: GPUBindGroup;
    batchBuf: GPUBuffer;
    taskCount: number;
}

const MAX_DISPATCH_X = 65535;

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
    private batchBuffers: Map<string, GPUBuffer> = new Map();
    private batchBindGroups: Map<string, GPUBindGroup> = new Map();
    private batchTaskCounts: Map<string, number> = new Map();
    private shardedBatches: Map<string, ShardedPairBatch[]> = new Map();
    private cachedTopologyKey: string = '';
    private cachedDataBuffer?: GPUBuffer;

    constructor(private context: IGpuContext) {
        if (!context || !context.isInitialized) throw new Error('GpuBoundarySynchronizer: Valid IGpuContext must be provided.');
        this.device = context.device;
    }

    private get batchBuffer(): GPUBuffer | undefined {
        const vals = Array.from(this.batchBuffers.values());
        return vals.length > 0 ? vals[vals.length - 1] : undefined;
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

        const targets: { slot: number; component: number }[] = [];
        for (const face of vGrid.dataContract.getFaceMappings()) {
            if (!face.requiresSync || (face.type || 'scalar').startsWith('atomic')) continue;
            const idx = parityManager.getFaceIndices(face.name);
            const base = target === 'read' ? idx.read : idx.write;
            for (let c = 0; c < (face.numComponents || 1); c++) targets.push({ slot: base + c, component: c });
        }
        if (targets.length === 0) return;

        const isSharded = buffer.storageMode === 'sharded';
        const topoKey = `${isSharded ? 'S' : 'P'}_${vGrid.chunks.length}_${vGrid.dimensions.nx}_${vGrid.dimensions.ny}_${vGrid.dimensions.nz}_${padding}_${layout.strideRow}_${layout.sliceSize}_${layout.strideFace}_${layout.strideChunkStandard}_${JSON.stringify(vGrid.config?.boundaries || {})}`;
        if (topoKey !== this.cachedTopologyKey || buffer.gpuBuffer !== this.cachedDataBuffer) {
            this.clearBatchCaches();
            this.cachedTopologyKey = topoKey;
            this.cachedDataBuffer = buffer.gpuBuffer;
        }

        const slotKey = targets.map(t => `${t.slot}:${t.component}`).join(',');
        if (isSharded) {
            let pairs = this.shardedBatches.get(slotKey);
            if (!pairs) {
                const grouped = new Map<string, SyncTask[]>();
                for (const t of this.buildSyncTasks(vGrid, layout, padding, targets, true)) {
                    const k = `${t.srcChunk}_${t.dstChunk}`;
                    (grouped.get(k) || (grouped.set(k, []), grouped.get(k)!)).push(t);
                }
                pairs = [];
                for (const [k, tasks] of grouped) {
                    const same = tasks[0].srcChunk === tasks[0].dstChunk;
                    const batchBuf = this.uploadTasks(tasks, `halo_sharded_${slotKey}_${k}`);
                    const dstBuf = buffer.getChunkBuffer(tasks[0].dstChunk).buffer;
                    const bindGroup = same
                        ? this.device.createBindGroup({ layout: this.pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: dstBuf } }, { binding: 2, resource: { buffer: batchBuf } }] })
                        : this.device.createBindGroup({ layout: this.shardedPipeline!.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: buffer.getChunkBuffer(tasks[0].srcChunk).buffer } }, { binding: 1, resource: { buffer: dstBuf } }, { binding: 2, resource: { buffer: batchBuf } }] });
                    pairs.push({ sameBuffer: same, bindGroup, batchBuf, taskCount: tasks.length });
                }
                this.shardedBatches.set(slotKey, pairs);
            }
            if (pairs.length === 0) return;
            const enc = encoder || this.device.createCommandEncoder({ label: 'halo_sharded_encoder' });
            const pass = enc.beginComputePass({ label: `halo_sharded_${slotKey}` });
            for (const b of pairs) {
                pass.setPipeline(b.sameBuffer ? this.pipeline : this.shardedPipeline!);
                pass.setBindGroup(0, b.bindGroup);
                pass.dispatchWorkgroups(Math.min(MAX_DISPATCH_X, b.taskCount), Math.ceil(b.taskCount / MAX_DISPATCH_X), 1);
            }
            pass.end();
            if (!encoder) this.device.queue.submit([enc.finish()]);
            return;
        }

        let bg = this.batchBindGroups.get(slotKey);
        let count = this.batchTaskCounts.get(slotKey);
        if (!bg || count === undefined) {
            const tasks = this.buildSyncTasks(vGrid, layout, padding, targets, false);
            count = tasks.length;
            this.batchTaskCounts.set(slotKey, count);
            if (count === 0) return;
            const batchBuf = this.uploadTasks(tasks, `halo_batch_${slotKey}`);
            bg = this.device.createBindGroup({
                layout: this.pipeline.getBindGroupLayout(0),
                entries: [{ binding: 0, resource: { buffer: buffer.gpuBuffer } }, { binding: 2, resource: { buffer: batchBuf } }]
            });
            this.batchBuffers.set(slotKey, batchBuf);
            this.batchBindGroups.set(slotKey, bg);
        }
        if (count === 0) return;
        const enc = encoder || this.device.createCommandEncoder({ label: 'halo_sync_encoder' });
        const pass = enc.beginComputePass({ label: `halo_sync_${slotKey}` });
        pass.setPipeline(this.pipeline);
        pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.min(MAX_DISPATCH_X, count), Math.ceil(count / MAX_DISPATCH_X), 1);
        pass.end();
        if (!encoder) this.device.queue.submit([enc.finish()]);
    }

    private buildSyncTasks(
        vGrid: IVirtualGrid,
        layout: { strideRow: number; sliceSize: number; strideFace: number; strideChunkStandard: number },
        pad: number,
        targets: Array<number | { slot: number; component: number }>,
        sharded: boolean
    ): SyncTask[] {
        const tasks: SyncTask[] = [];
        const { strideRow: sr, sliceSize: ss, strideFace: sf, strideChunkStandard: sc } = layout;
        const list = targets.map(t => typeof t === 'number' ? { slot: t, component: 0 } : t);
        const is3D = vGrid.dimensions.nz > 1;
        const bounds = (vGrid.config?.boundaries || {}) as Record<string, BoundarySide | undefined>;
        const idxById = new Map(vGrid.chunks.map((c, i) => [c.id, i]));

        const range = (dir: number, my: number, nb: number, active: boolean) =>
            !active ? { src: 0, dst: 0, len: 1 }
                : dir === 0 ? { src: pad, dst: pad, len: my }
                : dir < 0 ? { src: nb, dst: 0, len: pad }
                : { src: pad, dst: my + pad, len: pad };

        const sideVal = (s: BoundarySide | undefined, c: number) =>
            !s || s.value === undefined ? 0 : (Array.isArray(s.value) ? (s.value[c] ?? s.value[0] ?? 0) : s.value);

        for (let i = 0; i < vGrid.chunks.length; i++) {
            const ch = vGrid.chunks[i];
            const myBase = sharded ? 0 : i * sc;
            const myNx = ch.localDimensions?.nx ?? Math.floor(vGrid.dimensions.nx / vGrid.chunkLayout.x);
            const myNy = ch.localDimensions?.ny ?? Math.floor(vGrid.dimensions.ny / vGrid.chunkLayout.y);
            const myNz = is3D ? (ch.localDimensions?.nz ?? Math.floor(vGrid.dimensions.nz / vGrid.chunkLayout.z)) : 1;

            for (const joint of ch.joints) {
                const [dx, dy, dz] = faceToDelta(joint.face);
                if (!dx && !dy && !dz) continue;
                if (!is3D && dz !== 0) continue;

                if (joint.role === 'joint' && joint.neighborId) {
                    const nbIdx = idxById.get(joint.neighborId);
                    if (nbIdx === undefined) continue;
                    const nb = vGrid.chunks[nbIdx];
                    const theirBase = sharded ? 0 : nbIdx * sc;
                    const rx = range(dx, myNx, nb.localDimensions?.nx ?? myNx, true);
                    const ry = range(dy, myNy, nb.localDimensions?.ny ?? myNy, true);
                    const rz = range(dz, myNz, is3D ? (nb.localDimensions?.nz ?? myNz) : 1, is3D);

                    for (const { slot } of list) {
                        const mF = myBase + slot * sf, tF = theirBase + slot * sf;
                        const kLen = dz !== 0 ? rz.len : dy !== 0 ? ry.len : rx.len;
                        for (let k = 0; k < kLen; k++) {
                            const sOff = tF + (rz.src + (dz ? k : 0)) * ss + (ry.src + (!dz && dy ? k : 0)) * sr + (rx.src + (!dz && !dy ? k : 0));
                            const dOff = mF + (rz.dst + (dz ? k : 0)) * ss + (ry.dst + (!dz && dy ? k : 0)) * sr + (rx.dst + (!dz && !dy ? k : 0));
                            tasks.push({
                                srcChunk: nbIdx, dstChunk: i, srcOffset: sOff, dstOffset: dOff,
                                countInner: dz || dy ? rx.len : ry.len, strideInner: dz || dy ? 1 : sr,
                                countOuter: dz ? ry.len : rz.len, strideOuter: dz ? sr : ss,
                                factor: 1.0, bias: 0.0
                            });
                        }
                    }
                    continue;
                }

                if ((dx ? 1 : 0) + (dy ? 1 : 0) + (dz ? 1 : 0) !== 1) continue;
                const side: BoundarySide = bounds[joint.face] || bounds.all || { role: joint.role as any };
                const role = side.role || joint.role;
                const nDir = dx || dy || dz;
                const nExt = dx ? myNx : dy ? myNy : myNz;
                const zInt = is3D ? pad : 0, zLen = is3D ? myNz : 1;

                for (const { slot, component } of list) {
                    const mF = myBase + slot * sf;
                    const val = sideVal(side, component);
                    for (let k = 0; k < pad; k++) {
                        const dstN = nDir < 0 ? pad - 1 - k : nExt + pad + k;
                        const edgeN = nDir < 0 ? pad : nExt + pad - 1;
                        const mirrorN = nDir < 0 ? Math.min(nExt + pad - 1, pad + k) : Math.max(pad, nExt + pad - 1 - k);

                        let srcN = edgeN, factor = 1.0, bias = 0.0;
                        if (role === 'dirichlet' || role === 'inflow' || role === 'moving_wall') { srcN = dstN; factor = 0.0; bias = val; }
                        else if (role === 'neumann') { bias = (k + 1) * val; }
                        else if (role === 'outflow' || role === 'clamped') { /* edge copy */ }
                        else if (role === 'symmetry') { srcN = mirrorN; factor = side.factor ?? 1.0; }
                        else if (role === 'absorbing') { factor = side.factor ?? 0.0; bias = val; }
                        else { srcN = mirrorN; factor = side.factor ?? -1.0; bias = 2.0 * val; }

                        const planeOff = (n: number) => dz ? (n * ss + pad * sr + pad) : dy ? (zInt * ss + n * sr + pad) : (zInt * ss + pad * sr + n);
                        tasks.push({
                            srcChunk: i, dstChunk: i, srcOffset: mF + planeOff(srcN), dstOffset: mF + planeOff(dstN),
                            countInner: dz || dy ? myNx : myNy, strideInner: dz || dy ? 1 : sr,
                            countOuter: dz ? myNy : zLen, strideOuter: dz ? sr : ss, factor, bias
                        });
                    }
                }
            }
        }
        return tasks;
    }

    private clearBatchCaches(): void {
        for (const buf of this.batchBuffers.values()) buf.destroy();
        this.batchBuffers.clear();
        this.batchBindGroups.clear();
        this.batchTaskCounts.clear();
        for (const list of this.shardedBatches.values()) for (const b of list) b.batchBuf.destroy();
        this.shardedBatches.clear();
    }

    public destroy(): void {
        this.clearBatchCaches();
        this.cachedTopologyKey = '';
        this.cachedDataBuffer = undefined;
        this.pipeline = undefined;
        this.shardedPipeline = undefined;
    }
}
