import { IVirtualGrid, IBoundarySynchronizer, JointDescriptor } from './GridAbstractions';
import { MasterBuffer } from '../memory/MasterBuffer';
import { ParityManager } from '../infrastructure/ParityManager';
import { IGpuContext } from '../gpu/IGpuContext';
import { BoundarySide } from '../infrastructure/types';

interface SyncTask {
    srcChunk: number;
    dstChunk: number;
    srcOffset: number;
    dstOffset: number;
    countInner: number;
    strideInner: number;
    countOuter: number;
    strideOuter: number;
    factor: number;
    bias: number;
}

interface SyncFaceTarget {
    slot: number;
    component: number;
}

interface ShardedPairBatch {
    sameBuffer: boolean;
    bindGroup: GPUBindGroup;
    batchBuf: GPUBuffer;
    taskCount: number;
}

const MAX_DISPATCH_X = 65535;

const FACE_DIR_MAP: Record<JointDescriptor['face'], [number, number, number]> = {
    'left': [-1, 0, 0],
    'right': [1, 0, 0],
    'top': [0, -1, 0],
    'bottom': [0, 1, 0],
    'front': [0, 0, -1],
    'back': [0, 0, 1],
    'top-left': [-1, -1, 0],
    'top-right': [1, -1, 0],
    'bottom-left': [-1, 1, 0],
    'bottom-right': [1, 1, 0],
    'front-left': [-1, 0, -1],
    'front-right': [1, 0, -1],
    'front-top': [0, -1, -1],
    'front-bottom': [0, 1, -1],
    'back-left': [-1, 0, 1],
    'back-right': [1, 0, 1],
    'back-top': [0, -1, 1],
    'back-bottom': [0, 1, 1],
    'front-top-left': [-1, -1, -1],
    'front-top-right': [1, -1, -1],
    'front-bottom-left': [-1, 1, -1],
    'front-bottom-right': [1, 1, -1],
    'back-top-left': [-1, -1, 1],
    'back-top-right': [1, -1, 1],
    'back-bottom-left': [-1, 1, 1],
    'back-bottom-right': [1, 1, 1]
};

/**
 * Synchronizes 2D and 3D chunk halos, 1-chunk periodic self-wraps, AND physical
 * ghost-cell boundary conditions in both Packed (single GPUBuffer) and Sharded
 * (1 GPUBuffer per chunk) storage modes.
 */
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
        if (!context || !context.isInitialized) {
            throw new Error("GpuBoundarySynchronizer: Valid IGpuContext must be provided.");
        }
        this.device = context.device;
    }

    /** Backwards-compatible accessor to the most recently cached batch buffer. */
    private get batchBuffer(): GPUBuffer | undefined {
        const values = Array.from(this.batchBuffers.values());
        return values.length > 0 ? values[values.length - 1] : undefined;
    }

    private ensureInitialized(): void {
        if (this.pipeline) return;
        if (typeof this.device.createComputePipeline !== 'function') return;

        const singleBufWgsl = `
            struct SyncParams {
                srcOffset: u32,
                dstOffset: u32,
                countInner: u32,
                strideInner: u32,
                countOuter: u32,
                strideOuter: u32,
                factor: f32,
                bias: f32,
            };
            @group(0) @binding(0) var<storage, read_write> data: array<f32>;
            @group(0) @binding(2) var<storage, read> batch: array<SyncParams>;
            @compute @workgroup_size(64)
            fn main(@builtin(local_invocation_id) local_id: vec3<u32>, @builtin(workgroup_id) wg_id: vec3<u32>) {
                let taskIdx = wg_id.y * ${MAX_DISPATCH_X}u + wg_id.x;
                if (taskIdx >= arrayLength(&batch)) { return; }
                let p = batch[taskIdx];
                let total = p.countInner * p.countOuter;
                for (var i = local_id.x; i < total; i = i + 64u) {
                    let outer = i / p.countInner;
                    let inner = i % p.countInner;
                    let delta = outer * p.strideOuter + inner * p.strideInner;
                    data[p.dstOffset + delta] = data[p.srcOffset + delta] * p.factor + p.bias;
                }
            }
        `;
        const module = this.device.createShaderModule({ code: singleBufWgsl, label: 'GpuBoundarySynchronizer_Shader' });
        this.pipeline = this.device.createComputePipeline({
            layout: 'auto',
            compute: { module, entryPoint: 'main' },
            label: 'GpuBoundarySynchronizer_Pipeline'
        });

        const shardedWgsl = `
            struct SyncParams {
                srcOffset: u32,
                dstOffset: u32,
                countInner: u32,
                strideInner: u32,
                countOuter: u32,
                strideOuter: u32,
                factor: f32,
                bias: f32,
            };
            @group(0) @binding(0) var<storage, read> srcData: array<f32>;
            @group(0) @binding(1) var<storage, read_write> dstData: array<f32>;
            @group(0) @binding(2) var<storage, read> batch: array<SyncParams>;
            @compute @workgroup_size(64)
            fn main(@builtin(local_invocation_id) local_id: vec3<u32>, @builtin(workgroup_id) wg_id: vec3<u32>) {
                let taskIdx = wg_id.y * ${MAX_DISPATCH_X}u + wg_id.x;
                if (taskIdx >= arrayLength(&batch)) { return; }
                let p = batch[taskIdx];
                let total = p.countInner * p.countOuter;
                for (var i = local_id.x; i < total; i = i + 64u) {
                    let outer = i / p.countInner;
                    let inner = i % p.countInner;
                    let delta = outer * p.strideOuter + inner * p.strideInner;
                    dstData[p.dstOffset + delta] = srcData[p.srcOffset + delta] * p.factor + p.bias;
                }
            }
        `;
        const shardedMod = this.device.createShaderModule({ code: shardedWgsl, label: 'GpuBoundarySynchronizer_ShardedShader' });
        this.shardedPipeline = this.device.createComputePipeline({
            layout: 'auto',
            compute: { module: shardedMod, entryPoint: 'main' },
            label: 'GpuBoundarySynchronizer_ShardedPipeline'
        });
    }

    private uploadTasks(tasks: SyncTask[], label: string): GPUBuffer {
        const bytesPerTask = 32; // 6 x u32 + 2 x f32
        const batchSize = Math.ceil((tasks.length * bytesPerTask) / 256) * 256;
        const batchBuf = this.device.createBuffer({
            size: batchSize,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
            label
        });

        const raw = new ArrayBuffer(tasks.length * bytesPerTask);
        const u32 = new Uint32Array(raw);
        const f32 = new Float32Array(raw);
        for (let i = 0; i < tasks.length; i++) {
            const t = tasks[i];
            const base = i * 8;
            u32[base + 0] = t.srcOffset;
            u32[base + 1] = t.dstOffset;
            u32[base + 2] = t.countInner;
            u32[base + 3] = t.strideInner;
            u32[base + 4] = t.countOuter;
            u32[base + 5] = t.strideOuter;
            f32[base + 6] = t.factor;
            f32[base + 7] = t.bias;
        }
        this.device.queue.writeBuffer(batchBuf, 0, u32);
        return batchBuf;
    }

    public syncAll(
        vGrid: IVirtualGrid,
        buffer: MasterBuffer,
        parityManager: ParityManager,
        target: 'read' | 'write',
        encoder?: GPUCommandEncoder
    ): void {
        this.ensureInitialized();
        if (!this.pipeline) return;

        const gpuBuffer = buffer.gpuBuffer;
        const dataContract = vGrid.dataContract;
        const padding = dataContract.ghostCells;
        if (padding === 0 || !vGrid.chunks || vGrid.chunks.length === 0 || !vGrid.dimensions) return;

        const layout = buffer.layout || {
            strideRow: Math.floor(Math.sqrt((buffer as any).strideFace || Math.pow(vGrid.dimensions.nx + 2 * padding, 2))),
            sliceSize: (buffer as any).strideFace || Math.pow(vGrid.dimensions.nx + 2 * padding, 2),
            strideFace: (buffer as any).strideFace || Math.pow(vGrid.dimensions.nx + 2 * padding, 3),
            strideChunkStandard: buffer.totalSlotsPerChunk * ((buffer as any).strideFace || Math.pow(vGrid.dimensions.nx + 2 * padding, 3))
        };

        const faceMappings = dataContract.getFaceMappings();
        const syncTargets: SyncFaceTarget[] = [];

        for (const face of faceMappings) {
            if (!face.requiresSync) continue;
            if ((face.type || 'scalar').startsWith('atomic')) continue;

            const indices = parityManager.getFaceIndices(face.name);
            const baseSlot = target === 'read' ? indices.read : indices.write;
            const numComp = face.numComponents || 1;
            for (let c = 0; c < numComp; c++) {
                syncTargets.push({ slot: baseSlot + c, component: c });
            }
        }

        if (syncTargets.length === 0) return;

        const isSharded = buffer.storageMode === 'sharded';
        const boundariesKey = JSON.stringify(vGrid.config?.boundaries || {});
        const topologyKey = `${isSharded ? 'S' : 'P'}_${vGrid.chunks.length}_${vGrid.dimensions.nx}_${vGrid.dimensions.ny}_${vGrid.dimensions.nz}_${padding}_${layout.strideRow}_${layout.sliceSize}_${layout.strideFace}_${layout.strideChunkStandard}_${boundariesKey}`;
        if (topologyKey !== this.cachedTopologyKey || gpuBuffer !== this.cachedDataBuffer) {
            this.clearBatchCaches();
            this.cachedTopologyKey = topologyKey;
            this.cachedDataBuffer = gpuBuffer;
        }

        const slotKey = syncTargets.map(t => `${t.slot}:${t.component}`).join(',');

        // --- SHARDED MODE (1 GPUBuffer per chunk) ---
        if (isSharded) {
            let pairBatches = this.shardedBatches.get(slotKey);
            if (!pairBatches) {
                const allTasks = this.buildSyncTasks(vGrid, layout, padding, syncTargets, true);
                const grouped = new Map<string, SyncTask[]>();
                for (const t of allTasks) {
                    const pairKey = `${t.srcChunk}_${t.dstChunk}`;
                    let arr = grouped.get(pairKey);
                    if (!arr) { arr = []; grouped.set(pairKey, arr); }
                    arr.push(t);
                }

                pairBatches = [];
                for (const [pairKey, tasks] of grouped.entries()) {
                    const srcChunk = tasks[0].srcChunk;
                    const dstChunk = tasks[0].dstChunk;
                    const sameBuffer = srcChunk === dstChunk;
                    const batchBuf = this.uploadTasks(tasks, `halo_sharded_${slotKey}_${pairKey}`);
                    const dstSlice = buffer.getChunkBuffer(dstChunk);

                    let bindGroup: GPUBindGroup;
                    if (sameBuffer) {
                        bindGroup = this.device.createBindGroup({
                            layout: this.pipeline.getBindGroupLayout(0),
                            entries: [
                                { binding: 0, resource: { buffer: dstSlice.buffer } },
                                { binding: 2, resource: { buffer: batchBuf } }
                            ]
                        });
                    } else {
                        const srcSlice = buffer.getChunkBuffer(srcChunk);
                        bindGroup = this.device.createBindGroup({
                            layout: this.shardedPipeline!.getBindGroupLayout(0),
                            entries: [
                                { binding: 0, resource: { buffer: srcSlice.buffer } },
                                { binding: 1, resource: { buffer: dstSlice.buffer } },
                                { binding: 2, resource: { buffer: batchBuf } }
                            ]
                        });
                    }
                    pairBatches.push({ sameBuffer, bindGroup, batchBuf, taskCount: tasks.length });
                }
                this.shardedBatches.set(slotKey, pairBatches);
            }

            if (pairBatches.length === 0) return;

            const activeEncoder = encoder || this.device.createCommandEncoder({ label: 'halo_sharded_encoder' });
            const pass = activeEncoder.beginComputePass({ label: `halo_sharded_${slotKey}` });
            for (const b of pairBatches) {
                pass.setPipeline(b.sameBuffer ? this.pipeline : this.shardedPipeline!);
                pass.setBindGroup(0, b.bindGroup);
                pass.dispatchWorkgroups(Math.min(MAX_DISPATCH_X, b.taskCount), Math.ceil(b.taskCount / MAX_DISPATCH_X), 1);
            }
            pass.end();

            if (!encoder) {
                this.device.queue.submit([activeEncoder.finish()]);
            }
            return;
        }

        // --- PACKED MODE (single GPUBuffer) ---
        let bindGroup = this.batchBindGroups.get(slotKey);
        let taskCount = this.batchTaskCounts.get(slotKey);

        if (!bindGroup || taskCount === undefined) {
            const syncTasks = this.buildSyncTasks(vGrid, layout, padding, syncTargets, false);
            taskCount = syncTasks.length;
            this.batchTaskCounts.set(slotKey, taskCount);

            if (taskCount === 0) return;

            const batchBuf = this.uploadTasks(syncTasks, `halo_batch_${slotKey}`);

            bindGroup = this.device.createBindGroup({
                layout: this.pipeline.getBindGroupLayout(0),
                entries: [
                    { binding: 0, resource: { buffer: gpuBuffer } },
                    { binding: 2, resource: { buffer: batchBuf } }
                ]
            });

            this.batchBuffers.set(slotKey, batchBuf);
            this.batchBindGroups.set(slotKey, bindGroup);
        }

        if (taskCount === 0) return;

        const dispatchX = Math.min(MAX_DISPATCH_X, taskCount);
        const dispatchY = Math.ceil(taskCount / MAX_DISPATCH_X);

        const activeEncoder = encoder || this.device.createCommandEncoder({ label: 'halo_sync_encoder' });
        const pass = activeEncoder.beginComputePass({ label: `halo_sync_${slotKey}` });
        pass.setPipeline(this.pipeline);
        pass.setBindGroup(0, bindGroup);
        pass.dispatchWorkgroups(dispatchX, dispatchY, 1);
        pass.end();

        if (!encoder) {
            this.device.queue.submit([activeEncoder.finish()]);
        }
    }

    /**
     * Builds mathematically disjoint 2D-strided tasks for:
     * 1) Inter-chunk joints & periodic self-wraps (6 faces, 12 edges, 8 corners)
     * 2) Outer domain physical boundary conditions
     */
    private buildSyncTasks(
        vGrid: IVirtualGrid,
        layout: { strideRow: number; sliceSize: number; strideFace: number; strideChunkStandard: number },
        padding: number,
        syncFaceTargets: Array<number | SyncFaceTarget>,
        shardedLocalOffsets: boolean = false
    ): SyncTask[] {
        const syncTasks: SyncTask[] = [];
        const { strideRow, sliceSize, strideFace, strideChunkStandard } = layout;

        const targets: SyncFaceTarget[] = syncFaceTargets.map(t =>
            typeof t === 'number' ? { slot: t, component: 0 } : t
        );

        const is3D = vGrid.dimensions.nz > 1;
        const bounds = (vGrid.config?.boundaries || {}) as Record<string, BoundarySide | undefined>;
        const chunkIndexById = new Map<string, number>();
        for (let i = 0; i < vGrid.chunks.length; i++) {
            chunkIndexById.set(vGrid.chunks[i].id, i);
        }

        const axisRange = (
            dir: number,
            myExtent: number,
            neighborExtent: number,
            active: boolean
        ): { src: number; dst: number; len: number } => {
            if (!active) return { src: 0, dst: 0, len: 1 };
            if (dir === 0) return { src: padding, dst: padding, len: myExtent };
            if (dir < 0) return { src: neighborExtent, dst: 0, len: padding };
            return { src: padding, dst: myExtent + padding, len: padding };
        };

        const resolveValue = (side: BoundarySide | undefined, comp: number): number => {
            if (!side || side.value === undefined) return 0;
            if (Array.isArray(side.value)) return side.value[comp] ?? side.value[0] ?? 0;
            return side.value;
        };

        for (let i = 0; i < vGrid.chunks.length; i++) {
            const chunk = vGrid.chunks[i];
            const myBase = shardedLocalOffsets ? 0 : i * strideChunkStandard;
            const myNx = chunk.localDimensions?.nx ?? Math.floor(vGrid.dimensions.nx / vGrid.chunkLayout.x);
            const myNy = chunk.localDimensions?.ny ?? Math.floor(vGrid.dimensions.ny / vGrid.chunkLayout.y);
            const myNz = is3D ? (chunk.localDimensions?.nz ?? Math.floor(vGrid.dimensions.nz / vGrid.chunkLayout.z)) : 1;

            for (const joint of chunk.joints) {
                const dir = FACE_DIR_MAP[joint.face];
                if (!dir) continue;
                const [dx, dy, dz] = dir;
                if (!is3D && dz !== 0) continue;

                // CASE A: Inter-chunk joint or periodic wrap
                if (joint.role === 'joint' && joint.neighborId) {
                    const neighborIdx = chunkIndexById.get(joint.neighborId);
                    if (neighborIdx === undefined) continue;
                    const neighbor = vGrid.chunks[neighborIdx];
                    const theirBase = shardedLocalOffsets ? 0 : neighborIdx * strideChunkStandard;

                    const nbNx = neighbor.localDimensions?.nx ?? myNx;
                    const nbNy = neighbor.localDimensions?.ny ?? myNy;
                    const nbNz = is3D ? (neighbor.localDimensions?.nz ?? myNz) : 1;

                    const rx = axisRange(dx, myNx, nbNx, true);
                    const ry = axisRange(dy, myNy, nbNy, true);
                    const rz = axisRange(dz, myNz, nbNz, is3D);

                    for (const { slot } of targets) {
                        const mF = myBase + slot * strideFace;
                        const tF = theirBase + slot * strideFace;

                        if (dz !== 0) {
                            for (let kz = 0; kz < rz.len; kz++) {
                                syncTasks.push({
                                    srcChunk: neighborIdx, dstChunk: i,
                                    srcOffset: tF + (rz.src + kz) * sliceSize + ry.src * strideRow + rx.src,
                                    dstOffset: mF + (rz.dst + kz) * sliceSize + ry.dst * strideRow + rx.dst,
                                    countInner: rx.len, strideInner: 1,
                                    countOuter: ry.len, strideOuter: strideRow,
                                    factor: 1.0, bias: 0.0
                                });
                            }
                        } else if (dy !== 0) {
                            for (let ky = 0; ky < ry.len; ky++) {
                                syncTasks.push({
                                    srcChunk: neighborIdx, dstChunk: i,
                                    srcOffset: tF + rz.src * sliceSize + (ry.src + ky) * strideRow + rx.src,
                                    dstOffset: mF + rz.dst * sliceSize + (ry.dst + ky) * strideRow + rx.dst,
                                    countInner: rx.len, strideInner: 1,
                                    countOuter: rz.len, strideOuter: sliceSize,
                                    factor: 1.0, bias: 0.0
                                });
                            }
                        } else {
                            for (let kx = 0; kx < rx.len; kx++) {
                                syncTasks.push({
                                    srcChunk: neighborIdx, dstChunk: i,
                                    srcOffset: tF + rz.src * sliceSize + ry.src * strideRow + (rx.src + kx),
                                    dstOffset: mF + rz.dst * sliceSize + ry.dst * strideRow + (rx.dst + kx),
                                    countInner: ry.len, strideInner: strideRow,
                                    countOuter: rz.len, strideOuter: sliceSize,
                                    factor: 1.0, bias: 0.0
                                });
                            }
                        }
                    }
                    continue;
                }

                // CASE B: Outer domain physical boundary condition on primary face
                const activeAxes = (dx !== 0 ? 1 : 0) + (dy !== 0 ? 1 : 0) + (dz !== 0 ? 1 : 0);
                if (activeAxes !== 1) continue;

                const sideConfig: BoundarySide = bounds[joint.face] || bounds.all || { role: joint.role as any };
                const role = sideConfig.role || joint.role;

                const normalDir = dx !== 0 ? dx : (dy !== 0 ? dy : dz);
                const normalExtent = dx !== 0 ? myNx : (dy !== 0 ? myNy : myNz);

                for (const { slot, component } of targets) {
                    const mF = myBase + slot * strideFace;
                    const val = resolveValue(sideConfig, component);

                    for (let k = 0; k < padding; k++) {
                        const dstN = normalDir < 0 ? (padding - 1 - k) : (normalExtent + padding + k);
                        const edgeN = normalDir < 0 ? padding : (normalExtent + padding - 1);
                        const mirrorN = normalDir < 0
                            ? Math.min(normalExtent + padding - 1, padding + k)
                            : Math.max(padding, normalExtent + padding - 1 - k);

                        let srcN = edgeN;
                        let factor = 1.0;
                        let bias = 0.0;

                        switch (role) {
                            case 'dirichlet':
                            case 'inflow':
                            case 'moving_wall':
                                srcN = dstN;
                                factor = 0.0;
                                bias = val;
                                break;
                            case 'neumann':
                                srcN = edgeN;
                                factor = 1.0;
                                bias = (k + 1) * val;
                                break;
                            case 'outflow':
                            case 'clamped':
                                srcN = edgeN;
                                factor = 1.0;
                                bias = 0.0;
                                break;
                            case 'symmetry':
                                srcN = mirrorN;
                                factor = sideConfig.factor ?? 1.0;
                                bias = 0.0;
                                break;
                            case 'absorbing':
                                srcN = edgeN;
                                factor = sideConfig.factor ?? 0.0;
                                bias = val;
                                break;
                            case 'wall':
                            default:
                                srcN = mirrorN;
                                factor = sideConfig.factor ?? -1.0;
                                bias = 2.0 * val;
                                break;
                        }

                        const zInterior = is3D ? padding : 0;
                        const zLen = is3D ? myNz : 1;

                        if (dz !== 0) {
                            syncTasks.push({
                                srcChunk: i, dstChunk: i,
                                srcOffset: mF + srcN * sliceSize + padding * strideRow + padding,
                                dstOffset: mF + dstN * sliceSize + padding * strideRow + padding,
                                countInner: myNx, strideInner: 1,
                                countOuter: myNy, strideOuter: strideRow,
                                factor, bias
                            });
                        } else if (dy !== 0) {
                            syncTasks.push({
                                srcChunk: i, dstChunk: i,
                                srcOffset: mF + zInterior * sliceSize + srcN * strideRow + padding,
                                dstOffset: mF + zInterior * sliceSize + dstN * strideRow + padding,
                                countInner: myNx, strideInner: 1,
                                countOuter: zLen, strideOuter: sliceSize,
                                factor, bias
                            });
                        } else {
                            syncTasks.push({
                                srcChunk: i, dstChunk: i,
                                srcOffset: mF + zInterior * sliceSize + padding * strideRow + srcN,
                                dstOffset: mF + zInterior * sliceSize + padding * strideRow + dstN,
                                countInner: myNy, strideInner: strideRow,
                                countOuter: zLen, strideOuter: sliceSize,
                                factor, bias
                            });
                        }
                    }
                }
            }
        }
        return syncTasks;
    }

    private clearBatchCaches(): void {
        for (const buf of this.batchBuffers.values()) {
            buf.destroy();
        }
        this.batchBuffers.clear();
        this.batchBindGroups.clear();
        this.batchTaskCounts.clear();

        for (const list of this.shardedBatches.values()) {
            for (const b of list) b.batchBuf.destroy();
        }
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
