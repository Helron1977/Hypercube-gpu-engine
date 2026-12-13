import { IVirtualGrid, IBoundarySynchronizer, JointDescriptor } from './GridAbstractions';
import { MasterBuffer } from '../memory/MasterBuffer';
import { ParityManager } from '../infrastructure/ParityManager';
import { IGpuContext } from '../gpu/IGpuContext';

interface SyncTask {
    srcOffset: number;
    dstOffset: number;
    countInner: number;
    strideInner: number;
    countOuter: number;
    strideOuter: number;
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
 * Synchronizes 2D and 3D chunk boundaries (and 1-chunk periodic self-wraps) on the GPU
 * via a single zero-race 2D-strided compute pass with 2D workgroup dispatch (>65535 tasks).
 */
export class GpuBoundarySynchronizer implements IBoundarySynchronizer {
    private device: GPUDevice;
    private pipeline?: GPUComputePipeline;
    private batchBuffers: Map<string, GPUBuffer> = new Map();
    private batchBindGroups: Map<string, GPUBindGroup> = new Map();
    private batchTaskCounts: Map<string, number> = new Map();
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

        const wgsl = `
            struct SyncParams {
                srcOffset: u32,
                dstOffset: u32,
                countInner: u32,
                strideInner: u32,
                countOuter: u32,
                strideOuter: u32,
                _pad0: u32,
                _pad1: u32,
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
                    data[p.dstOffset + delta] = data[p.srcOffset + delta];
                }
            }
        `;
        const module = this.device.createShaderModule({ code: wgsl, label: 'GpuBoundarySynchronizer_Shader' });
        this.pipeline = this.device.createComputePipeline({
            layout: 'auto',
            compute: { module, entryPoint: 'main' },
            label: 'GpuBoundarySynchronizer_Pipeline'
        });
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
        if (padding === 0 || vGrid.chunks.length === 0) return;

        const layout = buffer.layout || {
            strideRow: Math.floor(Math.sqrt((buffer as any).strideFace || Math.pow(vGrid.dimensions.nx + 2 * padding, 2))),
            sliceSize: (buffer as any).strideFace || Math.pow(vGrid.dimensions.nx + 2 * padding, 2),
            strideFace: (buffer as any).strideFace || Math.pow(vGrid.dimensions.nx + 2 * padding, 3),
            strideChunkStandard: buffer.totalSlotsPerChunk * ((buffer as any).strideFace || Math.pow(vGrid.dimensions.nx + 2 * padding, 3))
        };

        const faceMappings = dataContract.getFaceMappings();
        const syncFaceOffsets: number[] = [];

        for (const face of faceMappings) {
            if (!face.requiresSync) continue;
            if ((face.type || 'scalar').startsWith('atomic')) continue;

            const indices = parityManager.getFaceIndices(face.name);
            const baseSlot = target === 'read' ? indices.read : indices.write;
            const numComp = face.numComponents || 1;
            for (let c = 0; c < numComp; c++) {
                syncFaceOffsets.push(baseSlot + c);
            }
        }

        if (syncFaceOffsets.length === 0) return;

        const topologyKey = `${vGrid.chunks.length}_${vGrid.dimensions.nx}_${vGrid.dimensions.ny}_${vGrid.dimensions.nz}_${padding}_${layout.strideRow}_${layout.sliceSize}_${layout.strideFace}_${layout.strideChunkStandard}`;
        if (topologyKey !== this.cachedTopologyKey || gpuBuffer !== this.cachedDataBuffer) {
            this.clearBatchCaches();
            this.cachedTopologyKey = topologyKey;
            this.cachedDataBuffer = gpuBuffer;
        }

        const parityKey = `${target}_${syncFaceOffsets.join(',')}`;
        let bindGroup = this.batchBindGroups.get(parityKey);
        let taskCount = this.batchTaskCounts.get(parityKey);

        if (!bindGroup || taskCount === undefined) {
            const syncTasks = this.buildSyncTasks(vGrid, layout, padding, syncFaceOffsets);
            taskCount = syncTasks.length;
            this.batchTaskCounts.set(parityKey, taskCount);

            if (taskCount === 0) return;

            const bytesPerTask = 32; // 8 x u32
            const batchSize = Math.ceil((taskCount * bytesPerTask) / 256) * 256;
            const batchBuf = this.device.createBuffer({
                size: batchSize,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
                label: `halo_batch_${parityKey}`
            });

            const data = new Uint32Array(taskCount * 8);
            for (let i = 0; i < taskCount; i++) {
                const t = syncTasks[i];
                const base = i * 8;
                data[base + 0] = t.srcOffset;
                data[base + 1] = t.dstOffset;
                data[base + 2] = t.countInner;
                data[base + 3] = t.strideInner;
                data[base + 4] = t.countOuter;
                data[base + 5] = t.strideOuter;
                data[base + 6] = 0;
                data[base + 7] = 0;
            }
            this.device.queue.writeBuffer(batchBuf, 0, data);

            bindGroup = this.device.createBindGroup({
                layout: this.pipeline.getBindGroupLayout(0),
                entries: [
                    { binding: 0, resource: { buffer: gpuBuffer } },
                    { binding: 2, resource: { buffer: batchBuf } }
                ]
            });

            this.batchBuffers.set(parityKey, batchBuf);
            this.batchBindGroups.set(parityKey, bindGroup);
        }

        if (taskCount === 0) return;

        const dispatchX = Math.min(MAX_DISPATCH_X, taskCount);
        const dispatchY = Math.ceil(taskCount / MAX_DISPATCH_X);

        const activeEncoder = encoder || this.device.createCommandEncoder({ label: 'halo_sync_encoder' });
        const pass = activeEncoder.beginComputePass({ label: `halo_sync_${parityKey}` });
        pass.setPipeline(this.pipeline);
        pass.setBindGroup(0, bindGroup);
        pass.dispatchWorkgroups(dispatchX, dispatchY, 1);
        pass.end();

        if (!encoder) {
            this.device.queue.submit([activeEncoder.finish()]);
        }
    }

    /**
     * Builds mathematically disjoint 2D-strided sync tasks covering all active joints
     * (6 primary faces, 12 edges, 8 corners) with interior-only sources and single-writer ghost targets.
     */
    private buildSyncTasks(
        vGrid: IVirtualGrid,
        layout: { strideRow: number; sliceSize: number; strideFace: number; strideChunkStandard: number },
        padding: number,
        syncFaceOffsets: number[]
    ): SyncTask[] {
        const syncTasks: SyncTask[] = [];
        const { strideRow, sliceSize, strideFace, strideChunkStandard } = layout;

        const is3D = vGrid.dimensions.nz > 1;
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

        for (let i = 0; i < vGrid.chunks.length; i++) {
            const chunk = vGrid.chunks[i];
            const myBase = i * strideChunkStandard;
            const myNx = chunk.localDimensions?.nx ?? Math.floor(vGrid.dimensions.nx / vGrid.chunkLayout.x);
            const myNy = chunk.localDimensions?.ny ?? Math.floor(vGrid.dimensions.ny / vGrid.chunkLayout.y);
            const myNz = is3D ? (chunk.localDimensions?.nz ?? Math.floor(vGrid.dimensions.nz / vGrid.chunkLayout.z)) : 1;

            for (const joint of chunk.joints) {
                if (joint.role !== 'joint' || !joint.neighborId) continue;
                const dir = FACE_DIR_MAP[joint.face];
                if (!dir) continue;
                const [dx, dy, dz] = dir;
                if (!is3D && dz !== 0) continue;

                const neighborIdx = chunkIndexById.get(joint.neighborId);
                if (neighborIdx === undefined) continue;
                const neighbor = vGrid.chunks[neighborIdx];
                const theirBase = neighborIdx * strideChunkStandard;

                const nbNx = neighbor.localDimensions?.nx ?? myNx;
                const nbNy = neighbor.localDimensions?.ny ?? myNy;
                const nbNz = is3D ? (neighbor.localDimensions?.nz ?? myNz) : 1;

                const rx = axisRange(dx, myNx, nbNx, true);
                const ry = axisRange(dy, myNy, nbNy, true);
                const rz = axisRange(dz, myNz, nbNz, is3D);

                for (const fOS of syncFaceOffsets) {
                    const mF = myBase + fOS * strideFace;
                    const tF = theirBase + fOS * strideFace;

                    if (dz !== 0) {
                        // Loop over ghost Z layers (p iterations), collapse (X, Y) into 1 2D task
                        for (let kz = 0; kz < rz.len; kz++) {
                            syncTasks.push({
                                srcOffset: tF + (rz.src + kz) * sliceSize + ry.src * strideRow + rx.src,
                                dstOffset: mF + (rz.dst + kz) * sliceSize + ry.dst * strideRow + rx.dst,
                                countInner: rx.len,
                                strideInner: 1,
                                countOuter: ry.len,
                                strideOuter: strideRow
                            });
                        }
                    } else if (dy !== 0) {
                        // Loop over ghost Y layers (p iterations), collapse (X, Z) into 1 2D task
                        for (let ky = 0; ky < ry.len; ky++) {
                            syncTasks.push({
                                srcOffset: tF + rz.src * sliceSize + (ry.src + ky) * strideRow + rx.src,
                                dstOffset: mF + rz.dst * sliceSize + (ry.dst + ky) * strideRow + rx.dst,
                                countInner: rx.len,
                                strideInner: 1,
                                countOuter: rz.len,
                                strideOuter: sliceSize
                            });
                        }
                    } else {
                        // dx !== 0, dy === 0, dz === 0: loop over ghost X layers (p iterations), collapse (Y, Z) into 1 2D task
                        for (let kx = 0; kx < rx.len; kx++) {
                            syncTasks.push({
                                srcOffset: tF + rz.src * sliceSize + ry.src * strideRow + (rx.src + kx),
                                dstOffset: mF + rz.dst * sliceSize + ry.dst * strideRow + (rx.dst + kx),
                                countInner: ry.len,
                                strideInner: strideRow,
                                countOuter: rz.len,
                                strideOuter: sliceSize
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
    }

    public destroy(): void {
        this.clearBatchCaches();
        this.cachedTopologyKey = '';
        this.cachedDataBuffer = undefined;
        this.pipeline = undefined;
    }
}
