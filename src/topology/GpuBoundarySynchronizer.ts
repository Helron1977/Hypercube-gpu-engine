import { IVirtualGrid, IBoundarySynchronizer } from './GridAbstractions';
import { MasterBuffer } from '../memory/MasterBuffer';
import { ParityManager } from '../infrastructure/ParityManager';
import { IGpuContext } from '../gpu/IGpuContext';

interface SyncTask {
    srcOffset: number;
    dstOffset: number;
    count: number;
    stride: number;
}

/**
 * Synchronizes boundaries on the GPU using Compute Shaders.
 * Caches per-parity task buffers and bind groups to eliminate per-tick allocations
 * and records directly into a caller-supplied CommandEncoder when available.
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
            struct SyncParams { srcOffset: u32, dstOffset: u32, count: u32, stride: u32 };
            @group(0) @binding(0) var<storage, read_write> data: array<f32>;
            @group(0) @binding(2) var<storage, read> batch: array<SyncParams>;
            @compute @workgroup_size(64)
            fn main(@builtin(local_invocation_id) local_id: vec3<u32>, @builtin(workgroup_id) wg_id: vec3<u32>) {
                let p = batch[wg_id.x];
                for (var i = local_id.x; i < p.count; i = i + 64u) {
                    data[p.dstOffset + i * p.stride] = data[p.srcOffset + i * p.stride];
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
        if (padding === 0 || vGrid.chunks.length <= 1) return;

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

        const topologyKey = `${vGrid.chunks.length}_${vGrid.dimensions.nx}_${vGrid.dimensions.ny}_${vGrid.dimensions.nz}_${padding}_${layout.strideRow}_${layout.strideFace}_${layout.strideChunkStandard}`;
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

            const batchSize = Math.ceil((taskCount * 16) / 256) * 256;
            const batchBuf = this.device.createBuffer({
                size: batchSize,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
                label: `halo_batch_${parityKey}`
            });

            const data = new Uint32Array(taskCount * 4);
            for (let i = 0; i < taskCount; i++) {
                const t = syncTasks[i];
                data[i * 4 + 0] = t.srcOffset;
                data[i * 4 + 1] = t.dstOffset;
                data[i * 4 + 2] = t.count;
                data[i * 4 + 3] = t.stride;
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

        const activeEncoder = encoder || this.device.createCommandEncoder({ label: 'halo_sync_encoder' });
        const pass = activeEncoder.beginComputePass({ label: `halo_sync_${parityKey}` });
        pass.setPipeline(this.pipeline);
        pass.setBindGroup(0, bindGroup);
        pass.dispatchWorkgroups(Math.min(65535, taskCount));
        pass.end();

        if (!encoder) {
            this.device.queue.submit([activeEncoder.finish()]);
        }
    }

    private buildSyncTasks(
        vGrid: IVirtualGrid,
        layout: { strideRow: number; sliceSize: number; strideFace: number; strideChunkStandard: number },
        padding: number,
        syncFaceOffsets: number[]
    ): SyncTask[] {
        const syncTasks: SyncTask[] = [];
        const { strideRow, sliceSize, strideFace, strideChunkStandard } = layout;

        const nx = Math.floor(vGrid.dimensions.nx / vGrid.chunkLayout.x);
        const ny = Math.floor(vGrid.dimensions.ny / vGrid.chunkLayout.y);
        const nz = vGrid.dimensions.nz > 1 ? Math.floor(vGrid.dimensions.nz / vGrid.chunkLayout.z) : 1;

        for (let i = 0; i < vGrid.chunks.length; i++) {
            const chunk = vGrid.chunks[i];
            const myBase = i * strideChunkStandard;
            for (const joint of chunk.joints) {
                if (joint.role !== 'joint' || !joint.neighborId) continue;
                const neighborIdx = vGrid.chunks.findIndex(c => c.id === joint.neighborId);
                if (neighborIdx === -1) continue;
                const theirBase = neighborIdx * strideChunkStandard;

                for (const fOS of syncFaceOffsets) {
                    const mF = myBase + fOS * strideFace;
                    const tF = theirBase + fOS * strideFace;

                    switch (joint.face) {
                        // 1. Primary Faces (6)
                        case 'left':
                            for (let z = 0; z < (nz > 1 ? nz + 2 * padding : 1); z++) for (let p = 0; p < padding; p++)
                                syncTasks.push({ srcOffset: tF + z * sliceSize + (nx + p), dstOffset: mF + z * sliceSize + p, count: (ny + 2 * padding), stride: strideRow });
                            break;
                        case 'right':
                            for (let z = 0; z < (nz > 1 ? nz + 2 * padding : 1); z++) for (let p = 0; p < padding; p++)
                                syncTasks.push({ srcOffset: tF + z * sliceSize + (padding + p), dstOffset: mF + z * sliceSize + (nx + padding + p), count: (ny + 2 * padding), stride: strideRow });
                            break;
                        case 'top':
                            for (let z = 0; z < (nz > 1 ? nz + 2 * padding : 1); z++) for (let p = 0; p < padding; p++)
                                syncTasks.push({ srcOffset: tF + z * sliceSize + (ny + p) * strideRow, dstOffset: mF + z * sliceSize + p * strideRow, count: (nx + 2 * padding), stride: 1 });
                            break;
                        case 'bottom':
                            for (let z = 0; z < (nz > 1 ? nz + 2 * padding : 1); z++) for (let p = 0; p < padding; p++)
                                syncTasks.push({ srcOffset: tF + z * sliceSize + (padding + p) * strideRow, dstOffset: mF + z * sliceSize + (ny + padding + p) * strideRow, count: (nx + 2 * padding), stride: 1 });
                            break;
                        case 'front': if (nz > 1) {
                            for (let p = 0; p < padding; p++)
                                syncTasks.push({ srcOffset: tF + (nz + p) * sliceSize, dstOffset: mF + p * sliceSize, count: sliceSize, stride: 1 });
                        } break;
                        case 'back': if (nz > 1) {
                            for (let p = 0; p < padding; p++)
                                syncTasks.push({ srcOffset: tF + (padding + p) * sliceSize, dstOffset: mF + (nz + padding + p) * sliceSize, count: sliceSize, stride: 1 });
                        } break;

                        // 2. Edges (12)
                        case 'top-left':
                            for (let z = 0; z < (nz > 1 ? nz + 2 * padding : 1); z++) for (let p1 = 0; p1 < padding; p1++) for (let p2 = 0; p2 < padding; p2++)
                                syncTasks.push({ srcOffset: tF + z * sliceSize + (ny + p1) * strideRow + (nx + p2), dstOffset: mF + z * sliceSize + p1 * strideRow + p2, count: 1, stride: 0 });
                            break;
                        case 'top-right':
                            for (let z = 0; z < (nz > 1 ? nz + 2 * padding : 1); z++) for (let p1 = 0; p1 < padding; p1++) for (let p2 = 0; p2 < padding; p2++)
                                syncTasks.push({ srcOffset: tF + z * sliceSize + (ny + p1) * strideRow + (padding + p2), dstOffset: mF + z * sliceSize + p1 * strideRow + (nx + padding + p2), count: 1, stride: 0 });
                            break;
                        case 'bottom-left':
                            for (let z = 0; z < (nz > 1 ? nz + 2 * padding : 1); z++) for (let p1 = 0; p1 < padding; p1++) for (let p2 = 0; p2 < padding; p2++)
                                syncTasks.push({ srcOffset: tF + z * sliceSize + (padding + p1) * strideRow + (nx + p2), dstOffset: mF + z * sliceSize + (ny + padding + p1) * strideRow + p2, count: 1, stride: 0 });
                            break;
                        case 'bottom-right':
                            for (let z = 0; z < (nz > 1 ? nz + 2 * padding : 1); z++) for (let p1 = 0; p1 < padding; p1++) for (let p2 = 0; p2 < padding; p2++)
                                syncTasks.push({ srcOffset: tF + z * sliceSize + (padding + p1) * strideRow + (padding + p2), dstOffset: mF + z * sliceSize + (ny + padding + p1) * strideRow + (nx + padding + p2), count: 1, stride: 0 });
                            break;

                        case 'front-left': if (nz > 1) {
                            for (let p1 = 0; p1 < padding; p1++) for (let p2 = 0; p2 < padding; p2++)
                                syncTasks.push({ srcOffset: tF + (nz + p1) * sliceSize + (nx + p2), dstOffset: mF + p1 * sliceSize + p2, count: (ny + 2 * padding), stride: strideRow });
                        } break;
                        case 'front-right': if (nz > 1) {
                            for (let p1 = 0; p1 < padding; p1++) for (let p2 = 0; p2 < padding; p2++)
                                syncTasks.push({ srcOffset: tF + (nz + p1) * sliceSize + (padding + p2), dstOffset: mF + p1 * sliceSize + (nx + padding + p2), count: (ny + 2 * padding), stride: strideRow });
                        } break;
                        case 'front-top': if (nz > 1) {
                            for (let p1 = 0; p1 < padding; p1++) for (let p2 = 0; p2 < padding; p2++)
                                syncTasks.push({ srcOffset: tF + (nz + p1) * sliceSize + (ny + p2) * strideRow, dstOffset: mF + p1 * sliceSize + p2 * strideRow, count: (nx + 2 * padding), stride: 1 });
                        } break;
                        case 'front-bottom': if (nz > 1) {
                            for (let p1 = 0; p1 < padding; p1++) for (let p2 = 0; p2 < padding; p2++)
                                syncTasks.push({ srcOffset: tF + (nz + p1) * sliceSize + (padding + p2) * strideRow, dstOffset: mF + p1 * sliceSize + (ny + padding + p2) * strideRow, count: (nx + 2 * padding), stride: 1 });
                        } break;
                        case 'back-left': if (nz > 1) {
                            for (let p1 = 0; p1 < padding; p1++) for (let p2 = 0; p2 < padding; p2++)
                                syncTasks.push({ srcOffset: tF + (padding + p1) * sliceSize + (nx + p2), dstOffset: mF + (nz + padding + p1) * sliceSize + p2, count: (ny + 2 * padding), stride: strideRow });
                        } break;
                        case 'back-right': if (nz > 1) {
                            for (let p1 = 0; p1 < padding; p1++) for (let p2 = 0; p2 < padding; p2++)
                                syncTasks.push({ srcOffset: tF + (padding + p1) * sliceSize + (padding + p2), dstOffset: mF + (nz + padding + p1) * sliceSize + (nx + padding + p2), count: (ny + 2 * padding), stride: strideRow });
                        } break;
                        case 'back-top': if (nz > 1) {
                            for (let p1 = 0; p1 < padding; p1++) for (let p2 = 0; p2 < padding; p2++)
                                syncTasks.push({ srcOffset: tF + (padding + p1) * sliceSize + (ny + p2) * strideRow, dstOffset: mF + (nz + padding + p1) * sliceSize + p2 * strideRow, count: (nx + 2 * padding), stride: 1 });
                        } break;
                        case 'back-bottom': if (nz > 1) {
                            for (let p1 = 0; p1 < padding; p1++) for (let p2 = 0; p2 < padding; p2++)
                                syncTasks.push({ srcOffset: tF + (padding + p1) * sliceSize + (padding + p2) * strideRow, dstOffset: mF + (nz + padding + p1) * sliceSize + (ny + padding + p2) * strideRow, count: (nx + 2 * padding), stride: 1 });
                        } break;

                        // 3. Corners (8)
                        case 'front-top-left': if (nz > 1) {
                            for (let pZ = 0; pZ < padding; pZ++) for (let pY = 0; pY < padding; pY++) for (let pX = 0; pX < padding; pX++)
                                syncTasks.push({ srcOffset: tF + (nz + pZ) * sliceSize + (ny + pY) * strideRow + (nx + pX), dstOffset: mF + pZ * sliceSize + pY * strideRow + pX, count: 1, stride: 0 });
                        } break;
                        case 'front-top-right': if (nz > 1) {
                            for (let pZ = 0; pZ < padding; pZ++) for (let pY = 0; pY < padding; pY++) for (let pX = 0; pX < padding; pX++)
                                syncTasks.push({ srcOffset: tF + (nz + pZ) * sliceSize + (ny + pY) * strideRow + (padding + pX), dstOffset: mF + pZ * sliceSize + pY * strideRow + (nx + padding + pX), count: 1, stride: 0 });
                        } break;
                        case 'front-bottom-left': if (nz > 1) {
                            for (let pZ = 0; pZ < padding; pZ++) for (let pY = 0; pY < padding; pY++) for (let pX = 0; pX < padding; pX++)
                                syncTasks.push({ srcOffset: tF + (nz + pZ) * sliceSize + (padding + pY) * strideRow + (nx + pX), dstOffset: mF + pZ * sliceSize + (ny + padding + pY) * strideRow + pX, count: 1, stride: 0 });
                        } break;
                        case 'front-bottom-right': if (nz > 1) {
                            for (let pZ = 0; pZ < padding; pZ++) for (let pY = 0; pY < padding; pY++) for (let pX = 0; pX < padding; pX++)
                                syncTasks.push({ srcOffset: tF + (nz + pZ) * sliceSize + (padding + pY) * strideRow + (padding + pX), dstOffset: mF + pZ * sliceSize + (ny + padding + pY) * strideRow + (nx + padding + pX), count: 1, stride: 0 });
                        } break;
                        case 'back-top-left': if (nz > 1) {
                            for (let pZ = 0; pZ < padding; pZ++) for (let pY = 0; pY < padding; pY++) for (let pX = 0; pX < padding; pX++)
                                syncTasks.push({ srcOffset: tF + (padding + pZ) * sliceSize + (ny + pY) * strideRow + (nx + pX), dstOffset: mF + (nz + padding + pZ) * sliceSize + pY * strideRow + pX, count: 1, stride: 0 });
                        } break;
                        case 'back-top-right': if (nz > 1) {
                            for (let pZ = 0; pZ < padding; pZ++) for (let pY = 0; pY < padding; pY++) for (let pX = 0; pX < padding; pX++)
                                syncTasks.push({ srcOffset: tF + (padding + pZ) * sliceSize + (ny + pY) * strideRow + (padding + pX), dstOffset: mF + (nz + padding + pZ) * sliceSize + pY * strideRow + (nx + padding + pX), count: 1, stride: 0 });
                        } break;
                        case 'back-bottom-left': if (nz > 1) {
                            for (let pZ = 0; pZ < padding; pZ++) for (let pY = 0; pY < padding; pY++) for (let pX = 0; pX < padding; pX++)
                                syncTasks.push({ srcOffset: tF + (padding + pZ) * sliceSize + (padding + pY) * strideRow + (nx + pX), dstOffset: mF + (nz + padding + pZ) * sliceSize + (ny + padding + pY) * strideRow + pX, count: 1, stride: 0 });
                        } break;
                        case 'back-bottom-right': if (nz > 1) {
                            for (let pZ = 0; pZ < padding; pZ++) for (let pY = 0; pY < padding; pY++) for (let pX = 0; pX < padding; pX++)
                                syncTasks.push({ srcOffset: tF + (padding + pZ) * sliceSize + (padding + pY) * strideRow + (padding + pX), dstOffset: mF + (nz + padding + pZ) * sliceSize + (ny + padding + pY) * strideRow + (nx + padding + pX), count: 1, stride: 0 });
                        } break;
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
