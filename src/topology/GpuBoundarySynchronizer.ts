import { IVirtualGrid, IBoundarySynchronizer } from './GridAbstractions';
import { MasterBuffer } from '../memory/MasterBuffer';
import { ParityManager } from '../infrastructure/ParityManager';
import { IGpuContext } from '../gpu/IGpuContext';

/**
 * Synchronizes boundaries on the GPU using Compute Shaders.
 * v7-core: Fully isolated. Injected IGpuContext.
 */
export class GpuBoundarySynchronizer implements IBoundarySynchronizer {
    private device: GPUDevice;
    private pipeline?: GPUComputePipeline;
    private batchBuffer?: GPUBuffer;
    private batchBindGroup?: GPUBindGroup;
    private cachedDataBuffer?: GPUBuffer;

    constructor(private context: IGpuContext) {
        if (!context || !context.isInitialized) {
            throw new Error("GpuBoundarySynchronizer: Valid IGpuContext must be provided.");
        }
        this.device = context.device;
    }

    private ensureInitialized() {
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

    public syncAll(vGrid: IVirtualGrid, buffer: MasterBuffer, parityManager: ParityManager, target: 'read' | 'write'): void {
        this.ensureInitialized();
        const gpuBuffer = buffer.gpuBuffer;
        const dataContract = vGrid.dataContract;
        const padding = dataContract.ghostCells;
        if (padding === 0) return;

        // OPTIMIZATION: If we only have 1 chunk, standard boundary synchronization is either 
        // 1. Unnecessary (Walls/Clamped)
        // 2. Handled via in-kernel logic (Periodic)
        // In this case, we bypass the explicit halo exchange loop.
        if (vGrid.chunks.length === 1) {
            return;
        }

        const syncTasks: { srcOffset: number, dstOffset: number, count: number, stride: number }[] = [];
        const tick = parityManager.currentTick;
        const mode = target === 'read' ? tick % 2 : (1 - (tick % 2));

        // Use precise layout parameters from the buffer, with a fallback for partial mocks in tests
        const layout = buffer.layout || {
            strideRow: Math.floor(Math.sqrt((buffer as any).strideFace || Math.pow(vGrid.dimensions.nx + 2 * padding, 2))),
            sliceSize: (buffer as any).strideFace || Math.pow(vGrid.dimensions.nx + 2 * padding, 2),
            strideFace: (buffer as any).strideFace || Math.pow(vGrid.dimensions.nx + 2 * padding, 3),
            strideChunkStandard: buffer.totalSlotsPerChunk * ((buffer as any).strideFace || Math.pow(vGrid.dimensions.nx + 2 * padding, 3))
        };

        const strideRow = layout.strideRow;
        const sliceSize = layout.sliceSize;
        const strideFace = layout.strideFace;

        const nx = Math.floor(vGrid.dimensions.nx / vGrid.chunkLayout.x);
        const ny = Math.floor(vGrid.dimensions.ny / vGrid.chunkLayout.y);
        const nz = vGrid.dimensions.nz > 1 ? Math.floor(vGrid.dimensions.nz / vGrid.chunkLayout.z) : 1;
        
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

        const facesPerChunk = buffer.totalSlotsPerChunk;

        for (let i = 0; i < vGrid.chunks.length; i++) {
            const chunk = vGrid.chunks[i];
            const myBase = i * layout.strideChunkStandard; // Use StrideChunkStandard for Pipe 0
            for (const joint of chunk.joints) {
                if (joint.role !== 'joint' || !joint.neighborId) continue;
                const neighborIdx = vGrid.chunks.findIndex(c => c.id === joint.neighborId);
                const theirBase = neighborIdx * layout.strideChunkStandard;

                for (const fOS of syncFaceOffsets) {
                    const mF = myBase + fOS * strideFace;
                    const tF = theirBase + fOS * strideFace;

                    // 26-DIRECTION VOLUMETRIC SYNCHRONIZATION MATRIX
                    // Math adjusted for strideRow alignment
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

                        // Z-Edges (only if nz > 1)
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
        if (syncTasks.length > 0) {
            this.dispatchBatch(gpuBuffer, syncTasks);
        }
    }

    private dispatchBatch(dataBuffer: GPUBuffer, tasks: any[]) {
        const batchSize = tasks.length * 16;
        if (!this.batchBuffer || this.batchBuffer.size < batchSize) {
            if (this.batchBuffer) this.batchBuffer.destroy();
            this.batchBuffer = this.device.createBuffer({ size: Math.ceil(batchSize / 256) * 256, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
            this.batchBindGroup = undefined;
        }
        const data = new Uint32Array(tasks.length * 4);
        tasks.forEach((t, i) => { data[i * 4 + 0] = t.srcOffset; data[i * 4 + 1] = t.dstOffset; data[i * 4 + 2] = t.count; data[i * 4 + 3] = t.stride; });
        this.device.queue.writeBuffer(this.batchBuffer!, 0, data);

        if (!this.batchBindGroup || this.cachedDataBuffer !== dataBuffer) {
            this.batchBindGroup = this.device.createBindGroup({
                layout: this.pipeline!.getBindGroupLayout(0),
                entries: [
                    { binding: 0, resource: { buffer: dataBuffer } },
                    { binding: 2, resource: { buffer: this.batchBuffer! } }
                ]
            });
            this.cachedDataBuffer = dataBuffer;
        }

        const encoder = this.device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        pass.setPipeline(this.pipeline!);
        pass.setBindGroup(0, this.batchBindGroup);
        pass.dispatchWorkgroups(Math.min(65535, tasks.length));
        pass.end();
        this.device.queue.submit([encoder.finish()]);
    }

    public destroy(): void {
        if (this.batchBuffer) {
            this.batchBuffer.destroy();
            this.batchBuffer = undefined;
        }
        this.batchBindGroup = undefined;
        this.cachedDataBuffer = undefined;
        this.pipeline = undefined;
    }
}
