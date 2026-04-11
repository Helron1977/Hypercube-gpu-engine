import { IVirtualGrid, VirtualChunk } from '../topology/GridAbstractions';
import { MasterBuffer } from '../memory/MasterBuffer';
import { IPipelineCache } from '../core/interfaces/ICompiler';
import { WgslHeaderResult, WorkgroupSize } from '../core/interfaces/ICommon';
import { ChunkDispatchMetadata } from '../core/interfaces/IBinding';
import { IHaloExchange } from '../core/interfaces/IMechanics';

interface HaloTransfer {
    srcBase: number;
    dstBase: number;
    stride: number;
    lx: number;
    ly: number;
    lz: number;
    numSlots: number;
    axis: number;
    srcPos: number;
    dstPos: number;
    size1: number;
    size2: number;
}

/**
 * MECHANICS: HaloExchange
 * Optimized GPU-to-GPU memory transfer engine for neighborhood synchronization.
 * Refactored as a standalone tool in the 'Mechanics' toolbox.
 */
export class HaloExchange implements IHaloExchange {
    private transferBuffer?: GPUBuffer;
    private bindGroupCache: Map<string, GPUBindGroup> = new Map();
    private topologyCache: HaloTransfer[] = [];
    private maxFaceDim1: number = 0;
    private maxFaceDim2: number = 0;
    private lastVGridVersion: string = "";
    private lastMappings: any[] = [];

    constructor() { }

    /**
     * Executes the topological bulk copy on the GPU.
     */
    public async execute(
        device: GPUDevice,
        vGrid: IVirtualGrid,
        buffer: MasterBuffer,
        uniformBuffer: GPUBuffer,
        dispatchMetadata: ChunkDispatchMetadata[],
        pipelineCache: IPipelineCache,
        getWgslHeader: (type: string, source: string, ua?: boolean, ug?: boolean) => WgslHeaderResult,
        kernels: Record<string, string>,
        encoder: GPUCommandEncoder,
        workgroupSize?: WorkgroupSize
    ): Promise<void> {
        const source = kernels['HaloExchange'];
        if (!source || vGrid.chunks.length <= 1) return;

        const metadata = await pipelineCache.getPipeline(
            device, 'HaloExchange', source, getWgslHeader, 'main', false, false, workgroupSize
        );

        const topologyChanged = this.resolveTopology(vGrid, dispatchMetadata, buffer.strideFace);
        if (this.topologyCache.length === 0) return;

        if (topologyChanged) {
            this.ensureBufferCapacity(device, this.topologyCache.length);
            this.writeTransferData(device);
        }

        const pass = encoder.beginComputePass({ label: 'mechanics_halo_exchange' });
        pass.setPipeline(metadata.pipeline);

        const bindGroup = this.getOrCreateBindGroup(device, metadata.pipeline, buffer, uniformBuffer, metadata.usesAtomics);
        pass.setBindGroup(0, bindGroup);

        const wgX = workgroupSize?.x || 16;
        const wgY = workgroupSize?.y || 16;

        pass.dispatchWorkgroups(
            Math.ceil(this.maxFaceDim1 / wgX),
            Math.ceil(this.maxFaceDim2 / wgY),
            this.topologyCache.length
        );

        pass.end();
    }

    private resolveTopology(vGrid: IVirtualGrid, dispatchMetadata: ChunkDispatchMetadata[], stride: number): boolean {
        const currentVersion = `${vGrid.chunks.length}_${vGrid.chunkLayout.x}_${vGrid.chunkLayout.y}`;
        if (this.lastVGridVersion === currentVersion && this.topologyCache.length > 0) return false;

        this.topologyCache = [];
        this.maxFaceDim1 = 0;
        this.maxFaceDim2 = 0;
        const mappings = vGrid.dataContract.getFaceMappings();
        const numSlots = mappings
            .filter(f => !(f.type || 'scalar').startsWith('atomic'))
            .reduce((acc, f) => acc + (f.numSlots * (f.numComponents || 1)), 0);
        this.lastMappings = mappings;

        for (const meta of dispatchMetadata) {
            const vChunk = meta.vChunk as VirtualChunk;
            for (const joint of vChunk.joints) {
                if (joint.role !== 'joint') continue;

                const neighbor = vGrid.chunks.find(c => c.id === joint.neighborId);
                const neighborMeta = dispatchMetadata.find(m => m.vChunk.id === neighbor?.id);
                if (!neighborMeta || !neighbor) continue;

                const dim = vChunk.localDimensions;
                const ghosts = vGrid.dataContract.requirements.ghosts || 0;
                const lx = dim.nx + (2 * ghosts);
                const ly = dim.ny + (2 * ghosts);
                const lz = (dim.nz || 1) > 1 ? (dim.nz || 1) + (2 * ghosts) : 1;

                let axis = 0, srcPos = 0, dstPos = 0, size1 = 0, size2 = 0;
                switch (joint.face) {
                    case 'left': axis = 0; srcPos = neighbor.localDimensions.nx; dstPos = 0; break;
                    case 'right': axis = 0; srcPos = ghosts; dstPos = dim.nx + ghosts; break;
                    case 'bottom': axis = 1; srcPos = neighbor.localDimensions.ny; dstPos = 0; break;
                    case 'top': axis = 1; srcPos = ghosts; dstPos = dim.ny + ghosts; break;
                    case 'back': axis = 2; srcPos = neighbor.localDimensions.nz || 1; dstPos = 0; break;
                    case 'front': axis = 2; srcPos = ghosts; dstPos = ((dim.nz || 1) > 1 ? (dim.nz || 1) : 1) + ghosts; break;
                    default: continue;
                }

                if (axis === 0) { size1 = ly; size2 = lz; }
                else if (axis === 1) { size1 = lx; size2 = lz; }
                else { size1 = lx; size2 = ly; }

                this.maxFaceDim1 = Math.max(this.maxFaceDim1, size1);
                this.maxFaceDim2 = Math.max(this.maxFaceDim2, size2);

                this.topologyCache.push({
                    srcBase: neighborMeta.dataOffset / 4,
                    dstBase: meta.dataOffset / 4,
                    stride, lx, ly, lz, numSlots, axis,
                    srcPos, dstPos, size1, size2
                });
            }
        }
        this.lastVGridVersion = currentVersion;
        this.bindGroupCache.clear();
        return true;
    }

    private ensureBufferCapacity(device: GPUDevice, count: number): void {
        const bytesNeeded = count * 12 * 4;
        if (!this.transferBuffer || this.transferBuffer.size < bytesNeeded) {
            if (this.transferBuffer) this.transferBuffer.destroy();
            this.transferBuffer = device.createBuffer({
                size: bytesNeeded,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
                label: 'halo_transfer_buffer'
            });
            this.bindGroupCache.clear();
        }
    }

    private writeTransferData(device: GPUDevice): void {
        const raw = new Uint32Array(this.topologyCache.length * 12);
        for (let i = 0; i < this.topologyCache.length; i++) {
            const t = this.topologyCache[i];
            const b = i * 12;
            raw[b + 0] = t.srcBase; raw[b + 1] = t.dstBase; raw[b + 2] = t.stride; raw[b + 3] = t.lx;
            raw[b + 4] = t.ly; raw[b + 5] = t.lz; raw[b + 6] = t.numSlots; raw[b + 7] = t.axis;
            raw[b + 8] = t.srcPos; raw[b + 9] = t.dstPos; raw[b + 10] = t.size1; raw[b + 11] = t.size2;
        }
        device.queue.writeBuffer(this.transferBuffer!, 0, raw);
    }

    private getOrCreateBindGroup(device: GPUDevice, pipeline: GPUComputePipeline, buffer: MasterBuffer, uniformBuffer: GPUBuffer, usesAtomics?: boolean): GPUBindGroup {
        const key = `${pipeline.label}_${buffer.gpuBuffer.size}_${uniformBuffer.size}_${this.transferBuffer?.size}_${usesAtomics}`;
        let bg = this.bindGroupCache.get(key);
        if (bg) return bg;

        const entries: GPUBindGroupEntry[] = [
            { binding: 0, resource: { buffer: buffer.gpuBuffer } },
            { binding: 2, resource: { buffer: this.transferBuffer! } },
            { binding: 4, resource: { buffer: uniformBuffer } }
        ];

        if (usesAtomics && buffer.gpuAtomicBuffer) {
            entries.push({ binding: 1, resource: { buffer: buffer.gpuAtomicBuffer } });
        }

        bg = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries });
        this.bindGroupCache.set(key, bg);
        return bg;
    }

    public destroy(): void {
        if (this.transferBuffer) this.transferBuffer.destroy();
        this.bindGroupCache.clear();
        this.topologyCache = [];
    }
}
