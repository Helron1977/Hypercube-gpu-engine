import { IVirtualGrid } from '../topology/GridAbstractions';
import { MasterBuffer } from '../memory/MasterBuffer';
import { ParityManager } from '../infrastructure/ParityManager';
import { IPipelineCache } from '../core/interfaces/ICompiler';
import { IUniformStaging, ChunkDispatchMetadata } from '../core/interfaces/IBinding';
import { PipelineMetadata, WgslHeaderResult, WorkgroupSize } from '../core/interfaces/ICommon';
import { IReduction } from '../core/interfaces/IMechanics';

/**
 * MECHANICS: Reduction
 * Logic for GPU-based reduction operations across the multi-chunk grid.
 * Refactored as a standalone tool in the 'Mechanics' toolbox.
 */
export class Reduction implements IReduction {
    private forceResultsBuffer?: GPUBuffer;
    private forceResultsStaging?: GPUBuffer;
    private bindGroupCache: WeakMap<GPUComputePipeline, Map<string, GPUBindGroup>> = new WeakMap();

    constructor() { }

    /**
     * Executes a reduction rule across all chunks and resolves results to the CPU.
     */
    public async reduce(
        device: GPUDevice,
        vGrid: IVirtualGrid,
        buffer: MasterBuffer,
        parityManager: ParityManager,
        pipelineCache: IPipelineCache,
        stagingManager: IUniformStaging,
        source: string, // WGSL Reduction Kernel Implementation
        numResults: number = 1,
        precisionScale: number = 1e9,
        workgroupSize?: WorkgroupSize
    ): Promise<number[]> {
        this.ensureBuffers(device);
        device.queue.writeBuffer(this.forceResultsBuffer!, 0, new Int32Array(4).fill(0));

        const layout = stagingManager.getLayout();
        const faces = vGrid.dataContract.getFaceMappings();
        const globals = vGrid.dataContract.getGlobalMappings();

        const isMonoChunk = vGrid.chunks.length === 1;
        const geometry = (buffer.layout && vGrid.dimensions) ? {
            strideRow: buffer.layout.strideRow,
            sliceSize: buffer.layout.sliceSize,
            strideFace: buffer.layout.strideFace,
            ghosts: vGrid.dataContract.ghostCells,
            nx: isMonoChunk ? vGrid.dimensions.nx : undefined,
            ny: isMonoChunk ? vGrid.dimensions.ny : undefined,
            nz: isMonoChunk ? (vGrid.dimensions.nz || 1) : undefined,
            isMonoChunk,
            boundaries: (vGrid.config?.boundaries || {}) as any
        } : undefined;

        const metadata = await pipelineCache.getPipeline(
            device, 'Reduction', source, faces, layout, globals,
            [], workgroupSize, vGrid.dataContract.requirements.is3D, 'Reduction', 'main', geometry
        );

        stagingManager.ensureBuffers(device);
        const faceMappings = vGrid.dataContract.getFaceMappings();

        stagingManager.updateStaging(0, [{ type: 'Reduction' }], faceMappings, { 'p7': precisionScale });
        device.queue.writeBuffer(stagingManager.uniformBuffer!, 0, stagingManager.stagingBuffer!.buffer);

        const encoder = device.createCommandEncoder({ label: 'mechanics_reduction_encoder' });
        const pass = encoder.beginComputePass();
        pass.setPipeline(metadata.pipeline);

        const dispatchMetadata = stagingManager.getMetadata();
        const bytesPerChunk = stagingManager.getBytesPerChunkAligned();
        const wgSize = workgroupSize || { x: 16, y: 16, z: 1 };
        const globalSize = vGrid.dataContract.calculateGlobalBytes();

        for (let i = 0; i < dispatchMetadata.length; i++) {
            const meta = dispatchMetadata[i];
            const bg = this.getOrCreateBindGroup(device, metadata, buffer, stagingManager, meta, bytesPerChunk, globalSize);

            pass.setBindGroup(0, bg);
            const dim = meta.vChunk.localDimensions;
            pass.dispatchWorkgroups(
                Math.ceil(dim.nx / wgSize.x),
                Math.ceil(dim.ny / wgSize.y),
                Math.ceil((dim.nz || 1) / wgSize.z)
            );
        }
        pass.end();

        encoder.copyBufferToBuffer(this.forceResultsBuffer!, 0, this.forceResultsStaging!, 0, 16);
        device.queue.submit([encoder.finish()]);

        return this.resolveStagingData(numResults, precisionScale);
    }

    private ensureBuffers(device: GPUDevice): void {
        if (!this.forceResultsBuffer) {
            this.forceResultsBuffer = device.createBuffer({
                size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
                label: 'reduction_results_gpu'
            });
            this.forceResultsStaging = device.createBuffer({
                size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
                label: 'reduction_results_staging'
            });
        }
    }

    private getOrCreateBindGroup(
        device: GPUDevice,
        pipelineMeta: PipelineMetadata,
        buffer: MasterBuffer,
        staging: IUniformStaging,
        meta: ChunkDispatchMetadata,
        stride: number,
        globalSize: number
    ): GPUBindGroup {
        let perPipeline = this.bindGroupCache.get(pipelineMeta.pipeline);
        if (!perPipeline) {
            perPipeline = new Map();
            this.bindGroupCache.set(pipelineMeta.pipeline, perPipeline);
        }
        const key = `${meta.uniformOffset}_${meta.dataOffset}_${stride}_${buffer.gpuBuffer.size}_${globalSize}`;
        let bg = perPipeline.get(key);
        if (bg) return bg;

        const slice = typeof buffer.getChunkBuffer === 'function'
            ? buffer.getChunkBuffer(meta.globalIdx)
            : { buffer: buffer.gpuBuffer, offset: meta.dataOffset, size: meta.dataSize };
        const entries: GPUBindGroupEntry[] = [
            { binding: 0, resource: { buffer: slice.buffer, offset: slice.offset, size: slice.size } },
            { binding: 4, resource: { buffer: staging.uniformBuffer!, offset: meta.uniformOffset, size: stride } },
            { binding: 1, resource: { buffer: this.forceResultsBuffer! } }
        ];

        if (pipelineMeta.usesGlobals && buffer.gpuGlobalBuffer) {
            entries.push({
                binding: 3,
                resource: { buffer: buffer.gpuGlobalBuffer, offset: 0, size: Math.max(globalSize, 16) }
            });
        }

        bg = device.createBindGroup({ layout: pipelineMeta.pipeline.getBindGroupLayout(0), entries });
        perPipeline.set(key, bg);
        return bg;
    }

    private async resolveStagingData(numResults: number, scale: number): Promise<number[]> {
        await this.forceResultsStaging!.mapAsync(GPUMapMode.READ);
        const mapped = new Int32Array(this.forceResultsStaging!.getMappedRange());
        const out: number[] = [];
        for (let i = 0; i < numResults; i++) out.push(mapped[i] / scale);
        this.forceResultsStaging!.unmap();
        return out;
    }

    public destroy(): void {
        if (this.forceResultsBuffer) this.forceResultsBuffer.destroy();
        if (this.forceResultsStaging) this.forceResultsStaging.destroy();
        this.bindGroupCache = new WeakMap();
    }
}
