import { IVirtualGrid } from '../topology/VirtualGrid';
import { MasterBuffer } from '../memory/MasterBuffer';
import { ParityManager } from '../infrastructure/ParityManager';
import { PipelineCache } from '../compiler/PipelineCache';
import { UniformRing } from '../binding/UniformRing';
import { ChunkDispatchMetadata, PipelineMetadata, WorkgroupSize } from '../infrastructure/types';

export class Reduction {
    private forceResultsBuffer?: GPUBuffer;
    private forceResultsStaging?: GPUBuffer;
    private bindGroupCache: WeakMap<GPUComputePipeline, Map<string, GPUBindGroup>> = new WeakMap();

    public async reduce(
        device: GPUDevice,
        vGrid: IVirtualGrid,
        buffer: MasterBuffer,
        _parityManager: ParityManager,
        pipelineCache: PipelineCache,
        staging: UniformRing,
        source: string,
        numResults: number = 1,
        precisionScale: number = 1e9,
        workgroupSize?: WorkgroupSize
    ): Promise<number[]> {
        if (!this.forceResultsBuffer) {
            this.forceResultsBuffer = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST, label: 'reduction_results_gpu' });
            this.forceResultsStaging = device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST, label: 'reduction_results_staging' });
        }
        device.queue.writeBuffer(this.forceResultsBuffer, 0, new Int32Array(4));

        const layout = staging.getLayout();
        const faces = vGrid.dataContract.getFaceMappings();
        const globals = vGrid.dataContract.getGlobalMappings();
        const isMono = vGrid.chunks.length === 1;
        const geometry = (buffer.layout && vGrid.dimensions) ? {
            strideRow: buffer.layout.strideRow, sliceSize: buffer.layout.sliceSize, strideFace: buffer.layout.strideFace,
            ghosts: vGrid.dataContract.ghostCells,
            nx: isMono ? vGrid.dimensions.nx : undefined, ny: isMono ? vGrid.dimensions.ny : undefined, nz: isMono ? (vGrid.dimensions.nz || 1) : undefined,
            isMonoChunk: isMono, boundaries: (vGrid.config?.boundaries || {}) as any
        } : undefined;

        const meta = await pipelineCache.getPipeline(device, 'Reduction', source, faces, layout, globals, [], workgroupSize, vGrid.dataContract.requirements.is3D, 'Reduction', 'main', geometry);

        staging.ensureBuffers(device);
        staging.updateStaging(0, [{ type: 'Reduction' }], faces, { p7: precisionScale });
        device.queue.writeBuffer(staging.uniformBuffer!, 0, staging.stagingBuffer!.buffer);

        const enc = device.createCommandEncoder({ label: 'mechanics_reduction_encoder' });
        const pass = enc.beginComputePass();
        pass.setPipeline(meta.pipeline);

        const stride = staging.getBytesPerChunkAligned();
        const wg = workgroupSize || { x: 16, y: 16, z: 1 };
        const globalSize = vGrid.dataContract.calculateGlobalBytes();

        for (const m of staging.getMetadata()) {
            pass.setBindGroup(0, this.getOrCreateBindGroup(device, meta, buffer, staging, m, stride, globalSize));
            const d = m.vChunk.localDimensions;
            pass.dispatchWorkgroups(Math.ceil(d.nx / wg.x), Math.ceil(d.ny / wg.y), Math.ceil((d.nz || 1) / wg.z));
        }
        pass.end();

        enc.copyBufferToBuffer(this.forceResultsBuffer, 0, this.forceResultsStaging!, 0, 16);
        device.queue.submit([enc.finish()]);

        await this.forceResultsStaging!.mapAsync(GPUMapMode.READ);
        const mapped = new Int32Array(this.forceResultsStaging!.getMappedRange());
        const out: number[] = [];
        for (let i = 0; i < numResults; i++) out.push(mapped[i] / precisionScale);
        this.forceResultsStaging!.unmap();
        return out;
    }

    private getOrCreateBindGroup(device: GPUDevice, pMeta: PipelineMetadata, buffer: MasterBuffer, staging: UniformRing, meta: ChunkDispatchMetadata, stride: number, globalSize: number): GPUBindGroup {
        let perPipe = this.bindGroupCache.get(pMeta.pipeline);
        if (!perPipe) { perPipe = new Map(); this.bindGroupCache.set(pMeta.pipeline, perPipe); }
        const key = `${meta.uniformOffset}_${meta.dataOffset}_${stride}_${buffer.gpuBuffer.size}_${globalSize}`;
        let bg = perPipe.get(key);
        if (bg) return bg;

        const slice = typeof buffer.getChunkBuffer === 'function'
            ? buffer.getChunkBuffer(meta.globalIdx)
            : { buffer: buffer.gpuBuffer, offset: meta.dataOffset, size: meta.dataSize };
        const entries: GPUBindGroupEntry[] = [
            { binding: 0, resource: { buffer: slice.buffer, offset: slice.offset, size: slice.size } },
            { binding: 4, resource: { buffer: staging.uniformBuffer!, offset: meta.uniformOffset, size: stride } },
            { binding: 1, resource: { buffer: this.forceResultsBuffer! } }
        ];
        if (pMeta.usesGlobals && buffer.gpuGlobalBuffer) {
            entries.push({ binding: 3, resource: { buffer: buffer.gpuGlobalBuffer, offset: 0, size: Math.max(globalSize, 16) } });
        }
        bg = device.createBindGroup({ layout: pMeta.pipeline.getBindGroupLayout(0), entries });
        perPipe.set(key, bg);
        return bg;
    }

    public destroy(): void {
        this.forceResultsBuffer?.destroy();
        this.forceResultsStaging?.destroy();
        this.bindGroupCache = new WeakMap();
    }
}
