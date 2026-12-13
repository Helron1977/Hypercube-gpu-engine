import { IVirtualGrid } from '../topology/VirtualGrid';
import { MasterBuffer } from '../memory/MasterBuffer';
import { ParityManager } from '../infrastructure/ParityManager';
import { PipelineCache } from '../compiler/PipelineCache';
import { UniformRing } from '../binding/UniformRing';
import { ChunkDispatchMetadata, PipelineMetadata, WorkgroupSize } from '../infrastructure/types';

/**
 * Isolated GPU reduction pass with dedicated uniform buffer (never mutates UniformRing).
 * Supports lock-free bit-exact deterministic workgroup partial sums (workgroupReduceSlot + f64 CPU sum)
 * and f32 CAS reduction (workgroupReduceAdd / atomicAdd_reduction) for custom kernels.
 */
export class Reduction {
    private forceResultsBuffer?: GPUBuffer;
    private forceResultsStaging?: GPUBuffer;
    private partialsBuffer?: GPUBuffer;
    private partialsStaging?: GPUBuffer;
    private reductionUniformBuffer?: GPUBuffer;
    private reductionUniformStaging?: Uint32Array;
    private bindGroupCache: WeakMap<GPUComputePipeline, Map<string, GPUBindGroup>> = new WeakMap();

    public async reduce(
        device: GPUDevice,
        vGrid: IVirtualGrid,
        buffer: MasterBuffer,
        parityManager: ParityManager,
        pipelineCache: PipelineCache,
        uniforms: UniformRing,
        source: string,
        numResults: number = 1,
        workgroupSize?: WorkgroupSize
    ): Promise<number[]> {
        const strippedSrc = source.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/[^\n]*/g, '');
        const isDeterministic = /\bworkgroupReduceSlot\b/.test(strippedSrc);

        const layout = uniforms.getLayout();
        const faces = vGrid.dataContract.getFaceMappings();
        const globals = vGrid.dataContract.getGlobalMappings();
        const isMono = vGrid.chunks.length === 1;
        const geometry = (buffer.layout && vGrid.dimensions) ? {
            strideRow: buffer.layout.strideRow, sliceSize: buffer.layout.sliceSize, strideFace: buffer.layout.strideFace,
            ghosts: vGrid.dataContract.ghostCells,
            nx: isMono ? vGrid.dimensions.nx : undefined, ny: isMono ? vGrid.dimensions.ny : undefined, nz: isMono ? (vGrid.dimensions.nz || 1) : undefined,
            isMonoChunk: isMono, boundaries: vGrid.config?.boundaries || {}
        } : undefined;

        const meta = await pipelineCache.getPipeline(device, 'Reduction', source, faces, layout, globals, [], workgroupSize, vGrid.dataContract.requirements.is3D, 'Reduction', 'main', geometry);

        // Isolated per-chunk uniform buffer so UniformRing is NEVER mutated
        const stride = uniforms.getBytesPerChunkAligned();
        const totalUniformBytes = Math.max(vGrid.chunks.length, 1) * stride;
        if (!this.reductionUniformBuffer || this.reductionUniformBuffer.size < totalUniformBytes) {
            this.reductionUniformBuffer?.destroy();
            this.reductionUniformBuffer = device.createBuffer({
                size: totalUniformBytes,
                usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
                label: 'reduction_isolated_uniforms'
            });
            this.reductionUniformStaging = new Uint32Array(totalUniformBytes / 4);
            this.bindGroupCache = new WeakMap();
        }
        uniforms.writeStandaloneFrame(this.reductionUniformStaging!, parityManager.currentTick, faces, { p7: 1.0 });
        device.queue.writeBuffer(this.reductionUniformBuffer, 0, this.reductionUniformStaging!.buffer);

        const wg = workgroupSize || { x: 16, y: 16, z: 1 };
        const globalSize = vGrid.dataContract.calculateGlobalBytes();
        const dispatchMeta = uniforms.getMetadata();

        if (isDeterministic) {
            // Allocate 256-byte-aligned per-chunk partial sum slices (4 f32 slots per workgroup)
            const align = device.limits?.minStorageBufferOffsetAlignment || 256;
            const slices: { byteOffset: number; byteSize: number; wgCount: number; wgX: number; wgY: number; wgZ: number }[] = [];
            let cursor = 0;
            for (const m of dispatchMeta) {
                const d = m.vChunk.localDimensions;
                const wgX = Math.ceil(d.nx / wg.x), wgY = Math.ceil(d.ny / wg.y), wgZ = Math.ceil((d.nz || 1) / wg.z);
                const wgCount = wgX * wgY * wgZ;
                const byteSize = Math.ceil((wgCount * 16) / align) * align;
                slices.push({ byteOffset: cursor, byteSize, wgCount, wgX, wgY, wgZ });
                cursor += byteSize;
            }
            const totalPartialBytes = Math.max(cursor, 256);
            if (!this.partialsBuffer || this.partialsBuffer.size < totalPartialBytes) {
                this.partialsBuffer?.destroy();
                this.partialsStaging?.destroy();
                this.partialsBuffer = device.createBuffer({ size: totalPartialBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, label: 'reduction_partials_gpu' });
                this.partialsStaging = device.createBuffer({ size: totalPartialBytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST, label: 'reduction_partials_staging' });
                this.bindGroupCache = new WeakMap();
            }

            const enc = device.createCommandEncoder({ label: 'mechanics_reduction_deterministic_encoder' });
            const pass = enc.beginComputePass();
            pass.setPipeline(meta.pipeline);
            for (let i = 0; i < dispatchMeta.length; i++) {
                const s = slices[i];
                const bg = this.getOrCreateBindGroup(device, meta, buffer, dispatchMeta[i], i * stride, stride, globalSize, this.partialsBuffer, s.byteOffset, s.byteSize);
                pass.setBindGroup(0, bg);
                pass.dispatchWorkgroups(s.wgX, s.wgY, s.wgZ);
            }
            pass.end();
            enc.copyBufferToBuffer(this.partialsBuffer, 0, this.partialsStaging!, 0, totalPartialBytes);
            device.queue.submit([enc.finish()]);

            await this.partialsStaging!.mapAsync(GPUMapMode.READ);
            const mapped = new Float32Array(this.partialsStaging!.getMappedRange());
            const sums = new Float64Array(numResults);
            for (const s of slices) {
                const fBase = s.byteOffset / 4;
                for (let w = 0; w < s.wgCount; w++) {
                    const off = fBase + w * 4;
                    for (let r = 0; r < numResults; r++) sums[r] += mapped[off + r];
                }
            }
            this.partialsStaging!.unmap();
            return Array.from(sums);
        }

        // Legacy custom kernel path (f32 CAS into 16-byte results buffer)
        if (!this.forceResultsBuffer) {
            this.forceResultsBuffer = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST, label: 'reduction_results_gpu' });
            this.forceResultsStaging = device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST, label: 'reduction_results_staging' });
        }
        device.queue.writeBuffer(this.forceResultsBuffer, 0, new Float32Array(4));

        const enc = device.createCommandEncoder({ label: 'mechanics_reduction_encoder' });
        const pass = enc.beginComputePass();
        pass.setPipeline(meta.pipeline);
        for (let i = 0; i < dispatchMeta.length; i++) {
            const m = dispatchMeta[i];
            pass.setBindGroup(0, this.getOrCreateBindGroup(device, meta, buffer, m, i * stride, stride, globalSize, this.forceResultsBuffer, 0, 16));
            const d = m.vChunk.localDimensions;
            pass.dispatchWorkgroups(Math.ceil(d.nx / wg.x), Math.ceil(d.ny / wg.y), Math.ceil((d.nz || 1) / wg.z));
        }
        pass.end();

        enc.copyBufferToBuffer(this.forceResultsBuffer, 0, this.forceResultsStaging!, 0, 16);
        device.queue.submit([enc.finish()]);

        await this.forceResultsStaging!.mapAsync(GPUMapMode.READ);
        const mapped = new Float32Array(this.forceResultsStaging!.getMappedRange());
        const out: number[] = [];
        for (let i = 0; i < numResults; i++) out.push(mapped[i]);
        this.forceResultsStaging!.unmap();
        return out;
    }

    private getOrCreateBindGroup(
        device: GPUDevice, pMeta: PipelineMetadata, buffer: MasterBuffer, meta: ChunkDispatchMetadata,
        uniformOff: number, stride: number, globalSize: number, outBuf: GPUBuffer, outOff: number, outSize: number
    ): GPUBindGroup {
        let perPipe = this.bindGroupCache.get(pMeta.pipeline);
        if (!perPipe) { perPipe = new Map(); this.bindGroupCache.set(pMeta.pipeline, perPipe); }
        const key = `${uniformOff}_${meta.dataOffset}_${stride}_${buffer.gpuBuffer.size}_${globalSize}_${outOff}_${outSize}`;
        let bg = perPipe.get(key);
        if (bg) return bg;

        const slice = buffer.getChunkBuffer(meta.globalIdx);
        const entries: GPUBindGroupEntry[] = [
            { binding: 0, resource: { buffer: slice.buffer, offset: slice.offset, size: slice.size } },
            { binding: 4, resource: { buffer: this.reductionUniformBuffer!, offset: uniformOff, size: stride } },
            { binding: 1, resource: { buffer: outBuf, offset: outOff, size: outSize } }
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
        this.partialsBuffer?.destroy();
        this.partialsStaging?.destroy();
        this.reductionUniformBuffer?.destroy();
        this.forceResultsBuffer = undefined;
        this.forceResultsStaging = undefined;
        this.partialsBuffer = undefined;
        this.partialsStaging = undefined;
        this.reductionUniformBuffer = undefined;
        this.reductionUniformStaging = undefined;
        this.bindGroupCache = new WeakMap();
    }
}
