import { IVirtualGrid } from '../topology/VirtualGrid';
import { MasterBuffer } from '../memory/MasterBuffer';
import { ParityManager } from '../infrastructure/ParityManager';
import { PipelineCache } from '../compiler/PipelineCache';
import { UniformRing } from '../binding/UniformRing';
import { ChunkDispatchMetadata, PipelineMetadata, ReductionDispatchOptions, WorkgroupSize } from '../infrastructure/types';

export interface ReduceChunkSlice {
    byteOffset: number;
    byteSize: number;
    wgCount: number;
    wgX: number;
    wgY: number;
    wgZ: number;
}

export interface CompiledGpuReducePass {
    label: string;
    pass1Pipeline: GPUComputePipeline;
    perParity: GPUBindGroup[][];
    slices: ReduceChunkSlice[];
    finalizePipeline: GPUComputePipeline;
    finalizeBindGroup: GPUBindGroup;
    dispose: () => void;
}

const FINALIZE_REDUCE_WGSL = `
struct SliceMeta {
    fBase: u32,
    wgCount: u32,
};
struct FinalizeUniforms {
    globalBaseIdx: u32,
    numResults: u32,
    numChunks: u32,
    _pad: u32,
};
@group(0) @binding(0) var<storage, read> partials: array<f32>;
@group(0) @binding(1) var<storage, read> slices: array<SliceMeta>;
@group(0) @binding(2) var<storage, read_write> globals: array<f32>;
@group(0) @binding(3) var<uniform> u: FinalizeUniforms;
var<workgroup> _hc_fin_hi: array<f32, 256>;
var<workgroup> _hc_fin_lo: array<f32, 256>;

fn _hc_two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = a + b;
    let bb = s - a;
    let err = (a - (s - bb)) + (b - bb);
    return vec2<f32>(s, err);
}

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32) {
    for (var r: u32 = 0u; r < u.numResults; r = r + 1u) {
        var hi: f32 = 0.0;
        var lo: f32 = 0.0;
        for (var c: u32 = 0u; c < u.numChunks; c = c + 1u) {
            let sl = slices[c];
            for (var w: u32 = lid; w < sl.wgCount; w = w + 256u) {
                let ts = _hc_two_sum(hi, partials[sl.fBase + w * 4u + r]);
                hi = ts.x;
                lo = lo + ts.y;
            }
        }
        let norm0 = _hc_two_sum(hi, lo);
        _hc_fin_hi[lid] = norm0.x;
        _hc_fin_lo[lid] = norm0.y;
        workgroupBarrier();
        var stride: u32 = 128u;
        loop {
            if (stride == 0u) { break; }
            if (lid < stride) {
                let ts = _hc_two_sum(_hc_fin_hi[lid], _hc_fin_hi[lid + stride]);
                let loSum = _hc_fin_lo[lid] + _hc_fin_lo[lid + stride] + ts.y;
                let norm = _hc_two_sum(ts.x, loSum);
                _hc_fin_hi[lid] = norm.x;
                _hc_fin_lo[lid] = norm.y;
            }
            workgroupBarrier();
            stride = stride >> 1u;
        }
        if (lid == 0u) {
            globals[u.globalBaseIdx + r] = _hc_fin_hi[0u] + _hc_fin_lo[0u];
        }
        workgroupBarrier();
    }
}
`;

/**
 * Isolated GPU reduction pass with dedicated uniform buffer (never mutates UniformRing).
 * Supports:
 * - 2-pass GPU-only deterministic reduction directly into gpuGlobalBuffer (zero CPU round-trip)
 * - Deterministic workgroup partial sums + f64 CPU finalization for on-demand host readback
 * - f32 CAS reduction (workgroupReduceAdd / atomicAdd_reduction) for custom kernels
 */
export class Reduction {
    private forceResultsBuffer?: GPUBuffer;
    private forceResultsStaging?: GPUBuffer;
    private partialsBuffer?: GPUBuffer;
    private singleResultBuffer?: GPUBuffer;
    private singleResultStaging?: GPUBuffer;
    private reduceSlicesBuffer?: GPUBuffer;
    private reduceFinUniformBuffer?: GPUBuffer;
    private reduceFinBindGroup?: GPUBindGroup;
    private reduceFinCacheKey?: string;
    private reductionUniformBuffer?: GPUBuffer;
    private reductionUniformStaging?: Uint32Array;
    private lastUniformParityKey?: string;
    private finalizePipeline?: GPUComputePipeline;
    private finalizeDevice?: GPUDevice;
    private compiledDisposers: Set<() => void> = new Set();
    private bindGroupCache: WeakMap<GPUComputePipeline, Map<string, GPUBindGroup>> = new WeakMap();

    private ensureFinalizePipeline(device: GPUDevice): GPUComputePipeline {
        if (!this.finalizePipeline || this.finalizeDevice !== device) {
            const mod = device.createShaderModule({ label: 'reduction_finalize_wgsl', code: FINALIZE_REDUCE_WGSL });
            this.finalizePipeline = device.createComputePipeline({
                label: 'reduction_finalize_pipeline',
                layout: 'auto',
                compute: { module: mod, entryPoint: 'main' }
            });
            this.finalizeDevice = device;
            this.reduceFinBindGroup = undefined;
            this.reduceFinCacheKey = undefined;
        }
        return this.finalizePipeline;
    }

    /**
     * Builds a 1D 256-thread coalesced deterministic sum kernel (8 elements per thread)
     * paired with an explicit typed ReductionDispatchOptions object (zero magic WGSL comments).
     */
    public static buildDefaultSumKernel(
        vGrid: IVirtualGrid,
        buffer: MasterBuffer,
        faceName: string
    ): { source: string; dispatch: ReductionDispatchOptions } {
        const is3D = !!vGrid.dataContract.requirements.is3D;
        const ghosts = vGrid.dataContract.ghostCells || 0;
        const layout = buffer.layout;
        const isLinear = ghosts === 0 && !!layout && vGrid.chunks.length > 0 && vGrid.chunks.every(c => {
            const d = c.localDimensions;
            return layout.strideRow === d.nx && (!is3D || layout.sliceSize === d.nx * d.ny);
        });
        const sampleStmt = isLinear
            ? `acc = acc + read_${faceName}(idx, 0u${is3D ? ', 0u' : ''});`
            : is3D
                ? `let nxy = nx * ny; let z = idx / nxy; let rem = idx - z * nxy; let y = rem / nx; let x = rem - y * nx; acc = acc + read_${faceName}(x, y, z);`
                : `let y = idx / nx; let x = idx - y * nx; acc = acc + read_${faceName}(x, y);`;

        const source = `@compute @workgroup_size(HYPERCUBE_WG_X, 1, 1)
fn main(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let wgIdx = wg.y * nwg.x + wg.x;
    let nx = uniforms.nx;
    let ny = uniforms.ny;
    let total = nx * ny${is3D ? ' * uniforms.nz' : ''};
    let base = wgIdx * (HYPERCUBE_WG_X * 8u) + lid;
    var acc: f32 = 0.0;
    for (var k: u32 = 0u; k < 8u; k = k + 1u) {
        let idx = base + k * HYPERCUBE_WG_X;
        if (idx < total) {
            ${sampleStmt}
        }
    }
    workgroupReduceSlot(0u, wgIdx, lid, acc);
}`;
        return { source, dispatch: { mode: 'flat1d', elementsPerThread: 8 } };
    }

    private resolveDispatch(
        dispatch: ReductionDispatchOptions | undefined,
        workgroupSize: WorkgroupSize | undefined,
        dispatchMeta: ChunkDispatchMetadata[],
        align: number
    ): { effectiveWg: WorkgroupSize; slices: ReduceChunkSlice[]; totalPartialBytes: number } {
        const slices: ReduceChunkSlice[] = [];
        let cursor = 0;

        if (dispatch?.mode === 'flat1d') {
            const elemsPerThread = Math.max(1, dispatch.elementsPerThread ?? 8);
            const effectiveWg: WorkgroupSize = { x: 256, y: 1, z: 1 };
            const cellsPerWg = effectiveWg.x * elemsPerThread;
            for (const m of dispatchMeta) {
                const d = m.vChunk.localDimensions;
                const total = d.nx * d.ny * (d.nz || 1);
                const wgCount = Math.max(1, Math.ceil(total / cellsPerWg));
                const wgX = Math.min(wgCount, 65535);
                const wgY = Math.ceil(wgCount / 65535);
                const byteSize = Math.ceil((wgX * wgY * 16) / align) * align;
                slices.push({ byteOffset: cursor, byteSize, wgCount: wgX * wgY, wgX, wgY, wgZ: 1 });
                cursor += byteSize;
            }
            return { effectiveWg, slices, totalPartialBytes: Math.max(cursor, 256) };
        }

        const effectiveWg = workgroupSize || { x: 16, y: 16, z: 1 };
        for (const m of dispatchMeta) {
            const d = m.vChunk.localDimensions;
            const wgX = Math.ceil(d.nx / effectiveWg.x), wgY = Math.ceil(d.ny / effectiveWg.y), wgZ = Math.ceil((d.nz || 1) / effectiveWg.z);
            const wgCount = wgX * wgY * wgZ;
            const byteSize = Math.ceil((wgCount * 16) / align) * align;
            slices.push({ byteOffset: cursor, byteSize, wgCount, wgX, wgY, wgZ });
            cursor += byteSize;
        }
        return { effectiveWg, slices, totalPartialBytes: Math.max(cursor, 256) };
    }

    public static recordGpuReduce(encoder: GPUCommandEncoder, compiled: CompiledGpuReducePass, paritySlot: number): void {
        const p = ((paritySlot % compiled.perParity.length) + compiled.perParity.length) % compiled.perParity.length;
        const pass1 = encoder.beginComputePass({ label: `reduce_pass1_${compiled.label}` });
        pass1.setPipeline(compiled.pass1Pipeline);
        const bgs = compiled.perParity[p];
        for (let i = 0; i < bgs.length; i++) {
            const s = compiled.slices[i];
            pass1.setBindGroup(0, bgs[i]);
            pass1.dispatchWorkgroups(s.wgX, s.wgY, s.wgZ);
        }
        pass1.end();

        const pass2 = encoder.beginComputePass({ label: `reduce_pass2_${compiled.label}` });
        pass2.setPipeline(compiled.finalizePipeline);
        pass2.setBindGroup(0, compiled.finalizeBindGroup);
        pass2.dispatchWorkgroups(1, 1, 1);
        pass2.end();
    }

    public async prepareGpuReduce(
        device: GPUDevice,
        vGrid: IVirtualGrid,
        buffer: MasterBuffer,
        pipelineCache: PipelineCache,
        uniforms: UniformRing,
        source: string,
        targetGlobalName: string,
        workgroupSize?: WorkgroupSize,
        dispatch?: ReductionDispatchOptions
    ): Promise<CompiledGpuReducePass> {
        const gm = vGrid.dataContract.getGlobal(targetGlobalName);
        if (!gm || !buffer.gpuGlobalBuffer) {
            throw new Error(`[Reduction] Target global '${targetGlobalName}' not available in gpuGlobalBuffer.`);
        }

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

        const dispatchMeta = uniforms.getMetadata();
        const align = device.limits?.minStorageBufferOffsetAlignment || 256;
        const requestedWg = dispatch?.mode === 'flat1d' ? { x: 256, y: 1, z: 1 } : (workgroupSize || { x: 16, y: 16, z: 1 });
        const meta = await pipelineCache.getPipeline(device, `Reduce_${targetGlobalName}`, source, faces, layout, globals, [], requestedWg, vGrid.dataContract.requirements.is3D, 'Reduction', 'main', geometry);
        const { slices, totalPartialBytes } = this.resolveDispatch(dispatch, meta.workgroupSize || requestedWg, dispatchMeta, align);

        const finPipe = this.ensureFinalizePipeline(device);

        const period = Math.max(1, uniforms.getParityPeriod());
        const stride = uniforms.getBytesPerChunkAligned();
        const numChunks = Math.max(dispatchMeta.length, 1);
        const frameBytes = numChunks * stride;
        const totalUniformBytes = period * frameBytes;

        const ownedUniformBuf = device.createBuffer({
            size: totalUniformBytes,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
            label: `reduce_gpu_uniforms_${targetGlobalName}`
        });
        const staging = new Uint32Array(totalUniformBytes / 4);
        const frameWords = frameBytes / 4;
        for (let p = 0; p < period; p++) {
            uniforms.writeStandaloneFrame(staging.subarray(p * frameWords, (p + 1) * frameWords), p, faces, { p7: 1.0 });
        }
        device.queue.writeBuffer(ownedUniformBuf, 0, staging);

        const ownedPartialsBuf = device.createBuffer({
            size: totalPartialBytes,
            usage: GPUBufferUsage.STORAGE,
            label: `reduce_gpu_partials_${targetGlobalName}`
        });

        const sliceMetaData = new Uint32Array(Math.max(slices.length * 2, 4));
        for (let i = 0; i < slices.length; i++) {
            sliceMetaData[i * 2] = slices[i].byteOffset / 4;
            sliceMetaData[i * 2 + 1] = slices[i].wgCount;
        }
        const ownedSlicesBuf = device.createBuffer({
            size: sliceMetaData.byteLength,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
            label: `reduce_gpu_slices_${targetGlobalName}`
        });
        device.queue.writeBuffer(ownedSlicesBuf, 0, sliceMetaData);

        const count = Math.min(gm.count, 4);
        const finUniformData = new Uint32Array([gm.byteOffset / 4, count, slices.length, 0]);
        const ownedFinUniformBuf = device.createBuffer({
            size: 16,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
            label: `reduce_gpu_fin_u_${targetGlobalName}`
        });
        device.queue.writeBuffer(ownedFinUniformBuf, 0, finUniformData);

        const globalSize = Math.max(vGrid.dataContract.calculateGlobalBytes(), 16);
        const perParity: GPUBindGroup[][] = [];
        for (let p = 0; p < period; p++) {
            const bgs: GPUBindGroup[] = [];
            for (let i = 0; i < dispatchMeta.length; i++) {
                const m = dispatchMeta[i];
                const s = slices[i];
                const chunkSlice = buffer.getChunkBuffer(m.globalIdx);
                const entries: GPUBindGroupEntry[] = [
                    { binding: 0, resource: { buffer: chunkSlice.buffer, offset: chunkSlice.offset, size: chunkSlice.size } },
                    { binding: 4, resource: { buffer: ownedUniformBuf, offset: p * frameBytes + i * stride, size: stride } },
                    { binding: 1, resource: { buffer: ownedPartialsBuf, offset: s.byteOffset, size: s.byteSize } }
                ];
                if (meta.usesGlobals) {
                    entries.push({ binding: 3, resource: { buffer: buffer.gpuGlobalBuffer, offset: 0, size: globalSize } });
                }
                bgs.push(device.createBindGroup({ layout: meta.pipeline.getBindGroupLayout(0), entries }));
            }
            perParity.push(bgs);
        }

        const finalizeBindGroup = device.createBindGroup({
            layout: finPipe.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: ownedPartialsBuf, offset: 0, size: totalPartialBytes } },
                { binding: 1, resource: { buffer: ownedSlicesBuf, offset: 0, size: sliceMetaData.byteLength } },
                { binding: 2, resource: { buffer: buffer.gpuGlobalBuffer, offset: 0, size: globalSize } },
                { binding: 3, resource: { buffer: ownedFinUniformBuf, offset: 0, size: 16 } }
            ]
        });

        let disposed = false;
        const dispose = () => {
            if (disposed) return;
            disposed = true;
            ownedUniformBuf.destroy();
            ownedPartialsBuf.destroy();
            ownedSlicesBuf.destroy();
            ownedFinUniformBuf.destroy();
            this.compiledDisposers.delete(dispose);
        };
        this.compiledDisposers.add(dispose);

        return {
            label: targetGlobalName,
            pass1Pipeline: meta.pipeline,
            perParity,
            slices,
            finalizePipeline: finPipe,
            finalizeBindGroup,
            dispose
        };
    }

    public async reduce(
        device: GPUDevice,
        vGrid: IVirtualGrid,
        buffer: MasterBuffer,
        parityManager: ParityManager,
        pipelineCache: PipelineCache,
        uniforms: UniformRing,
        source: string,
        numResults: number = 1,
        workgroupSize?: WorkgroupSize,
        dispatch?: ReductionDispatchOptions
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

        const dispatchMeta = uniforms.getMetadata();
        const align = device.limits?.minStorageBufferOffsetAlignment || 256;
        const requestedWg = dispatch?.mode === 'flat1d' ? { x: 256, y: 1, z: 1 } : (workgroupSize || { x: 16, y: 16, z: 1 });
        const meta = await pipelineCache.getPipeline(device, 'Reduction', source, faces, layout, globals, [], requestedWg, vGrid.dataContract.requirements.is3D, 'Reduction', 'main', geometry);
        const { slices, totalPartialBytes } = this.resolveDispatch(dispatch, meta.workgroupSize || requestedWg, dispatchMeta, align);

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
            this.lastUniformParityKey = undefined;
            this.bindGroupCache = new WeakMap();
        }
        const period = Math.max(1, uniforms.getParityPeriod());
        const paritySlot = ((parityManager.currentTick % period) + period) % period;
        const uniformKey = `${paritySlot}_${vGrid.chunks.length}_${stride}_${faces.length}`;
        if (this.lastUniformParityKey !== uniformKey) {
            uniforms.writeStandaloneFrame(this.reductionUniformStaging!, parityManager.currentTick, faces, { p7: 1.0 });
            device.queue.writeBuffer(this.reductionUniformBuffer, 0, this.reductionUniformStaging!.buffer);
            this.lastUniformParityKey = uniformKey;
        }

        const globalSize = vGrid.dataContract.calculateGlobalBytes();

        if (isDeterministic) {
            const finPipe = this.ensureFinalizePipeline(device);
            if (!this.partialsBuffer || this.partialsBuffer.size < totalPartialBytes) {
                this.partialsBuffer?.destroy();
                this.partialsBuffer = device.createBuffer({ size: totalPartialBytes, usage: GPUBufferUsage.STORAGE, label: 'reduction_partials_gpu' });
                this.bindGroupCache = new WeakMap();
                this.reduceFinBindGroup = undefined;
                this.reduceFinCacheKey = undefined;
            }
            if (!this.singleResultBuffer) {
                this.singleResultBuffer = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, label: 'reduction_single_total_gpu' });
                this.singleResultStaging = device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST, label: 'reduction_single_total_staging' });
            }

            const count = Math.min(Math.max(1, numResults), 4);
            const sliceKey = `${this.partialsBuffer.size}_${count}_` + slices.map(s => `${s.byteOffset}:${s.wgCount}`).join(',');
            if (!this.reduceFinBindGroup || this.reduceFinCacheKey !== sliceKey) {
                const sliceMetaData = new Uint32Array(Math.max(slices.length * 2, 4));
                for (let i = 0; i < slices.length; i++) {
                    sliceMetaData[i * 2] = slices[i].byteOffset / 4;
                    sliceMetaData[i * 2 + 1] = slices[i].wgCount;
                }
                if (!this.reduceSlicesBuffer || this.reduceSlicesBuffer.size < sliceMetaData.byteLength) {
                    this.reduceSlicesBuffer?.destroy();
                    this.reduceSlicesBuffer = device.createBuffer({
                        size: sliceMetaData.byteLength,
                        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
                        label: 'reduction_single_slices'
                    });
                }
                device.queue.writeBuffer(this.reduceSlicesBuffer, 0, sliceMetaData);

                if (!this.reduceFinUniformBuffer) {
                    this.reduceFinUniformBuffer = device.createBuffer({
                        size: 16,
                        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
                        label: 'reduction_single_fin_u'
                    });
                }
                device.queue.writeBuffer(this.reduceFinUniformBuffer, 0, new Uint32Array([0, count, slices.length, 0]));

                this.reduceFinBindGroup = device.createBindGroup({
                    layout: finPipe.getBindGroupLayout(0),
                    entries: [
                        { binding: 0, resource: { buffer: this.partialsBuffer, offset: 0, size: totalPartialBytes } },
                        { binding: 1, resource: { buffer: this.reduceSlicesBuffer, offset: 0, size: sliceMetaData.byteLength } },
                        { binding: 2, resource: { buffer: this.singleResultBuffer, offset: 0, size: 16 } },
                        { binding: 3, resource: { buffer: this.reduceFinUniformBuffer, offset: 0, size: 16 } }
                    ]
                });
                this.reduceFinCacheKey = sliceKey;
            }

            const enc = device.createCommandEncoder({ label: 'mechanics_reduction_deterministic_encoder' });
            const pass1 = enc.beginComputePass();
            pass1.setPipeline(meta.pipeline);
            for (let i = 0; i < dispatchMeta.length; i++) {
                const s = slices[i];
                const bg = this.getOrCreateBindGroup(device, meta, buffer, dispatchMeta[i], i * stride, stride, globalSize, this.partialsBuffer, s.byteOffset, s.byteSize);
                pass1.setBindGroup(0, bg);
                pass1.dispatchWorkgroups(s.wgX, s.wgY, s.wgZ);
            }
            pass1.end();

            const pass2 = enc.beginComputePass();
            pass2.setPipeline(finPipe);
            pass2.setBindGroup(0, this.reduceFinBindGroup);
            pass2.dispatchWorkgroups(1, 1, 1);
            pass2.end();

            enc.copyBufferToBuffer(this.singleResultBuffer, 0, this.singleResultStaging!, 0, 16);
            device.queue.submit([enc.finish()]);

            await this.singleResultStaging!.mapAsync(GPUMapMode.READ, 0, 16);
            const mapped = new Float32Array(this.singleResultStaging!.getMappedRange(0, 16));
            const out: number[] = [];
            for (let r = 0; r < numResults; r++) out.push(mapped[r]);
            this.singleResultStaging!.unmap();
            return out;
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
            const s = slices[i];
            pass.setBindGroup(0, this.getOrCreateBindGroup(device, meta, buffer, m, i * stride, stride, globalSize, this.forceResultsBuffer, 0, 16));
            pass.dispatchWorkgroups(s.wgX, s.wgY, s.wgZ);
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
        for (const dispose of Array.from(this.compiledDisposers)) dispose();
        this.compiledDisposers.clear();
        this.forceResultsBuffer?.destroy();
        this.forceResultsStaging?.destroy();
        this.partialsBuffer?.destroy();
        this.singleResultBuffer?.destroy();
        this.singleResultStaging?.destroy();
        this.reduceSlicesBuffer?.destroy();
        this.reduceFinUniformBuffer?.destroy();
        this.reductionUniformBuffer?.destroy();
        this.forceResultsBuffer = undefined;
        this.forceResultsStaging = undefined;
        this.partialsBuffer = undefined;
        this.singleResultBuffer = undefined;
        this.singleResultStaging = undefined;
        this.reduceSlicesBuffer = undefined;
        this.reduceFinUniformBuffer = undefined;
        this.reduceFinBindGroup = undefined;
        this.reduceFinCacheKey = undefined;
        this.reductionUniformBuffer = undefined;
        this.reductionUniformStaging = undefined;
        this.lastUniformParityKey = undefined;
        this.finalizePipeline = undefined;
        this.finalizeDevice = undefined;
        this.bindGroupCache = new WeakMap();
    }
}
