import { IVirtualGrid, VirtualChunk, TopologyResolver } from '../topology/VirtualGrid';
import { HypercubeParams, HypercubeParameter, ChunkDispatchMetadata, PipelineMetadata } from '../infrastructure/types';
import { MasterBuffer } from '../memory/MasterBuffer';
import { ParityManager } from '../infrastructure/ParityManager';
import { createUniformLayout, UniformLayout } from './UniformLayout';

const gcd = (a: number, b: number): number => (b === 0 ? a : gcd(b, a % b));
const lcm = (a: number, b: number): number => (a * b) / gcd(a, b);

/**
 * Multi-parity uniform ring, host staging buffer, and GPUBindGroup cache.
 * Single parity source of truth: frame p always encodes slot offsets for tick % parityPeriod === p.
 */
export class UniformRing {
    public uniformBuffer?: GPUBuffer;
    public stagingBuffer?: Uint32Array;
    public paramNames: string[] = [];

    private f32View?: Float32Array;
    private dispatchMetadata: ChunkDispatchMetadata[] = [];
    private bytesPerChunkAligned: number = 0;
    private maxRules: number = 8;
    private parityPeriod: number = 1;
    private readonly topologyResolver = new TopologyResolver();
    private readonly layout: UniformLayout;

    private bindGroupMatrix: GPUBindGroup[][][] = [];
    private rules: PipelineMetadata[] = [];
    private globalBindGroup: GPUBindGroup | null = null;
    private ringSynced: boolean = false;
    private lastStateSignature: string = '';

    constructor(
        private vGrid: IVirtualGrid,
        private buffer: MasterBuffer,
        private parityManager: ParityManager,
        private device?: GPUDevice
    ) {
        if (vGrid.config?.params) this.paramNames = Object.keys(vGrid.config.params);
        const faceMappings = vGrid.dataContract.getFaceMappings();
        const totalFaceSlots = faceMappings.reduce((acc, f) => acc + (f.numSlots || 1), 0);

        this.parityPeriod = faceMappings.reduce((acc, f) => lcm(acc, Math.max(1, f.numSlots || 1)), 1);
        this.maxRules = Math.max(vGrid.config?.maxRules || 0, vGrid.dataContract.rules.length, 8);
        this.layout = createUniformLayout(Math.max(this.paramNames.length, 8), Math.max(totalFaceSlots, 16));

        const structBytes = this.layout.TOTAL_WORDS * 4;
        this.bytesPerChunkAligned = Math.max(256, Math.ceil(structBytes / 256) * 256);
        this.refreshMetadata();
    }

    public getMaxRules(): number { return this.maxRules; }
    public getParityPeriod(): number { return this.parityPeriod; }
    public getBytesPerChunkAligned(): number { return this.bytesPerChunkAligned; }
    public getBytesPerParityFrame(): number { return this.vGrid.chunks.length * this.maxRules * this.bytesPerChunkAligned; }
    public getLayout(): UniformLayout { return this.layout; }
    public getMetadata(): ChunkDispatchMetadata[] { return this.dispatchMetadata; }
    public getUniformBuffer(): GPUBuffer | undefined { return this.uniformBuffer; }
    public getStagingBuffer(): Uint32Array | undefined { return this.stagingBuffer; }
    public getRequiredParamNames(): string[] { return this.paramNames; }
    public setRules(rules: PipelineMetadata[]): void { this.rules = rules; }

    public refreshMetadata(): void {
        this.maxRules = Math.max(this.maxRules, this.vGrid.config?.maxRules || 0, this.vGrid.dataContract.rules.length, 8);
        const layout = this.buffer.layout;
        this.dispatchMetadata = this.vGrid.chunks.map((vChunk: VirtualChunk, i: number) => {
            const gid = (vChunk.z * this.vGrid.chunkLayout.y + vChunk.y) * this.vGrid.chunkLayout.x + vChunk.x;
            const origin = typeof this.vGrid.getChunkOrigin === 'function'
                ? this.vGrid.getChunkOrigin(vChunk)
                : { x: vChunk.x * vChunk.localDimensions.nx, y: vChunk.y * vChunk.localDimensions.ny, z: vChunk.z * (vChunk.localDimensions.nz || 1) };
            return {
                vChunk,
                uniformOffset: i * this.maxRules * this.bytesPerChunkAligned,
                dataOffset: gid * layout.strideChunkStandard * 4,
                dataSize: layout.strideChunkStandard * 4,
                atomicDataOffset: gid * layout.strideChunkAtomic * 4,
                atomicDataSize: layout.strideChunkAtomic * 4,
                globalIdx: gid,
                offsetX: origin.x, offsetY: origin.y, offsetZ: origin.z,
                topology: this.topologyResolver.resolve(vChunk, this.vGrid.chunkLayout, this.vGrid.config.boundaries)
            };
        });

        const totalSize = this.parityPeriod * this.getBytesPerParityFrame();
        if (!this.stagingBuffer || this.stagingBuffer.byteLength < totalSize) {
            this.stagingBuffer = new Uint32Array(totalSize / 4);
            this.f32View = new Float32Array(this.stagingBuffer.buffer);
        }
    }

    public ensureBuffers(device: GPUDevice = this.device!): void {
        this.device = device;
        const totalSize = this.parityPeriod * this.getBytesPerParityFrame();
        if (!this.uniformBuffer || this.uniformBuffer.size < totalSize) {
            this.uniformBuffer?.destroy();
            this.uniformBuffer = device.createBuffer({
                size: totalSize,
                usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
                label: 'binding_uniform_buffer'
            });
        }
    }

    public updateStaging(t: number, rules: any[], faceMappings: any[], overrides?: HypercubeParams): void {
        if (rules.length > this.maxRules) { this.maxRules = rules.length; this.refreshMetadata(); }
        this.ringSynced = false;
        this.writeFrameToBuffer(this.stagingBuffer!, this.f32View!, 0, this.maxRules, t, this.parityManager.currentTick, rules, faceMappings, overrides);
    }

    public updateAllParities(t: number, rules: any[], faceMappings: any[], overrides?: HypercubeParams): void {
        if (rules.length > this.maxRules) { this.maxRules = rules.length; this.refreshMetadata(); }
        const frameWords = this.getBytesPerParityFrame() / 4;
        for (let p = 0; p < this.parityPeriod; p++) {
            this.writeFrameToBuffer(this.stagingBuffer!, this.f32View!, p * frameWords, this.maxRules, t, p, rules, faceMappings, overrides);
        }
    }

    /**
     * Populates a caller-owned single-rule uniform buffer (e.g. Reduction) without mutating UniformRing state.
     */
    public writeStandaloneFrame(outU32: Uint32Array, tickVal: number, faceMappings: any[], overrides?: HypercubeParams): void {
        const outF32 = new Float32Array(outU32.buffer, outU32.byteOffset, outU32.length);
        this.writeFrameToBuffer(outU32, outF32, 0, 1, 0, tickVal, [{ type: 'standalone' }], faceMappings, overrides);
    }

    public sync(t: number, rules: any[], faceMappings: any[], overrides?: HypercubeParams): void {
        const prev = this.maxRules;
        this.updateStaging(t, rules, faceMappings, overrides);
        if (this.maxRules !== prev) this.invalidate();
        this.ensureBuffers(this.device!);
        this.device!.queue.writeBuffer(this.uniformBuffer!, 0, this.stagingBuffer!.buffer, 0, this.getBytesPerParityFrame());
        this.ringSynced = false;
    }

    /**
     * Writes exact (t, currentTick) into the active parity slot frame p = currentTick % parityPeriod
     * and uploads only that frame, keeping a single slot-pointer layout across batched and per-tick execution.
     */
    public syncTickFrame(t: number, rules: any[], faceMappings: any[], overrides?: HypercubeParams): number {
        const prev = this.maxRules;
        if (rules.length > this.maxRules) { this.maxRules = rules.length; this.refreshMetadata(); }
        const p = this.parityManager.currentTick % this.parityPeriod;
        const frameBytes = this.getBytesPerParityFrame();
        this.writeFrameToBuffer(this.stagingBuffer!, this.f32View!, (p * frameBytes) / 4, this.maxRules, t, this.parityManager.currentTick, rules, faceMappings, overrides);
        if (this.maxRules !== prev) this.invalidate();
        this.ensureBuffers(this.device!);
        this.device!.queue.writeBuffer(this.uniformBuffer!, p * frameBytes, this.stagingBuffer!.buffer as ArrayBuffer, p * frameBytes, frameBytes);
        this.ringSynced = false;
        return p;
    }

    public syncParityRing(t: number, rules: any[], faceMappings: any[], overrides?: HypercubeParams): boolean {
        const prev = this.maxRules;
        const sig = this.computeStateSignature(rules, overrides);
        if (this.ringSynced && sig === this.lastStateSignature && this.uniformBuffer) return false;
        this.updateAllParities(t, rules, faceMappings, overrides);
        if (this.maxRules !== prev) this.invalidate();
        this.ensureBuffers(this.device!);
        this.device!.queue.writeBuffer(this.uniformBuffer!, 0, this.stagingBuffer!.buffer);
        this.lastStateSignature = sig;
        this.ringSynced = true;
        return true;
    }

    public computeStateSignature(rules: any[], overrides?: HypercubeParams): string {
        const cfg = this.vGrid.config.params || {};
        const parts: string[] = [String(rules.length)];
        for (let r = 0; r < rules.length; r++) {
            for (let p = 0; p < this.layout.PARAMS_COUNT; p++) {
                parts.push(String(this.resolveParamValue(p, rules[r], cfg, overrides)));
            }
        }
        return parts.join(';');
    }

    public resolve(chunk: VirtualChunk, ruleIndex: number, paritySlot: number = 0): GPUBindGroup {
        const perParity = (this.bindGroupMatrix[paritySlot] ||= []);
        const perRule = (perParity[ruleIndex] ||= []);
        const existing = perRule[chunk.uid];
        if (existing) return existing;

        const pipeline = this.rules[ruleIndex];
        if (!pipeline) throw new Error(`[UniformRing] No pipeline metadata for rule index ${ruleIndex}. Ensure engine.use() has been called.`);
        const meta = this.dispatchMetadata[chunk.uid];
        if (!meta) throw new Error(`Physical metadata for chunk uid ${chunk.uid} not found.`);

        const uniformOffset = paritySlot * this.getBytesPerParityFrame() + meta.uniformOffset + ruleIndex * this.bytesPerChunkAligned;
        const entries: GPUBindGroupEntry[] = [
            { binding: 4, resource: { buffer: this.uniformBuffer!, offset: uniformOffset, size: this.bytesPerChunkAligned } }
        ];
        if (meta.dataSize > 0 && this.buffer.gpuBuffer) {
            const slice = this.buffer.getChunkBuffer(chunk.uid);
            entries.push({ binding: 0, resource: { buffer: slice.buffer, offset: slice.offset, size: slice.size } });
        }
        if (pipeline.usesAtomics && this.buffer.gpuAtomicBuffer && meta.atomicDataSize > 0) {
            entries.push({ binding: 1, resource: { buffer: this.buffer.gpuAtomicBuffer, offset: this.buffer.atomicOffset + meta.atomicDataOffset, size: meta.atomicDataSize } });
        }
        if (pipeline.usesGlobals && this.buffer.gpuGlobalBuffer && this.buffer.globalBufferSize > 0) {
            entries.push({ binding: 3, resource: { buffer: this.buffer.gpuGlobalBuffer, offset: this.buffer.globalOffset, size: this.buffer.globalBufferSize } });
        }
        const bg = this.device!.createBindGroup({ layout: pipeline.pipeline.getBindGroupLayout(0), entries });
        perRule[chunk.uid] = bg;
        return bg;
    }

    public resolveGlobal(): GPUBindGroup {
        if (this.globalBindGroup) return this.globalBindGroup;
        if (!this.rules[0]) throw new Error('resolveGlobal requires at least one rule to be set.');
        const entries: GPUBindGroupEntry[] = this.buffer.gpuGlobalBuffer
            ? [{ binding: 3, resource: { buffer: this.buffer.gpuGlobalBuffer, offset: this.buffer.globalOffset, size: this.buffer.globalBufferSize } }]
            : [];
        this.globalBindGroup = this.device!.createBindGroup({ layout: this.rules[0].pipeline.getBindGroupLayout(0), entries });
        return this.globalBindGroup;
    }

    public invalidate(): void {
        this.bindGroupMatrix = [];
        this.globalBindGroup = null;
        this.ringSynced = false;
        this.lastStateSignature = '';
        this.refreshMetadata();
    }

    public destroy(): void {
        this.uniformBuffer?.destroy();
        this.uniformBuffer = undefined;
        this.bindGroupMatrix = [];
        this.globalBindGroup = null;
    }

    private resolveParamValue(p: number, scheme: any, cfg: HypercubeParams, overrides?: HypercubeParams): number {
        const gKey = `p${p}`, sKey = this.paramNames[p];
        let val: HypercubeParameter = 0;
        if (overrides && sKey && overrides[sKey] !== undefined) val = overrides[sKey];
        else if (overrides && overrides[gKey] !== undefined) val = overrides[gKey];
        else if (scheme?.params && sKey && scheme.params[sKey] !== undefined) val = scheme.params[sKey];
        else if (scheme?.params && scheme.params[gKey] !== undefined) val = scheme.params[gKey];
        else if (sKey) val = cfg[sKey];
        const v = (typeof val === 'object' && val !== null) ? (val as any).value : val;
        return typeof v === 'number' ? v : 0;
    }

    private writeFrameToBuffer(
        u32: Uint32Array, f32: Float32Array, frameBase: number, ruleStride: number,
        t: number, tickVal: number, rules: any[], faceMappings: any[], overrides: HypercubeParams | undefined
    ): void {
        const ghosts = this.vGrid.dataContract?.requirements?.ghosts ?? 0;
        const L = this.layout;
        const u32Chunk = this.bytesPerChunkAligned / 4;
        const cfg = this.vGrid.config.params || {};

        for (let r = 0; r < rules.length; r++) {
            const scheme = rules[r];
            for (let i = 0; i < this.dispatchMetadata.length; i++) {
                const meta = this.dispatchMetadata[i];
                const b = frameBase + (i * ruleStride + r) * u32Chunk;
                const dim = meta.vChunk.localDimensions;

                u32[b + L.NX] = dim.nx;
                u32[b + L.NY] = dim.ny;
                u32[b + L.NZ] = dim.nz;
                u32[b + L.STRIDE_ROW] = this.buffer.layout?.strideRow || Math.ceil((dim.nx + ghosts * 2) / 16) * 16;
                u32[b + L.PHYSICAL_NY] = Math.floor(dim.ny + ghosts * 2);
                u32[b + L.OFFSET_X] = meta.offsetX || 0;
                u32[b + L.OFFSET_Y] = meta.offsetY || 0;
                u32[b + L.OFFSET_Z] = meta.offsetZ || 0;
                f32[b + L.T] = t;
                u32[b + L.TICK] = tickVal;
                u32[b + L.STRIDE_FACE] = this.buffer.strideFace;
                u32[b + L.NUM_FACES] = faceMappings.length;
                u32[b + L.SLICE_SIZE] = this.buffer.layout.sliceSize;

                for (let p = 0; p < L.PARAMS_COUNT; p++) f32[b + L.PARAMS_START + p] = this.resolveParamValue(p, scheme, cfg, overrides);
                for (let f = 0; f < L.FACES_COUNT; f++) u32[b + L.FACES_START + f] = 0;

                for (let f = 0; f < Math.min(faceMappings.length, L.FACES_COUNT); f++) {
                    const fm = faceMappings[f];
                    const numSlots = fm.numSlots || 1, comp = fm.numComponents || 1;
                    let slots: number[];
                    if (numSlots > 1) {
                        const m = tickVal % numSlots;
                        slots = [
                            fm.physicalOffset + m * comp,
                            fm.physicalOffset + ((m + 1) % numSlots) * comp,
                            fm.physicalOffset + ((m - 1 + numSlots) % numSlots) * comp,
                            fm.physicalOffset
                        ];
                    } else {
                        slots = [fm.physicalOffset, fm.physicalOffset, fm.physicalOffset, fm.physicalOffset];
                    }
                    for (let s = 0; s < Math.min(numSlots, 4); s++) u32[b + L.FACES_START + fm.pointerOffset + s] = slots[s];
                }

                const topo = meta.topology;
                u32[b + L.LEFT_ROLE] = topo.leftRole;
                u32[b + L.RIGHT_ROLE] = topo.rightRole;
                u32[b + L.TOP_ROLE] = topo.topRole;
                u32[b + L.BOTTOM_ROLE] = topo.bottomRole;
                u32[b + L.FRONT_ROLE] = topo.frontRole;
                u32[b + L.BACK_ROLE] = topo.backRole;
                u32[b + L.GHOSTS] = ghosts;
            }
        }
    }
}
