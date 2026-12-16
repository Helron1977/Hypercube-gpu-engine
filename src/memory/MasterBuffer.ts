import { IVirtualGrid, IPhysicalChunk, IMasterBuffer, GpuChunk } from '../topology/VirtualGrid';
import { MemoryLayout, LogicalPartitionMapper, HostMemory } from './MemoryLayout';
import { IGpuContext, StorageMode } from '../infrastructure/types';
import { ParityManager } from '../infrastructure/ParityManager';

export type { HostMemory };

export const MAX_SAMPLE_POINTS = 256;

export interface ChunkBufferSlice {
    buffer: GPUBuffer;
    offset: number;
    size: number;
}

export interface MemoryAllocationOptions {
    gpuBuffer?: GPUBuffer;
    gpuAtomicBuffer?: GPUBuffer;
    gpuGlobalBuffer?: GPUBuffer;
    gpuGlobalStagingBuffer?: GPUBuffer;
    stagingBuffer?: GPUBuffer;
    rawBuffer?: ArrayBuffer;
    rawAtomicBuffer?: ArrayBuffer;
    rawGlobalBuffer?: ArrayBuffer;
    globalOffset?: number;
    byteOffset?: number;
    atomicOffset?: number;
    storageMode?: StorageMode;
}

export class MasterBuffer implements IMasterBuffer {
    public readonly layout: MemoryLayout;
    public readonly storageMode: 'packed' | 'sharded';
    public readonly byteOffset: number = 0;
    public readonly atomicOffset: number = 0;
    public readonly globalOffset: number = 0;
    public readonly globalBufferSize: number = 0;

    private _gpuBuffer?: GPUBuffer;
    private readonly chunkBuffers: GPUBuffer[] = [];
    private readonly _gpuAtomicBuffer?: GPUBuffer;
    private readonly _gpuGlobalBuffer?: GPUBuffer;
    private readonly _gpuGlobalStagingBuffer?: GPUBuffer;
    private _stagingBuffer?: GPUBuffer;
    private _outputTexture?: GPUTexture;

    private _hostMemory: HostMemory | null = null;
    private _globalHostBuffer: ArrayBuffer | null = null;
    private _chunks: Map<string, GpuChunk> | null = null;
    private readonly faceMappingCache: Map<string, { mapping: any; hostViewOffset: number; faceIdx: number }> = new Map();
    private stagingLock: Promise<void> | null = null;
    private globalLock: Promise<void> | null = null;

    constructor(
        private vGrid: IVirtualGrid,
        private parity: ParityManager,
        private context: IGpuContext,
        private readonly options?: MemoryAllocationOptions,
        basePhysicalOffset: number = 0
    ) {
        this.layout = new MemoryLayout(vGrid, basePhysicalOffset);
        this.globalBufferSize = this.layout.globalByteLength;

        if (options?.rawBuffer || options?.rawAtomicBuffer) {
            this.ensureHostMirror();
        }
        if (options?.rawGlobalBuffer) {
            this._globalHostBuffer = options.rawGlobalBuffer;
        }

        const strideFaceBytes = this.layout.strideFace * 4;
        this.byteOffset = options?.byteOffset !== undefined ? options.byteOffset : basePhysicalOffset * strideFaceBytes;
        this.atomicOffset = options?.atomicOffset !== undefined ? options.atomicOffset : basePhysicalOffset * strideFaceBytes;
        this.globalOffset = options?.globalOffset || 0;

        // GPU storage allocation (hybrid Packed / Sharded)
        const device = context.device;
        const numChunks = vGrid.chunks.length;
        const chunkBytes = this.layout.strideChunkStandard * 4;
        const reqMode: StorageMode = options?.storageMode || vGrid.config?.storageMode || 'auto';
        const maxSingle = Math.min(device.limits?.maxBufferSize || 268_435_456, device.limits?.maxStorageBufferBindingSize || 134_217_728);

        if (options?.gpuBuffer) this.storageMode = 'packed';
        else if (reqMode === 'sharded' && this.layout.standardByteLength > 0) this.storageMode = 'sharded';
        else if (reqMode === 'auto' && numChunks > 1 && this.layout.standardByteLength > maxSingle) this.storageMode = 'sharded';
        else this.storageMode = 'packed';

        const rwUsage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        if (options?.gpuBuffer || this.layout.standardByteLength > 0) {
            if (this.storageMode === 'sharded') {
                for (let i = 0; i < numChunks; i++) {
                    this.chunkBuffers.push(device.createBuffer({ label: `hypercube_chunk_buffer_${i}`, size: Math.max(chunkBytes, 16), usage: rwUsage }));
                }
                this._gpuBuffer = this.chunkBuffers[0];
            } else {
                this._gpuBuffer = options?.gpuBuffer || device.createBuffer({ label: 'hypercube_master_buffer', size: this.layout.standardByteLength, usage: rwUsage });
            }
        }
        if (options?.gpuAtomicBuffer || this.layout.atomicByteLength > 0) {
            this._gpuAtomicBuffer = options?.gpuAtomicBuffer || device.createBuffer({ label: 'hypercube_atomic_buffer', size: this.layout.atomicByteLength, usage: rwUsage });
        }
        if (options?.gpuGlobalBuffer || this.globalBufferSize > 0) {
            const gSize = Math.max(this.globalBufferSize, 16);
            this._gpuGlobalBuffer = options?.gpuGlobalBuffer || device.createBuffer({ label: 'hypercube_global_buffer', size: gSize, usage: rwUsage });
            this._gpuGlobalStagingBuffer = options?.gpuGlobalStagingBuffer || device.createBuffer({ label: 'hypercube_global_staging', size: gSize, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        }
        if (options?.stagingBuffer) this._stagingBuffer = options.stagingBuffer;

        let hostViewOffset = 0;
        const mappingsSnap = this.layout.getFaceMappingsSnapshot();
        for (let faceIdx = 0; faceIdx < mappingsSnap.length; faceIdx++) {
            const mapping = mappingsSnap[faceIdx];
            this.faceMappingCache.set(mapping.name, { mapping, hostViewOffset, faceIdx });
            hostViewOffset += (mapping.numSlots || 1) * (mapping.numComponents || 1);
        }
    }

    public get hasHostMirror(): boolean { return this._hostMemory !== null; }
    public get hostMemory(): HostMemory { return this.ensureHostMirror(); }
    public get hasStagingBuffer(): boolean { return this._stagingBuffer !== undefined; }
    public get stagingBuffer(): GPUBuffer {
        return this._stagingBuffer || this.ensureStagingBuffer(Math.max(this.layout.standardByteLength + this.layout.atomicByteLength, 65536));
    }

    private ensureStagingBuffer(minBytes: number): GPUBuffer {
        const size = Math.max(minBytes, 16);
        if (!this._stagingBuffer || this._stagingBuffer.size < size) {
            this._stagingBuffer?.destroy();
            this._stagingBuffer = this.context.device.createBuffer({
                label: 'hypercube_unified_staging',
                size,
                usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST
            });
        }
        return this._stagingBuffer;
    }

    private ensureHostMirror(): HostMemory {
        if (!this._hostMemory) {
            const alloc = (p: ArrayBuffer | undefined, n: number) => (p && p.byteLength >= n) ? p : new ArrayBuffer(n);
            this._hostMemory = {
                standard: alloc(this.options?.rawBuffer, this.layout.standardByteLength),
                atomic: alloc(this.options?.rawAtomicBuffer, this.layout.atomicByteLength),
                global: this.rawGlobalBuffer
            };
            this._chunks = new LogicalPartitionMapper(this.layout, this._hostMemory).map();
        }
        return this._hostMemory;
    }

    public releaseHostMirror(): void {
        this._hostMemory = null;
        this._chunks = null;
        if (this._stagingBuffer) {
            this._stagingBuffer.destroy();
            this._stagingBuffer = undefined;
        }
    }

    public get rawBuffer(): ArrayBuffer { return this.ensureHostMirror().standard; }
    public get rawAtomicBuffer(): ArrayBuffer { return this.ensureHostMirror().atomic; }
    public get rawGlobalBuffer(): ArrayBuffer {
        if (!this._globalHostBuffer) {
            const req = this.layout.globalByteLength;
            const p = this.options?.rawGlobalBuffer;
            this._globalHostBuffer = (p && p.byteLength >= req) ? p : new ArrayBuffer(req);
        }
        return this._globalHostBuffer;
    }
    public get byteLength(): number { return this.layout.byteLength; }
    public get totalSlotsPerChunk(): number { return this.layout.totalSlotsPerChunk; }
    public get strideFace(): number { return this.layout.strideFace; }
    public get gpuBuffer(): GPUBuffer { return this._gpuBuffer!; }
    public get gpuAtomicBuffer(): GPUBuffer | undefined { return this._gpuAtomicBuffer; }
    public get gpuGlobalBuffer(): GPUBuffer | undefined { return this._gpuGlobalBuffer; }

    public get gpuOutputTexture(): GPUTexture {
        if (!this._outputTexture) {
            const dims = this.vGrid.config.dimensions;
            this._outputTexture = this.context.device.createTexture({
                label: 'hypercube_output_texture',
                size: [dims.nx, dims.ny, 1],
                format: 'rgba8unorm',
                usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC
            });
        }
        return this._outputTexture;
    }

    public getChunkBuffer(chunkIdx: number): ChunkBufferSlice {
        const chunkBytes = this.layout.strideChunkStandard * 4;
        if (this.storageMode === 'sharded') {
            const buf = this.chunkBuffers[chunkIdx];
            if (!buf) throw new Error(`[MasterBuffer] Sharded buffer for chunk ${chunkIdx} not found.`);
            return { buffer: buf, offset: 0, size: chunkBytes };
        }
        return { buffer: this._gpuBuffer!, offset: this.byteOffset + chunkIdx * chunkBytes, size: chunkBytes };
    }

    public getChunk(chunkId: string): GpuChunk {
        this.ensureHostMirror();
        const chunk = this._chunks!.get(chunkId);
        if (!chunk) throw new Error(`Chunk '${chunkId}' not found in MasterBuffer.`);
        return chunk;
    }

    public getFaceOffset(chunkIdx: number, faceIdx: number, slotIdx: number = 0): number { return this.layout.getFaceOffset(chunkIdx, faceIdx, slotIdx); }

    public syncToDevice(): void {
        const queue = this.context.device.queue;
        const mem = this.ensureHostMirror();
        if (this._gpuBuffer && this.layout.standardByteLength > 0) {
            if (this.storageMode === 'sharded') {
                const chunkBytes = this.layout.strideChunkStandard * 4;
                for (let c = 0; c < this.vGrid.chunks.length; c++) {
                    queue.writeBuffer(this.getChunkBuffer(c).buffer, 0, new Uint8Array(mem.standard, c * chunkBytes, chunkBytes), 0, chunkBytes);
                }
            } else {
                queue.writeBuffer(this._gpuBuffer, this.layout.basePhysicalOffset * this.layout.strideFace * 4, new Uint8Array(mem.standard), 0, this.layout.standardByteLength);
            }
        }
        if (this._gpuAtomicBuffer && this.layout.atomicByteLength > 0) {
            queue.writeBuffer(this._gpuAtomicBuffer, 0, new Uint8Array(mem.atomic), 0, this.layout.atomicByteLength);
        }
    }

    public syncGlobalsToDevice(): void {
        if (this._gpuGlobalBuffer) this.context.device.queue.writeBuffer(this._gpuGlobalBuffer, 0, this.rawGlobalBuffer);
    }

    public async syncToHost(): Promise<void> {
        await this.syncFacesToHost(this.layout.getFaceMappingsSnapshot().map(f => f.name));
    }

    public async syncFacesToHost(faces: (string | number)[]): Promise<void> {
        while (this.stagingLock) await this.stagingLock;
        let release!: () => void;
        this.stagingLock = new Promise(r => { release = r; });

        try {
            const device = this.context.device;
            const mappings = this.layout.getFaceMappingsSnapshot();
            const chunks = this.vGrid.chunks;

            const copies: { src: GPUBuffer; gpuOff: number; stageOff: number; hostOff: number; bytes: number; isStd: boolean }[] = [];
            let stageCursor = 0;
            for (const ref of faces) {
                const faceIdx = typeof ref === 'string' ? mappings.findIndex(f => f.name === ref) : ref;
                if (faceIdx === -1) continue;
                const binding = this.layout.getBinding(faceIdx);
                const m = mappings[faceIdx];
                const bytes = m.numComponents * this.layout.strideFace * 4;
                for (let s = 0; s < m.numSlots; s++) {
                    for (let c = 0; c < chunks.length; c++) {
                        const src = (binding === 0 && this.storageMode === 'sharded')
                            ? this.getChunkBuffer(c).buffer
                            : (binding === 0 ? this._gpuBuffer : this._gpuAtomicBuffer);
                        if (!src) continue;
                        const gpuOff = (binding === 0 && this.storageMode === 'sharded')
                            ? this.layout.getFaceOffset(0, faceIdx, s) * 4
                            : this.layout.getPhysicalFaceOffset(c, faceIdx, s) * 4;
                        copies.push({ src, gpuOff, stageOff: stageCursor, hostOff: this.layout.getFaceOffset(c, faceIdx, s) * 4, bytes, isStd: binding === 0 });
                        stageCursor += bytes;
                    }
                }
            }

            if (copies.length === 0) return;
            const staging = this.ensureStagingBuffer(stageCursor);
            const enc = device.createCommandEncoder();
            for (const op of copies) enc.copyBufferToBuffer(op.src, op.gpuOff, staging, op.stageOff, op.bytes);
            device.queue.submit([enc.finish()]);
            await device.queue.onSubmittedWorkDone();

            await staging.mapAsync(GPUMapMode.READ);
            try {
                const view = new Uint8Array(staging.getMappedRange());
                const mem = this.ensureHostMirror();
                const stdDst = new Uint8Array(mem.standard);
                const atomDst = new Uint8Array(mem.atomic);
                for (const op of copies) {
                    (op.isStd ? stdDst : atomDst).set(view.subarray(op.stageOff, op.stageOff + op.bytes), op.hostOff);
                }
            } finally {
                staging.unmap();
            }
        } finally {
            this.stagingLock = null;
            release();
        }
    }

    private resolveFaceGpuSlice(chunkIdx: number, faceIdx: number, slot: number, component: number): { buffer: GPUBuffer; byteOffset: number } | null {
        const binding = this.layout.getBinding(faceIdx);
        const compOff = component * this.layout.strideFace;
        if (binding === 0 && this.storageMode === 'sharded') {
            return {
                buffer: this.getChunkBuffer(chunkIdx).buffer,
                byteOffset: (this.layout.getFaceOffset(0, faceIdx, slot) + compOff) * 4
            };
        }
        const buf = binding === 0 ? this._gpuBuffer : this._gpuAtomicBuffer;
        if (!buf) return null;
        return {
            buffer: buf,
            byteOffset: (this.layout.getPhysicalFaceOffset(chunkIdx, faceIdx, slot) + compOff) * 4
        };
    }

    /**
     * Writes one padded chunk face slice directly to GPU VRAM without allocating a full-grid CPU HostMemory mirror.
     */
    public writeFaceSlice(chunkIdx: number, faceName: string, slot: number, component: number, paddedF32: Float32Array): void {
        const entry = this.faceMappingCache.get(faceName);
        if (!entry) throw new Error(`Face '${faceName}' not found in contract.`);
        const { mapping, hostViewOffset, faceIdx } = entry;
        if (component < 0 || component >= mapping.numComponents) {
            throw new Error(`Component index ${component} out of bounds for face '${faceName}' (numComponents=${mapping.numComponents}).`);
        }
        const target = this.resolveFaceGpuSlice(chunkIdx, faceIdx, slot, component);
        if (!target) throw new Error(`[MasterBuffer] GPU buffer unavailable for face '${faceName}'.`);
        this.context.device.queue.writeBuffer(target.buffer, target.byteOffset, paddedF32.buffer as ArrayBuffer, paddedF32.byteOffset, paddedF32.byteLength);

        if (this._hostMemory && this._chunks) {
            const chunk = this._chunks.get(this.vGrid.chunks[chunkIdx].id);
            if (chunk) chunk.physical.faces[hostViewOffset + slot * mapping.numComponents + component].set(paddedF32);
        }
    }

    /**
     * Reads one logical face (single-chunk or multi-chunk, packed or sharded) chunk-by-chunk
     * via a 1-chunk staging buffer without materializing a full-grid CPU HostMemory mirror.
     */
    public async readFaceDirect(faceName: string, slot: number, component: number = 0): Promise<Float32Array> {
        const entry = this.faceMappingCache.get(faceName);
        if (!entry) throw new Error(`Face '${faceName}' not found in contract.`);
        const { mapping, faceIdx } = entry;
        if (component < 0 || component >= mapping.numComponents) {
            throw new Error(`Component index ${component} out of bounds for face '${faceName}' (numComponents=${mapping.numComponents}).`);
        }

        while (this.stagingLock) await this.stagingLock;
        let release!: () => void;
        this.stagingLock = new Promise(r => { release = r; });

        try {
            const device = this.context.device;
            const chunks = this.vGrid.chunks;
            const bytesPerChunk = this.layout.strideFace * 4;
            const staging = this.ensureStagingBuffer(bytesPerChunk);
            const { nx: gNx, ny: gNy, nz: gNz } = this.vGrid.dimensions;
            const out = new Float32Array(gNx * gNy * (gNz || 1));

            for (let c = 0; c < chunks.length; c++) {
                const src = this.resolveFaceGpuSlice(c, faceIdx, slot, component);
                if (!src) continue;
                const enc = device.createCommandEncoder();
                enc.copyBufferToBuffer(src.buffer, src.byteOffset, staging, 0, bytesPerChunk);
                device.queue.submit([enc.finish()]);
                await device.queue.onSubmittedWorkDone();

                await staging.mapAsync(GPUMapMode.READ);
                try {
                    const srcF32 = new Float32Array(staging.getMappedRange(), 0, this.layout.strideFace);
                    const chunk = chunks[c];
                    if (chunks.length === 1) {
                        const extracted = LogicalPartitionMapper.extractInner(srcF32, this.layout.getMappingContext(chunk.id), out);
                        if (extracted === srcF32) out.set(srcF32.subarray(0, out.length));
                    } else {
                        const { nx: lNx, ny: lNy, nz: lNz } = chunk.localDimensions;
                        const realLNz = lNz || 1;
                        const local = LogicalPartitionMapper.extractInner(srcF32, this.layout.getMappingContext(chunk.id));
                        const { x: x0, y: y0, z: z0 } = this.vGrid.getChunkOrigin(chunk);
                        for (let z = 0; z < realLNz; z++) {
                            for (let y = 0; y < lNy; y++) {
                                const gStart = (z + z0) * gNy * gNx + (y + y0) * gNx + x0;
                                const lStart = z * lNy * lNx + y * lNx;
                                out.set(local.subarray(lStart, lStart + lNx), gStart);
                            }
                        }
                    }
                } finally {
                    staging.unmap();
                }
            }
            return out;
        } finally {
            this.stagingLock = null;
            release();
        }
    }

    /**
     * Samples up to MAX_SAMPLE_POINTS (256) individual (x, y, z) cells directly from GPU VRAM
     * via 4-byte-per-point copies in a single CommandEncoder (O(points * chunks) lookup).
     */
    public async sampleFacePoints(
        faceName: string,
        slot: number,
        points: Array<{ x: number; y: number; z?: number }>,
        component: number = 0
    ): Promise<Float32Array> {
        const entry = this.faceMappingCache.get(faceName);
        if (!entry) throw new Error(`Face '${faceName}' not found in contract.`);
        const { mapping, faceIdx } = entry;
        if (component < 0 || component >= mapping.numComponents) {
            throw new Error(`Component index ${component} out of bounds for face '${faceName}' (numComponents=${mapping.numComponents}).`);
        }
        if (points.length === 0) return new Float32Array(0);
        if (points.length > MAX_SAMPLE_POINTS) {
            throw new Error(`[MasterBuffer] sampleFacePoints: points count (${points.length}) exceeds MAX_SAMPLE_POINTS (${MAX_SAMPLE_POINTS}). Use readFace() for bulk reads.`);
        }

        const { nx: gNx, ny: gNy, nz: gNz } = this.vGrid.dimensions;
        const realGNz = gNz || 1;
        const ghosts = this.vGrid.dataContract.ghostCells || 0;
        const is3D = this.layout.pNz > 1;
        const chunks = this.vGrid.chunks;

        const copyOps: Array<{ buffer: GPUBuffer; byteOffset: number }> = [];
        for (let i = 0; i < points.length; i++) {
            const p = points[i];
            const px = Math.trunc(p.x), py = Math.trunc(p.y), pz = Math.trunc(p.z ?? 0);
            if (!Number.isInteger(p.x) || !Number.isInteger(p.y) || (p.z !== undefined && !Number.isInteger(p.z)) ||
                px < 0 || px >= gNx || py < 0 || py >= gNy || pz < 0 || pz >= realGNz) {
                throw new Error(`[MasterBuffer] sampleFacePoints: Point #${i} (${p.x}, ${p.y}, ${p.z ?? 0}) out of bounds for grid ${gNx}x${gNy}x${realGNz}.`);
            }
            let found = false;
            for (let c = 0; c < chunks.length; c++) {
                const chunk = chunks[c];
                const { x: x0, y: y0, z: z0 } = this.vGrid.getChunkOrigin(chunk);
                const { nx: lNx, ny: lNy, nz: lNz } = chunk.localDimensions;
                const realLNz = lNz || 1;
                if (px >= x0 && px < x0 + lNx && py >= y0 && py < y0 + lNy && pz >= z0 && pz < z0 + realLNz) {
                    const slice = this.resolveFaceGpuSlice(c, faceIdx, slot, component);
                    if (!slice) throw new Error(`[MasterBuffer] GPU buffer unavailable for face '${faceName}'.`);
                    const lx = px - x0, ly = py - y0, lz = pz - z0;
                    const zOff = is3D ? (lz + ghosts) * this.layout.sliceSize : 0;
                    const elemOff = zOff + (ly + ghosts) * this.layout.strideRow + (lx + ghosts);
                    copyOps.push({ buffer: slice.buffer, byteOffset: slice.byteOffset + elemOff * 4 });
                    found = true;
                    break;
                }
            }
            if (!found) throw new Error(`[MasterBuffer] sampleFacePoints: No chunk covers point (${px}, ${py}, ${pz}).`);
        }

        while (this.stagingLock) await this.stagingLock;
        let release!: () => void;
        this.stagingLock = new Promise(r => { release = r; });

        try {
            const device = this.context.device;
            const bytes = points.length * 4;
            const staging = this.ensureStagingBuffer(bytes);
            const enc = device.createCommandEncoder({ label: 'hypercube_sample_points' });
            for (let i = 0; i < copyOps.length; i++) {
                enc.copyBufferToBuffer(copyOps[i].buffer, copyOps[i].byteOffset, staging, i * 4, 4);
            }
            device.queue.submit([enc.finish()]);
            await device.queue.onSubmittedWorkDone();

            await staging.mapAsync(GPUMapMode.READ);
            try {
                const mapped = new Float32Array(staging.getMappedRange(), 0, points.length);
                return new Float32Array(mapped);
            } finally {
                staging.unmap();
            }
        } finally {
            this.stagingLock = null;
            release();
        }
    }

    public async readGlobalData(name: string): Promise<Float32Array | Int32Array> {
        while (this.globalLock) await this.globalLock;
        if (!this._gpuGlobalBuffer || !this._gpuGlobalStagingBuffer) throw new Error('Global storage not initialized.');
        const mapping = this.vGrid.dataContract.getGlobal(name);
        if (!mapping) throw new Error(`Global variable '${name}' not found.`);

        let release!: () => void;
        this.globalLock = new Promise(r => { release = r; });
        try {
            const device = this.context.device;
            const enc = device.createCommandEncoder();
            enc.copyBufferToBuffer(this._gpuGlobalBuffer, 0, this._gpuGlobalStagingBuffer, 0, this.layout.globalByteLength);
            device.queue.submit([enc.finish()]);
            await this._gpuGlobalStagingBuffer.mapAsync(GPUMapMode.READ);
            try {
                const full = this._gpuGlobalStagingBuffer.getMappedRange();
                const rawCopy = full.slice(mapping.byteOffset, mapping.byteOffset + mapping.count * 4);
                return (mapping.type === 'i32' || mapping.type === 'atomic_i32')
                    ? new Int32Array(rawCopy)
                    : new Float32Array(rawCopy);
            } finally {
                this._gpuGlobalStagingBuffer.unmap();
            }
        } finally {
            this.globalLock = null;
            release();
        }
    }

    public writeGlobalData(name: string, values: Float32Array | Int32Array | Uint8Array | number[]): void {
        if (!this._gpuGlobalBuffer) throw new Error('Global storage not initialized.');
        const mapping = this.vGrid.dataContract.getGlobal(name);
        if (!mapping) throw new Error(`Global variable '${name}' not found.`);

        let bytes: Uint8Array;
        if (values instanceof Uint8Array) {
            if (values.byteLength !== mapping.count * 4) {
                throw new Error(`[MasterBuffer] writeGlobalData('${name}'): expected ${mapping.count * 4} bytes, got ${values.byteLength}.`);
            }
            bytes = values;
        } else {
            if (values.length !== mapping.count) {
                throw new Error(`[MasterBuffer] writeGlobalData('${name}'): expected ${mapping.count} values, got ${values.length}.`);
            }
            const isInt = mapping.type === 'i32' || mapping.type === 'atomic_i32';
            const typed = isInt
                ? (values instanceof Int32Array ? values : Int32Array.from(values))
                : (values instanceof Float32Array ? values : Float32Array.from(values));
            bytes = new Uint8Array(typed.buffer, typed.byteOffset, typed.byteLength);
        }

        const copy = new Uint8Array(bytes.byteLength);
        copy.set(bytes);
        this.context.device.queue.writeBuffer(this._gpuGlobalBuffer, mapping.byteOffset, copy.buffer as ArrayBuffer, 0, copy.byteLength);
        if (this._globalHostBuffer) {
            new Uint8Array(this._globalHostBuffer, mapping.byteOffset, copy.byteLength).set(copy);
        }
    }

    public setFaceData(chunkId: string, faceName: string, data: Float32Array | number[], fillAllPingPong: boolean = false, parity?: number, component: number = 0): void {
        const chunk = this.getChunk(chunkId);
        const entry = this.faceMappingCache.get(faceName);
        if (!entry) throw new Error(`Face '${faceName}' not found in contract.`);
        const { mapping, hostViewOffset } = entry;
        if (component < 0 || component >= mapping.numComponents) {
            throw new Error(`Component index ${component} out of bounds for face '${faceName}' (numComponents=${mapping.numComponents}).`);
        }
        if (fillAllPingPong) {
            for (let s = 0; s < mapping.numSlots; s++) chunk.physical.faces[hostViewOffset + s * mapping.numComponents + component].set(data);
        } else {
            const slot = parity !== undefined ? parity : this.parity.getFaceIndices(faceName).slotWrite;
            chunk.physical.faces[hostViewOffset + slot * mapping.numComponents + component].set(data);
        }
    }

    public getFaceData(chunkId: string, faceName: string, parity?: number, component: number = 0): Float32Array {
        const chunk = this.getChunk(chunkId);
        const entry = this.faceMappingCache.get(faceName);
        if (!entry) throw new Error(`Face '${faceName}' not found in contract.`);
        const { mapping, hostViewOffset } = entry;
        if (component < 0 || component >= mapping.numComponents) {
            throw new Error(`Component index ${component} out of bounds for face '${faceName}' (numComponents=${mapping.numComponents}).`);
        }
        const slot = parity !== undefined ? parity : this.parity.getFaceIndices(faceName).slotRead;
        return chunk.physical.faces[hostViewOffset + slot * mapping.numComponents + component];
    }

    public destroy(): void {
        this.releaseHostMirror();
        if (this.storageMode === 'sharded') {
            for (const buf of this.chunkBuffers) buf.destroy();
            this.chunkBuffers.length = 0;
        } else {
            this._gpuBuffer?.destroy();
        }
        this._gpuAtomicBuffer?.destroy();
        this._gpuGlobalBuffer?.destroy();
        this._gpuGlobalStagingBuffer?.destroy();
        this._outputTexture?.destroy();
        this._outputTexture = undefined;
    }
}
