import { IVirtualGrid, IPhysicalChunk, IMasterBuffer, GpuChunk } from '../topology/GridAbstractions';
import { MemoryLayout } from './MemoryLayout';
import { GpuStorage, ChunkBufferSlice } from './GpuStorage';
import { LogicalPartitionMapper } from './LogicalPartitionMapper';
import { MemoryTransferEngine } from './MemoryTransferEngine';
import { IGpuContext } from '../gpu/IGpuContext';
import { ParityManager } from '../infrastructure/ParityManager';
import { StorageMode } from '../infrastructure/types';

export type { ChunkBufferSlice };

export interface MemoryAllocationOptions {
    gpuBuffer?: GPUBuffer;
    gpuAtomicBuffer?: GPUBuffer;
    gpuGlobalBuffer?: GPUBuffer;
    stagingBuffer?: GPUBuffer;
    rawBuffer?: ArrayBuffer;
    rawAtomicBuffer?: ArrayBuffer;
    rawGlobalBuffer?: ArrayBuffer;
    globalOffset?: number;
    byteOffset?: number;
    atomicOffset?: number;
    storageMode?: StorageMode;
}

/**
 * Host memory storage for GPU synchronization.
 */
export interface HostMemory {
    standard: ArrayBuffer;
    atomic: ArrayBuffer;
    global: ArrayBuffer;
}

/**
 * Coordinator for GPU memory.
 */
export class MasterBuffer implements IMasterBuffer {
    public readonly layout: MemoryLayout;

    private _hostMemory: HostMemory | null = null;
    private readonly initialHostOptions?: MemoryAllocationOptions;
    private storage: GpuStorage;
    private mapper: LogicalPartitionMapper | null = null;
    private transferEngine: MemoryTransferEngine;
    private _chunks: Map<string, GpuChunk> | null = null;
    private faceMappingCache: Map<string, any> = new Map();

    public readonly byteOffset: number = 0;
    public readonly atomicOffset: number = 0;
    public readonly globalOffset: number = 0;
    public readonly globalBufferSize: number = 0;

    constructor(
        private vGrid: IVirtualGrid,
        private parity: ParityManager,
        private context: IGpuContext,
        options?: MemoryAllocationOptions,
        basePhysicalOffset: number = 0
    ) {
        this.layout = new MemoryLayout(vGrid, basePhysicalOffset);
        this.globalBufferSize = this.layout.globalByteLength;
        this.initialHostOptions = options;

        // Materialize host memory eagerly ONLY when caller explicitly provides host buffers
        if (options?.rawBuffer || options?.rawAtomicBuffer || options?.rawGlobalBuffer) {
            this.ensureHostMirror();
        }

        const strideFaceBytes = this.layout.strideFace * 4;
        this.byteOffset = options?.byteOffset !== undefined ? options.byteOffset : (basePhysicalOffset * strideFaceBytes);
        this.atomicOffset = options?.atomicOffset !== undefined ? options.atomicOffset : (basePhysicalOffset * strideFaceBytes);
        this.globalOffset = options?.globalOffset || 0;

        // 1. Initialize GPU storage and transfer engine (VRAM-first: 0 CPU RAM mirror until needed)
        const device = context.device;
        this.storage = new GpuStorage(device, this.layout, options);
        this.transferEngine = new MemoryTransferEngine(device, vGrid, this.layout, this.storage, () => this.ensureHostMirror());

        // 2. Cache face mappings and host view offsets (matching LogicalPartitionMapper push order)
        let hostViewOffset = 0;
        for (const mapping of this.layout.getFaceMappingsSnapshot()) {
            this.faceMappingCache.set(mapping.name, { mapping, hostViewOffset });
            hostViewOffset += (mapping.numSlots || 1) * (mapping.numComponents || 1);
        }
    }

    public get hasHostMirror(): boolean {
        return this._hostMemory !== null;
    }

    public get hostMemory(): HostMemory {
        return this.ensureHostMirror();
    }

    private ensureHostMirror(): HostMemory {
        if (!this._hostMemory) {
            const opts = this.initialHostOptions;
            const standard = this.allocate(opts?.rawBuffer, this.layout.standardByteLength);
            const atomic = this.allocate(opts?.rawAtomicBuffer, this.layout.atomicByteLength);
            const global = this.allocate(opts?.rawGlobalBuffer, this.layout.globalByteLength);
            this._hostMemory = { standard, atomic, global };
            this.mapper = new LogicalPartitionMapper(this.layout, this._hostMemory);
            this._chunks = this.mapper.map();
        }
        return this._hostMemory;
    }

    /**
     * Releases the CPU RAM mirror and GPU D2H staging buffer to minimize memory footprint
     * during GPU-only simulation/rendering loops. Re-materializes automatically on next CPU I/O.
     */
    public releaseHostMirror(): void {
        this._hostMemory = null;
        this.mapper = null;
        this._chunks = null;
        this.storage.releaseStagingBuffer();
    }

    private allocate(provided: ArrayBuffer | undefined, required: number): ArrayBuffer {
        return (provided && provided.byteLength >= required) ? provided : new ArrayBuffer(required);
    }

    // --- IMasterBuffer Implementation ---

    public get rawBuffer(): ArrayBuffer { return this.ensureHostMirror().standard; }
    public get rawAtomicBuffer(): ArrayBuffer { return this.ensureHostMirror().atomic; }
    public get rawGlobalBuffer(): ArrayBuffer { return this.ensureHostMirror().global; }

    public get storageMode(): 'packed' | 'sharded' { return this.storage.storageMode; }
    public getChunkBuffer(chunkIdx: number): ChunkBufferSlice {
        return this.storage.getChunkBuffer(chunkIdx, this.byteOffset);
    }

    public get byteLength(): number { return this.layout.byteLength; }
    public get totalSlotsPerChunk(): number { return this.layout.totalSlotsPerChunk; }
    public get strideFace(): number { return this.layout.strideFace; }
    public get gpuBuffer(): GPUBuffer { return this.storage.gpuBuffer!; }
    public get gpuAtomicBuffer(): GPUBuffer | undefined { return this.storage.gpuAtomicBuffer; }
    public get gpuGlobalBuffer(): GPUBuffer | undefined { return this.storage.gpuGlobalBuffer; }
    public get gpuOutputTexture(): GPUTexture { return this.storage.outputTexture; }

    public getChunk(chunkId: string): GpuChunk {
        this.ensureHostMirror();
        const chunk = this._chunks!.get(chunkId);
        if (!chunk) throw new Error(`Chunk '${chunkId}' not found in MasterBuffer.`);
        return chunk;
    }

    /**
     * @deprecated Use getChunk(chunkId).physical
     */
    public getChunkViews(chunkId: string): IPhysicalChunk {
        return this.getChunk(chunkId).physical;
    }

    /**
     * Returns the absolute float32 offset for a specific face and slot in the GPU buffer.
     */
    public getFaceOffset(chunkIdx: number, faceIdx: number, slotIdx: number = 0): number {
        return this.layout.getFaceOffset(chunkIdx, faceIdx, slotIdx);
    }

    public syncToDevice(): void {
        this.transferEngine.syncToDevice();
    }

    public syncGlobalsToDevice(): void {
        if (!this.gpuGlobalBuffer) return;
        this.context.device.queue.writeBuffer(this.gpuGlobalBuffer, 0, this.rawGlobalBuffer);
    }

    /**
     * Delegates global data retrieval to the internal transfer engine.
     */
    public async readGlobalData(name: string): Promise<Float32Array> {
        return await this.transferEngine.readGlobalData(name);
    }

    public async syncToHost(): Promise<void> {
        const faceNames = this.layout.getFaceMappingsSnapshot().map(f => f.name);
        await this.syncFacesToHost(faceNames);
    }

    public async syncFacesToHost(faces: (string | number)[]): Promise<void> {
        const encoder = this.context.device.createCommandEncoder();
        this.transferEngine.syncFacesToHost(faces, encoder);
        this.context.device.queue.submit([encoder.finish()]);
        await this.context.device.queue.onSubmittedWorkDone();
        await this.transferEngine.pullFromStaging(faces);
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
            for (let s = 0; s < mapping.numSlots; s++) {
                chunk.physical.faces[hostViewOffset + (s * mapping.numComponents) + component].set(data);
            }
        } else {
            const slot = parity !== undefined ? parity : this.parity.getFaceIndices(faceName).slotWrite;
            chunk.physical.faces[hostViewOffset + (slot * mapping.numComponents) + component].set(data);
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
        return chunk.physical.faces[hostViewOffset + (slot * mapping.numComponents) + component];
    }

    public destroy(): void {
        this._hostMemory = null;
        this.mapper = null;
        this._chunks = null;
        this.storage.destroy();
    }
}
