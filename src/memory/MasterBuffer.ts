import { IVirtualGrid, IPhysicalChunk, IMasterBuffer, GpuChunk } from '../topology/GridAbstractions';
import { MemoryLayout } from './MemoryLayout';
import { GpuStorage } from './GpuStorage';
import { LogicalPartitionMapper } from './LogicalPartitionMapper';
import { MemoryTransferEngine } from './MemoryTransferEngine';
import { IGpuContext } from '../gpu/IGpuContext';
import { ParityManager } from '../infrastructure/ParityManager';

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
    public readonly hostMemory: HostMemory;

    private storage: GpuStorage;
    private mapper: LogicalPartitionMapper;
    private transferEngine: MemoryTransferEngine;
    private chunks: Map<string, GpuChunk> = new Map();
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

        // Host memory allocation (with aliasing support)
        const standard = this.allocate(options?.rawBuffer, this.layout.standardByteLength);
        const atomic = this.allocate(options?.rawAtomicBuffer, this.layout.atomicByteLength);
        const global = this.allocate(options?.rawGlobalBuffer, this.layout.globalByteLength);

        this.hostMemory = { standard, atomic, global };

        this.byteOffset = options?.byteOffset || 0;
        this.atomicOffset = options?.atomicOffset || 0;
        this.globalOffset = options?.globalOffset || 0;

        // 1. Initialize specialized engines
        const device = context.device;
        this.storage = new GpuStorage(device, this.layout, options);
        this.mapper = new LogicalPartitionMapper(this.layout, this.hostMemory);
        this.transferEngine = new MemoryTransferEngine(device, vGrid, this.layout, this.storage, this.hostMemory);

        // 2. Perform initial physical/virtual mapping
        this.chunks = this.mapper.map();

        // 3. Cache face mappings for O(1) host-side access
        for (const mapping of this.layout.getFaceMappingsSnapshot()) {
            this.faceMappingCache.set(mapping.name, mapping);
        }
    }

    private allocate(provided: ArrayBuffer | undefined, required: number): ArrayBuffer {
        return (provided && provided.byteLength >= required) ? provided : new ArrayBuffer(required);
    }

    // --- IMasterBuffer Implementation ---

    public get rawBuffer(): ArrayBuffer { return this.hostMemory.standard; }
    public get rawAtomicBuffer(): ArrayBuffer { return this.hostMemory.atomic; }
    public get rawGlobalBuffer(): ArrayBuffer { return this.hostMemory.global; }

    public get byteLength(): number { return this.layout.byteLength; }
    public get totalSlotsPerChunk(): number { return this.layout.totalSlotsPerChunk; }
    public get strideFace(): number { return this.layout.strideFace; }
    public get gpuBuffer(): GPUBuffer { return this.storage.gpuBuffer; }
    public get gpuAtomicBuffer(): GPUBuffer | undefined { return this.storage.gpuAtomicBuffer; }
    public get gpuGlobalBuffer(): GPUBuffer | undefined { return this.storage.gpuGlobalBuffer; }

    // Offset properties for GpuDispatcher (removed duplicate getters, using readonly properties)

    public getChunk(chunkId: string): GpuChunk {
        const chunk = this.chunks.get(chunkId);
        if (!chunk) throw new Error(`Chunk '${chunkId}' not found in MasterBuffer.`);
        return chunk;
    }

    /**
     * @deprecated Use getChunk(chunkId).physical
     */
    public getChunkViews(chunkId: string): IPhysicalChunk {
        return this.getChunk(chunkId).physical;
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

        // Explicit wait for queue completion before mapping
        await this.context.device.queue.onSubmittedWorkDone();

        // Delegate D2H mapping to the specialized transfer engine
        await this.transferEngine.pullFromStaging(faces);
    }

    public setFaceData(chunkId: string, faceName: string, data: Float32Array | number[], fillAllPingPong: boolean = false, slot?: number): void {
        const chunk = this.getChunk(chunkId);
        const mapping = this.faceMappingCache.get(faceName);
        if (!mapping) throw new Error(`Face '${faceName}' not found in contract.`);
        const context = this.layout.getMappingContext(chunkId);

        if (fillAllPingPong) {
            for (let s = 0; s < mapping.numSlots; s++) {
                LogicalPartitionMapper.injectInner(data as any, chunk.physical.faces[mapping.faceIndex + s], context);
            }
        } else {
            const resolvedSlot = slot !== undefined ? slot : this.parity.getFaceIndices(faceName).slotWrite;
            LogicalPartitionMapper.injectInner(data as any, chunk.physical.faces[mapping.faceIndex + resolvedSlot], context);
        }
    }

    public getFaceData(chunkId: string, faceName: string, slot?: number): Float32Array {
        const chunk = this.getChunk(chunkId);
        const mapping = this.faceMappingCache.get(faceName);
        if (!mapping) throw new Error(`Face '${faceName}' not found in contract.`);

        const resolvedSlot = slot !== undefined ? slot : this.parity.getFaceIndices(faceName).slotRead;
        return chunk.physical.faces[mapping.faceIndex + resolvedSlot];
    }

    public destroy(): void {
        this.storage.destroy();
    }
}
