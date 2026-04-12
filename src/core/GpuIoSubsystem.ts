import { IVirtualGrid, GpuChunk } from '../topology/GridAbstractions';
import { ChunkId } from '../topology/ChunkId';
import { MasterBuffer } from '../memory/MasterBuffer';
import { GpuDispatcher } from './GpuDispatcher';
import { ParityManager } from '../infrastructure/ParityManager';
import { LogicalPartitionMapper } from '../memory/LogicalPartitionMapper';

/**
 * GpuIoSubsystem
 * Responsible for all host-to-device and device-to-host data transfers,
 * including spatial mapping (padding/ghosts) and field diagnostics.
 */
export class GpuIoSubsystem {
    private bufferPool: Map<string, Float32Array> = new Map();
    private pendingFaceReads = new Set<string>();
    private static readonly MAX_SAFE_INT32_REDUCE = 2_000_000_000;
    private static readonly DEFAULT_PRECISION_SCALE = 1_000_000_000;

    constructor(
        private vGrid: IVirtualGrid,
        private buffer: MasterBuffer,
        private dispatcher: GpuDispatcher,
        private parityManager: ParityManager
    ) {}

    /**
     * Internal semantic access to the primary chunk.
     */
    private get main(): GpuChunk {
        const id = this.vGrid.chunks[0]?.id || ChunkId.FIRST;
        return this.buffer.getChunk(id);
    }

    /**
     * Validates that a face exists in the simulation contract.
     */
    public validateFace(name: string): void {
        if (!this.vGrid.dataContract.getFace(name)) {
            throw new Error(`[GpuIo] Unknown face: '${name}'.`);
        }
    }

    /**
     * Validates that a chunk exists in the virtual grid.
     */
    public validateChunk(id: string): any {
        const chunks = this.vGrid.chunks || [];
        if (chunks.length === 0) {
            throw new Error("vGrid.chunks is strictly mandatory and cannot be empty");
        }
        const chunk = chunks.find(c => c.id === id);
        if (!chunk) {
            throw new Error(`[GpuIo] Unknown chunk ID: '${id}'.`);
        }
        return chunk;
    }

    public injectData(faceName: string, data: Float32Array | number[], chunkId: string = ChunkId.FIRST): void {
        this.validateFace(faceName);
        const vChunk = this.validateChunk(chunkId);
        const mapping = this.vGrid.dataContract.getFace(faceName)!;
        const { nx, ny, nz } = vChunk.localDimensions;
        const realNz = nz || 1;
        const comps = mapping.numComponents || 1;

        if (data.length !== nx * ny * realNz * comps) {
            throw new Error(`[GpuIo] injectData: Data length mismatch for '${faceName}'. Expected ${nx * ny * realNz * comps}, got ${data.length}`);
        }

        const slot = this.parityManager.getFaceIndices(faceName).slotRead;
        this.buffer.setFaceData(chunkId, faceName, data, false, slot);
        this.buffer.syncToDevice();
    }

    /**
     * Low-level setter for raw physical partitions.
     */
    public writeFaceRaw(chunkId: string, faceName: string, data: Float32Array | number[], fillAllPingPong: boolean = false, slot?: number): void {
        this.validateFace(faceName);
        this.validateChunk(chunkId);
        this.buffer.setFaceData(chunkId, faceName, data, fillAllPingPong, slot);
    }

    /**
     * Low-level getter for raw physical partitions.
     */
    public readFaceRaw(chunkId: string, faceName: string, slot?: number): Float32Array {
        this.validateFace(faceName);
        this.validateChunk(chunkId);
        return this.buffer.getFaceData(chunkId, faceName, slot);
    }

    /**
     * High-level reader: syncs to host and extracts inner data.
     * @param throttle If true, will return last host-side data if a sync is already in progress.
     */
    public async readFace(faceName: string, slot?: number, throttle: boolean = false): Promise<Float32Array> {
        this.validateFace(faceName);
        const resolvedSlot = slot !== undefined ? slot : this.parityManager.getFaceIndices(faceName).slotRead;

        if (throttle && this.pendingFaceReads.has(faceName)) {
            return this.readInnerFace(this.main.id, faceName, resolvedSlot);
        }

        try {
            this.pendingFaceReads.add(faceName);
            await this.buffer.syncFacesToHost([faceName]);
        } finally {
            this.pendingFaceReads.delete(faceName);
        }
        
        const chunk = this.main;
        const mapping = this.vGrid.dataContract.getFace(faceName)!;
        const fullData = this.buffer.getFaceData(chunk.id, faceName, resolvedSlot);
        const { nx, ny } = this.vGrid.dimensions;

        if (fullData.length < nx * ny * (mapping.numComponents || 1)) {
            throw new Error(`[GpuIo] readFace: Internal Buffer mismatch. Expected ${nx * ny * (mapping.numComponents || 1)}, got ${fullData.length}`);
        }

        return this.readInnerFace(chunk.id, faceName, resolvedSlot);
    }

    /**
     * Returns logical "inner" data (without ghosts or row strides).
     */
    public readInnerFace(chunkId: string, faceName: string, slot?: number): Float32Array {
        this.validateFace(faceName);
        const vChunk = this.validateChunk(chunkId);
        const resolvedSlot = slot !== undefined ? slot : this.parityManager.getFaceIndices(faceName).slotRead;
        const ghosts = this.vGrid.dataContract.requirements.ghosts || 0;

        const fullData = this.buffer.getFaceData(chunkId, faceName, resolvedSlot);
        if (ghosts === 0) return fullData;

        const { nx, ny, nz } = vChunk.localDimensions;
        const realNz = nz || 1;

        const poolKey = `${chunkId}:${faceName}:${resolvedSlot}:${nx}:${ny}:${realNz}`;
        let innerData = this.bufferPool.get(poolKey);

        if (!innerData || innerData.length !== nx * ny * realNz) {
            innerData = new Float32Array(nx * ny * realNz * (this.vGrid.dataContract.getFace(faceName)?.numComponents || 1));
            this.bufferPool.set(poolKey, innerData);
        }

        const context = this.buffer.layout.getMappingContext(chunkId);
        return LogicalPartitionMapper.extractInner(fullData, context, innerData);
    }

    /**
     * Writes logical "inner" data back to the physical physical buffer.
     */
    public writeInnerFace(chunkId: string, faceName: string, data: Float32Array | number[], slot?: number): void {
        this.validateFace(faceName);
        const resolvedSlot = slot !== undefined ? slot : this.parityManager.getFaceIndices(faceName).slotWrite;
        
        const fullData = this.buffer.getFaceData(chunkId, faceName, resolvedSlot);
        const vChunk = this.validateChunk(chunkId);
        const mapping = this.vGrid.dataContract.getFace(faceName)!;
        const { nx, ny, nz } = vChunk.localDimensions;
        const realNz = nz || 1;
        const comps = mapping.numComponents || 1;

        if (data.length !== nx * ny * realNz * comps) {
            throw new Error(`[GpuIo] writeInnerFace: Data length mismatch for '${faceName}'. Expected ${nx * ny * realNz * comps}, got ${data.length}`);
        }

        const context = this.buffer.layout.getMappingContext(chunkId);
        LogicalPartitionMapper.injectInner(data, fullData, context);
    }

    /**
     * Reads a global buffer or mapped global variable.
     */
    public async readGlobal(name: string): Promise<Float32Array | Int32Array> {
        if (name === 'raw') {
            return new Float32Array(this.buffer.rawGlobalBuffer);
        }
        return await this.buffer.readGlobalData(name);
    }

    /**
     * Performs a reduction kernel on a field and returns the scaled result.
     */
    public async reduceField(faceName: string, source: string): Promise<number> {
        this.validateFace(faceName);
        const { nx, ny, nz } = this.vGrid.dimensions;
        const totalCells = nx * ny * (nz || 1);

        const safeScale = Math.floor(GpuIoSubsystem.MAX_SAFE_INT32_REDUCE / (totalCells * 2.0));
        const precisionScale = Math.max(1, Math.min(GpuIoSubsystem.DEFAULT_PRECISION_SCALE, safeScale));

        const results = await this.dispatcher.reduce('Reduction', source, 1, precisionScale);
        return results[0];
    }

    /**
     * Returns diagnostic stats for a field (min, max, avg, hasNaN).
     */
    public async getFieldStats(faceName: string, chunkId: string = ChunkId.FIRST): Promise<{ min: number, max: number, avg: number, hasNaN: boolean }> {
        const data = await this.readFace(faceName);
        let min = Infinity;
        let max = -Infinity;
        let sum = 0;
        let hasNaN = false;

        for (let i = 0; i < data.length; i++) {
            const v = data[i];
            if (isNaN(v)) { hasNaN = true; continue; }
            if (v < min) min = v;
            if (v > max) max = v;
            sum += v;
        }

        return {
            min: min === Infinity ? 0 : min,
            max: max === -Infinity ? 0 : max,
            avg: sum / data.length,
            hasNaN
        };
    }

    /**
     * Syncs all host memory to GPU.
     */
    public syncToDevice(): void {
        this.buffer.syncToDevice();
    }

    /**
     * Syncs GPU memory to host.
     */
    public async syncToHost(): Promise<void> {
        await this.buffer.syncToHost();
    }

    /**
     * Clears internal buffer pools.
     */
    public clearPool(): void {
        this.bufferPool.clear();
    }
}
