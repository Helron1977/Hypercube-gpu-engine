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
    private static readonly MAX_SAFE_INT32_REDUCE = 2_000_000_000;
    private static readonly DEFAULT_PRECISION_SCALE = 1_000_000_000;

    constructor(
        private vGrid: IVirtualGrid,
        private buffer: MasterBuffer,
        private dispatcher: GpuDispatcher,
        private parityManager: ParityManager
    ) { }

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

    /**
     * Injects logical data into a specific face/chunk's read slot and syncs to GPU.
     * Uses writeInnerFace to ensure correct spatial mapping (ghosts/strides).
     */
    public injectData(faceName: string, data: Float32Array | number[], chunkId: string = ChunkId.FIRST): void {
        this.validateFace(faceName);
        this.validateChunk(chunkId);
        const parity = this.parityManager.getFaceIndices(faceName).slotRead;
        this.writeInnerFace(chunkId, faceName, data, parity);
        this.syncToDevice();
    }

    /**
     * @deprecated Use writeInnerFace for standard simulation work.
     * @internal Low-level setter for raw physical partitions. 
     * WARNING: Does not handle ghosts or row strides. Data length must match physical strideFace.
     */
    public writeFaceRaw(chunkId: string, faceName: string, data: Float32Array | number[], fillAllPingPong: boolean = false, parity?: number): void {
        this.validateFace(faceName);
        this.validateChunk(chunkId);
        this.buffer.setFaceData(chunkId, faceName, data, fillAllPingPong, parity);
    }

    /**
     * @deprecated Use readFace for standard simulation work.
     * @internal Low-level getter for raw physical partitions.
     * WARNING: Returns raw buffer including ghosts and row strides.
     */
    public readFaceRaw(chunkId: string, faceName: string, parity?: number): Float32Array {
        this.validateFace(faceName);
        this.validateChunk(chunkId);
        return this.buffer.getFaceData(chunkId, faceName, parity);
    }

    /**
     * High-level reader: syncs to host and extracts inner data.
     */
    /**
     * High-level reader: syncs to host and extracts inner data.
     * Automatically handles multi-chunk reconstruction.
     */
    public async readFace(faceName: string, parity?: number, component: number = 0): Promise<Float32Array> {
        this.validateFace(faceName);
        if (this.vGrid.chunks.length > 1) {
            return await this.readGlobalFace(faceName, parity, component);
        }

        const resolvedParity = parity !== undefined ? parity : this.parityManager.getFaceIndices(faceName).slotRead;
        await this.buffer.syncFacesToHost([faceName]);

        const chunk = this.main;
        const fullData = this.buffer.getFaceData(chunk.id, faceName, resolvedParity, component);
        const { nx, ny, nz } = this.vGrid.dimensions;
        const logicalSize = nx * ny * (nz || 1);

        if (fullData.length <= logicalSize) {
            return fullData;
        }

        return this.readInnerFace(chunk.id, faceName, resolvedParity, component);
    }

    /**
     * Returns logical "inner" data (without ghosts or row strides).
     */
    public readInnerFace(chunkId: string, faceName: string, parity?: number, component: number = 0): Float32Array {
        this.validateFace(faceName);
        const vChunk = this.validateChunk(chunkId);
        const resolvedParity = parity !== undefined ? parity : this.parityManager.getFaceIndices(faceName).slotRead;

        const fullData = this.buffer.getFaceData(chunkId, faceName, resolvedParity, component);

        const { nx, ny, nz } = vChunk.localDimensions;
        const realNz = nz || 1;

        const poolKey = `${chunkId}:${faceName}:${resolvedParity}:${component}:${nx}:${ny}:${realNz}`;
        let innerData = this.bufferPool.get(poolKey);

        if (!innerData || innerData.length !== nx * ny * realNz) {
            innerData = new Float32Array(nx * ny * realNz);
            this.bufferPool.set(poolKey, innerData);
        }

        const context = this.buffer.layout.getMappingContext(chunkId);
        return LogicalPartitionMapper.extractInner(fullData, context, innerData);
    }

    /**
     * Writes logical "inner" data back to the physical physical buffer.
     */
    public writeInnerFace(chunkId: string, faceName: string, data: Float32Array | number[], parity?: number, fillAllSlots: boolean = true, additive: boolean = false, component: number = 0): void {
        this.validateFace(faceName);
        const mapping = this.vGrid.dataContract.getFace(faceName)!;
        const slotsToFill = fillAllSlots ? mapping.numSlots : 1;
        const startSlot = parity !== undefined ? parity : this.parityManager.getFaceIndices(faceName).slotWrite;

        const vChunk = this.validateChunk(chunkId);
        const { nx, ny, nz } = vChunk.localDimensions;
        const realNz = nz || 1;

        if (data.length !== nx * ny * realNz) {
            throw new Error(`[GpuIo] writeInnerFace: Data length mismatch. Expected ${nx * ny * realNz}, got ${data.length}`);
        }

        const context = this.buffer.layout.getMappingContext(chunkId);

        for (let s = 0; s < slotsToFill; s++) {
            const resolvedParity = fillAllSlots ? s : startSlot;
            const physicalFace = this.buffer.getFaceData(chunkId, faceName, resolvedParity, component);
            LogicalPartitionMapper.injectInner(data, physicalFace, context, additive);
        }
    }

    /**
     * High-level writer: automatically handles spatial distribution and GPU sync.
     * Alias for writeGlobalFace to provide a cleaner unified API.
     */
    public async writeFace(faceName: string, data: Float32Array | number[], parity?: number, fillAllSlots: boolean = true, component: number = 0): Promise<void> {
        this.writeGlobalFace(faceName, data, parity, fillAllSlots, component);
        this.syncToDevice();
    }

    /**
     * Writes global logical data across all chunks.
     * Automatically handles spatial distribution.
     */
    public writeGlobalFace(faceName: string, data: Float32Array | number[], parity?: number, fillAllSlots: boolean = false, component: number = 0): void {
        this.validateFace(faceName);
        const { nx: gNx, ny: gNy, nz: gNz } = this.vGrid.dimensions;
        const realGNz = gNz || 1;

        if (data.length !== gNx * gNy * realGNz) {
            throw new Error(`[GpuIo] writeGlobalFace: Global data length mismatch. Expected ${gNx * gNy * realGNz}, got ${data.length}`);
        }

        // Distribute data to chunks
        for (const chunk of this.vGrid.chunks) {
            const { nx: lNx, ny: lNy, nz: lNz } = chunk.localDimensions;
            const realLNz = lNz || 1;
            const chunkData = new Float32Array(lNx * lNy * realLNz);

            const { x: chunkX0, y: chunkY0, z: chunkZ0 } = this.vGrid.getChunkOrigin(chunk);

            for (let z = 0; z < realLNz; z++) {
                for (let y = 0; y < lNy; y++) {
                    const globalStart = ((z + chunkZ0) * gNy * gNx) + ((y + chunkY0) * gNx) + chunkX0;
                    const localStart = (z * lNy * lNx) + (y * lNx);

                    for (let x = 0; x < lNx; x++) {
                        chunkData[localStart + x] = data[globalStart + x];
                    }
                }
            }

            this.writeInnerFace(chunk.id, faceName, chunkData, parity, fillAllSlots, false, component);
        }
    }

    /**
     * Reads global face data across all chunks.
     * Automatically handles spatial reconstruction.
     */
    public async readGlobalFace(faceName: string, parity?: number, component: number = 0): Promise<Float32Array> {
        this.validateFace(faceName);
        const { nx: gNx, ny: gNy, nz: gNz } = this.vGrid.dimensions;
        const realGNz = gNz || 1;

        // 1. Sync all partitions to host
        await this.buffer.syncFacesToHost([faceName]);

        const globalData = new Float32Array(gNx * gNy * realGNz);

        // 2. Reconstruct from chunks
        for (const chunk of this.vGrid.chunks) {
            const { nx: lNx, ny: lNy, nz: lNz } = chunk.localDimensions;
            const realLNz = lNz || 1;

            // Read local inner data
            const localData = this.readInnerFace(chunk.id, faceName, parity, component);

            const { x: chunkX0, y: chunkY0, z: chunkZ0 } = this.vGrid.getChunkOrigin(chunk);

            for (let z = 0; z < realLNz; z++) {
                for (let y = 0; y < lNy; y++) {
                    const globalStart = ((z + chunkZ0) * gNy * gNx) + ((y + chunkY0) * gNx) + chunkX0;
                    const localStart = (z * lNy * lNx) + (y * lNx);

                    for (let x = 0; x < lNx; x++) {
                        globalData[globalStart + x] = localData[localStart + x];
                    }
                }
            }
        }

        return globalData;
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
     * Computes the exact sum of a scalar field on GPU using hierarchical workgroup SRAM tree reduction.
     */
    public async sumField(faceName: string): Promise<number> {
        this.validateFace(faceName);
        const is3D = !!this.vGrid.dataContract.requirements.is3D;
        const source = is3D
            ? `@compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, HYPERCUBE_WG_Z)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    var val = 0.0;
    if (id.x < uniforms.nx && id.y < uniforms.ny && id.z < uniforms.nz) { val = read_${faceName}(id.x, id.y, id.z); }
    workgroupReduceAdd(0u, lid, val, uniforms.params[7u]);
}`
            : `@compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    var val = 0.0;
    if (id.x < uniforms.nx && id.y < uniforms.ny) { val = read_${faceName}(id.x, id.y); }
    workgroupReduceAdd(0u, lid, val, uniforms.params[7u]);
}`;
        return this.reduceField(faceName, source);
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
        this.dispatcher.ghostsDirty = true;
    }

    /**
     * Syncs GPU memory to host.
     */
    public async syncToHost(): Promise<void> {
        await this.buffer.syncToHost();
    }

    /**
     * Syncs selected faces from GPU memory to host.
     */
    public async syncFacesToHost(faces: string[]): Promise<void> {
        await this.buffer.syncFacesToHost(faces);
    }

    /**
     * Clears internal buffer pools.
     */
    public clearPool(): void {
        this.bufferPool.clear();
    }
}
