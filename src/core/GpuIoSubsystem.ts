import { IVirtualGrid, GpuChunk } from '../topology/GridAbstractions';
import { ChunkId } from '../topology/ChunkId';
import { MasterBuffer } from '../memory/MasterBuffer';
import { GpuDispatcher } from './GpuDispatcher';
import { ParityManager } from '../infrastructure/ParityManager';
import { LogicalPartitionMapper } from '../memory/MemoryLayout';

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

    private get main(): GpuChunk {
        return this.buffer.getChunk(this.vGrid.chunks[0]?.id || ChunkId.FIRST);
    }

    public validateFace(name: string): void {
        if (!this.vGrid.dataContract.getFace(name)) throw new Error(`[GpuIo] Unknown face: '${name}'.`);
    }

    public validateChunk(id: string): any {
        const chunks = this.vGrid.chunks || [];
        if (chunks.length === 0) throw new Error('vGrid.chunks is strictly mandatory and cannot be empty');
        const chunk = chunks.find(c => c.id === id);
        if (!chunk) throw new Error(`[GpuIo] Unknown chunk ID: '${id}'.`);
        return chunk;
    }

    public async readFace(faceName: string, parity?: number, component: number = 0): Promise<Float32Array> {
        this.validateFace(faceName);
        if (this.vGrid.chunks.length > 1) return this.readGlobalFace(faceName, parity, component);

        const slot = parity !== undefined ? parity : this.parityManager.getFaceIndices(faceName).slotRead;
        await this.buffer.syncFacesToHost([faceName]);
        const chunk = this.main;
        const full = this.buffer.getFaceData(chunk.id, faceName, slot, component);
        const { nx, ny, nz } = this.vGrid.dimensions;
        return full.length <= nx * ny * (nz || 1) ? full : this.readInnerFace(chunk.id, faceName, slot, component);
    }

    public readInnerFace(chunkId: string, faceName: string, parity?: number, component: number = 0): Float32Array {
        this.validateFace(faceName);
        const vChunk = this.validateChunk(chunkId);
        const slot = parity !== undefined ? parity : this.parityManager.getFaceIndices(faceName).slotRead;
        const full = this.buffer.getFaceData(chunkId, faceName, slot, component);
        const { nx, ny, nz } = vChunk.localDimensions;
        const realNz = nz || 1;
        const key = `${chunkId}:${faceName}:${slot}:${component}:${nx}:${ny}:${realNz}`;
        let inner = this.bufferPool.get(key);
        if (!inner || inner.length !== nx * ny * realNz) {
            inner = new Float32Array(nx * ny * realNz);
            this.bufferPool.set(key, inner);
        }
        return LogicalPartitionMapper.extractInner(full, this.buffer.layout.getMappingContext(chunkId), inner);
    }

    public writeInnerFace(chunkId: string, faceName: string, data: Float32Array | number[], parity?: number, fillAllSlots: boolean = true, additive: boolean = false, component: number = 0): void {
        this.validateFace(faceName);
        const mapping = this.vGrid.dataContract.getFace(faceName)!;
        const vChunk = this.validateChunk(chunkId);
        const { nx, ny, nz } = vChunk.localDimensions;
        const expected = nx * ny * (nz || 1);
        if (data.length !== expected) throw new Error(`[GpuIo] writeInnerFace: Data length mismatch. Expected ${expected}, got ${data.length}`);

        const ctx = this.buffer.layout.getMappingContext(chunkId);
        const startSlot = parity !== undefined ? parity : this.parityManager.getFaceIndices(faceName).slotWrite;
        const count = fillAllSlots ? mapping.numSlots : 1;
        for (let s = 0; s < count; s++) {
            const phys = this.buffer.getFaceData(chunkId, faceName, fillAllSlots ? s : startSlot, component);
            LogicalPartitionMapper.injectInner(data, phys, ctx, additive);
        }
    }

    public async writeFace(faceName: string, data: Float32Array | number[], parity?: number, fillAllSlots: boolean = true, component: number = 0): Promise<void> {
        this.writeGlobalFace(faceName, data, parity, fillAllSlots, component);
        this.syncToDevice();
    }

    public writeGlobalFace(faceName: string, data: Float32Array | number[], parity?: number, fillAllSlots: boolean = false, component: number = 0): void {
        this.validateFace(faceName);
        const { nx: gNx, ny: gNy, nz: gNz } = this.vGrid.dimensions;
        const expected = gNx * gNy * (gNz || 1);
        if (data.length !== expected) throw new Error(`[GpuIo] writeGlobalFace: Global data length mismatch. Expected ${expected}, got ${data.length}`);

        for (const chunk of this.vGrid.chunks) {
            const { nx: lNx, ny: lNy, nz: lNz } = chunk.localDimensions;
            const realLNz = lNz || 1;
            const local = new Float32Array(lNx * lNy * realLNz);
            const { x: x0, y: y0, z: z0 } = this.vGrid.getChunkOrigin(chunk);
            for (let z = 0; z < realLNz; z++) {
                for (let y = 0; y < lNy; y++) {
                    const gStart = (z + z0) * gNy * gNx + (y + y0) * gNx + x0;
                    const lStart = z * lNy * lNx + y * lNx;
                    for (let x = 0; x < lNx; x++) local[lStart + x] = data[gStart + x];
                }
            }
            this.writeInnerFace(chunk.id, faceName, local, parity, fillAllSlots, false, component);
        }
    }

    public async readGlobalFace(faceName: string, parity?: number, component: number = 0): Promise<Float32Array> {
        this.validateFace(faceName);
        const { nx: gNx, ny: gNy, nz: gNz } = this.vGrid.dimensions;
        await this.buffer.syncFacesToHost([faceName]);
        const global = new Float32Array(gNx * gNy * (gNz || 1));

        for (const chunk of this.vGrid.chunks) {
            const { nx: lNx, ny: lNy, nz: lNz } = chunk.localDimensions;
            const realLNz = lNz || 1;
            const local = this.readInnerFace(chunk.id, faceName, parity, component);
            const { x: x0, y: y0, z: z0 } = this.vGrid.getChunkOrigin(chunk);
            for (let z = 0; z < realLNz; z++) {
                for (let y = 0; y < lNy; y++) {
                    const gStart = (z + z0) * gNy * gNx + (y + y0) * gNx + x0;
                    const lStart = z * lNy * lNx + y * lNx;
                    for (let x = 0; x < lNx; x++) global[gStart + x] = local[lStart + x];
                }
            }
        }
        return global;
    }

    public async readGlobal(name: string): Promise<Float32Array | Int32Array> {
        return name === 'raw' ? new Float32Array(this.buffer.rawGlobalBuffer) : this.buffer.readGlobalData(name);
    }

    public async reduceField(faceName: string, source: string): Promise<number> {
        this.validateFace(faceName);
        const { nx, ny, nz } = this.vGrid.dimensions;
        const safeScale = Math.floor(GpuIoSubsystem.MAX_SAFE_INT32_REDUCE / (nx * ny * (nz || 1) * 2.0));
        const scale = Math.max(1, Math.min(GpuIoSubsystem.DEFAULT_PRECISION_SCALE, safeScale));
        return (await this.dispatcher.reduce('Reduction', source, 1, scale))[0];
    }

    public async sumField(faceName: string): Promise<number> {
        this.validateFace(faceName);
        const is3D = !!this.vGrid.dataContract.requirements.is3D;
        const wg = is3D ? 'HYPERCUBE_WG_X, HYPERCUBE_WG_Y, HYPERCUBE_WG_Z' : 'HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1';
        const cond = is3D ? 'id.x < uniforms.nx && id.y < uniforms.ny && id.z < uniforms.nz' : 'id.x < uniforms.nx && id.y < uniforms.ny';
        const args = is3D ? 'id.x, id.y, id.z' : 'id.x, id.y';
        const src = `@compute @workgroup_size(${wg})
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    var val = 0.0;
    if (${cond}) { val = read_${faceName}(${args}); }
    workgroupReduceAdd(0u, lid, val, uniforms.params[7u]);
}`;
        return this.reduceField(faceName, src);
    }

    public async getFieldStats(faceName: string): Promise<{ min: number; max: number; avg: number; hasNaN: boolean }> {
        const data = await this.readFace(faceName);
        let min = Infinity, max = -Infinity, sum = 0, hasNaN = false;
        for (let i = 0; i < data.length; i++) {
            const v = data[i];
            if (isNaN(v)) { hasNaN = true; continue; }
            if (v < min) min = v;
            if (v > max) max = v;
            sum += v;
        }
        return { min: min === Infinity ? 0 : min, max: max === -Infinity ? 0 : max, avg: sum / data.length, hasNaN };
    }

    public syncToDevice(): void {
        this.buffer.syncToDevice();
        this.dispatcher.ghostsDirty = true;
    }

    public async syncToHost(): Promise<void> { await this.buffer.syncToHost(); }
    public async syncFacesToHost(faces: string[]): Promise<void> { await this.buffer.syncFacesToHost(faces); }
    public clearPool(): void { this.bufferPool.clear(); }
}
