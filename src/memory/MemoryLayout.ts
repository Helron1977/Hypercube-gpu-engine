import { IVirtualGrid, IPhysicalChunk, GpuChunk } from '../topology/GridAbstractions';
import { FaceMapping, GlobalMapping } from '../infrastructure/DataContract';

export interface MappingContext {
    nx: number;
    ny: number;
    nz: number;
    ghosts: number;
    strideRow: number;
    sliceSize: number;
}

export interface HostMemory {
    standard: ArrayBuffer;
    atomic: ArrayBuffer;
    global: ArrayBuffer;
}

export class MemoryLayout {
    public readonly pNx: number;
    public readonly pNy: number;
    public readonly pNz: number;
    public readonly cellsPerFace: number;
    public readonly byteLength: number;
    public readonly strideRow: number;
    public readonly strideFace: number;
    public readonly sliceSize: number;
    public readonly strideChunkStandard: number;
    public readonly strideChunkAtomic: number;
    public readonly totalStandardSlotsPerChunk: number;
    public readonly totalAtomicSlotsPerChunk: number;
    public readonly standardByteLength: number;
    public readonly atomicByteLength: number;
    public readonly basePhysicalOffset: number;
    public readonly efficiencyRatio: number;

    private readonly faceMappings: FaceMapping[];
    private readonly globalMappings: GlobalMapping[];

    public get globalByteLength(): number { return this.vGrid.dataContract.calculateGlobalBytes(); }
    public get totalSlotsPerChunk(): number { return this.totalStandardSlotsPerChunk + this.totalAtomicSlotsPerChunk; }

    constructor(public readonly vGrid: IVirtualGrid, basePhysicalOffset: number = 0) {
        this.basePhysicalOffset = basePhysicalOffset;
        const dc = this.vGrid.dataContract;
        this.faceMappings = dc.getFaceMappings();
        this.globalMappings = dc.getGlobalMappings();

        let maxNx = 0, maxNy = 0, maxNz = 0;
        for (const chunk of this.vGrid.chunks) {
            maxNx = Math.max(maxNx, chunk.localDimensions.nx);
            maxNy = Math.max(maxNy, chunk.localDimensions.ny);
            maxNz = Math.max(maxNz, chunk.localDimensions.nz);
        }

        const ghosts = (dc.requirements?.ghosts ?? (dc as any).descriptor?.requirements?.ghostCells) ?? 0;
        this.pNx = maxNx + 2 * ghosts;
        this.pNy = maxNy + 2 * ghosts;
        this.pNz = maxNz > 1 ? maxNz + 2 * ghosts : 1;

        this.strideRow = Math.ceil(this.pNx / 16) * 16;
        const rawSlice = this.strideRow * this.pNy;
        const isPow2 = rawSlice >= 4096 && (rawSlice & (rawSlice - 1)) === 0;
        this.sliceSize = (this.pNz > 1 && isPow2) ? rawSlice + 16 : rawSlice;
        this.cellsPerFace = this.sliceSize * this.pNz;
        this.strideFace = Math.ceil(this.cellsPerFace / 4) * 4;

        this.totalStandardSlotsPerChunk = this.faceMappings
            .filter(f => !(f.type || 'scalar').startsWith('atomic'))
            .reduce((acc, f) => acc + f.numComponents * f.numSlots, 0);
        this.totalAtomicSlotsPerChunk = this.faceMappings
            .filter(f => (f.type || 'scalar').startsWith('atomic'))
            .reduce((acc, f) => acc + f.numComponents * f.numSlots, 0);

        const bytesStd = Math.ceil((this.totalStandardSlotsPerChunk * this.strideFace * 4) / 256) * 256;
        const bytesAtom = Math.ceil((this.totalAtomicSlotsPerChunk * this.strideFace * 4) / 256) * 256;
        this.strideChunkStandard = bytesStd / 4;
        this.strideChunkAtomic = bytesAtom / 4;
        this.standardByteLength = this.vGrid.chunks.length * bytesStd;
        this.atomicByteLength = this.vGrid.chunks.length * bytesAtom;
        this.byteLength = this.standardByteLength + this.atomicByteLength;

        const usefulBytes = this.vGrid.chunks.length * this.totalSlotsPerChunk * (this.pNx * this.pNy * this.pNz) * 4;
        this.efficiencyRatio = usefulBytes / (this.byteLength || 1);
    }

    public getBinding(faceIdx: number): 0 | 1 | 2 {
        if (faceIdx < 0 || faceIdx >= this.faceMappings.length) throw new Error(`Out of bounds Face Index: ${faceIdx}`);
        return (this.faceMappings[faceIdx].type || 'scalar').startsWith('atomic') ? 1 : 0;
    }

    public getFaceOffset(chunkIdx: number, faceIdx: number, slotIdx: number = 0): number {
        const binding = this.getBinding(faceIdx);
        let offset = chunkIdx * (binding === 0 ? this.strideChunkStandard : this.strideChunkAtomic);
        if (binding === 0) offset += this.basePhysicalOffset * this.strideFace;

        for (let i = 0; i < faceIdx; i++) {
            if (this.getBinding(i) === binding) {
                const fm = this.faceMappings[i];
                offset += fm.numComponents * fm.numSlots * this.strideFace;
            }
        }
        const target = this.faceMappings[faceIdx];
        if (slotIdx >= target.numSlots) throw new Error(`Out of bounds Slot Index: ${slotIdx} for face ${target.name}`);
        return offset + slotIdx * target.numComponents * this.strideFace;
    }

    public getPhysicalFaceOffset(chunkIdx: number, faceIdx: number, slotIdx: number = 0): number {
        return this.getFaceOffset(chunkIdx, faceIdx, slotIdx);
    }

    public getFaceIdx(name: string): number {
        const idx = this.faceMappings.findIndex(f => f.name === name);
        if (idx === -1) throw new Error(`Face '${name}' not found in layout.`);
        return idx;
    }

    public getFaceBaseOffset(name: string): number {
        const faceIdx = this.getFaceIdx(name);
        if (this.getBinding(faceIdx) !== 0) throw new Error(`getFaceBaseOffset only supported for Pipe 0 (Standard).`);
        let slotOffset = this.basePhysicalOffset;
        for (let i = 0; i < faceIdx; i++) {
            if (this.getBinding(i) === 0) slotOffset += this.faceMappings[i].numComponents * this.faceMappings[i].numSlots;
        }
        return slotOffset;
    }

    public getGlobalOffset(name: string): number {
        const gm = this.globalMappings.find(g => g.name === name);
        if (!gm) throw new Error(`Global variable '${name}' not found.`);
        return gm.byteOffset / 4;
    }

    public getLogicalFaceOffset(chunkIdx: number, faceIdx: number, slotIdx: number = 0): number {
        const binding = this.getBinding(faceIdx);
        const bufferOffset = binding === 0 ? 0 : this.standardByteLength / 4;
        let offset = this.getFaceOffset(chunkIdx, faceIdx, slotIdx);
        if (binding === 0) offset -= this.basePhysicalOffset * this.strideFace;
        return bufferOffset + offset;
    }

    public getFaceMappingsSnapshot(): FaceMapping[] { return [...this.faceMappings]; }

    public getMappingContext(chunkId: string): MappingContext {
        const chunk = this.vGrid.chunks.find(c => c.id === chunkId);
        if (!chunk) throw new Error(`[MemoryLayout] Unknown chunk ID: ${chunkId}`);
        const { nx, ny, nz } = chunk.localDimensions;
        const ghosts = (this.vGrid.dataContract.requirements?.ghosts ?? (this.vGrid.dataContract as any).descriptor?.requirements?.ghostCells) ?? 0;
        return { nx, ny, nz: nz || 1, ghosts, strideRow: this.strideRow, sliceSize: this.sliceSize };
    }
}

export class LogicalPartitionMapper {
    private standard: ArrayBuffer;
    private atomic: ArrayBuffer;

    constructor(private layout: MemoryLayout, host: HostMemory | ArrayBuffer) {
        if (host instanceof ArrayBuffer) {
            this.standard = host;
            this.atomic = new ArrayBuffer(0);
        } else {
            this.standard = host.standard;
            this.atomic = host.atomic;
        }
    }

    public map(): Map<string, GpuChunk> {
        const chunkViews = new Map<string, GpuChunk>();
        const faceMappings = this.layout.vGrid.dataContract.getFaceMappings();
        const chunks = this.layout.vGrid.chunks;
        if (!chunks) throw new Error('[LogicalPartitionMapper] vGrid.chunks is undefined.');

        chunks.forEach((chunk, chunkIdx) => {
            const faces: Float32Array[] = [];
            faceMappings.forEach((m, faceIdx) => {
                const src = this.layout.getBinding(faceIdx) === 0 ? this.standard : this.atomic;
                for (let s = 0; s < (m.numSlots || 1); s++) {
                    for (let c = 0; c < (m.numComponents || 1); c++) {
                        const offset = this.layout.getFaceOffset(chunkIdx, faceIdx, s) + c * this.layout.strideFace;
                        faces.push(new Float32Array(src, offset * 4, this.layout.strideFace));
                    }
                }
            });
            const physical: IPhysicalChunk = { id: chunk.id, faces };
            chunkViews.set(chunk.id, new GpuChunk(chunk, physical));
        });
        return chunkViews;
    }

    public static extractInner(physical: Float32Array, ctx: MappingContext, dst?: Float32Array): Float32Array {
        const { nx, ny, nz, ghosts, strideRow, sliceSize } = ctx;
        if (ghosts === 0 && strideRow === nx && (nz <= 1 || sliceSize === nx * ny)) return physical;
        const inner = dst || new Float32Array(nx * ny * nz);
        this.transfer(inner, physical, ctx, false);
        return inner;
    }

    public static injectInner(logical: Float32Array | number[], physical: Float32Array, ctx: MappingContext, additive: boolean = false): void {
        const { nx, ny, nz, ghosts, strideRow, sliceSize } = ctx;
        const input = logical instanceof Float32Array ? logical : new Float32Array(logical);
        if (ghosts === 0 && strideRow === nx && (nz <= 1 || sliceSize === nx * ny)) {
            if (additive) { for (let i = 0; i < input.length; i++) physical[i] += input[i]; }
            else physical.set(input);
            return;
        }
        this.transfer(input, physical, ctx, true, additive);
    }

    private static transfer(logical: Float32Array, physical: Float32Array, ctx: MappingContext, toPhysical: boolean, additive: boolean = false): void {
        const { nx, ny, nz, ghosts, strideRow, sliceSize } = ctx;
        let logIdx = 0;
        for (let z = 0; z < nz; z++) {
            const zOff = nz > 1 ? z + ghosts : 0;
            for (let y = 0; y < ny; y++) {
                const physStart = zOff * sliceSize + (y + ghosts) * strideRow + ghosts;
                if (toPhysical) {
                    if (additive) { for (let x = 0; x < nx; x++) physical[physStart + x] += logical[logIdx + x]; }
                    else physical.set(logical.subarray(logIdx, logIdx + nx), physStart);
                } else {
                    logical.set(physical.subarray(physStart, physStart + nx), logIdx);
                }
                logIdx += nx;
            }
        }
    }
}
