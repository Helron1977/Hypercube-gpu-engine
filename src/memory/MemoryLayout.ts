import { IVirtualGrid } from '../topology/GridAbstractions';
import { FaceMapping, GlobalMapping } from '../infrastructure/DataContract';

/**
 * MappingContext defines the spatial parameters for a logical chunk.
 * Used for host-to-device data transformation (padding/unpadding).
 */
export interface MappingContext {
    nx: number;
    ny: number;
    nz: number;
    ghosts: number;
    strideRow: number;
    sliceSize: number;
}

/**
 * Memory mapping schema for GPU.
 */
export class MemoryLayout {
    /** Dimensions including ghosts. */
    public readonly pNx: number;
    public readonly pNy: number;
    public readonly pNz: number;
    public readonly cellsPerFace: number;          // Total cells per face including row padding

    /** Strides and alignment. */
    public readonly byteLength: number;
    public readonly strideRow: number;             // Row alignment (multiple of 16 floats / 64 bytes)
    public readonly strideFace: number;            // Face alignment (multiple of 4 floats / 16 bytes)
    public readonly sliceSize: number;             // Row * Col stride for 3D slicing
    public readonly strideChunkStandard: number;   // Standard buffer chunk alignment (multiple of 256 bytes)
    public readonly strideChunkAtomic: number;     // Atomic buffer chunk alignment (multiple of 256 bytes)

    public readonly totalStandardSlotsPerChunk: number;
    public readonly totalAtomicSlotsPerChunk: number;
    public readonly standardByteLength: number;
    public readonly atomicByteLength: number;
    public readonly basePhysicalOffset: number; // Base offset for aliasing (physical slots)

    public get globalByteLength(): number { return this.vGrid.dataContract.calculateGlobalBytes(); }

    public get totalSlotsPerChunk(): number {
        return this.totalStandardSlotsPerChunk + this.totalAtomicSlotsPerChunk;
    }

    /** Efficiency ratio (useful/allocated). */
    public readonly efficiencyRatio: number;

    // State
    private readonly faceMappings: FaceMapping[];
    private readonly globalMappings: GlobalMapping[];

    constructor(public readonly vGrid: IVirtualGrid, basePhysicalOffset: number = 0) {
        this.basePhysicalOffset = basePhysicalOffset;
        const dataContract = this.vGrid.dataContract;
        this.faceMappings = dataContract.getFaceMappings();
        this.globalMappings = dataContract.getGlobalMappings();

        // Topology resolution
        let maxNx = 0, maxNy = 0, maxNz = 0;
        for (const chunk of this.vGrid.chunks) {
            maxNx = Math.max(maxNx, chunk.localDimensions.nx);
            maxNy = Math.max(maxNy, chunk.localDimensions.ny);
            maxNz = Math.max(maxNz, chunk.localDimensions.nz);
        }

        // Requirements resolution
        const ghosts = (dataContract.requirements?.ghosts ?? (dataContract as any).descriptor?.requirements?.ghostCells) ?? 0;
        const is3D = (dataContract.requirements?.is3D ?? (dataContract as any).descriptor?.requirements?.is3D) ?? false;

        this.pNx = maxNx + 2 * ghosts;
        this.pNy = maxNy + 2 * ghosts;
        this.pNz = maxNz > 1 ? maxNz + 2 * ghosts : 1;

        // Strides
        this.strideRow = Math.ceil(this.pNx / 16) * 16;

        // 16 bytes boundary alignment
        this.sliceSize = this.strideRow * this.pNy;
        this.cellsPerFace = this.sliceSize * this.pNz;
        this.strideFace = Math.ceil(this.cellsPerFace / 4) * 4;

        // Slots
        this.totalStandardSlotsPerChunk = this.faceMappings
            .filter(f => !(f.type || 'scalar').startsWith('atomic'))
            .reduce((acc, f) => acc + (f.numComponents * f.numSlots), 0);

        this.totalAtomicSlotsPerChunk = this.faceMappings
            .filter(f => (f.type || 'scalar').startsWith('atomic'))
            .reduce((acc, f) => acc + (f.numComponents * f.numSlots), 0);

        // Chunk alignment (256 bytes)
        const rawStandardStride = this.totalStandardSlotsPerChunk * this.strideFace;
        const rawAtomicStride = this.totalAtomicSlotsPerChunk * this.strideFace;

        const bytesStandardAligned = Math.ceil((rawStandardStride * 4) / 256) * 256;
        this.strideChunkStandard = bytesStandardAligned / 4;

        const bytesAtomicAligned = Math.ceil((rawAtomicStride * 4) / 256) * 256;
        this.strideChunkAtomic = bytesAtomicAligned / 4;

        this.standardByteLength = this.vGrid.chunks.length * bytesStandardAligned;
        this.atomicByteLength = this.vGrid.chunks.length * bytesAtomicAligned;
        this.byteLength = this.standardByteLength + this.atomicByteLength;

        // Indexing: physicalOffset corresponds to the cumulative slot count before this face in the chunk.faces array.
        let standardFaceIndex = 0;
        let atomicFaceIndex = 0;
        for (const m of this.faceMappings) {
            const binding = (m.type || 'scalar').startsWith('atomic') ? 1 : 0;
            if (binding === 0) {
                (m as any).physicalOffset = standardFaceIndex;
                standardFaceIndex += (m.numComponents || 1) * (m.numSlots || 1);
            } else {
                (m as any).physicalOffset = atomicFaceIndex;
                atomicFaceIndex += (m.numComponents || 1) * (m.numSlots || 1);
            }
        }

        // Efficiency
        const totalUsefulSlots = this.totalStandardSlotsPerChunk + this.totalAtomicSlotsPerChunk;
        const usefulCellsPerFace = this.pNx * this.pNy * this.pNz;
        const usefulBytes = this.vGrid.chunks.length * totalUsefulSlots * usefulCellsPerFace * 4;
        this.efficiencyRatio = usefulBytes / (this.byteLength || 1);
    }

    /**
     * Get binding index for face.
     * v7.1 Pipe Standard: 0=Main, 1=Sync (Atomic), 2=Exchange (Shared)
     */
    public getBinding(faceIdx: number): 0 | 1 | 2 {
        if (faceIdx < 0 || faceIdx >= this.faceMappings.length) throw new Error(`Out of bounds Face Index: ${faceIdx}`);
        const fm = this.faceMappings[faceIdx];
        const type = fm.type || 'scalar';

        if (type.startsWith('atomic')) return 1;
        // Future: add check for 'isShared' or similar for Binding 2
        return 0;
    }

    /**
     * Get face offset (float32, absolute in GPU/Host buffer).
     * Includes aliasing (basePhysicalOffset).
     */
    public getFaceOffset(chunkIdx: number, faceIdx: number, slotIdx: number = 0): number {
        const binding = this.getBinding(faceIdx);
        const strideChunk = (binding === 0) ? this.strideChunkStandard : this.strideChunkAtomic;

        let offset = chunkIdx * strideChunk;

        // Aliasing adjustment (Pipe 0 only)
        if (binding === 0) {
            offset += this.basePhysicalOffset * this.strideFace;
        }

        // Binding group offset (Relative to binding)
        for (let i = 0; i < faceIdx; i++) {
            if (this.getBinding(i) === binding) {
                const fm = this.faceMappings[i];
                offset += fm.numComponents * fm.numSlots * this.strideFace;
            }
        }

        const targetFace = this.faceMappings[faceIdx];
        if (slotIdx >= targetFace.numSlots) throw new Error(`Out of bounds Slot Index: ${slotIdx} for face ${targetFace.name}`);

        offset += slotIdx * targetFace.numComponents * this.strideFace;
        return offset;
    }

    /**
     * Get physical face offset (Alias for getFaceOffset for clarity).
     */
    public getPhysicalFaceOffset(chunkIdx: number, faceIdx: number, slotIdx: number = 0): number {
        return this.getFaceOffset(chunkIdx, faceIdx, slotIdx);
    }

    /**
     * Resolve face index by name.
     */
    public getFaceIdx(name: string): number {
        const idx = this.faceMappings.findIndex(f => f.name === name);
        if (idx === -1) throw new Error(`Face '${name}' not found in layout.`);
        return idx;
    }

    /**
     * Get base offset of a face (physical slots relative to buffer start).
     */
    public getFaceBaseOffset(name: string): number {
        const faceIdx = this.getFaceIdx(name);
        const binding = this.getBinding(faceIdx);
        if (binding !== 0) throw new Error(`getFaceBaseOffset only supported for Pipe 0 (Standard).`);

        let slotOffset = this.basePhysicalOffset;
        for (let i = 0; i < faceIdx; i++) {
            if (this.getBinding(i) === 0) {
                const fm = this.faceMappings[i];
                slotOffset += fm.numComponents * fm.numSlots;
            }
        }
        return slotOffset;
    }

    /**
     * Get global offset (float32).
     */
    public getGlobalOffset(name: string): number {
        const gm = this.globalMappings.find(g => g.name === name);
        if (!gm) throw new Error(`Global variable '${name}' not found.`);
        return gm.byteOffset / 4;
    }

    /**
     * Logical address calculation for staging buffers (Relative to Engine Start).
     */
    public getLogicalFaceOffset(chunkIdx: number, faceIdx: number, slotIdx: number = 0): number {
        const binding = this.getBinding(faceIdx);
        const bufferOffset = (binding === 0) ? 0 : this.standardByteLength / 4;

        // Use relative offset (by subtracting basePhysicalOffset)
        let offset = this.getFaceOffset(chunkIdx, faceIdx, slotIdx);
        if (binding === 0) {
            offset -= (this.basePhysicalOffset * this.strideFace);
        }

        return bufferOffset + offset;
    }

    /**
     * Face mappings snapshot.
     */
    public getFaceMappingsSnapshot(): FaceMapping[] {
        return [...this.faceMappings];
    }

    /**
     * Resolves the mapping context for a specific chunk.
     */
    public getMappingContext(chunkId: string): MappingContext {
        const chunk = this.vGrid.chunks.find(c => c.id === chunkId);
        if (!chunk) throw new Error(`[MemoryLayout] Unknown chunk ID: ${chunkId}`);

        const { nx, ny, nz } = chunk.localDimensions;
        const ghosts = (this.vGrid.dataContract.requirements?.ghosts ?? (this.vGrid.dataContract as any).descriptor?.requirements?.ghostCells) ?? 0;

        return {
            nx, ny, nz: nz || 1,
            ghosts,
            strideRow: this.strideRow,
            sliceSize: this.sliceSize
        };
    }
}
