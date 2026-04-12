import { MemoryLayout, MappingContext } from './MemoryLayout';
import { VirtualChunk, IPhysicalChunk, GpuChunk } from '../topology/GridAbstractions';

/**
 * Host memory storage for GPU synchronization.
 */
export interface HostMemory {
    standard: ArrayBuffer;
    atomic: ArrayBuffer;
    global: ArrayBuffer;
}

/**
 * LogicalPartitionMapper
 * Manages the mapping between logical data (compact) and physical GPU memory.
 * Manages the addition/removal of ghost cells and row alignment (strides).
 */
export class LogicalPartitionMapper {
    private standard: ArrayBuffer;
    private atomic: ArrayBuffer;

    constructor(
        private layout: MemoryLayout,
        hostMemoryOrBuffer: HostMemory | ArrayBuffer
    ) {
        if (hostMemoryOrBuffer instanceof ArrayBuffer) {
            this.standard = hostMemoryOrBuffer;
            this.atomic = new ArrayBuffer(0);
        } else {
            this.standard = hostMemoryOrBuffer.standard;
            this.atomic = hostMemoryOrBuffer.atomic;
        }
    }

    /**
     * Maps virtual chunks to physical views in the host memory.
     * Segments the MasterBuffer into a Map of IPhysicalChunk.
     */
    public map(): Map<string, GpuChunk> {
        const chunkViews = new Map<string, GpuChunk>();
        const faceMappings = this.layout.vGrid.dataContract.getFaceMappings();
        const chunks = this.layout.vGrid.chunks;

        if (!chunks) throw new Error("[LogicalPartitionMapper] vGrid.chunks is undefined.");

        chunks.forEach((chunk, chunkIdx) => {
            const faces: Float32Array[] = [];

            faceMappings.forEach((m, faceIdx) => {
                const numSlots = m.numSlots || 1;
                const numComponents = m.numComponents || 1;

                for (let s = 0; s < numSlots; s++) {
                    const offset = this.layout.getFaceOffset(chunkIdx, faceIdx, s);
                    const length = this.layout.strideFace * numComponents;
                    const binding = this.layout.getBinding(faceIdx);
                    // Standard = 0, Atomic = 1
                    const source = (binding === 0) ? this.standard : this.atomic;

                    faces.push(new Float32Array(source, offset * 4, length));
                }
            });

            const physicalChunk: IPhysicalChunk = { id: chunk.id, faces };
            chunkViews.set(chunk.id, new GpuChunk(chunk, physicalChunk));
        });

        return chunkViews;
    }

    /**
     * Extracts a logical "inner" view from a physical buffer.
     * Effectively removes ghost cells and ignores row-stride padding.
     */
    public static extractInner(
        physicalBuffer: Float32Array,
        context: MappingContext,
        destination?: Float32Array
    ): Float32Array {
        const { nx, ny, nz, ghosts } = context;
        if (ghosts === 0) return physicalBuffer;

        const innerData = destination || new Float32Array(nx * ny * nz);
        this.transfer(innerData, physicalBuffer, context, false);
        return innerData;
    }

    /**
     * Injects logical "inner" data into a physical buffer.
     * Restores ghost cell padding and enforces row-stride alignment for GPU ingestion.
     */
    public static injectInner(
        logicalData: Float32Array | number[],
        physicalBuffer: Float32Array,
        context: MappingContext
    ): void {
        const { nx, ny, nz, ghosts } = context;
        const input = logicalData instanceof Float32Array ? logicalData : new Float32Array(logicalData);

        if (ghosts === 0) {
            physicalBuffer.set(input);
            return;
        }

        this.transfer(input, physicalBuffer, context, true);
    }

    /**
     * Core spatial transformation engine.
     * Unifies logical-to-physical and physical-to-logical transfers.
     * 
     * SPATIAL MAPPING MECHANISM:
     * 1. Linearizes the logical space: Index = (z * ny * nx) + (y * nx) + x.
     * 2. Maps to Physical Space:
     *    - Z-Offset: (z + ghosts) * sliceSize.
     *    - Y-Offset: (y + ghosts) * strideRow.
     *    - X-Offset: ghosts + x.
     * 3. Alignment: strideRow is typically ceil((nx + 2*ghosts) / 16) * 16.
     * 
     * @param logical The logical buffer (nx * ny * nz).
     * @param physical The physical partition (strideFace).
     * @param context Mapping metadata (strides, padding).
     * @param toPhysical If true, copies logical -> physical. Otherwise physical -> logical.
     */
    private static transfer(
        logical: Float32Array,
        physical: Float32Array,
        context: MappingContext,
        toPhysical: boolean
    ): void {
        const { nx, ny, nz, ghosts, strideRow, sliceSize } = context;
        const comps = Math.round(physical.length / (sliceSize * (nz > 1 ? nz + 2 * ghosts : 1))); 
        
        let logIdx = 0;

        for (let c = 0; c < comps; c++) {
            const compPhysOffset = c * sliceSize;

            for (let z = 0; z < nz; z++) {
                const zOff = (nz > 1) ? z + ghosts : 0;

                for (let y = 0; y < ny; y++) {
                    const yOff = y + ghosts;
                    const physStart = compPhysOffset + (zOff * sliceSize) + (yOff * strideRow) + ghosts;

                    if (toPhysical) {
                        physical.set(logical.subarray(logIdx, logIdx + nx), physStart);
                    } else {
                        logical.set(physical.subarray(physStart, physStart + nx), logIdx);
                    }

                    logIdx += nx;
                }
            }
        }
    }
}
