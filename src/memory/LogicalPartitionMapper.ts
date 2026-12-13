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
                    for (let c = 0; c < numComponents; c++) {
                        const offset = this.layout.getFaceOffset(chunkIdx, faceIdx, s) + (c * this.layout.strideFace);
                        const length = this.layout.strideFace;
                        const binding = this.layout.getBinding(faceIdx);
                        // Standard = 0, Atomic = 1
                        const source = (binding === 0) ? this.standard : this.atomic;

                        faces.push(new Float32Array(source, offset * 4, length));
                    }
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
        const { nx, ny, nz, ghosts, strideRow, sliceSize } = context;
        if (ghosts === 0 && strideRow === nx && (nz <= 1 || sliceSize === nx * ny)) return physicalBuffer;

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
        context: MappingContext,
        additive: boolean = false
    ): void {
        const { nx, ny, nz, ghosts, strideRow, sliceSize } = context;
        const input = logicalData instanceof Float32Array ? logicalData : new Float32Array(logicalData);

        if (ghosts === 0 && strideRow === nx && (nz <= 1 || sliceSize === nx * ny)) {
            if (additive) {
                for (let i = 0; i < input.length; i++) physicalBuffer[i] += input[i];
            } else {
                physicalBuffer.set(input);
            }
            return;
        }

        this.transfer(input, physicalBuffer, context, true, additive);
    }

    private static transfer(
        logical: Float32Array,
        physical: Float32Array,
        context: MappingContext,
        toPhysical: boolean,
        additive: boolean = false
    ): void {
        const { nx, ny, nz, ghosts, strideRow, sliceSize } = context;
        let logIdx = 0;

        for (let z = 0; z < nz; z++) {
            const zOff = (nz > 1) ? z + ghosts : 0;
            for (let y = 0; y < ny; y++) {
                const yOff = y + ghosts;
                const physStart = (zOff * sliceSize) + (yOff * strideRow) + ghosts;

                if (toPhysical) {
                    if (additive) {
                        for (let x = 0; x < nx; x++) {
                            physical[physStart + x] += logical[logIdx + x];
                        }
                    } else {
                        physical.set(logical.subarray(logIdx, logIdx + nx), physStart);
                    }
                } else {
                    logical.set(physical.subarray(physStart, physStart + nx), logIdx);
                }

                logIdx += nx;
            }
        }
    }
}
