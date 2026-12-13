import { IVirtualGrid } from '../topology/GridAbstractions';
import { MemoryLayout } from './MemoryLayout';
import { GpuStorage } from './GpuStorage';
import { HostMemory } from './MasterBuffer';

/**
 * Data transport between host and GPU.
 */
export class MemoryTransferEngine {
    private stagingMappingPromise: Promise<void> | null = null;
    private globalMappingPromise: Promise<void> | null = null;

    constructor(
        private device: GPUDevice,
        private vGrid: IVirtualGrid,
        private layout: MemoryLayout,
        private storage: GpuStorage,
        private memoryOrProvider: HostMemory | (() => HostMemory)
    ) {}

    private get memory(): HostMemory {
        return typeof this.memoryOrProvider === 'function'
            ? this.memoryOrProvider()
            : this.memoryOrProvider;
    }

    /**
     * Sync host buffer to GPU.
     */
    public syncToDevice(): void {
        const queue = this.device.queue;
        const physicalOffsetBytes = (this.layout.basePhysicalOffset * this.layout.strideFace * 4);

        // Standard buffer (supports both Packed single-buffer and Sharded 1-buffer-per-chunk)
        if (this.storage.gpuBuffer && this.layout.standardByteLength > 0) {
            if (this.storage.storageMode === 'sharded') {
                const chunkBytes = this.layout.strideChunkStandard * 4;
                const numChunks = this.vGrid.chunks.length;
                for (let c = 0; c < numChunks; c++) {
                    const slice = this.storage.getChunkBuffer(c);
                    queue.writeBuffer(
                        slice.buffer,
                        0,
                        new Uint8Array(this.memory.standard, c * chunkBytes, chunkBytes),
                        0,
                        chunkBytes
                    );
                }
            } else {
                queue.writeBuffer(
                    this.storage.gpuBuffer,
                    physicalOffsetBytes,
                    new Uint8Array(this.memory.standard),
                    0,
                    this.layout.standardByteLength
                );
            }
        }

        // Atomic buffer
        if (this.storage.gpuAtomicBuffer && this.layout.atomicByteLength > 0) {
            queue.writeBuffer(
                this.storage.gpuAtomicBuffer,
                0,
                new Uint8Array(this.memory.atomic),
                0,
                this.layout.atomicByteLength
            );
        }
    }

    /**
     * Sync faces from GPU to host staging buffer.
     */
    public syncFacesToHost(faces: (string | number)[], encoder: GPUCommandEncoder): void {
        const faceMappings = this.layout.getFaceMappingsSnapshot();
        const chunks = this.vGrid.chunks;

        for (const faceRef of faces) {
            const faceIdx = typeof faceRef === 'string' 
                ? faceMappings.findIndex(f => f.name === faceRef)
                : faceRef;

            if (faceIdx === -1) continue;

            const binding = this.layout.getBinding(faceIdx);
            const mapping = faceMappings[faceIdx];
            
            for (let sIdx = 0; sIdx < mapping.numSlots; sIdx++) {
                for (let chunkIdx = 0; chunkIdx < chunks.length; chunkIdx++) {
                    const bytesPerSlot = mapping.numComponents * this.layout.strideFace * 4;
                    const cpuOffset = this.layout.getLogicalFaceOffset(chunkIdx, faceIdx, sIdx) * 4;

                    let gpuSource: GPUBuffer | undefined;
                    let gpuOffset: number;

                    if (binding === 0 && this.storage.storageMode === 'sharded') {
                        const slice = this.storage.getChunkBuffer(chunkIdx);
                        gpuSource = slice.buffer;
                        gpuOffset = this.layout.getFaceOffset(0, faceIdx, sIdx) * 4;
                    } else {
                        gpuSource = (binding === 0) ? this.storage.gpuBuffer : this.storage.gpuAtomicBuffer;
                        gpuOffset = this.layout.getPhysicalFaceOffset(chunkIdx, faceIdx, sIdx) * 4;
                    }
                    if (!gpuSource) continue;

                    encoder.copyBufferToBuffer(
                        gpuSource,
                        gpuOffset,
                        this.storage.stagingBuffer,
                        cpuOffset,
                        bytesPerSlot
                    );
                }
            }
        }
    }

    /**
     * @internal DIAGNOSTIC/TEST ONLY.
     * Map the staging buffer and copy the required data back into the rawBuffer.
     * WARNING: Heavy VRAM->RAM sync. Do not use in real-time loops.
     * Enforces serial access to ensure no concurrent mapAsync calls.
     */
    public async pullFromStaging(faces: (string | number)[]): Promise<void> {
        // Wait if another mapping is already in progress
        while (this.stagingMappingPromise) {
            await this.stagingMappingPromise;
        }

        const staging = this.storage.stagingBuffer;
        const faceMappings = this.layout.getFaceMappingsSnapshot();
        const chunks = this.vGrid.chunks;

        // Acquire lock
        let resolveMapping: () => void = () => {};
        this.stagingMappingPromise = new Promise(resolve => { resolveMapping = resolve; });

        try {
            if ((this.device as any).isNative || this.device.label === 'native_node_device') {
                await new Promise(r => setTimeout(r, 50));
            }
            await staging.mapAsync(GPUMapMode.READ);

            const mappedRange = staging.getMappedRange();
            const mappedView = new Uint8Array(mappedRange);

            for (const faceRef of faces) {
                const faceIdx = typeof faceRef === 'string'
                    ? faceMappings.findIndex(f => f.name === faceRef)
                    : faceRef;

                if (faceIdx === -1) continue;
                const mapping = faceMappings[faceIdx];
                const binding = this.layout.getBinding(faceIdx);
                const destinationBuffer = (binding === 0) ? this.memory.standard : this.memory.atomic;

                for (let sIdx = 0; sIdx < mapping.numSlots; sIdx++) {
                    for (let chunkIdx = 0; chunkIdx < chunks.length; chunkIdx++) {
                        const bytesPerSlot = mapping.numComponents * this.layout.strideFace * 4;
                        const gpuCpuStagingOffset = this.layout.getLogicalFaceOffset(chunkIdx, faceIdx, sIdx) * 4;
                        const hostBufferOffset = this.layout.getFaceOffset(chunkIdx, faceIdx, sIdx) * 4;

                        new Uint8Array(destinationBuffer).set(
                            mappedView.subarray(gpuCpuStagingOffset, gpuCpuStagingOffset + bytesPerSlot),
                            hostBufferOffset
                        );
                    }
                }
            }
        } finally {
            staging.unmap();
            // Release lock
            this.stagingMappingPromise = null;
            resolveMapping();
        }
    }

    /**
     * @internal DIAGNOSTIC/TEST ONLY.
     * Read global data.
     * WARNING: Heavy VRAM->RAM sync. Do not use in real-time loops.
     * Enforces serial access for the global staging buffer.
     */
    public async readGlobalData(name: string): Promise<Float32Array> {
        while (this.globalMappingPromise) {
            await this.globalMappingPromise;
        }

        if (!this.storage.gpuGlobalBuffer || !this.storage.gpuGlobalStagingBuffer) {
            throw new Error('Global storage not initialized.');
        }

        const mapping = this.vGrid.dataContract.getGlobal(name);
        if (!mapping) throw new Error(`Global variable '${name}' not found.`);

        let resolveMapping: () => void = () => {};
        this.globalMappingPromise = new Promise(resolve => { resolveMapping = resolve; });

        try {
            const encoder = this.device.createCommandEncoder();
            encoder.copyBufferToBuffer(
                this.storage.gpuGlobalBuffer, 
                0, 
                this.storage.gpuGlobalStagingBuffer, 
                0, 
                this.layout.globalByteLength
            );
            this.device.queue.submit([encoder.finish()]);

            const globalBuffer = this.storage.gpuGlobalStagingBuffer;
            await globalBuffer.mapAsync(GPUMapMode.READ);
            const fullRange = globalBuffer.getMappedRange();
            
            const offset = mapping.byteOffset / 4;
            const count = mapping.count;
            const slice = new Float32Array(fullRange.slice(offset * 4, (offset + count) * 4));
            
            globalBuffer.unmap();
            return slice;
        } finally {
            this.globalMappingPromise = null;
            resolveMapping();
        }
    }
}
