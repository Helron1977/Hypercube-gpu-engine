import { MemoryLayout } from './MemoryLayout';
import { StorageMode } from '../infrastructure/types';

export interface ChunkBufferSlice {
    buffer: GPUBuffer;
    offset: number;
    size: number;
}

export interface GpuStorageOptions {
    gpuBuffer?: GPUBuffer;
    gpuAtomicBuffer?: GPUBuffer;
    gpuGlobalBuffer?: GPUBuffer;
    gpuGlobalStagingBuffer?: GPUBuffer;
    stagingBuffer?: GPUBuffer;
    storageMode?: StorageMode;
}

/**
 * GPU buffer storage with hybrid auto-selected Packed / Sharded chunk allocation,
 * lazy D2H staging buffer, and lazy display output texture.
 */
export class GpuStorage {
    public readonly storageMode: 'packed' | 'sharded';
    public readonly gpuBuffer?: GPUBuffer;
    public readonly chunkBuffers: GPUBuffer[] = [];
    public readonly gpuAtomicBuffer?: GPUBuffer;
    public readonly gpuGlobalBuffer?: GPUBuffer;
    public readonly gpuGlobalStagingBuffer?: GPUBuffer;
    private _stagingBuffer?: GPUBuffer;
    private _outputTexture?: GPUTexture;

    constructor(
        private device: GPUDevice,
        private layout: MemoryLayout,
        options: GpuStorageOptions = {}
    ) {
        const numChunks = layout.vGrid.chunks.length;
        const chunkBytes = layout.strideChunkStandard * 4;
        const requestedMode: StorageMode = options.storageMode || layout.vGrid.config?.storageMode || 'auto';

        const maxBuffer = device.limits?.maxBufferSize || 268_435_456;
        const maxBinding = device.limits?.maxStorageBufferBindingSize || 134_217_728;
        const maxSingleLimit = Math.min(maxBuffer, maxBinding);

        if (options.gpuBuffer) {
            this.storageMode = 'packed';
        } else if (requestedMode === 'sharded' && layout.standardByteLength > 0) {
            this.storageMode = 'sharded';
        } else if (requestedMode === 'auto' && numChunks > 1 && layout.standardByteLength > maxSingleLimit) {
            this.storageMode = 'sharded';
        } else {
            this.storageMode = 'packed';
        }

        // Pipe 0: Standard buffer (Packed 1 buffer OR Sharded 1 GPUBuffer per chunk)
        if (options.gpuBuffer || layout.standardByteLength > 0) {
            if (this.storageMode === 'sharded') {
                for (let i = 0; i < numChunks; i++) {
                    this.chunkBuffers.push(device.createBuffer({
                        label: `hypercube_chunk_buffer_${i}`,
                        size: Math.max(chunkBytes, 16),
                        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
                    }));
                }
                this.gpuBuffer = this.chunkBuffers[0];
            } else {
                this.gpuBuffer = options.gpuBuffer || device.createBuffer({
                    label: 'hypercube_master_buffer',
                    size: layout.standardByteLength,
                    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
                });
            }
        }

        // Pipe 1: Atomic buffer
        if (options.gpuAtomicBuffer || layout.atomicByteLength > 0) {
            this.gpuAtomicBuffer = options.gpuAtomicBuffer || device.createBuffer({
                label: 'hypercube_atomic_buffer',
                size: layout.atomicByteLength,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
            });
        }

        // Pipe 3: Global buffer
        const globalSize = layout.globalByteLength;
        if (options.gpuGlobalBuffer || globalSize > 0) {
            this.gpuGlobalBuffer = options.gpuGlobalBuffer || device.createBuffer({
                label: 'hypercube_global_buffer',
                size: Math.max(globalSize, 16),
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
            });

            this.gpuGlobalStagingBuffer = options.gpuGlobalStagingBuffer || device.createBuffer({
                label: 'hypercube_global_staging',
                size: Math.max(globalSize, 16),
                usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST
            });
        }

        if (options.stagingBuffer) {
            this._stagingBuffer = options.stagingBuffer;
        }
    }

    /**
     * Unified chunk buffer accessor for both Packed (single buffer + offset) and Sharded (1 buffer per chunk, offset 0).
     */
    public getChunkBuffer(chunkIdx: number, baseByteOffset: number = 0): ChunkBufferSlice {
        const chunkBytes = this.layout.strideChunkStandard * 4;
        if (this.storageMode === 'sharded') {
            const buf = this.chunkBuffers[chunkIdx];
            if (!buf) throw new Error(`[GpuStorage] Sharded buffer for chunk ${chunkIdx} not found.`);
            return { buffer: buf, offset: 0, size: chunkBytes };
        }
        return {
            buffer: this.gpuBuffer!,
            offset: baseByteOffset + chunkIdx * chunkBytes,
            size: chunkBytes
        };
    }

    public get hasStagingBuffer(): boolean {
        return this._stagingBuffer !== undefined;
    }

    /**
     * Lazy D2H staging buffer allocation (allocated only when CPU readback is requested).
     */
    public get stagingBuffer(): GPUBuffer {
        if (!this._stagingBuffer) {
            this._stagingBuffer = this.device.createBuffer({
                label: 'hypercube_unified_staging',
                size: Math.max(this.layout.standardByteLength + this.layout.atomicByteLength, 65536),
                usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST
            });
        }
        return this._stagingBuffer;
    }

    public releaseStagingBuffer(): void {
        if (this._stagingBuffer) {
            this._stagingBuffer.destroy();
            this._stagingBuffer = undefined;
        }
    }

    /**
     * Lazy display texture allocation (allocated only when rendering is requested).
     */
    public get outputTexture(): GPUTexture {
        if (!this._outputTexture) {
            const dims = this.layout.vGrid.config.dimensions;
            this._outputTexture = this.device.createTexture({
                label: 'hypercube_output_texture',
                size: [dims.nx, dims.ny, dims.nz || 1],
                format: 'rgba8unorm',
                usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT
            });
        }
        return this._outputTexture;
    }

    /**
     * Destroy all allocated GPU resources.
     */
    public destroy(): void {
        if (this.storageMode === 'sharded') {
            for (const buf of this.chunkBuffers) buf.destroy();
            this.chunkBuffers.length = 0;
        } else {
            this.gpuBuffer?.destroy();
        }
        this.gpuAtomicBuffer?.destroy();
        this.gpuGlobalBuffer?.destroy();
        this.gpuGlobalStagingBuffer?.destroy();
        this.releaseStagingBuffer();
        this._outputTexture?.destroy();
        this._outputTexture = undefined;
    }
}
