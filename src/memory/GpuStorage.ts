import { MemoryLayout } from './MemoryLayout';

export interface GpuStorageOptions {
    gpuBuffer?: GPUBuffer;
    gpuAtomicBuffer?: GPUBuffer;
    gpuGlobalBuffer?: GPUBuffer;
    gpuGlobalStagingBuffer?: GPUBuffer;
    stagingBuffer?: GPUBuffer;
}

/**
 * GPU buffer storage (4-Pipe physical allocation).
 * Allocates buffers conditionally (0 bytes => no allocation) and outputTexture lazily on first display use.
 */
export class GpuStorage {
    public readonly gpuBuffer?: GPUBuffer;
    public readonly gpuAtomicBuffer?: GPUBuffer;
    public readonly gpuGlobalBuffer?: GPUBuffer;
    public readonly gpuGlobalStagingBuffer?: GPUBuffer;
    public readonly stagingBuffer: GPUBuffer;
    private _outputTexture?: GPUTexture;

    constructor(
        private device: GPUDevice,
        private layout: MemoryLayout,
        options: GpuStorageOptions = {}
    ) {
        // Pipe 0: Standard buffer (conditional allocation)
        if (options.gpuBuffer || layout.standardByteLength > 0) {
            this.gpuBuffer = options.gpuBuffer || device.createBuffer({
                label: 'hypercube_master_buffer',
                size: layout.standardByteLength,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
            });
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

        // Unified staging buffer for D2H readback
        this.stagingBuffer = options.stagingBuffer || device.createBuffer({
            label: 'hypercube_unified_staging',
            size: Math.max(layout.standardByteLength + layout.atomicByteLength, 65536),
            usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST
        });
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
        this.gpuBuffer?.destroy();
        this.gpuAtomicBuffer?.destroy();
        this.gpuGlobalBuffer?.destroy();
        this.gpuGlobalStagingBuffer?.destroy();
        this.stagingBuffer.destroy();
        this._outputTexture?.destroy();
        this._outputTexture = undefined;
    }
}
