import { MemoryLayout } from './MemoryLayout';

export interface GpuStorageOptions {
    gpuBuffer?: GPUBuffer;
    gpuAtomicBuffer?: GPUBuffer;
    gpuGlobalBuffer?: GPUBuffer;
    gpuGlobalStagingBuffer?: GPUBuffer;
    stagingBuffer?: GPUBuffer;
}

/**
 * GPU buffer storage.
 */
export class GpuStorage {
    public readonly gpuBuffer: GPUBuffer;
    public readonly gpuAtomicBuffer?: GPUBuffer;
    public readonly gpuGlobalBuffer?: GPUBuffer;
    public readonly gpuGlobalStagingBuffer?: GPUBuffer;
    public readonly stagingBuffer: GPUBuffer;

    constructor(
        private device: GPUDevice,
        private layout: MemoryLayout,
        options: GpuStorageOptions = {}
    ) {
        // Standard buffer
        this.gpuBuffer = options.gpuBuffer || device.createBuffer({
            label: 'hypercube_master_buffer',
            size: layout.standardByteLength,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
        });

        // Atomic buffer
        if (layout.atomicByteLength > 0) {
            this.gpuAtomicBuffer = options.gpuAtomicBuffer || device.createBuffer({
                label: 'hypercube_atomic_buffer',
                size: layout.atomicByteLength,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
            });
        }

        // Global buffer
        const globalSize = layout.globalByteLength;
        if (globalSize > 0) {
            this.gpuGlobalBuffer = options.gpuGlobalBuffer || device.createBuffer({
                label: 'hypercube_global_buffer',
                size: Math.max(globalSize, 16), // WGSL alignment (16 bytes)
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
            });

            this.gpuGlobalStagingBuffer = options.gpuGlobalStagingBuffer || device.createBuffer({
                label: 'hypercube_global_staging',
                size: Math.max(globalSize, 16),
                usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST
            });
        }

        // Unified staging buffer for all faces
        this.stagingBuffer = options.stagingBuffer || device.createBuffer({
            label: 'hypercube_unified_staging',
            size: Math.max(layout.standardByteLength + layout.atomicByteLength, 1024),
            usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST
        });
    }

    /**
     * Destroy resources.
     */
    public destroy(): void {
        this.gpuBuffer.destroy();
        this.gpuAtomicBuffer?.destroy();
        this.gpuGlobalBuffer?.destroy();
        this.gpuGlobalStagingBuffer?.destroy();
        this.stagingBuffer.destroy();
    }
}
