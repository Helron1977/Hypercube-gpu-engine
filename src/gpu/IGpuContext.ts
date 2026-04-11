/// <reference types="@webgpu/types" />
/**
 * Hardware context abstraction (Hardware/Headless/Mock).
 */
export interface IGpuContext {
    readonly device: GPUDevice;
    readonly adapter: GPUAdapter;
    readonly limits: GPUSupportedLimits;
    readonly isInitialized: boolean;
    readonly isNative: boolean;
    readonly isMock: boolean;
    readonly debug?: boolean;
    initialize(mockDevice?: any, debug?: boolean): Promise<void>;
    createComputePipelineAsync(source: string, label: string, entryPoint: string): Promise<GPUComputePipeline>;
    alignToUniform(size: number): number;
}
