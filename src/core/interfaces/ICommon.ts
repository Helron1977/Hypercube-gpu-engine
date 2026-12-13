/**
 * CORE: Common Simulation Types
 */

export interface WgslHeaderResult {
    code: string;
    usesAtomics: boolean;
    usesGlobals: boolean;
    toString(): string;
}

export interface PipelineMetadata {
    pipeline: GPUComputePipeline;
    type: string;
    usesAtomics: boolean;
    usesGlobals: boolean;
    entryPoint: string;
}

export interface WorkgroupSize {
    x: number;
    y: number;
    z: number;
}
