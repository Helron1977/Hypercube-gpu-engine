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
    usesAtomics: boolean;
    usesGlobals: boolean;
}

export interface WorkgroupSize {
    x: number;
    y: number;
    z: number;
}
