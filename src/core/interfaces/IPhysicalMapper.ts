import { VirtualChunk } from '../../topology/GridAbstractions';
import { HypercubeParams } from '../../infrastructure/types';
import { PipelineMetadata } from './ICommon';

/**
 * Port representing the mapping between conceptual topology and physical GPU resources.
 */
export interface IPhysicalMapper {
    /**
     * Resolves a VirtualChunk into its physical GPUBindGroup for a specific rule and parity frame.
     */
    resolve(chunk: VirtualChunk, ruleIndex: number, paritySlot?: number): GPUBindGroup;

    /**
     * Access to the underlying uniform staging engine.
     */
    readonly staging: any; // Using any for interface but will be concrete in implementation

    /**
     * Returns the physical uniform buffer used for staging.
     */
    getUniformBuffer(): GPUBuffer | undefined;

    /**
     * Returns the dispatch metadata for all chunks.
     */
    getMetadata(): any[];

    /**
     * Synchronizes host-side data (uniforms/params) to the physical GPU buffers.
     */
    sync(t: number, rules: any[], faceMappings: any[], overrides?: HypercubeParams): void;

    /**
     * Pre-stages all parity frames into VRAM once per parameter change for multi-tick batching.
     */
    syncParityRing?(t: number, rules: any[], faceMappings: any[], overrides?: HypercubeParams): boolean;

    /**
     * Returns the LCM parity period across all faces.
     */
    getParityPeriod?(): number;

    /**
     * Priming the mapper with the current pipeline metadata.
     */
    setRules(rules: PipelineMetadata[]): void;

    /**
     * Resolves the global resources (params, constants) into a GPUBindGroup.
     */
    resolveGlobal(): GPUBindGroup;

    /**
     * Returns the list of parameter names defined by the physical mapping.
     */
    getRequiredParamNames(): string[];

    /**
     * Returns the logical layout of the uniform data.
     */
    getLayout(): any;

    /**
     * Returns the host-side staging buffer containing the raw uniform data.
     */
    getStagingBuffer(): Uint32Array | undefined;

    /**
     * Invalidates the internal cache, forcing re-creation of BindGroups.
     * Call this when pipeline rules or environment staging changes.
     */
    invalidate(): void;
}
