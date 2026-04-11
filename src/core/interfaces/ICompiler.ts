import { WgslHeaderResult, PipelineMetadata, WorkgroupSize } from './ICommon';
import { FaceMapping, GlobalMapping } from '../../infrastructure/DataContract';
import { IUniformLayout } from './IBinding';

/**
 * CORE: ICompiler
 * Contract for WGSL source generation and pipeline management.
 */

export interface IWgslGenerator {
    getHeader(
        mode: string,
        faces: FaceMapping[],
        layout: IUniformLayout,
        globals: GlobalMapping[],
        usesAtomicsManual?: boolean,
        usesGlobalsManual?: boolean,
        paramNames?: string[],
        workgroupSize?: WorkgroupSize,
        is3DManual?: boolean,
        debug?: boolean
    ): WgslHeaderResult;
    detectRequirements(kernelSource: string): { usesAtomics: boolean, usesGlobals: boolean };
}

export interface IPipelineCache {
    getPipeline(
        device: GPUDevice,
        ruleType: string,
        source: string,
        getWgslHeader: (type: string, source: string, usesAtomics?: boolean, usesGlobals?: boolean) => WgslHeaderResult,
        entryPoint?: string,
        usesAtomics?: boolean,
        usesGlobals?: boolean,
        workgroupSize?: WorkgroupSize
    ): Promise<PipelineMetadata>;
    clear(): void;
}
