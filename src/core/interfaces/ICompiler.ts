import { WgslHeaderResult, PipelineMetadata, WorkgroupSize } from './ICommon';
import { FaceMapping, GlobalMapping } from '../../infrastructure/DataContract';
import { IUniformLayout } from './IBinding';
import { CompileGeometrySpec } from '../../infrastructure/wgsl/WgslBlocks';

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
        ruleName: string,
        source: string,
        faces: FaceMapping[],
        layout: IUniformLayout,
        globals: GlobalMapping[],
        paramNames?: string[],
        workgroupSize?: WorkgroupSize,
        is3D?: boolean,
        mode?: 'Simulation' | 'Reduction',
        entryPoint?: string,
        geometry?: CompileGeometrySpec
    ): Promise<PipelineMetadata>;
    getPipelineSync(
        ruleName: string,
        source: string,
        workgroupSize: WorkgroupSize,
        mode: string,
        entryPoint: string,
        is3D?: boolean,
        geometry?: CompileGeometrySpec
    ): PipelineMetadata | undefined;
    clear(): void;
}
