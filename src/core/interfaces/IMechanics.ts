import { IVirtualGrid } from '../../topology/GridAbstractions';
import { MasterBuffer } from '../../memory/MasterBuffer';
import { ParityManager } from '../../infrastructure/ParityManager';
import { WgslHeaderResult, WorkgroupSize } from './ICommon';

/**
 * CORE: IMechanics
 * Contract for the simulation's high-performance transfer and reduction engines.
 */

export interface IHaloExchange {
    execute(
        device: GPUDevice,
        vGrid: IVirtualGrid,
        buffer: MasterBuffer,
        uniformBuffer: GPUBuffer,
        dispatchMetadata: any[],
        pipelineCache: any,
        getWgslHeader: Function,
        kernels: Record<string, string>,
        encoder: GPUCommandEncoder,
        workgroupSize?: WorkgroupSize
    ): Promise<void>;
    destroy(): void;
}

export interface IReduction {
    reduce(
        device: GPUDevice,
        vGrid: IVirtualGrid,
        buffer: MasterBuffer,
        parityManager: ParityManager,
        pipelineCache: any,
        stagingManager: any,
        getWgslHeader: Function,
        source: string,
        numResults?: number,
        precisionScale?: number,
        workgroupSize?: WorkgroupSize
    ): Promise<number[]>;
    destroy(): void;
}
