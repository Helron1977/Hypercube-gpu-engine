import { IVirtualGrid } from '../../topology/GridAbstractions';
import { MasterBuffer } from '../../memory/MasterBuffer';
import { ParityManager } from '../../infrastructure/ParityManager';
import { WorkgroupSize } from './ICommon';

/**
 * CORE: IMechanics
 * Contract for the simulation's reduction engine.
 */
export interface IReduction {
    reduce(
        device: GPUDevice,
        vGrid: IVirtualGrid,
        buffer: MasterBuffer,
        parityManager: ParityManager,
        pipelineCache: any,
        stagingManager: any,
        source: string,
        numResults?: number,
        precisionScale?: number,
        workgroupSize?: WorkgroupSize
    ): Promise<number[]>;
    destroy(): void;
}
