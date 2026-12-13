import { IGpuContext } from '../gpu/IGpuContext';
import { IVirtualGrid } from '../topology/GridAbstractions';
import { MasterBuffer } from '../memory/MasterBuffer';
import { ParityManager } from '../infrastructure/ParityManager';
import { GpuDispatcher } from './GpuDispatcher';
import { ComputeGraph } from './ComputeGraph';
import { HypercubeParams } from '../infrastructure/types';

/**
 * CORE: WorkflowManager
 * Backwards-compatible orchestration facade delegating to the compiled V8 ComputeGraph.
 */
export class WorkflowManager {
    public readonly graph: ComputeGraph;

    constructor(
        context: IGpuContext,
        vGrid: IVirtualGrid,
        buffer: MasterBuffer,
        dispatcher: GpuDispatcher,
        parityManager: ParityManager
    ) {
        this.graph = new ComputeGraph(context, vGrid, buffer, dispatcher, parityManager);
    }

    public async executeBatch(count: number, kernels: Record<string, string>, overrides?: HypercubeParams): Promise<void> {
        return this.graph.executeBatch(count, kernels, overrides);
    }

    public async executeTick(t: number, kernels: Record<string, string>, overrides?: HypercubeParams): Promise<void> {
        return this.graph.executeTick(t, kernels, overrides);
    }

    public invalidate(): void {
        this.graph.invalidate();
    }
}
