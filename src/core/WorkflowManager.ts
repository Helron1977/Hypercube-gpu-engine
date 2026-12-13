import { IGpuContext } from '../gpu/IGpuContext';
import { IVirtualGrid } from '../topology/GridAbstractions';
import { MasterBuffer } from '../memory/MasterBuffer';
import { ParityManager } from '../infrastructure/ParityManager';
import { GpuDispatcher } from './GpuDispatcher';
import { WorkflowStep, ComputeStep, SyncStep, ReduceStep, HypercubeParams } from '../infrastructure/types';

/**
 * CORE: WorkflowManager [V8.5]
 * Orchestrates the execution of heterogeneous simulation steps.
 */
export class WorkflowManager {
    constructor(
        private readonly context: IGpuContext,
        private readonly vGrid: IVirtualGrid,
        private readonly buffer: MasterBuffer,
        private readonly dispatcher: GpuDispatcher,
        private readonly parityManager: ParityManager
    ) {}

    /**
     * Executes the entire workflow for a given simulation tick.
     */
    public async executeTick(t: number, kernels: Record<string, string>, overrides?: HypercubeParams): Promise<void> {
        const workflow = this.vGrid.dataContract.workflow;
        
        // V9 SOVEREIGN SYNC: Synchronize uniforms once for all rules in the contract
        // This prevents the "last-rule-overwrites-all" bug when using multiple compute steps in one encoder.
        await this.dispatcher.prepareEnvironment(t, kernels, overrides, false);

        // If no workflow defined, fall back to legacy compute-all-rules behavior
        if (!workflow || workflow.length === 0) {
            await this.dispatcher.dispatch(t, kernels, overrides, undefined);
            return;
        }

        let encoder = this.context.device.createCommandEncoder({ label: `workflow_tick_${t}` });
        let hasRecordedCompute = false;

        for (const step of workflow) {
            if (step.active === false) continue;
            
            // Handle Frequency
            if (step.frequency && t % step.frequency !== 0) continue;

            switch (step.type) {
                case 'compute':
                    await this.handleComputeStep(step as ComputeStep, kernels, encoder, t, overrides);
                    hasRecordedCompute = true;
                    break;
                case 'sync':
                    // Submit pending compute passes BEFORE syncing
                    if (hasRecordedCompute) {
                        this.context.device.queue.submit([encoder.finish()]);
                        encoder = this.context.device.createCommandEncoder({ label: `workflow_tick_${t}_post_sync` });
                        hasRecordedCompute = false;
                    }
                    await this.handleSyncStep(step as SyncStep);
                    break;
                case 'reduce':
                    if (hasRecordedCompute) {
                        this.context.device.queue.submit([encoder.finish()]);
                        encoder = this.context.device.createCommandEncoder({ label: `workflow_tick_${t}_post_reduce` });
                        hasRecordedCompute = false;
                    }
                    await this.handleReduceStep(step as ReduceStep, kernels);
                    break;
                default:
                    console.warn(`[WorkflowManager] Unknown step type: ${step.type}`);
            }
        }

        this.context.device.queue.submit([encoder.finish()]);
    }

    private async handleComputeStep(
        step: ComputeStep, 
        kernels: Record<string, string>, 
        encoder: GPUCommandEncoder, 
        t: number,
        overrides?: HypercubeParams
    ): Promise<void> {
        const source = kernels[step.kernel];
        if (!source) {
            throw new Error(`[WorkflowManager] Missing kernel source for stage '${step.kernel}'.`);
        }
        
        // NEW: Resolve the absolute rule index from the contract
        const rules = this.vGrid.dataContract.rules;
        const ruleIndex = rules.findIndex(r => r.type === step.kernel);
        if (ruleIndex === -1) {
            throw new Error(`[WorkflowManager] Rule '${step.kernel}' not found in engine contract.`);
        }

        // We use skipSync=true because we already synced at the beginning of executeTick
        await this.dispatcher.dispatch(t, { [step.kernel]: source }, overrides, encoder, ruleIndex);
    }

    private async handleSyncStep(step: SyncStep): Promise<void> {
        // Implementation of specialized sync or full sync
        const faces = step.faces;
        if (faces && faces.length > 0) {
            // TODO: Specialized face sync (Topology optimization)
            // For now, use the global sync
            (this.dispatcher as any).boundarySync.syncAll(this.vGrid, this.buffer, this.parityManager, 'write');
        } else {
            (this.dispatcher as any).boundarySync.syncAll(this.vGrid, this.buffer, this.parityManager, 'write');
        }
    }

    private async handleReduceStep(step: ReduceStep, kernels: Record<string, string>): Promise<void> {
        const customSource = (step.kernel && kernels[step.kernel]) || kernels[step.name];
        const is3D = !!this.vGrid.dataContract.requirements.is3D;
        const source = customSource || this.buildDefaultSumReductionWgsl(step.face, is3D);
        await this.dispatcher.reduce(step.name, source, 1);
    }

    private buildDefaultSumReductionWgsl(faceName: string, is3D: boolean): string {
        if (is3D) {
            return `
@compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, HYPERCUBE_WG_Z)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= uniforms.nx || id.y >= uniforms.ny || id.z >= uniforms.nz) { return; }
    let val = read_${faceName}(id.x, id.y, id.z);
    atomicAdd_reduction(0u, val, uniforms.params[7u]);
}`;
        }
        return `
@compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
    let val = read_${faceName}(id.x, id.y);
    atomicAdd_reduction(0u, val, uniforms.params[7u]);
}`;
    }
}
