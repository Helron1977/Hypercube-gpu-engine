import { IGpuContext } from '../gpu/IGpuContext';
import { IVirtualGrid } from '../topology/GridAbstractions';
import { MasterBuffer } from '../memory/MasterBuffer';
import { ParityManager } from '../infrastructure/ParityManager';
import { GpuDispatcher } from './GpuDispatcher';
import { ComputeStep, SyncStep, ReduceStep, HypercubeParams } from '../infrastructure/types';

/**
 * CORE: WorkflowManager
 * Orchestrates single-tick execution and single-CommandEncoder multi-tick batching.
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
     * Executes N simulation ticks.
     * When safe (no blocking reduce step and kernels do not depend on uniforms.t / uniforms.tick),
     * records all N ticks (compute + halo sync) into a SINGLE CommandEncoder and submits ONCE.
     */
    public async executeBatch(count: number, kernels: Record<string, string>, overrides?: HypercubeParams): Promise<void> {
        if (count <= 0) return;

        if (!this.canBatch(kernels)) {
            for (let i = 0; i < count; i++) {
                const tick = this.parityManager.currentTick;
                await this.executeTick(tick, kernels, overrides);
                this.parityManager.increment();
            }
            return;
        }

        const workflow = this.vGrid.dataContract.workflow;
        const parityPeriod = this.dispatcher.getParityPeriod();

        await this.dispatcher.prepareBatchEnvironment(this.parityManager.currentTick, kernels, overrides);

        const encoder = this.context.device.createCommandEncoder({ label: `workflow_batch_${count}` });
        const hasGhosts = (this.vGrid.dataContract.requirements.ghosts || 0) > 0;

        if (hasGhosts && this.dispatcher.ghostsDirty) {
            this.dispatcher.boundarySync.syncAll(this.vGrid, this.buffer, this.parityManager, 'read', encoder);
            this.dispatcher.ghostsDirty = false;
        }

        for (let i = 0; i < count; i++) {
            const tick = this.parityManager.currentTick;
            const paritySlot = tick % parityPeriod;

            if (!workflow || workflow.length === 0) {
                await this.dispatcher.dispatch(tick, kernels, overrides, encoder, undefined, paritySlot);
                if (hasGhosts) {
                    this.dispatcher.boundarySync.syncAll(this.vGrid, this.buffer, this.parityManager, 'write', encoder);
                }
            } else {
                for (const step of workflow) {
                    if (step.active === false) continue;
                    if (step.frequency && tick % step.frequency !== 0) continue;

                    if (step.type === 'compute') {
                        await this.handleComputeStep(step as ComputeStep, kernels, encoder, tick, overrides, paritySlot);
                    } else if (step.type === 'sync') {
                        this.handleSyncStep(step as SyncStep, encoder);
                    }
                }
            }

            this.parityManager.increment();
        }

        this.context.device.queue.submit([encoder.finish()]);
    }

    /**
     * Executes a single simulation tick (used directly or as fallback when batching is disabled).
     */
    public async executeTick(t: number, kernels: Record<string, string>, overrides?: HypercubeParams): Promise<void> {
        const workflow = this.vGrid.dataContract.workflow;

        await this.dispatcher.prepareEnvironment(t, kernels, overrides, false);

        if (!workflow || workflow.length === 0) {
            await this.dispatcher.dispatch(t, kernels, overrides, undefined);
            return;
        }

        let encoder = this.context.device.createCommandEncoder({ label: `workflow_tick_${t}` });
        let hasRecordedPasses = false;
        const hasGhosts = (this.vGrid.dataContract.requirements.ghosts || 0) > 0;
        if (hasGhosts && this.dispatcher.ghostsDirty) {
            this.dispatcher.boundarySync.syncAll(this.vGrid, this.buffer, this.parityManager, 'read', encoder);
            this.dispatcher.ghostsDirty = false;
            hasRecordedPasses = true;
        }

        for (const step of workflow) {
            if (step.active === false) continue;
            if (step.frequency && t % step.frequency !== 0) continue;

            switch (step.type) {
                case 'compute':
                    await this.handleComputeStep(step as ComputeStep, kernels, encoder, t, overrides, 0);
                    hasRecordedPasses = true;
                    break;
                case 'sync':
                    this.handleSyncStep(step as SyncStep, encoder);
                    hasRecordedPasses = true;
                    break;
                case 'reduce':
                    if (hasRecordedPasses) {
                        this.context.device.queue.submit([encoder.finish()]);
                        encoder = this.context.device.createCommandEncoder({ label: `workflow_tick_${t}_post_reduce` });
                        hasRecordedPasses = false;
                    }
                    await this.handleReduceStep(step as ReduceStep, kernels);
                    break;
                default:
                    console.warn(`[WorkflowManager] Unknown step type: ${step.type}`);
            }
        }

        this.context.device.queue.submit([encoder.finish()]);
    }

    private canBatch(kernels: Record<string, string>): boolean {
        const workflow = this.vGrid.dataContract.workflow || [];
        for (const step of workflow) {
            if (step.active !== false && step.type === 'reduce') return false;
        }

        for (const source of Object.values(kernels)) {
            if (!source) continue;
            const stripped = source
                .replace(/\/\*[\s\S]*?\*\//g, '')
                .replace(/\/\/[^\n]*/g, '');
            if (/\buniforms\.(?:t|tick)\b/.test(stripped)) {
                return false;
            }
        }

        return true;
    }

    private async handleComputeStep(
        step: ComputeStep,
        kernels: Record<string, string>,
        encoder: GPUCommandEncoder,
        t: number,
        overrides?: HypercubeParams,
        paritySlot: number = 0
    ): Promise<void> {
        const source = kernels[step.kernel];
        if (!source) {
            throw new Error(`[WorkflowManager] Missing kernel source for stage '${step.kernel}'.`);
        }

        const rules = this.vGrid.dataContract.rules;
        const ruleIndex = rules.findIndex(r => r.type === step.kernel);
        if (ruleIndex === -1) {
            throw new Error(`[WorkflowManager] Rule '${step.kernel}' not found in engine contract.`);
        }

        await this.dispatcher.dispatch(t, { [step.kernel]: source }, overrides, encoder, ruleIndex, paritySlot);
    }

    private handleSyncStep(_step: SyncStep, encoder?: GPUCommandEncoder): void {
        this.dispatcher.boundarySync.syncAll(this.vGrid, this.buffer, this.parityManager, 'write', encoder);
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
fn main(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_index) lid: u32
) {
    var val = 0.0;
    if (id.x < uniforms.nx && id.y < uniforms.ny && id.z < uniforms.nz) {
        val = read_${faceName}(id.x, id.y, id.z);
    }
    workgroupReduceAdd(0u, lid, val, uniforms.params[7u]);
}`;
        }
        return `
@compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
fn main(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_index) lid: u32
) {
    var val = 0.0;
    if (id.x < uniforms.nx && id.y < uniforms.ny) {
        val = read_${faceName}(id.x, id.y);
    }
    workgroupReduceAdd(0u, lid, val, uniforms.params[7u]);
}`;
    }
}
