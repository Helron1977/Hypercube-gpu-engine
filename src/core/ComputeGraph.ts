import { IGpuContext } from '../gpu/IGpuContext';
import { IVirtualGrid } from '../topology/GridAbstractions';
import { MasterBuffer } from '../memory/MasterBuffer';
import { ParityManager } from '../infrastructure/ParityManager';
import { GpuDispatcher } from './GpuDispatcher';
import { ComputeStep, SyncStep, ReduceStep, HypercubeParams, WorkflowStep } from '../infrastructure/types';
import { PipelineMetadata, WorkgroupSize } from './interfaces/ICommon';

export type GraphNode =
    | { type: 'clear_global' }
    | { type: 'compute'; ruleIndex: number; kernelName: string; frequency?: number }
    | { type: 'sync'; target: 'read' | 'write'; frequency?: number }
    | { type: 'reduce'; name: string; face: string; kernel?: string; frequency?: number };

export interface CompiledChunkDispatch {
    bindGroup: GPUBindGroup;
    wgX: number;
    wgY: number;
    wgZ: number;
}

export type CompiledPass =
    | { kind: 'clear_global' }
    | { kind: 'compute'; pipeline: GPUComputePipeline; label: string; dispatches: CompiledChunkDispatch[]; frequency?: number }
    | { kind: 'sync'; target: 'read' | 'write'; frequency?: number };

/**
 * CORE: ComputeGraph [V8]
 * Unified compiled execution graph replacing dual rules[] / workflow[] code paths.
 * Compiles nodes once into per-parity pre-resolved GPUCommandEncoder replay plans
 * so multi-tick execution runs with zero per-tick bindGroup / pipeline / rule lookup overhead.
 */
export class ComputeGraph {
    private nodes: GraphNode[] = [];
    private compiledParityPlans: CompiledPass[][] = [];
    private compiledSignature: string = '';

    constructor(
        private readonly context: IGpuContext,
        private readonly vGrid: IVirtualGrid,
        private readonly buffer: MasterBuffer,
        private readonly dispatcher: GpuDispatcher,
        private readonly parityManager: ParityManager
    ) {}

    /**
     * Builds the canonical node list from either explicit workflow[] or implicit contract rules[].
     */
    public buildNodes(): GraphNode[] {
        const workflow: WorkflowStep[] = this.vGrid.dataContract.workflow || [];
        const rules = this.vGrid.dataContract.rules || [];
        const hasGhosts = (this.vGrid.dataContract.requirements.ghosts || 0) > 0;
        const nodes: GraphNode[] = [];

        if (workflow.length === 0) {
            if (this.dispatcher.needsGlobalClear && this.buffer.gpuGlobalBuffer) {
                nodes.push({ type: 'clear_global' });
            }
            for (let i = 0; i < rules.length; i++) {
                nodes.push({ type: 'compute', ruleIndex: i, kernelName: rules[i].type });
            }
            if (hasGhosts) {
                nodes.push({ type: 'sync', target: 'write' });
            }
            return nodes;
        }

        for (const step of workflow) {
            if (step.active === false) continue;
            if (step.type === 'compute') {
                const cs = step as ComputeStep;
                const ruleIndex = rules.findIndex(r => r.type === cs.kernel);
                if (ruleIndex !== -1) {
                    if (this.dispatcher.needsGlobalClear && this.buffer.gpuGlobalBuffer) {
                        nodes.push({ type: 'clear_global' });
                    }
                    nodes.push({ type: 'compute', ruleIndex, kernelName: cs.kernel, frequency: cs.frequency });
                }
            } else if (step.type === 'sync') {
                nodes.push({ type: 'sync', target: 'write', frequency: step.frequency });
            } else if (step.type === 'reduce') {
                const rs = step as ReduceStep;
                nodes.push({ type: 'reduce', name: rs.name, face: rs.face, kernel: rs.kernel, frequency: rs.frequency });
            }
        }
        return nodes;
    }

    public invalidate(): void {
        this.compiledParityPlans = [];
        this.compiledSignature = '';
    }

    public canBatch(kernels: Record<string, string>): boolean {
        const nodes = this.buildNodes();
        for (const n of nodes) {
            if (n.type === 'reduce') return false;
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

    /**
     * Compiles and caches per-parity replay plans (pipeline + pre-resolved bindGroups + workgroup counts).
     */
    private async ensureCompiledPlans(
        tick: number,
        kernels: Record<string, string>,
        overrides?: HypercubeParams
    ): Promise<CompiledPass[][]> {
        const activeRules = await this.dispatcher.prepareBatchEnvironment(tick, kernels, overrides);
        const parityPeriod = this.dispatcher.getParityPeriod();
        const uniformBuf = this.dispatcher.mapper.getUniformBuffer();
        const sig = `${parityPeriod}_${this.vGrid.chunks.length}_${activeRules.length}_${Object.keys(kernels).join(',')}_${uniformBuf ? 'u' : 'n'}`;

        if (this.compiledParityPlans.length === parityPeriod && this.compiledSignature === sig) {
            return this.compiledParityPlans;
        }

        this.nodes = this.buildNodes();
        const wg: WorkgroupSize = (this.dispatcher as any).workgroupSize || { x: 8, y: 8, z: 1 };
        const plans: CompiledPass[][] = [];

        for (let p = 0; p < parityPeriod; p++) {
            const passes: CompiledPass[] = [];
            for (const node of this.nodes) {
                if (node.type === 'clear_global') {
                    passes.push({ kind: 'clear_global' });
                } else if (node.type === 'sync') {
                    passes.push({ kind: 'sync', target: node.target, frequency: node.frequency });
                } else if (node.type === 'compute') {
                    const meta: PipelineMetadata | null = activeRules[node.ruleIndex] || null;
                    if (!meta) continue;
                    const dispatches: CompiledChunkDispatch[] = [];
                    for (const vChunk of this.vGrid.chunks) {
                        const bindGroup = this.dispatcher.mapper.resolve(vChunk, node.ruleIndex, p);
                        const dim = vChunk.localDimensions;
                        dispatches.push({
                            bindGroup,
                            wgX: Math.ceil(dim.nx / wg.x),
                            wgY: Math.ceil(dim.ny / wg.y),
                            wgZ: Math.ceil((dim.nz || 1) / wg.z)
                        });
                    }
                    passes.push({
                        kind: 'compute',
                        pipeline: meta.pipeline,
                        label: `pass_${meta.pipeline.label || node.kernelName}`,
                        dispatches,
                        frequency: node.frequency
                    });
                }
            }
            plans.push(passes);
        }

        this.compiledParityPlans = plans;
        this.compiledSignature = sig;
        return plans;
    }

    /**
     * Executes N simulation ticks in a single GPUCommandEncoder by replaying pre-resolved parity plans.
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

        const plans = await this.ensureCompiledPlans(this.parityManager.currentTick, kernels, overrides);
        const parityPeriod = plans.length;
        const encoder = this.context.device.createCommandEncoder({ label: `compute_graph_batch_${count}` });
        const hasGhosts = (this.vGrid.dataContract.requirements.ghosts || 0) > 0;

        if (hasGhosts && this.dispatcher.ghostsDirty) {
            this.dispatcher.boundarySync.syncAll(this.vGrid, this.buffer, this.parityManager, 'read', encoder);
            this.dispatcher.ghostsDirty = false;
        }

        for (let i = 0; i < count; i++) {
            const tick = this.parityManager.currentTick;
            const plan = plans[tick % parityPeriod];

            for (const passSpec of plan) {
                if (passSpec.kind === 'clear_global') {
                    if (this.buffer.gpuGlobalBuffer) encoder.clearBuffer(this.buffer.gpuGlobalBuffer);
                } else if (passSpec.kind === 'compute') {
                    if (passSpec.frequency && tick % passSpec.frequency !== 0) continue;
                    const pass = encoder.beginComputePass({ label: passSpec.label });
                    pass.setPipeline(passSpec.pipeline);
                    for (const d of passSpec.dispatches) {
                        pass.setBindGroup(0, d.bindGroup);
                        pass.dispatchWorkgroups(d.wgX, d.wgY, d.wgZ);
                    }
                    pass.end();
                } else if (passSpec.kind === 'sync') {
                    if (passSpec.frequency && tick % passSpec.frequency !== 0) continue;
                    this.dispatcher.boundarySync.syncAll(this.vGrid, this.buffer, this.parityManager, passSpec.target, encoder);
                }
            }

            this.parityManager.increment();
        }

        this.context.device.queue.submit([encoder.finish()]);
    }

    /**
     * Executes a single tick (supports tick-dependent uniforms and blocking GPU->CPU reduce nodes).
     */
    public async executeTick(t: number, kernels: Record<string, string>, overrides?: HypercubeParams): Promise<void> {
        const workflow = this.vGrid.dataContract.workflow;

        await this.dispatcher.prepareEnvironment(t, kernels, overrides, false);

        if (!workflow || workflow.length === 0) {
            await this.dispatcher.dispatch(t, kernels, overrides, undefined);
            return;
        }

        let encoder = this.context.device.createCommandEncoder({ label: `compute_graph_tick_${t}` });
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
                case 'compute': {
                    const cs = step as ComputeStep;
                    const source = kernels[cs.kernel];
                    if (!source) throw new Error(`[ComputeGraph] Missing kernel source for stage '${cs.kernel}'.`);
                    const ruleIndex = this.vGrid.dataContract.rules.findIndex(r => r.type === cs.kernel);
                    if (ruleIndex === -1) throw new Error(`[ComputeGraph] Rule '${cs.kernel}' not found in engine contract.`);
                    await this.dispatcher.dispatch(t, { [cs.kernel]: source }, overrides, encoder, ruleIndex, 0);
                    hasRecordedPasses = true;
                    break;
                }
                case 'sync':
                    this.dispatcher.boundarySync.syncAll(this.vGrid, this.buffer, this.parityManager, 'write', encoder);
                    hasRecordedPasses = true;
                    break;
                case 'reduce': {
                    if (hasRecordedPasses) {
                        this.context.device.queue.submit([encoder.finish()]);
                        encoder = this.context.device.createCommandEncoder({ label: `compute_graph_tick_${t}_post_reduce` });
                        hasRecordedPasses = false;
                    }
                    const rs = step as ReduceStep;
                    const customSource = (rs.kernel && kernels[rs.kernel]) || kernels[rs.name];
                    const is3D = !!this.vGrid.dataContract.requirements.is3D;
                    const source = customSource || this.buildDefaultSumReductionWgsl(rs.face, is3D);
                    await this.dispatcher.reduce(rs.name, source, 1);
                    break;
                }
            }
        }

        this.context.device.queue.submit([encoder.finish()]);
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
