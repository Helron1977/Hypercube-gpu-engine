import { IVirtualGrid } from '../topology/VirtualGrid';
import { MasterBuffer } from '../memory/MasterBuffer';
import { ParityManager } from '../infrastructure/ParityManager';
import { GpuDispatcher } from './GpuDispatcher';
import { ComputeStep, ReduceStep, HypercubeParams, IGpuContext, PipelineMetadata, WorkflowStep } from '../infrastructure/types';

export type GraphNode =
    | { type: 'clear_global' }
    | { type: 'compute'; ruleIndex: number; kernelName: string; frequency?: number }
    | { type: 'sync'; target: 'read' | 'write'; frequency?: number }
    | { type: 'reduce'; name: string; face: string; targetGlobal?: string; kernel?: string; frequency?: number };

export interface CompiledChunkDispatch {
    bindGroup: GPUBindGroup;
    wgX: number; wgY: number; wgZ: number;
}

export type CompiledPass =
    | { kind: 'clear_global' }
    | { kind: 'compute'; pipeline: GPUComputePipeline; label: string; dispatches: CompiledChunkDispatch[]; frequency?: number }
    | { kind: 'sync'; target: 'read' | 'write'; frequency?: number };

export class ComputeGraph {
    public readonly lastReductionResults: Map<string, number[]> = new Map();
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

    public buildNodes(): GraphNode[] {
        const workflow: WorkflowStep[] = this.vGrid.dataContract.workflow || [];
        const rules = this.vGrid.dataContract.rules || [];
        const hasGhosts = (this.vGrid.dataContract.requirements.ghosts || 0) > 0;
        const nodes: GraphNode[] = [];

        if (workflow.length === 0) {
            if (this.dispatcher.needsGlobalClear && this.buffer.gpuGlobalBuffer) nodes.push({ type: 'clear_global' });
            for (let i = 0; i < rules.length; i++) nodes.push({ type: 'compute', ruleIndex: i, kernelName: rules[i].type });
            if (hasGhosts) nodes.push({ type: 'sync', target: 'write' });
            return nodes;
        }

        for (const step of workflow) {
            if (step.active === false) continue;
            if (step.type === 'compute') {
                const cs = step as ComputeStep;
                const ruleIndex = rules.findIndex(r => r.type === cs.kernel);
                if (ruleIndex !== -1) {
                    if (this.dispatcher.needsGlobalClear && this.buffer.gpuGlobalBuffer) nodes.push({ type: 'clear_global' });
                    nodes.push({ type: 'compute', ruleIndex, kernelName: cs.kernel, frequency: cs.frequency });
                }
            } else if (step.type === 'sync') {
                nodes.push({ type: 'sync', target: 'write', frequency: step.frequency });
            } else if (step.type === 'reduce') {
                const rs = step as ReduceStep;
                nodes.push({ type: 'reduce', name: rs.name, face: rs.face, targetGlobal: rs.targetGlobal, kernel: rs.kernel, frequency: rs.frequency });
            }
        }
        return nodes;
    }

    public invalidate(): void {
        this.compiledParityPlans = [];
        this.compiledSignature = '';
    }

    public canBatch(kernels: Record<string, string>): boolean {
        if (this.buildNodes().some(n => n.type === 'reduce')) return false;
        for (const src of Object.values(kernels)) {
            if (!src) continue;
            const stripped = src.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/[^\n]*/g, '');
            if (/\buniforms\.(?:t|tick)\b/.test(stripped)) return false;
        }
        return true;
    }

    private async ensureCompiledPlans(tick: number, kernels: Record<string, string>, overrides?: HypercubeParams): Promise<CompiledPass[][]> {
        const activeRules = await this.dispatcher.prepareBatchEnvironment(tick, kernels, overrides);
        const period = this.dispatcher.getParityPeriod();
        const sig = `${this.dispatcher.generation}_${period}_${this.vGrid.chunks.length}_${activeRules.length}_${Object.keys(kernels).join(',')}_${this.dispatcher.uniforms.getUniformBuffer() ? 'u' : 'n'}`;
        if (this.compiledParityPlans.length === period && this.compiledSignature === sig) return this.compiledParityPlans;

        this.nodes = this.buildNodes();
        const wg = this.dispatcher.workgroupSize || { x: 8, y: 8, z: 1 };
        const plans: CompiledPass[][] = [];

        for (let p = 0; p < period; p++) {
            const passes: CompiledPass[] = [];
            for (const node of this.nodes) {
                if (node.type === 'clear_global') passes.push({ kind: 'clear_global' });
                else if (node.type === 'sync') passes.push({ kind: 'sync', target: node.target, frequency: node.frequency });
                else if (node.type === 'compute') {
                    const meta: PipelineMetadata | null = activeRules[node.ruleIndex] || null;
                    if (!meta) continue;
                    const dispatches = this.vGrid.chunks.map(vChunk => ({
                        bindGroup: this.dispatcher.uniforms.resolve(vChunk, node.ruleIndex, p),
                        wgX: Math.ceil(vChunk.localDimensions.nx / wg.x),
                        wgY: Math.ceil(vChunk.localDimensions.ny / wg.y),
                        wgZ: Math.ceil((vChunk.localDimensions.nz || 1) / wg.z)
                    }));
                    passes.push({ kind: 'compute', pipeline: meta.pipeline, label: `pass_${meta.pipeline.label || node.kernelName}`, dispatches, frequency: node.frequency });
                }
            }
            plans.push(passes);
        }
        this.compiledParityPlans = plans;
        this.compiledSignature = sig;
        return plans;
    }

    public async executeBatch(count: number, kernels: Record<string, string>, overrides?: HypercubeParams): Promise<void> {
        if (count <= 0) return;
        if (!this.canBatch(kernels)) {
            for (let i = 0; i < count; i++) {
                await this.executeTick(this.parityManager.currentTick, kernels, overrides);
                this.parityManager.increment();
            }
            return;
        }

        const plans = await this.ensureCompiledPlans(this.parityManager.currentTick, kernels, overrides);
        const enc = this.context.device.createCommandEncoder({ label: `compute_graph_batch_${count}` });
        const hasGhosts = (this.vGrid.dataContract.requirements.ghosts || 0) > 0;
        if (hasGhosts && this.dispatcher.ghostsDirty) {
            this.dispatcher.boundarySync.syncAll(this.vGrid, this.buffer, this.parityManager, 'read', enc);
            this.dispatcher.ghostsDirty = false;
        }

        for (let i = 0; i < count; i++) {
            const tick = this.parityManager.currentTick;
            for (const passSpec of plans[tick % plans.length]) {
                if (passSpec.kind === 'clear_global') {
                    if (this.buffer.gpuGlobalBuffer) enc.clearBuffer(this.buffer.gpuGlobalBuffer);
                } else if (passSpec.kind === 'compute') {
                    if (passSpec.frequency && tick % passSpec.frequency !== 0) continue;
                    const pass = enc.beginComputePass({ label: passSpec.label });
                    pass.setPipeline(passSpec.pipeline);
                    for (const d of passSpec.dispatches) { pass.setBindGroup(0, d.bindGroup); pass.dispatchWorkgroups(d.wgX, d.wgY, d.wgZ); }
                    pass.end();
                } else if (passSpec.kind === 'sync') {
                    if (passSpec.frequency && tick % passSpec.frequency !== 0) continue;
                    this.dispatcher.boundarySync.syncAll(this.vGrid, this.buffer, this.parityManager, passSpec.target, enc);
                }
            }
            this.parityManager.increment();
        }
        this.context.device.queue.submit([enc.finish()]);
    }

    public async executeTick(t: number, kernels: Record<string, string>, overrides?: HypercubeParams): Promise<void> {
        const workflow = this.vGrid.dataContract.workflow;
        await this.dispatcher.prepareEnvironment(t, kernels, overrides, false);
        if (!workflow || workflow.length === 0) {
            await this.dispatcher.dispatch(t, kernels, overrides, undefined);
            return;
        }

        let enc = this.context.device.createCommandEncoder({ label: `compute_graph_tick_${t}` });
        let recorded = false;
        const hasGhosts = (this.vGrid.dataContract.requirements.ghosts || 0) > 0;
        if (hasGhosts && this.dispatcher.ghostsDirty) {
            this.dispatcher.boundarySync.syncAll(this.vGrid, this.buffer, this.parityManager, 'read', enc);
            this.dispatcher.ghostsDirty = false;
            recorded = true;
        }

        for (const step of workflow) {
            if (step.active === false || (step.frequency && t % step.frequency !== 0)) continue;
            if (step.type === 'compute') {
                const cs = step as ComputeStep;
                const src = kernels[cs.kernel];
                if (!src) throw new Error(`[ComputeGraph] Missing kernel source for stage '${cs.kernel}'.`);
                const ruleIdx = this.vGrid.dataContract.rules.findIndex(r => r.type === cs.kernel);
                if (ruleIdx === -1) throw new Error(`[ComputeGraph] Rule '${cs.kernel}' not found in engine contract.`);
                await this.dispatcher.dispatch(t, { [cs.kernel]: src }, overrides, enc, ruleIdx, 0);
                recorded = true;
            } else if (step.type === 'sync') {
                this.dispatcher.boundarySync.syncAll(this.vGrid, this.buffer, this.parityManager, 'write', enc);
                recorded = true;
            } else if (step.type === 'reduce') {
                if (recorded) {
                    this.context.device.queue.submit([enc.finish()]);
                    enc = this.context.device.createCommandEncoder({ label: `compute_graph_tick_${t}_post_reduce` });
                    recorded = false;
                }
                const rs = step as ReduceStep;
                const is3D = !!this.vGrid.dataContract.requirements.is3D;
                const wg = is3D ? 'HYPERCUBE_WG_X, HYPERCUBE_WG_Y, HYPERCUBE_WG_Z' : 'HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1';
                const cond = is3D ? 'id.x < uniforms.nx && id.y < uniforms.ny && id.z < uniforms.nz' : 'id.x < uniforms.nx && id.y < uniforms.ny';
                const args = is3D ? 'id.x, id.y, id.z' : 'id.x, id.y';
                const defSrc = `@compute @workgroup_size(${wg})\nfn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) { var val = 0.0; if (${cond}) { val = read_${rs.face}(${args}); } workgroupReduceSlot(0u, (wg.z * nwg.y + wg.y) * nwg.x + wg.x, lid, val); }`;
                const gm = rs.targetGlobal ? this.vGrid.dataContract.getGlobal(rs.targetGlobal) : undefined;
                const count = gm ? Math.min(gm.count, 4) : 1;
                const values = await this.dispatcher.reduce(rs.name, (rs.kernel && kernels[rs.kernel]) || kernels[rs.name] || defSrc, count);
                this.lastReductionResults.set(rs.targetGlobal || rs.name, values);
                if (gm) {
                    const f32 = new Float32Array(values);
                    new Float32Array(this.buffer.rawGlobalBuffer, gm.byteOffset, count).set(f32);
                    if (this.buffer.gpuGlobalBuffer) {
                        this.context.device.queue.writeBuffer(this.buffer.gpuGlobalBuffer, gm.byteOffset, f32);
                    }
                }
            }
        }
        this.context.device.queue.submit([enc.finish()]);
    }
}
