import { IVirtualGrid } from '../topology/VirtualGrid';
import { MasterBuffer } from '../memory/MasterBuffer';
import { ParityManager } from '../infrastructure/ParityManager';
import { GpuDispatcher } from './GpuDispatcher';
import { Reduction, CompiledGpuReducePass } from '../mechanics/Reduction';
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
    | { kind: 'sync'; target: 'read' | 'write'; frequency?: number }
    | { kind: 'reduce_gpu'; compiled: CompiledGpuReducePass; paritySlot: number; frequency?: number }
    | { kind: 'reduce_cpu'; name: string; targetGlobal?: string; source: string; count: number; frequency?: number };

export class ComputeGraph {
    public readonly lastReductionResults: Map<string, number[]> = new Map();
    private nodes: GraphNode[] = [];
    private compiledParityPlans: CompiledPass[][] = [];
    private compiledReducePasses: CompiledGpuReducePass[] = [];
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

        const hasPingPong = this.vGrid.dataContract.getFaceMappings().some(f => (f.numSlots || 1) > 1);
        for (const step of workflow) {
            if (step.active === false) continue;
            if (step.type === 'compute') {
                const cs = step as ComputeStep;
                if (hasPingPong && cs.frequency !== undefined && cs.frequency > 1) {
                    throw new Error(`[ComputeGraph] Step '${cs.name}': frequency=${cs.frequency} is unsupported on compute stages when ping-pong faces are present (would desynchronize slot parity). Use frequency on 'reduce' or 'sync' stages only.`);
                }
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
        for (const r of this.compiledReducePasses) r.dispose();
        this.compiledReducePasses = [];
        this.compiledParityPlans = [];
        this.compiledSignature = '';
    }

    private buildDefaultReduceSource(faceName: string): string {
        const is3D = !!this.vGrid.dataContract.requirements.is3D;
        const wg = is3D ? 'HYPERCUBE_WG_X, HYPERCUBE_WG_Y, HYPERCUBE_WG_Z' : 'HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1';
        const cond = is3D ? 'id.x < uniforms.nx && id.y < uniforms.ny && id.z < uniforms.nz' : 'id.x < uniforms.nx && id.y < uniforms.ny';
        const args = is3D ? 'id.x, id.y, id.z' : 'id.x, id.y';
        return `@compute @workgroup_size(${wg})\nfn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) { var val = 0.0; if (${cond}) { val = read_${faceName}(${args}); } workgroupReduceSlot(0u, (wg.z * nwg.y + wg.y) * nwg.x + wg.x, lid, val); }`;
    }

    private resolveReduceSpec(node: Extract<GraphNode, { type: 'reduce' }>, kernels: Record<string, string>) {
        const source = (node.kernel && kernels[node.kernel]) || kernels[node.name] || this.buildDefaultReduceSource(node.face);
        const gm = node.targetGlobal ? this.vGrid.dataContract.getGlobal(node.targetGlobal) : undefined;
        const stripped = source.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/[^\n]*/g, '');
        const gpuOnly = !!(gm && this.buffer.gpuGlobalBuffer && /\bworkgroupReduceSlot\b/.test(stripped));
        return { source, gm, count: gm ? Math.min(gm.count, 4) : 1, gpuOnly };
    }

    public canBatch(kernels: Record<string, string>): boolean {
        for (const node of this.buildNodes()) {
            if (node.type === 'reduce' && !this.resolveReduceSpec(node, kernels).gpuOnly) return false;
        }
        for (const src of Object.values(kernels)) {
            if (!src) continue;
            const stripped = src.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/[^\n]*/g, '');
            if (/\buniforms\.(?:t|tick)\b/.test(stripped)) return false;
        }
        return true;
    }

    private async ensureCompiledPlans(tick: number, kernels: Record<string, string>, overrides: HypercubeParams | undefined, syncRing: boolean): Promise<CompiledPass[][]> {
        const activeRules = syncRing
            ? await this.dispatcher.prepareBatchEnvironment(tick, kernels, overrides)
            : await this.dispatcher.prepareEnvironment(tick, kernels, overrides, true);
        const period = this.dispatcher.getParityPeriod();
        const sig = `${this.dispatcher.generation}_${period}_${this.vGrid.chunks.length}_${activeRules.length}_${Object.keys(kernels).join(',')}_${this.dispatcher.uniforms.getUniformBuffer() ? 'u' : 'n'}`;
        if (this.compiledParityPlans.length === period && this.compiledSignature === sig) return this.compiledParityPlans;

        for (const r of this.compiledReducePasses) r.dispose();
        this.compiledReducePasses = [];

        this.nodes = this.buildNodes();
        const wg = this.dispatcher.workgroupSize || { x: 8, y: 8, z: 1 };

        // Pre-compile any GPU-only reduce nodes once (they hold all parity slots internally)
        const gpuReduces = new Map<number, { compiled: CompiledGpuReducePass; parityShift: number }>();
        let hadCompute = false;
        for (let idx = 0; idx < this.nodes.length; idx++) {
            const node = this.nodes[idx];
            if (node.type === 'compute') {
                hadCompute = true;
            } else if (node.type === 'reduce') {
                const spec = this.resolveReduceSpec(node, kernels);
                if (spec.gpuOnly && node.targetGlobal) {
                    const compiled = await this.dispatcher.prepareGpuReduce(spec.source, node.targetGlobal);
                    this.compiledReducePasses.push(compiled);
                    gpuReduces.set(idx, { compiled, parityShift: hadCompute ? 1 : 0 });
                }
            }
        }

        const plans: CompiledPass[][] = [];
        for (let p = 0; p < period; p++) {
            const passes: CompiledPass[] = [];
            for (let idx = 0; idx < this.nodes.length; idx++) {
                const node = this.nodes[idx];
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
                } else if (node.type === 'reduce') {
                    const gpuEntry = gpuReduces.get(idx);
                    if (gpuEntry) {
                        passes.push({ kind: 'reduce_gpu', compiled: gpuEntry.compiled, paritySlot: (p + gpuEntry.parityShift) % period, frequency: node.frequency });
                    } else {
                        const spec = this.resolveReduceSpec(node, kernels);
                        passes.push({ kind: 'reduce_cpu', name: node.name, targetGlobal: node.targetGlobal, source: spec.source, count: spec.count, frequency: node.frequency });
                    }
                }
            }
            plans.push(passes);
        }
        this.compiledParityPlans = plans;
        this.compiledSignature = sig;
        return plans;
    }

    private async executePlanPasses(
        passes: CompiledPass[],
        tick: number,
        enc: GPUCommandEncoder,
        state: { recorded: boolean }
    ): Promise<GPUCommandEncoder> {
        let currentEnc = enc;
        for (const passSpec of passes) {
            if (passSpec.kind === 'clear_global') {
                if (this.buffer.gpuGlobalBuffer) { currentEnc.clearBuffer(this.buffer.gpuGlobalBuffer); state.recorded = true; }
            } else if (passSpec.kind === 'compute') {
                if (passSpec.frequency && tick % passSpec.frequency !== 0) continue;
                const pass = currentEnc.beginComputePass({ label: passSpec.label });
                pass.setPipeline(passSpec.pipeline);
                for (const d of passSpec.dispatches) { pass.setBindGroup(0, d.bindGroup); pass.dispatchWorkgroups(d.wgX, d.wgY, d.wgZ); }
                pass.end();
                state.recorded = true;
            } else if (passSpec.kind === 'sync') {
                if (passSpec.frequency && tick % passSpec.frequency !== 0) continue;
                this.dispatcher.boundarySync.syncAll(this.vGrid, this.buffer, this.parityManager, passSpec.target, currentEnc);
                state.recorded = true;
            } else if (passSpec.kind === 'reduce_gpu') {
                if (passSpec.frequency && tick % passSpec.frequency !== 0) continue;
                Reduction.recordGpuReduce(currentEnc, passSpec.compiled, passSpec.paritySlot);
                state.recorded = true;
            } else if (passSpec.kind === 'reduce_cpu') {
                if (passSpec.frequency && tick % passSpec.frequency !== 0) continue;
                if (state.recorded) {
                    this.context.device.queue.submit([currentEnc.finish()]);
                    currentEnc = this.context.device.createCommandEncoder({ label: `compute_graph_tick_${tick}_post_reduce` });
                    state.recorded = false;
                }
                const values = await this.dispatcher.reduce(passSpec.name, passSpec.source, passSpec.count);
                this.lastReductionResults.set(passSpec.targetGlobal || passSpec.name, values);
                const gm = passSpec.targetGlobal ? this.vGrid.dataContract.getGlobal(passSpec.targetGlobal) : undefined;
                if (gm) {
                    const f32 = new Float32Array(values);
                    new Float32Array(this.buffer.rawGlobalBuffer, gm.byteOffset, passSpec.count).set(f32);
                    if (this.buffer.gpuGlobalBuffer) {
                        this.context.device.queue.writeBuffer(this.buffer.gpuGlobalBuffer, gm.byteOffset, f32);
                    }
                }
            }
        }
        return currentEnc;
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

        const plans = await this.ensureCompiledPlans(this.parityManager.currentTick, kernels, overrides, true);
        let enc = this.context.device.createCommandEncoder({ label: `compute_graph_batch_${count}` });
        const state = { recorded: false };
        const hasGhosts = (this.vGrid.dataContract.requirements.ghosts || 0) > 0;
        if (hasGhosts && this.dispatcher.ghostsDirty) {
            this.dispatcher.boundarySync.syncAll(this.vGrid, this.buffer, this.parityManager, 'read', enc);
            this.dispatcher.ghostsDirty = false;
            state.recorded = true;
        }

        for (let i = 0; i < count; i++) {
            const tick = this.parityManager.currentTick;
            enc = await this.executePlanPasses(plans[tick % plans.length], tick, enc, state);
            this.parityManager.increment();
        }
        this.context.device.queue.submit([enc.finish()]);
    }

    public async executeTick(t: number, kernels: Record<string, string>, overrides?: HypercubeParams): Promise<void> {
        const faces = this.vGrid.dataContract.getFaceMappings();
        const rules = this.vGrid.dataContract.rules;
        const p = typeof this.dispatcher.uniforms.syncTickFrame === 'function'
            ? this.dispatcher.uniforms.syncTickFrame(t, rules, faces, overrides)
            : (this.dispatcher.uniforms.sync(t, rules, faces, overrides), 0);

        const plans = await this.ensureCompiledPlans(t, kernels, overrides, false);
        let enc = this.context.device.createCommandEncoder({ label: `compute_graph_tick_${t}` });
        const state = { recorded: false };
        const hasGhosts = (this.vGrid.dataContract.requirements.ghosts || 0) > 0;
        if (hasGhosts && this.dispatcher.ghostsDirty) {
            this.dispatcher.boundarySync.syncAll(this.vGrid, this.buffer, this.parityManager, 'read', enc);
            this.dispatcher.ghostsDirty = false;
            state.recorded = true;
        }

        enc = await this.executePlanPasses(plans[p % plans.length], t, enc, state);
        this.context.device.queue.submit([enc.finish()]);
    }
}
