import { IPhysicalMapper } from '../core/interfaces/IPhysicalMapper';
import { VirtualChunk, IMasterBuffer } from '../topology/GridAbstractions';
import { HypercubeParams } from '../infrastructure/types';
import { UniformStaging } from './UniformStaging';
import { ChunkDispatchMetadata } from '../core/interfaces/IBinding';
import { PipelineMetadata } from '../core/interfaces/ICommon';

/**
 * Implementation of IPhysicalMapper that bridges Conceptual and Physical topologies.
 * Provides O(1) GPUBindGroup resolution per (paritySlot, ruleIndex, chunk.uid)
 * and dirty-checked parity ring synchronization for multi-tick batching.
 */
export class TopologicalMapper implements IPhysicalMapper {
    private bindGroupMatrix: GPUBindGroup[][][] = [];
    private rules: PipelineMetadata[] = [];
    private metadata: ChunkDispatchMetadata[] = [];
    private globalBindGroup: GPUBindGroup | null = null;
    private bytesPerChunkAligned: number = 0;
    private bytesPerParityFrame: number = 0;
    private ringSynced: boolean = false;
    private lastStateSignature: string = '';

    constructor(
        private device: GPUDevice,
        private buffer: IMasterBuffer,
        public readonly staging: UniformStaging
    ) {
        this.refreshMetadata();
    }

    private refreshMetadata(): void {
        this.metadata = this.staging.getMetadata();
        this.bytesPerChunkAligned = this.staging.getBytesPerChunkAligned();
        this.bytesPerParityFrame = this.staging.getBytesPerParityFrame();
    }

    public getParityPeriod(): number {
        return this.staging.getParityPeriod();
    }

    public sync(t: number, rules: any[], faceMappings: any[], overrides?: HypercubeParams): void {
        const prevMaxRules = this.staging.getMaxRules();
        this.staging.updateStaging(t, rules, faceMappings, overrides);
        if (this.staging.getMaxRules() !== prevMaxRules) {
            this.invalidate();
        }
        this.staging.ensureBuffers(this.device);
        const frameBytes = this.staging.getBytesPerParityFrame();
        this.device.queue.writeBuffer(this.staging.uniformBuffer!, 0, this.staging.stagingBuffer!.buffer, 0, frameBytes);
        this.ringSynced = false;
    }

    /**
     * Pre-stages all parity frames once and skips GPU upload when parameters/objects are unchanged.
     */
    public syncParityRing(t: number, rules: any[], faceMappings: any[], overrides?: HypercubeParams): boolean {
        const prevMaxRules = this.staging.getMaxRules();
        const signature = this.staging.computeStateSignature(rules, overrides);

        if (this.ringSynced && signature === this.lastStateSignature && this.staging.uniformBuffer) {
            return false;
        }

        this.staging.updateAllParities(t, rules, faceMappings, overrides);
        if (this.staging.getMaxRules() !== prevMaxRules) {
            this.invalidate();
        }
        this.staging.ensureBuffers(this.device);
        this.device.queue.writeBuffer(this.staging.uniformBuffer!, 0, this.staging.stagingBuffer!.buffer);

        this.lastStateSignature = signature;
        this.ringSynced = true;
        return true;
    }

    public setRules(rules: PipelineMetadata[]): void {
        this.rules = rules;
    }

    public resolve(chunk: VirtualChunk, ruleIndex: number, paritySlot: number = 0): GPUBindGroup {
        if (!this.bindGroupMatrix[paritySlot]) {
            this.bindGroupMatrix[paritySlot] = [];
        }
        if (!this.bindGroupMatrix[paritySlot][ruleIndex]) {
            this.bindGroupMatrix[paritySlot][ruleIndex] = [];
        }

        const bg = this.bindGroupMatrix[paritySlot][ruleIndex][chunk.uid!];
        if (bg) return bg;

        return this.createBindGroup(chunk, ruleIndex, paritySlot);
    }

    public getUniformBuffer(): GPUBuffer | undefined {
        return this.staging.uniformBuffer;
    }

    public getMetadata(): any[] {
        return this.staging.getMetadata();
    }

    public getStagingBuffer(): Uint32Array | undefined {
        return this.staging.stagingBuffer;
    }

    public getRequiredParamNames(): string[] {
        return this.staging.paramNames;
    }

    public getLayout(): any {
        return this.staging.getLayout();
    }

    public resolveGlobal(): GPUBindGroup {
        if (this.globalBindGroup) return this.globalBindGroup;

        if (!this.rules[0]) {
            throw new Error('resolveGlobal requires at least one rule to be set to resolve layout.');
        }

        const entries: GPUBindGroupEntry[] = [];
        if (this.buffer.gpuGlobalBuffer) {
            entries.push({
                binding: 3,
                resource: {
                    buffer: this.buffer.gpuGlobalBuffer,
                    offset: this.buffer.globalOffset,
                    size: this.buffer.globalBufferSize
                }
            });
        }

        this.globalBindGroup = this.device.createBindGroup({
            layout: this.rules[0].pipeline.getBindGroupLayout(0),
            entries
        });

        return this.globalBindGroup;
    }

    public invalidate(): void {
        this.bindGroupMatrix = [];
        this.globalBindGroup = null;
        this.ringSynced = false;
        this.lastStateSignature = '';
        this.refreshMetadata();
    }

    private createBindGroup(vChunk: VirtualChunk, ruleIndex: number, paritySlot: number): GPUBindGroup {
        const pipeline = this.rules[ruleIndex];
        if (!pipeline) {
            throw new Error(`[TopologicalMapper] No pipeline metadata for rule index ${ruleIndex}. Ensure engine.use() has been called for this rule.`);
        }

        const chunk = this.metadata[vChunk.uid];
        if (!chunk) throw new Error(`Physical metadata for chunk uid ${vChunk.uid} not found.`);

        const ruleOffset = ruleIndex * this.bytesPerChunkAligned;
        const parityOffset = paritySlot * this.bytesPerParityFrame;

        const dataOffset = this.buffer.byteOffset + chunk.dataOffset;
        const uniformOffset = parityOffset + chunk.uniformOffset + ruleOffset;

        const entries: GPUBindGroupEntry[] = [
            { binding: 4, resource: { buffer: this.staging.uniformBuffer!, offset: uniformOffset, size: this.bytesPerChunkAligned } }
        ];

        if (chunk.dataSize > 0 && this.buffer.gpuBuffer) {
            const slice = typeof (this.buffer as any).getChunkBuffer === 'function'
                ? (this.buffer as any).getChunkBuffer(vChunk.uid)
                : { buffer: this.buffer.gpuBuffer, offset: dataOffset, size: chunk.dataSize };
            entries.push({ binding: 0, resource: { buffer: slice.buffer, offset: slice.offset, size: slice.size } });
        }

        if (pipeline.usesAtomics && this.buffer.gpuAtomicBuffer && chunk.atomicDataSize > 0) {
            entries.push({
                binding: 1,
                resource: {
                    buffer: this.buffer.gpuAtomicBuffer,
                    offset: this.buffer.atomicOffset + chunk.atomicDataOffset,
                    size: chunk.atomicDataSize
                }
            });
        }

        if (pipeline.usesGlobals && this.buffer.gpuGlobalBuffer && this.buffer.globalBufferSize > 0) {
            entries.push({
                binding: 3,
                resource: {
                    buffer: this.buffer.gpuGlobalBuffer,
                    offset: this.buffer.globalOffset,
                    size: this.buffer.globalBufferSize
                }
            });
        }

        const bg = this.device.createBindGroup({
            layout: pipeline.pipeline.getBindGroupLayout(0),
            entries
        });

        this.bindGroupMatrix[paritySlot][ruleIndex][vChunk.uid] = bg;
        return bg;
    }
}
