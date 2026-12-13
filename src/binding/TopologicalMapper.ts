import { IPhysicalMapper } from '../core/interfaces/IPhysicalMapper';
import { VirtualChunk, IMasterBuffer } from '../topology/GridAbstractions';
import { HypercubeParams } from '../infrastructure/types';
import { UniformStaging } from './UniformStaging';
import { ChunkDispatchMetadata } from '../core/interfaces/IBinding';
import { PipelineMetadata } from '../core/interfaces/ICommon';

/**
 * Implementation of the IPhysicalMapper that bridges Conceptual and Physical topologies.
 * It uses the topological UID of chunks to provide O(1) access to GPU resources.
 */
export class TopologicalMapper implements IPhysicalMapper {
    private bindGroupMatrix: GPUBindGroup[][] = [];
    private rules: PipelineMetadata[] = [];
    private metadata: ChunkDispatchMetadata[] = [];
    private globalBindGroup: GPUBindGroup | null = null;
    private bytesPerChunkAligned: number = 0;

    constructor(
        private device: GPUDevice,
        private buffer: IMasterBuffer,
        public readonly staging: UniformStaging
    ) {
        this.refreshMetadata();
    }

    /**
     * Refreshes the local cache of physical metadata.
     */
    private refreshMetadata(): void {
        this.metadata = this.staging.getMetadata();
        this.bytesPerChunkAligned = this.staging.getBytesPerChunkAligned();
    }

    /**
     * @inheritdoc
     */
    public sync(t: number, rules: any[], faceMappings: any[], overrides?: HypercubeParams): void {
        this.staging.ensureBuffers(this.device);
        this.staging.updateStaging(t, rules, faceMappings, overrides);
        this.device.queue.writeBuffer(this.staging.uniformBuffer!, 0, this.staging.stagingBuffer!.buffer);
    }

    /**
     * @inheritdoc
     */
    public setRules(rules: PipelineMetadata[]): void {
        this.rules = rules;
    }

    /**
     * @inheritdoc
     */
    public resolve(chunk: VirtualChunk, ruleIndex: number): GPUBindGroup {
        if (!this.bindGroupMatrix[ruleIndex]) {
            this.bindGroupMatrix[ruleIndex] = [];
        }

        // Use the topological UID as the direct index for O(1) resolution
        let bg = this.bindGroupMatrix[ruleIndex][chunk.uid!];
        if (bg) return bg;

        return this.createBindGroup(chunk, ruleIndex);
    }

    /**
     * @inheritdoc
     */
    public getUniformBuffer(): GPUBuffer | undefined {
        return this.staging.uniformBuffer;
    }

    /**
     * @inheritdoc
     */
    public getMetadata(): any[] {
        return this.staging.getMetadata();
    }

    /**
     * @inheritdoc
     */
    public getStagingBuffer(): Uint32Array | undefined {
        return this.staging.stagingBuffer;
    }

    /**
     * @inheritdoc
     */
    public getRequiredParamNames(): string[] {
        return this.staging.paramNames;
    }

    /**
     * @inheritdoc
     */
    public getLayout(): any {
        return this.staging.getLayout();
    }

    /**
     * @inheritdoc
     */
    public resolveGlobal(): GPUBindGroup {
        if (this.globalBindGroup) return this.globalBindGroup;

        if (!this.rules[0]) {
            throw new Error('resolveGlobal requires at least one rule to be set to resolve layout.');
        }

        const entries: GPUBindGroupEntry[] = [];
        if (this.buffer.gpuGlobalBuffer) {
            entries.push({
                binding: 3, // Moved to slot 3 for Pipe 3 (Global)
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

    /**
     * @inheritdoc
     */
    public invalidate(): void {
        this.bindGroupMatrix = [];
        this.globalBindGroup = null;
        this.refreshMetadata();
    }

    private createBindGroup(vChunk: VirtualChunk, ruleIndex: number): GPUBindGroup {
        const pipeline = this.rules[ruleIndex];
        if (!pipeline) {
            // Rule exists in contract but no pipeline metadata is available yet.
            // We return a dummy bindgroup or throw a more descriptive error.
            throw new Error(`[TopologicalMapper] No pipeline metadata for rule index ${ruleIndex}. Ensure engine.use() has been called for this rule.`);
        }

        // Get physical metadata for this chunk
        const chunk = this.metadata[vChunk.uid];
        if (!chunk) throw new Error(`Physical metadata for chunk uid ${vChunk.uid} not found.`);

        const ruleOffset = ruleIndex * this.bytesPerChunkAligned;
        
        // PHYSICAL TOPOLOGY LOGIC (The "Rangement")
        const dataOffset = this.buffer.byteOffset + chunk.dataOffset;
        const uniformOffset = chunk.uniformOffset + ruleOffset;

        const entries: GPUBindGroupEntry[] = [
            { binding: 4, resource: { buffer: this.staging.uniformBuffer!, offset: uniformOffset, size: this.bytesPerChunkAligned } }
        ];

        if (chunk.dataSize > 0) {
            entries.push({ binding: 0, resource: { buffer: this.buffer.gpuBuffer!, offset: dataOffset, size: chunk.dataSize } });
        }
        
        // ADD ATOMICS (Physical Bridge 3) -> Move to PIPE 1 (Binding 1)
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

        // ADD GLOBALS (Physical Bridge 4) -> Move to PIPE 3 (Binding 3)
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

        this.bindGroupMatrix[ruleIndex][vChunk.uid] = bg;
        return bg;
    }
}
