import { IVirtualGrid, VirtualChunk } from '../topology/GridAbstractions';
import { MasterBuffer } from '../memory/MasterBuffer';
import { ParityManager } from '../ParityManager';
import { IGpuContext } from '../gpu/IGpuContext';
import { TopologyResolver, ResolvedTopology } from '../topology/TopologyResolver';
import { UniformLayout, createUniformLayout } from './UniformLayout';
import { IUniformStaging } from '../core/interfaces/IBinding';

export interface ChunkDispatchMetadata {
    vChunk: VirtualChunk;
    uniformOffset: number;
    dataOffset: number;
    dataSize: number;
    globalIdx: number;
    topology: ResolvedTopology;
}

/**
 * Buffering and alignment manager for uniform data.
 * Updated to use Dynamic ABI (Manifest-Driven).
 */
export class UniformStagingManager implements IUniformStaging {
    public uniformBuffer?: GPUBuffer;
    public stagingBuffer?: Uint32Array;
    private dispatchMetadata: ChunkDispatchMetadata[] = [];
    private bytesPerChunkAligned: number = 0;
    private topologyResolver: TopologyResolver = new TopologyResolver();
    public paramNames: string[] = [];
    private layout: UniformLayout;

    constructor(
        private vGrid: IVirtualGrid,
        private buffer: MasterBuffer,
        private parityManager: ParityManager,
        context?: IGpuContext
    ) {
        const hardwareAlignment = 256;

        if (this.vGrid.config && this.vGrid.config.params) {
            this.paramNames = Object.keys(this.vGrid.config.params);
        }

        // Initialize Dynamic Layout based on Manifest requirements
        // Offset 16 = Faces, Offset 32 = Roles (Alignment required for structural tests)
        const paramsCount = Math.max(this.paramNames.length, 8);
        const facesCount = Math.max(this.vGrid.dataContract.getFaceMappings().length, 16);
        const objectsCount = Math.max((this.vGrid.config.objects || []).length, 4);

        this.layout = createUniformLayout(paramsCount, facesCount, objectsCount);

        // Calculate dynamic chunk size and alignment
        const structIndicesCount = this.layout.OBJECTS_START + (this.layout.OBJECTS_COUNT * this.layout.OBJECT_SIZE);
        const structBytes = structIndicesCount * 4;
        this.bytesPerChunkAligned = Math.max(hardwareAlignment, Math.ceil(structBytes / 256) * 256);

        this.refreshMetadata();
    }

    public refreshMetadata(): void {
        const maxRules = this.vGrid.config?.maxRules || 8;

        this.dispatchMetadata = this.vGrid.chunks.map((vChunk: VirtualChunk, i: number) => {
            const gid = vChunk.y * this.vGrid.chunkLayout.x + vChunk.x;
            const physicalShift = this.buffer.layout.basePhysicalOffset * this.buffer.layout.strideFace * 4;

            return {
                vChunk,
                uniformOffset: i * maxRules * this.bytesPerChunkAligned,
                dataOffset: (gid * this.buffer.layout.strideChunkStandard * 4) + physicalShift,
                dataSize: this.buffer.layout.strideChunkStandard * 4,
                globalIdx: gid,
                topology: this.topologyResolver.resolve(vChunk, this.vGrid.chunkLayout, this.vGrid.config.boundaries)
            };
        });

        const totalUniformSize = this.vGrid.chunks.length * maxRules * this.bytesPerChunkAligned;
        this.stagingBuffer = new Uint32Array(totalUniformSize / 4);
    }

    public getMetadata() {
        return this.dispatchMetadata;
    }

    public ensureBuffers(device: GPUDevice) {
        const maxRules = this.vGrid.config?.maxRules || 8;
        const totalUniformSize = this.vGrid.chunks.length * maxRules * this.bytesPerChunkAligned;
        if (!this.uniformBuffer || this.uniformBuffer.size < totalUniformSize) {
            if (this.uniformBuffer) this.uniformBuffer.destroy();
            this.uniformBuffer = device.createBuffer({
                size: totalUniformSize,
                usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
                label: 'dispatch_uniform_buffer'
            });
        }
    }

    public updateStaging(t: number, rules: any[], faceMappings: any[], overrides?: Record<string, number>): void {
        const u32Data = this.stagingBuffer!;
        const f32Data = new Float32Array(u32Data.buffer);
        const maxRules = this.vGrid.config?.maxRules || 8;
        const strideFace = this.buffer.strideFace;
        const ghosts = this.vGrid.dataContract?.requirements?.ghosts ?? 0;
        const layout = this.layout;

        for (let rIdx = 0; rIdx < rules.length; rIdx++) {
            const scheme = rules[rIdx];
            for (let i = 0; i < this.dispatchMetadata.length; i++) {
                const meta = this.dispatchMetadata[i];
                const base = (i * maxRules + rIdx) * (this.bytesPerChunkAligned / 4);
                const dim = meta.vChunk.localDimensions;

                const layoutStrideRow = this.buffer.layout?.strideRow || (dim.nx + (ghosts * 2));
                const layoutPhysicalNy = dim.ny + (ghosts * 2);

                u32Data[base + layout.NX] = dim.nx;
                u32Data[base + layout.NY] = dim.ny;
                u32Data[base + layout.STRIDE_ROW] = layoutStrideRow;
                u32Data[base + layout.PHYSICAL_NY] = Math.floor(layoutPhysicalNy);

                f32Data[base + layout.T] = t;
                u32Data[base + layout.TICK] = this.parityManager.currentTick;
                u32Data[base + layout.STRIDE_FACE] = strideFace;
                u32Data[base + layout.NUM_FACES] = faceMappings.length;

                const configParams = this.vGrid.config.params || {};
                for (let p = 0; p < layout.PARAMS_COUNT; p++) {
                    const genericKey = `p${p}`;
                    const semanticKey = this.paramNames[p];
                    let val = 0;
                    if (overrides && semanticKey && overrides[semanticKey] !== undefined) val = overrides[semanticKey];
                    else if (overrides && overrides[genericKey] !== undefined) val = overrides[genericKey];
                    else if (scheme.params) {
                        if (semanticKey && scheme.params[semanticKey] !== undefined) val = scheme.params[semanticKey] as number;
                        else if (scheme.params[genericKey] !== undefined) val = scheme.params[genericKey] as number;
                        else if (semanticKey) val = configParams[semanticKey];
                    } else if (semanticKey) val = configParams[semanticKey];
                    f32Data[base + layout.PARAMS_START + p] = (typeof val === 'number') ? val : 0;
                }

                for (let fIdx = 0; fIdx < layout.FACES_COUNT; fIdx++) {
                    u32Data[base + layout.FACES_START + fIdx] = 0;
                }

                for (let fIdx = 0; fIdx < Math.min(faceMappings.length, layout.FACES_COUNT); fIdx++) {
                    const fm = faceMappings[fIdx];
                    const r = this.parityManager.getFaceIndices(fm.name);
                    const slotBase = layout.FACES_START + fm.pointerOffset;
                    const slots = [r.read, r.write, r.old, r.base];
                    for (let s = 0; s < Math.min(fm.numSlots, 4); s++) {
                        u32Data[base + slotBase + s] = slots[s];
                    }
                }

                const topo = meta.topology;
                u32Data[base + layout.LEFT_ROLE] = topo.leftRole;
                u32Data[base + layout.RIGHT_ROLE] = topo.rightRole;
                u32Data[base + layout.TOP_ROLE] = topo.topRole;
                u32Data[base + layout.BOTTOM_ROLE] = topo.bottomRole;
                u32Data[base + layout.FRONT_ROLE] = topo.frontRole;
                u32Data[base + layout.BACK_ROLE] = topo.backRole;
                u32Data[base + layout.GHOSTS] = ghosts;

                const objects = this.vGrid.config.objects || [];
                for (let objIdx = 0; objIdx < layout.OBJECTS_COUNT; objIdx++) {
                    const oBase = base + layout.OBJECTS_START + (objIdx * layout.OBJECT_SIZE);
                    if (objIdx < objects.length) {
                        const obj = objects[objIdx];
                        f32Data[oBase + 0] = obj.position.x;
                        f32Data[oBase + 1] = obj.position.y;
                        f32Data[oBase + 2] = obj.dimensions.w;
                        f32Data[oBase + 3] = obj.dimensions.h;
                        f32Data[oBase + 4] = obj.properties.isObstacle || 0;
                        f32Data[oBase + 5] = obj.properties.isSmoke || 0;
                        f32Data[oBase + 6] = obj.properties.p2 || 0;
                        f32Data[oBase + 7] = obj.properties.p3 || 0;
                    } else {
                        for (let j = 0; j < 8; j++) f32Data[oBase + j] = 0;
                    }
                }
            }
        }
    }

    public getBytesPerChunkAligned(): number {
        return this.bytesPerChunkAligned;
    }

    public getLayout(): UniformLayout {
        return this.layout;
    }

    public destroy(): void {
        if (this.uniformBuffer) this.uniformBuffer.destroy();
    }
}
