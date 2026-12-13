import { IVirtualGrid, VirtualChunk } from '../topology/GridAbstractions';
import { HypercubeParams, HypercubeParameter } from '../infrastructure/types';
import { MasterBuffer } from '../memory/MasterBuffer';
import { ParityManager } from '../infrastructure/ParityManager';
import { TopologyResolver } from '../topology/TopologyResolver';
import { createUniformLayout, UniformLayout } from './UniformLayout';
import { IUniformStaging, ChunkDispatchMetadata } from '../core/interfaces/IBinding';

/**
 * BINDING: UniformStaging
 * Buffering and alignment manager for uniform data.
 * Updated to use Dynamic ABI (Manifest-Driven).
 * Refactored as a standalone tool in the 'Binding' controller.
 */
export class UniformStaging implements IUniformStaging {
    public uniformBuffer?: GPUBuffer;
    public stagingBuffer?: Uint32Array;
    private f32View?: Float32Array;
    private dispatchMetadata: ChunkDispatchMetadata[] = [];
    private bytesPerChunkAligned: number = 0;
    private topologyResolver: TopologyResolver = new TopologyResolver();
    public paramNames: string[] = [];
    private layout: UniformLayout;

    constructor(
        private vGrid: IVirtualGrid,
        private buffer: MasterBuffer,
        private parityManager: ParityManager
    ) {
        const hardwareAlignment = 256;

        if (this.vGrid.config && this.vGrid.config.params) {
            this.paramNames = Object.keys(this.vGrid.config.params);
        }

        const paramsCount = Math.max(this.paramNames.length, 8);
        const faceMappings = this.vGrid.dataContract.getFaceMappings();
        const totalFaceSlots = faceMappings.reduce((acc, f) => acc + (f.numSlots || 1), 0);
        const facesCount = Math.max(totalFaceSlots, 16);
        const objectsCount = Math.max((this.vGrid.config.objects || []).length, 4);

        this.layout = createUniformLayout(paramsCount, facesCount, objectsCount);

        const structIndicesCount = this.layout.OBJECTS_START + (this.layout.OBJECTS_COUNT * this.layout.OBJECT_SIZE);
        const structBytes = structIndicesCount * 4;
        this.bytesPerChunkAligned = Math.max(hardwareAlignment, Math.ceil(structBytes / 256) * 256);

        this.refreshMetadata();
    }

    public refreshMetadata(): void {
        const maxRules = this.vGrid.config?.maxRules || 8;

        this.dispatchMetadata = this.vGrid.chunks.map((vChunk: VirtualChunk, i: number) => {
            const gid = (vChunk.z * this.vGrid.chunkLayout.y + vChunk.y) * this.vGrid.chunkLayout.x + vChunk.x;
            const origin = typeof this.vGrid.getChunkOrigin === 'function'
                ? this.vGrid.getChunkOrigin(vChunk)
                : {
                    x: vChunk.x * vChunk.localDimensions.nx,
                    y: vChunk.y * vChunk.localDimensions.ny,
                    z: vChunk.z * (vChunk.localDimensions.nz || 1)
                };

            return {
                vChunk,
                uniformOffset: i * maxRules * this.bytesPerChunkAligned,
                dataOffset: (gid * this.buffer.layout.strideChunkStandard * 4),
                dataSize: this.buffer.layout.strideChunkStandard * 4,
                atomicDataOffset: (gid * this.buffer.layout.strideChunkAtomic * 4),
                atomicDataSize: this.buffer.layout.strideChunkAtomic * 4,
                globalIdx: gid,
                offsetX: origin.x,
                offsetY: origin.y,
                offsetZ: origin.z,
                topology: this.topologyResolver.resolve(vChunk, this.vGrid.chunkLayout, this.vGrid.config.boundaries)
            };
        });

        const totalUniformSize = this.vGrid.chunks.length * maxRules * this.bytesPerChunkAligned;
        if (!this.stagingBuffer || this.stagingBuffer.byteLength < totalUniformSize) {
            this.stagingBuffer = new Uint32Array(totalUniformSize / 4);
            this.f32View = new Float32Array(this.stagingBuffer.buffer);
        }
    }

    public getMetadata(): any[] {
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
                label: 'binding_uniform_buffer'
            });
        }
    }

    public updateStaging(t: number, rules: any[], faceMappings: any[], overrides?: HypercubeParams): void {
        const u32Data = this.stagingBuffer!;
        const f32Data = this.f32View!;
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

                const rawStride = dim.nx + (ghosts * 2);
                const layoutStrideRow = this.buffer.layout?.strideRow || (Math.ceil(rawStride / 16) * 16);
                const layoutPhysicalNy = dim.ny + (ghosts * 2);

                u32Data[base + layout.NX] = dim.nx;
                u32Data[base + layout.NY] = dim.ny;
                u32Data[base + layout.NZ] = dim.nz;
                u32Data[base + layout.STRIDE_ROW] = layoutStrideRow;
                u32Data[base + layout.PHYSICAL_NY] = Math.floor(layoutPhysicalNy);
                u32Data[base + layout.OFFSET_X] = meta.offsetX || 0;
                u32Data[base + layout.OFFSET_Y] = meta.offsetY || 0;
                u32Data[base + layout.OFFSET_Z] = meta.offsetZ || 0;

                f32Data[base + layout.T] = t;
                u32Data[base + layout.TICK] = this.parityManager.currentTick;
                u32Data[base + layout.STRIDE_FACE] = strideFace;
                u32Data[base + layout.NUM_FACES] = faceMappings.length;

                const configParams = this.vGrid.config.params || {};
                for (let p = 0; p < layout.PARAMS_COUNT; p++) {
                    const genericKey = `p${p}`;
                    const semanticKey = this.paramNames[p];
                    let val: HypercubeParameter = 0;
                    if (overrides && semanticKey && overrides[semanticKey] !== undefined) val = overrides[semanticKey];
                    else if (overrides && overrides[genericKey] !== undefined) val = overrides[genericKey];
                    else if (scheme.params) {
                        if (semanticKey && scheme.params[semanticKey] !== undefined) val = scheme.params[semanticKey] as number;
                        else if (scheme.params[genericKey] !== undefined) val = scheme.params[genericKey] as number;
                        else if (semanticKey) val = configParams[semanticKey];
                    } else if (semanticKey) val = configParams[semanticKey];

                    // Unpack Object { value: number } if present
                    const extractedVal = (typeof val === 'object' && val !== null) ? (val as any).value : val;
                    f32Data[base + layout.PARAMS_START + p] = (typeof extractedVal === 'number') ? extractedVal : 0;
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
                        const props = obj.properties || {};
                        const hasGenericKeys = props.p0 !== undefined || props.p1 !== undefined || props.p2 !== undefined || props.p3 !== undefined;
                        if (hasGenericKeys) {
                            f32Data[oBase + 4] = props.p0 ?? 0;
                            f32Data[oBase + 5] = props.p1 ?? 0;
                            f32Data[oBase + 6] = props.p2 ?? 0;
                            f32Data[oBase + 7] = props.p3 ?? 0;
                        } else {
                            const vals = Object.values(props).filter((v): v is number => typeof v === 'number');
                            f32Data[oBase + 4] = vals[0] ?? 0;
                            f32Data[oBase + 5] = vals[1] ?? 0;
                            f32Data[oBase + 6] = vals[2] ?? 0;
                            f32Data[oBase + 7] = vals[3] ?? 0;
                        }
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
