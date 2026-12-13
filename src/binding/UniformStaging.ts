import { IVirtualGrid, VirtualChunk } from '../topology/GridAbstractions';
import { HypercubeParams, HypercubeParameter } from '../infrastructure/types';
import { MasterBuffer } from '../memory/MasterBuffer';
import { ParityManager } from '../infrastructure/ParityManager';
import { TopologyResolver } from '../topology/TopologyResolver';
import { createUniformLayout, UniformLayout } from './UniformLayout';
import { IUniformStaging, ChunkDispatchMetadata } from '../core/interfaces/IBinding';

const gcd = (a: number, b: number): number => (b === 0 ? a : gcd(b, a % b));
const lcm = (a: number, b: number): number => (a * b) / gcd(a, b);

/**
 * BINDING: UniformStaging
 * Buffering and alignment manager for uniform data.
 * Supports dynamic maxRules sizing and pre-staged multi-parity rings for single-submit multi-tick batching.
 */
export class UniformStaging implements IUniformStaging {
    public uniformBuffer?: GPUBuffer;
    public stagingBuffer?: Uint32Array;
    private f32View?: Float32Array;
    private dispatchMetadata: ChunkDispatchMetadata[] = [];
    private bytesPerChunkAligned: number = 0;
    private maxRules: number = 8;
    private parityPeriod: number = 1;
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

        this.parityPeriod = faceMappings.reduce((acc, f) => lcm(acc, Math.max(1, f.numSlots || 1)), 1);
        this.maxRules = Math.max(
            this.vGrid.config?.maxRules || 0,
            this.vGrid.dataContract.rules.length,
            8
        );

        this.layout = createUniformLayout(paramsCount, facesCount, objectsCount);

        const structIndicesCount = this.layout.OBJECTS_START + (this.layout.OBJECTS_COUNT * this.layout.OBJECT_SIZE);
        const structBytes = structIndicesCount * 4;
        this.bytesPerChunkAligned = Math.max(hardwareAlignment, Math.ceil(structBytes / 256) * 256);

        this.refreshMetadata();
    }

    public getMaxRules(): number {
        return this.maxRules;
    }

    public getParityPeriod(): number {
        return this.parityPeriod;
    }

    public getBytesPerParityFrame(): number {
        return this.vGrid.chunks.length * this.maxRules * this.bytesPerChunkAligned;
    }

    public refreshMetadata(): void {
        this.maxRules = Math.max(
            this.maxRules,
            this.vGrid.config?.maxRules || 0,
            this.vGrid.dataContract.rules.length,
            8
        );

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
                uniformOffset: i * this.maxRules * this.bytesPerChunkAligned,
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

        const totalUniformSize = this.parityPeriod * this.getBytesPerParityFrame();
        if (!this.stagingBuffer || this.stagingBuffer.byteLength < totalUniformSize) {
            this.stagingBuffer = new Uint32Array(totalUniformSize / 4);
            this.f32View = new Float32Array(this.stagingBuffer.buffer);
        }
    }

    public getMetadata(): any[] {
        return this.dispatchMetadata;
    }

    public ensureBuffers(device: GPUDevice): void {
        const totalUniformSize = this.parityPeriod * this.getBytesPerParityFrame();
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
        if (rules.length > this.maxRules) {
            this.maxRules = rules.length;
            this.refreshMetadata();
        }
        this.writeParityFrame(0, t, this.parityManager.currentTick, rules, faceMappings, overrides, false);
    }

    /**
     * Populates all parity frames (0 .. parityPeriod - 1) in stagingBuffer so a single
     * queue.submit can execute an arbitrary number of ping-pong / triple-buffered steps.
     */
    public updateAllParities(t: number, rules: any[], faceMappings: any[], overrides?: HypercubeParams): void {
        if (rules.length > this.maxRules) {
            this.maxRules = rules.length;
            this.refreshMetadata();
        }
        for (let p = 0; p < this.parityPeriod; p++) {
            this.writeParityFrame(p, t, p, rules, faceMappings, overrides, true);
        }
    }

    /**
     * Computes a deterministic signature of parameters, objects, and rule count for dirty checking.
     */
    public computeStateSignature(rules: any[], overrides?: HypercubeParams): string {
        const configParams = this.vGrid.config.params || {};
        const parts: string[] = [String(rules.length)];

        for (let rIdx = 0; rIdx < rules.length; rIdx++) {
            const scheme = rules[rIdx];
            for (let p = 0; p < this.layout.PARAMS_COUNT; p++) {
                parts.push(String(this.resolveParamValue(p, scheme, configParams, overrides)));
            }
        }

        const objects = this.vGrid.config.objects || [];
        parts.push('|', String(objects.length));
        for (let i = 0; i < Math.min(objects.length, this.layout.OBJECTS_COUNT); i++) {
            const obj = objects[i];
            const props = obj.properties || {};
            parts.push(
                `${obj.position.x},${obj.position.y},${obj.dimensions.w},${obj.dimensions.h},${JSON.stringify(props)}`
            );
        }
        return parts.join(';');
    }

    private resolveParamValue(
        p: number,
        scheme: any,
        configParams: HypercubeParams,
        overrides?: HypercubeParams
    ): number {
        const genericKey = `p${p}`;
        const semanticKey = this.paramNames[p];
        let val: HypercubeParameter = 0;
        if (overrides && semanticKey && overrides[semanticKey] !== undefined) val = overrides[semanticKey];
        else if (overrides && overrides[genericKey] !== undefined) val = overrides[genericKey];
        else if (scheme?.params) {
            if (semanticKey && scheme.params[semanticKey] !== undefined) val = scheme.params[semanticKey] as number;
            else if (scheme.params[genericKey] !== undefined) val = scheme.params[genericKey] as number;
            else if (semanticKey) val = configParams[semanticKey];
        } else if (semanticKey) val = configParams[semanticKey];

        const extractedVal = (typeof val === 'object' && val !== null) ? (val as any).value : val;
        return (typeof extractedVal === 'number') ? extractedVal : 0;
    }

    private writeParityFrame(
        paritySlot: number,
        t: number,
        tickValue: number,
        rules: any[],
        faceMappings: any[],
        overrides: HypercubeParams | undefined,
        useSyntheticParity: boolean
    ): void {
        const u32Data = this.stagingBuffer!;
        const f32Data = this.f32View!;
        const strideFace = this.buffer.strideFace;
        const ghosts = this.vGrid.dataContract?.requirements?.ghosts ?? 0;
        const layout = this.layout;
        const u32PerChunk = this.bytesPerChunkAligned / 4;
        const parityFrameU32Base = paritySlot * (this.getBytesPerParityFrame() / 4);
        const configParams = this.vGrid.config.params || {};

        for (let rIdx = 0; rIdx < rules.length; rIdx++) {
            const scheme = rules[rIdx];
            for (let i = 0; i < this.dispatchMetadata.length; i++) {
                const meta = this.dispatchMetadata[i];
                const base = parityFrameU32Base + (i * this.maxRules + rIdx) * u32PerChunk;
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
                u32Data[base + layout.TICK] = tickValue;
                u32Data[base + layout.STRIDE_FACE] = strideFace;
                u32Data[base + layout.NUM_FACES] = faceMappings.length;
                u32Data[base + layout.SLICE_SIZE] = this.buffer.layout.sliceSize;

                for (let p = 0; p < layout.PARAMS_COUNT; p++) {
                    f32Data[base + layout.PARAMS_START + p] = this.resolveParamValue(p, scheme, configParams, overrides);
                }

                for (let fIdx = 0; fIdx < layout.FACES_COUNT; fIdx++) {
                    u32Data[base + layout.FACES_START + fIdx] = 0;
                }

                for (let fIdx = 0; fIdx < Math.min(faceMappings.length, layout.FACES_COUNT); fIdx++) {
                    const fm = faceMappings[fIdx];
                    const slotBase = layout.FACES_START + fm.pointerOffset;
                    const numSlots = fm.numSlots || 1;
                    const comp = fm.numComponents || 1;
                    let slots: number[];

                    if (useSyntheticParity) {
                        if (numSlots > 1) {
                            const modTick = paritySlot % numSlots;
                            const nowSlot = modTick;
                            const nextSlot = (modTick + 1) % numSlots;
                            const oldSlot = (modTick - 1 + numSlots) % numSlots;
                            slots = [
                                fm.physicalOffset + nowSlot * comp,
                                fm.physicalOffset + nextSlot * comp,
                                fm.physicalOffset + oldSlot * comp,
                                fm.physicalOffset
                            ];
                        } else {
                            slots = [fm.physicalOffset, fm.physicalOffset, fm.physicalOffset, fm.physicalOffset];
                        }
                    } else {
                        const r = this.parityManager.getFaceIndices(fm.name);
                        slots = [r.read, r.write, r.old, r.base];
                    }

                    for (let s = 0; s < Math.min(numSlots, 4); s++) {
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
