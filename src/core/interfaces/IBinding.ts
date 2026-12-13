import { IVirtualGrid, VirtualChunk } from '../../topology/GridAbstractions';
import { MasterBuffer } from '../../memory/MasterBuffer';
import { ResolvedTopology } from '../../topology/TopologyResolver';
import { HypercubeParams } from '../../infrastructure/types';

/**
 * CORE: IBinding
 * Contract for uniform memory mapping and Host-to-Device staging.
 */

export interface ChunkDispatchMetadata {
    vChunk: VirtualChunk;
    uniformOffset: number;
    dataOffset: number;
    dataSize: number;
    atomicDataOffset: number;
    atomicDataSize: number;
    globalIdx: number;
    offsetX: number;
    offsetY: number;
    offsetZ: number;
    topology: ResolvedTopology;
}

export interface IUniformLayout {
    NX: number;
    NY: number;
    STRIDE_ROW: number;
    PHYSICAL_NY: number;
    T: number;
    TICK: number;
    STRIDE_FACE: number;
    NUM_FACES: number;
    PARAMS_START: number;
    PARAMS_COUNT: number;
    FACES_START: number;
    FACES_COUNT: number;
    LEFT_ROLE: number;
    RIGHT_ROLE: number;
    TOP_ROLE: number;
    BOTTOM_ROLE: number;
    FRONT_ROLE: number;
    BACK_ROLE: number;
    GHOSTS: number;
    RESERVED: number;
    OBJECTS_START: number;
    OBJECTS_COUNT: number;
    OBJECT_SIZE: number;
    structWGSL: string;
}

export interface IUniformStaging {
    uniformBuffer?: GPUBuffer;
    stagingBuffer?: Uint32Array;
    paramNames: string[];
    
    refreshMetadata(): void;
    getMetadata(): any[];
    ensureBuffers(device: GPUDevice): void;
    updateStaging(t: number, rules: any[], faceMappings: any[], overrides?: HypercubeParams): void;
    getBytesPerChunkAligned(): number;
    getLayout(): IUniformLayout;
    destroy(): void;
}
