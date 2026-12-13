import { BoundaryRole, GridBoundaries, Dimension3D, VirtualObject, HypercubeConfig } from '../infrastructure/types';
import { DataContract } from '../infrastructure/DataContract';

/**
 * Descriptor for a joint between two chunks or a world boundary.
 */
export interface JointDescriptor {
    role: BoundaryRole;
    neighborId?: string;
    face: 'left' | 'right' | 'top' | 'bottom' | 'front' | 'back' | 
          'top-left' | 'top-right' | 'bottom-left' | 'bottom-right' |
          'front-left' | 'front-right' | 'front-top' | 'front-bottom' |
          'back-left' | 'back-right' | 'back-top' | 'back-bottom' |
          'front-top-left' | 'front-top-right' | 'front-bottom-left' | 'front-bottom-right' |
          'back-top-left' | 'back-top-right' | 'back-bottom-left' | 'back-bottom-right';
}

export interface IMapConstructor {
    buildMap(dims: Dimension3D, chunks: { x: number; y: number; z?: number }, bounds: GridBoundaries): VirtualChunk[];
}

/**
 * A Virtual Chunk is a declarative slice of the global grid.
 */
export interface VirtualChunk {
    uid: number;
    x: number;
    y: number;
    z: number;
    id: string;
    joints: JointDescriptor[];
    localDimensions: Dimension3D;
    origin?: { x: number; y: number; z: number };
}

/**
 * Holds the virtual representation of the entire grid.
 */
export interface IVirtualGrid<TParams = any> {
    readonly config: HypercubeConfig<TParams>;
    readonly params: TParams;
    readonly dataContract: DataContract;
    readonly dimensions: Dimension3D;
    readonly chunkLayout: { x: number; y: number; z: number };
    readonly chunks: VirtualChunk[];
    findChunkAt(x: number, y: number, z?: number): VirtualChunk | undefined;
    getChunkOrigin(chunk: VirtualChunk): { x: number; y: number; z: number };
    getObjectsInChunk(chunk: VirtualChunk, t?: number): VirtualObject[];
}

/**
 * A Physical Chunk is a set of memory views (Float32Array) for a chunk.
 */
export interface IPhysicalChunk {
    readonly id: string;
    readonly faces: Float32Array[];
}

/**
 * A GpuChunk unifies the Virtual (topology) and Physical (memory) metadata.
 * It is the primarily "semantic" object for chunk-specific operations.
 */
export class GpuChunk {
    constructor(
        public readonly virtual: VirtualChunk,
        public readonly physical: IPhysicalChunk
    ) {}

    public get id(): string {
        return this.virtual.id;
    }

    public get x(): number { return this.virtual.x; }
    public get y(): number { return this.virtual.y; }
    public get z(): number { return this.virtual.z; }

    /**
     * Shortcut to access face data for this chunk.
     */
    public getFace(faceIndex: number): Float32Array {
        return this.physical.faces[faceIndex];
    }
}

/**
 * The MasterBuffer manages the physical allocation and segmenting of memory on the GPU.
 */
export interface IMasterBuffer {
    readonly byteLength: number;
    readonly totalSlotsPerChunk: number;
    readonly strideFace: number;
    readonly rawBuffer: ArrayBuffer;
    readonly rawAtomicBuffer: ArrayBuffer;
    readonly rawGlobalBuffer: ArrayBuffer;
    readonly gpuBuffer: GPUBuffer;
    readonly gpuAtomicBuffer?: GPUBuffer;
    readonly gpuGlobalBuffer?: GPUBuffer;
    readonly byteOffset: number;
    readonly atomicOffset: number;
    readonly globalOffset: number;
    readonly globalBufferSize: number;

    getFaceOffset(chunkIdx: number, faceIdx: number, slotIdx?: number): number;
    getChunkViews(chunkId: string): IPhysicalChunk;
    syncToDevice(): void;
    setFaceData(chunkId: string, faceName: string, data: Float32Array | number[], fillAllPingPong?: boolean): void;
    getFaceData(chunkId: string, faceName: string): Float32Array;
    syncToHost(): Promise<void>;
    syncFacesToHost(faces: (string | number)[]): Promise<void>;
}

export interface IBoundarySynchronizer {
    syncAll(vGrid: IVirtualGrid, bridge: any, parityManager?: any, mode?: 'read' | 'write'): void;
}

export interface IRasterizer {
    rasterizeChunk(
        vChunk: VirtualChunk,
        vGrid: IVirtualGrid,
        bridge: any,
        t: number,
        parityTarget?: 'read' | 'write'
    ): void;
}
