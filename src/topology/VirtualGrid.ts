import { BoundaryRole, BoundarySide, GridBoundaries, Dimension3D, HypercubeConfig, EngineDescriptor } from '../infrastructure/types';
import { DataContract } from '../infrastructure/DataContract';

export type BoundaryKind = 'periodic' | 'fixed' | 'edge' | 'neumann' | 'mirror';

export interface ResolvedBoundaryRule {
    kind: BoundaryKind;
    factor: number;
    bias: number;
    value: number;
}

/**
 * Single source of truth for resolving a face/side boundary configuration.
 * Shared by both GpuBoundarySynchronizer (ghosts > 0) and WgslInlineBoundaryBlock (ghosts === 0).
 */
export function resolveBoundarySide(bounds: GridBoundaries | Record<string, any> | undefined, faceName: string | undefined, side: string): BoundarySide {
    const b = (bounds || {}) as Record<string, any>;
    const fb = faceName ? b.faces?.[faceName] : undefined;
    return fb?.[side] || fb?.all || b[side] || b.all || { role: 'wall' };
}

/**
 * Pure mapping from declarative BoundarySide to affine mathematical rule (kind, factor, bias, value).
 * Note: `wall` defaults to antisymmetric reflection (`factor = -1`, no-slip velocity); use `neumann` (0) or `symmetry` (`factor = +1`) for zero-flux scalar fields.
 */
export function resolveBoundaryRule(side: BoundarySide, component: number = 0): ResolvedBoundaryRule {
    const role = side.role || 'wall';
    const value = side.value === undefined ? 0 : (Array.isArray(side.value) ? (side.value[component] ?? side.value[0] ?? 0) : side.value);
    if (role === 'periodic' || role === 'joint') return { kind: 'periodic', factor: 1.0, bias: 0.0, value: 0.0 };
    if (role === 'dirichlet' || role === 'inflow' || role === 'moving_wall') return { kind: 'fixed', factor: 0.0, bias: value, value };
    if (role === 'neumann') return { kind: 'neumann', factor: 1.0, bias: value, value };
    if (role === 'outflow' || role === 'clamped') return { kind: 'edge', factor: 1.0, bias: 0.0, value: 0.0 };
    if (role === 'absorbing') return { kind: 'edge', factor: side.factor ?? 0.0, bias: value, value };
    if (role === 'symmetry') return { kind: 'mirror', factor: side.factor ?? 1.0, bias: 0.0, value: 0.0 };
    return { kind: 'mirror', factor: side.factor ?? -1.0, bias: 2.0 * value, value };
}

export class ChunkId {
    public static readonly FIRST = 'chunk_0_0_0';
    public static from(x: number, y: number, z: number = 0): string { return `chunk_${x}_${y}_${z}`; }
    public static isValid(id: string): boolean { return /^chunk_\d+_\d+_\d+$/.test(id); }
    public static parse(id: string): { x: number; y: number; z: number } | null {
        const m = id.match(/^chunk_(\d+)_(\d+)_(\d+)$/);
        return m ? { x: +m[1], y: +m[2], z: +m[3] } : null;
    }
}

export enum BoundaryRoleID {
    JOINT = 0, CONTINUITY = 1, WALL = 2, INFLOW = 3, OUTFLOW = 4,
    SYMMETRY = 5, ABSORBING = 6, CLAMPED = 7, DIRICHLET = 8, NEUMANN = 9, MOVING_WALL = 10
}

export interface ResolvedTopology {
    leftRole: number; rightRole: number; topRole: number;
    bottomRole: number; frontRole: number; backRole: number;
}

export interface JointDescriptor {
    role: BoundaryRole;
    neighborId?: string;
    face: 'left' | 'right' | 'top' | 'bottom' | 'front' | 'back'
        | 'top-left' | 'top-right' | 'bottom-left' | 'bottom-right'
        | 'front-left' | 'front-right' | 'front-top' | 'front-bottom'
        | 'back-left' | 'back-right' | 'back-top' | 'back-bottom'
        | 'front-top-left' | 'front-top-right' | 'front-bottom-left' | 'front-bottom-right'
        | 'back-top-left' | 'back-top-right' | 'back-bottom-left' | 'back-bottom-right';
}

export interface VirtualChunk {
    uid: number;
    x: number; y: number; z: number;
    id: string;
    joints: JointDescriptor[];
    localDimensions: Dimension3D;
    origin?: { x: number; y: number; z: number };
}

export interface IPhysicalChunk {
    readonly id: string;
    readonly faces: Float32Array[];
}

export class GpuChunk {
    constructor(public readonly virtual: VirtualChunk, public readonly physical: IPhysicalChunk) {}
    public get id(): string { return this.virtual.id; }
    public get x(): number { return this.virtual.x; }
    public get y(): number { return this.virtual.y; }
    public get z(): number { return this.virtual.z; }
    public getFace(faceIndex: number): Float32Array { return this.physical.faces[faceIndex]; }
}

export interface IMapConstructor {
    buildMap(dims: Dimension3D, chunks: { x: number; y: number; z?: number }, bounds: GridBoundaries): VirtualChunk[];
}

export interface IVirtualGrid<TParams = any> {
    readonly config: HypercubeConfig<TParams>;
    readonly params: TParams;
    readonly dataContract: DataContract;
    readonly dimensions: Dimension3D;
    readonly chunkLayout: { x: number; y: number; z: number };
    readonly chunks: VirtualChunk[];
    findChunkAt(x: number, y: number, z?: number): VirtualChunk | undefined;
    getChunkOrigin(chunk: VirtualChunk): { x: number; y: number; z: number };
}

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
    syncToDevice(): void;
    setFaceData(chunkId: string, faceName: string, data: Float32Array | number[], fillAllPingPong?: boolean): void;
    getFaceData(chunkId: string, faceName: string): Float32Array;
    syncToHost(): Promise<void>;
    syncFacesToHost(faces: (string | number)[]): Promise<void>;
}

export interface IBoundarySynchronizer {
    syncAll(vGrid: IVirtualGrid, bridge: any, parityManager?: any, mode?: 'read' | 'write', encoder?: GPUCommandEncoder): void;
}

const ALL_26_FACES: JointDescriptor['face'][] = [
    'left', 'right', 'top', 'bottom', 'front', 'back',
    'top-left', 'top-right', 'bottom-left', 'bottom-right',
    'front-left', 'front-right', 'front-top', 'front-bottom',
    'back-left', 'back-right', 'back-top', 'back-bottom',
    'front-top-left', 'front-top-right', 'front-bottom-left', 'front-bottom-right',
    'back-top-left', 'back-top-right', 'back-bottom-left', 'back-bottom-right'
];

const ROLE_TO_ID: Record<string, BoundaryRoleID> = {
    wall: BoundaryRoleID.WALL, inflow: BoundaryRoleID.INFLOW, outflow: BoundaryRoleID.OUTFLOW,
    periodic: BoundaryRoleID.CONTINUITY, joint: BoundaryRoleID.CONTINUITY,
    symmetry: BoundaryRoleID.SYMMETRY, absorbing: BoundaryRoleID.ABSORBING,
    dirichlet: BoundaryRoleID.DIRICHLET, neumann: BoundaryRoleID.NEUMANN,
    clamped: BoundaryRoleID.CLAMPED, moving_wall: BoundaryRoleID.MOVING_WALL
};

export function faceToDelta(face: string): [number, number, number] {
    const t = face.split('-');
    return [
        t.includes('left') ? -1 : t.includes('right') ? 1 : 0,
        t.includes('top') ? -1 : t.includes('bottom') ? 1 : 0,
        t.includes('front') ? -1 : t.includes('back') ? 1 : 0
    ];
}

export class MapConstructor implements IMapConstructor {
    buildMap(dims: Dimension3D, chunks: { x: number; y: number; z?: number }, globalBoundaries: GridBoundaries): VirtualChunk[] {
        const out: VirtualChunk[] = [];
        const numZ = chunks.z || 1;
        const sizeOf = (total: number, count: number, idx: number) => Math.floor(total / count) + (idx < total % count ? 1 : 0);

        let oz = 0;
        for (let cz = 0; cz < numZ; cz++) {
            const lnz = sizeOf(dims.nz || 1, numZ, cz);
            let oy = 0;
            for (let cy = 0; cy < chunks.y; cy++) {
                const lny = sizeOf(dims.ny, chunks.y, cy);
                let ox = 0;
                for (let cx = 0; cx < chunks.x; cx++) {
                    const lnx = sizeOf(dims.nx, chunks.x, cx);
                    const joints: JointDescriptor[] = [];
                    for (const face of ALL_26_FACES) {
                        const j = this.deduceJoint(cx, cy, cz, face, chunks, globalBoundaries);
                        if (j) joints.push(j);
                    }
                    out.push({
                        uid: out.length, x: cx, y: cy, z: cz, id: ChunkId.from(cx, cy, cz), joints,
                        localDimensions: { nx: lnx, ny: lny, nz: lnz }, origin: { x: ox, y: oy, z: oz }
                    });
                    ox += lnx;
                }
                oy += lny;
            }
            oz += lnz;
        }
        return out;
    }

    private deduceJoint(cx: number, cy: number, cz: number, face: JointDescriptor['face'], chunks: { x: number; y: number; z?: number }, globalBoundaries: GridBoundaries): JointDescriptor | undefined {
        const [dx, dy, dz] = faceToDelta(face);
        const nx = cx + dx, ny = cy + dy, nz = cz + dz, numZ = chunks.z || 1;
        const outX = nx < 0 || nx >= chunks.x, outY = ny < 0 || ny >= chunks.y, outZ = nz < 0 || nz >= numZ;
        if (!outX && !outY && !outZ) return { role: 'joint', face, neighborId: ChunkId.from(nx, ny, nz) };

        const b = globalBoundaries || {};
        const isPer = (r?: BoundaryRole) => r === 'periodic' || b.all?.role === 'periodic';
        const px = (dx === -1 && isPer(b.left?.role)) || (dx === 1 && isPer(b.right?.role));
        const py = (dy === -1 && isPer(b.top?.role)) || (dy === 1 && isPer(b.bottom?.role));
        const pz = (dz === -1 && isPer(b.front?.role)) || (dz === 1 && isPer(b.back?.role));

        if ((outX && !px) || (outY && !py) || (outZ && !pz)) {
            if (dx !== 0 && dy === 0 && dz === 0 && outX) return { role: (dx === -1 ? b.left : b.right)?.role || b.all?.role || 'wall', face };
            if (dy !== 0 && dx === 0 && dz === 0 && outY) return { role: (dy === -1 ? b.top : b.bottom)?.role || b.all?.role || 'wall', face };
            if (dz !== 0 && dx === 0 && dy === 0 && outZ) return { role: (dz === -1 ? b.front : b.back)?.role || b.all?.role || 'wall', face };
            return undefined;
        }
        const wrap = (v: number, m: number) => (v + m) % m;
        return { role: 'joint', face, neighborId: ChunkId.from(outX ? wrap(nx, chunks.x) : nx, outY ? wrap(ny, chunks.y) : ny, outZ ? wrap(nz, numZ) : nz) };
    }
}

export class TopologyResolver {
    resolve(vChunk: VirtualChunk, _chunkLayout: { x: number; y: number; z?: number }, globalBoundaries: GridBoundaries): ResolvedTopology {
        const res: any = { leftRole: 0, rightRole: 0, topRole: 0, bottomRole: 0, frontRole: 0, backRole: 0 };
        const bounds = (globalBoundaries || {}) as Record<string, any>;
        for (const face of ['left', 'right', 'top', 'bottom', 'front', 'back'] as const) {
            const joint = vChunk.joints.find(j => j.face === face);
            const roleStr = joint ? joint.role : (bounds[face] || bounds.all || { role: 'wall' }).role;
            res[`${face}Role`] = ROLE_TO_ID[roleStr] ?? BoundaryRoleID.WALL;
        }
        return res;
    }
}

export class VirtualGrid implements IVirtualGrid {
    public readonly chunks: VirtualChunk[];
    public readonly dataContract: DataContract;

    constructor(
        public readonly config: HypercubeConfig,
        descriptor: EngineDescriptor,
        basePhysicalOffsetOrContract: number | DataContract = 0,
        mapConstructor: IMapConstructor = new MapConstructor()
    ) {
        this.dataContract = basePhysicalOffsetOrContract instanceof DataContract
            ? basePhysicalOffsetOrContract
            : new DataContract(descriptor, basePhysicalOffsetOrContract);
        this.chunks = mapConstructor.buildMap(config.dimensions, config.chunks || { x: 1, y: 1, z: 1 }, config.boundaries);
    }

    get params(): any { return this.config.params; }
    get dimensions(): Dimension3D { return this.config.dimensions; }
    get chunkLayout(): { x: number; y: number; z: number } {
        const c = this.config.chunks || { x: 1, y: 1, z: 1 };
        return { x: c.x, y: c.y, z: c.z || 1 };
    }

    findChunkAt(x: number, y: number, z: number = 0): VirtualChunk | undefined {
        return this.chunks.find(c => c.x === x && c.y === y && c.z === z);
    }

    getChunkOrigin(chunk: VirtualChunk): { x: number; y: number; z: number } {
        if (chunk.origin) return chunk.origin;
        let x = 0, y = 0, z = 0;
        for (const c of this.chunks) {
            if (c.y === chunk.y && c.z === chunk.z && c.x < chunk.x) x += c.localDimensions.nx;
            if (c.x === chunk.x && c.z === chunk.z && c.y < chunk.y) y += c.localDimensions.ny;
            if (c.x === chunk.x && c.y === chunk.y && c.z < chunk.z) z += c.localDimensions.nz || 1;
        }
        return { x, y, z };
    }
}
