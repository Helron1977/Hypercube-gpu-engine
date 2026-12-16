/**
 * Core type definitions for Hypercube GPU Core.
 */

export type HypercubeParameter = number | { value: number; min?: number; max?: number; step?: number };
export type HypercubeParams = Record<string, HypercubeParameter>;

export interface Dimension3D {
    nx: number;
    ny: number;
    nz: number; // 1 for 2D
}

/**
 * Boundary condition roles for grid borders and per-face overrides (`@boundary`).
 * - `wall`: antisymmetric mirror reflection (`ghost = -inner + 2*value`, default `factor = -1`, e.g. no-slip velocity).
 *   For scalar fields requiring zero normal gradient (e.g. density, pressure), use `neumann` (value `0`) or `symmetry` (`factor = +1`).
 * - `neumann`: constant normal gradient (`ghost = edge + dist * value`, zero-flux when `value = 0`).
 * - `symmetry`: symmetric mirror reflection (`ghost = +inner`, default `factor = +1`).
 * - `dirichlet` / `inflow` / `moving_wall`: fixed value (`ghost = value`).
 * - `periodic`: toroidal wrap-around across opposite domain faces.
 * - `outflow` / `clamped`: zero-order edge extrapolation (`ghost = edge`).
 * - `absorbing`: damped edge extrapolation (`ghost = factor * edge + value`, default `factor = 0`).
 */
export type BoundaryRole = 'joint' | 'wall' | 'periodic' | 'absorbing' | 'clamped' | 'dirichlet' | 'neumann' | 'symmetry' | 'inflow' | 'outflow' | 'moving_wall';

export const BoundaryCode: Record<BoundaryRole, number> = {
    'joint': 0,
    'periodic': 1,
    'wall': 2,
    'inflow': 3,
    'outflow': 4,
    'symmetry': 5,
    'absorbing': 6,
    'clamped': 7,
    'dirichlet': 8,
    'neumann': 9,
    'moving_wall': 10
};

export interface BoundarySide {
    role: BoundaryRole;
    factor?: number;
    value?: number | number[];
}

export interface GridBoundaries {
    left?: BoundarySide;
    right?: BoundarySide;
    top?: BoundarySide;
    bottom?: BoundarySide;
    front?: BoundarySide;
    back?: BoundarySide;
    all?: BoundarySide;
    faces?: Record<string, {
        left?: BoundarySide;
        right?: BoundarySide;
        top?: BoundarySide;
        bottom?: BoundarySide;
        front?: BoundarySide;
        back?: BoundarySide;
        all?: BoundarySide;
    }>;
}

export type FaceType = 'scalar' | 'f32' | 'f16' | 'f16x2' | 'f16x4' | 'u32' | 'i32' | 'vec2' | 'vec3' | 'vec4' | 'vector' | 'tensor' | 'macro' | 'field' | 'mask' | 'tensor3D' | 'atomic_i32' | 'atomic_u32' | 'atomic_f32';

export interface EngineFace {
    name: string;
    type: FaceType;
    isSynchronized: boolean; // Sync ghost cells
    isReadOnly?: boolean;
    isPersistent?: boolean;
    isPingPong?: boolean;
    numSlots?: number; // Optional: specify number of buffers (e.g. 3 for triple-buffered waves)
    numComponents?: number; // Optional: specify number of components (e.g. 27 for LBM D3Q27)
    defaultValue?: number;
}

export interface EngineGlobal {
    name: string;
    type: 'f32' | 'i32' | 'atomic_i32' | 'atomic_f32';
    count: number; // Number of components (e.g. 2 for Fx, Fy)
}

export interface NumericalScheme {
    type: string;
    source: string;
    destination?: string;
    field?: string;
    params?: Record<string, number | string>;
    faces?: string[];
    entryPoint?: string;
    usesAtomics?: boolean;
    usesGlobals?: boolean;
}

/**
 * WORKFLOW: Step Definitions (V8.5+)
 */
export type WorkflowStepType = 'compute' | 'sync' | 'reduce' | 'boundary' | 'custom';

export interface BaseStep {
    type: WorkflowStepType;
    name: string;
    frequency?: number; // Execute every N ticks
    active?: boolean;
}

export interface ComputeStep extends BaseStep {
    type: 'compute';
    kernel: string;
}

export interface SyncStep extends BaseStep {
    type: 'sync';
    faces?: string[]; // If empty, sync all synchronized faces
}

export type ReductionDispatchMode = 'grid' | 'flat1d';

export interface ReductionDispatchOptions {
    mode: ReductionDispatchMode;
    elementsPerThread?: number;
}

export interface ReduceStep extends BaseStep {
    type: 'reduce';
    face: string;
    targetGlobal: string;
    kernel?: string;
    dispatchMode?: ReductionDispatchMode;
    elementsPerThread?: number;
}

export type WorkflowStep = ComputeStep | SyncStep | ReduceStep | BaseStep;

export interface EngineDescriptor<TFaces = any> {
    name: string;
    version: string;
    faces: EngineFace[];
    globals?: EngineGlobal[];
    colormap?: string;
    rules: NumericalScheme[];
    workflow?: WorkflowStep[];
    requirements: {
        ghostCells: number;
        pingPong: boolean;
        is3D?: boolean;
    };
}

export type StorageMode = 'auto' | 'packed' | 'sharded';

export interface HypercubeConfig<TParams = any> {
    dimensions: Dimension3D;
    chunks: {
        x: number;
        y: number;
        z?: number;
    };
    boundaries: GridBoundaries;
    engine: string;
    params: TParams;
    storageMode?: StorageMode;
    maxRules?: number;
    workgroupSize?: Partial<WorkgroupSize>;
}

export interface IGpuContext {
    readonly device: GPUDevice;
    readonly adapter: GPUAdapter;
    readonly limits: GPUSupportedLimits;
    readonly isInitialized: boolean;
    readonly isNative: boolean;
    readonly isMock: boolean;
    readonly isLost?: boolean;
    readonly lostMessage?: string | null;
    readonly lastError?: string | null;
    readonly lostPromise?: Promise<{ reason: string; message: string }> | null;
    readonly debug?: boolean;
    initialize(mockDevice?: any, debug?: boolean): Promise<void>;
    createComputePipelineAsync(source: string, label: string, entryPoint: string): Promise<GPUComputePipeline>;
    alignToUniform(size: number): number;
    destroy?(): void;
}

export interface WorkgroupSize {
    x: number;
    y: number;
    z: number;
}

export interface PipelineMetadata {
    pipeline: GPUComputePipeline;
    type: string;
    usesAtomics: boolean;
    usesGlobals: boolean;
    entryPoint: string;
    workgroupSize?: WorkgroupSize;
}

export interface WgslHeaderResult {
    code: string;
    usesAtomics: boolean;
    usesGlobals: boolean;
    toString(): string;
}

export interface ChunkDispatchMetadata {
    vChunk: any;
    uniformOffset: number;
    dataOffset: number;
    dataSize: number;
    atomicDataOffset: number;
    atomicDataSize: number;
    globalIdx: number;
    offsetX: number;
    offsetY: number;
    offsetZ: number;
    topology: { leftRole: number; rightRole: number; topRole: number; bottomRole: number; frontRole: number; backRole: number };
}
