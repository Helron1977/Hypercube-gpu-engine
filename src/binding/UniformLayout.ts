import { IUniformLayout } from '../core/interfaces/IBinding';

/**
 * BINDING: UniformLayout
 * 16-byte-aligned var<uniform>-compliant ABI with vec4-packed params/faces
 * and zero-bloat conditional GpuObject array (omitted when objectsCount === 0).
 */
export interface UniformLayout extends IUniformLayout {
    NX: number;
    NY: number;
    NZ: number;
    STRIDE_ROW: number;
    PHYSICAL_NY: number;
    T: number;
    TICK: number;
    STRIDE_FACE: number;
    NUM_FACES: number;
    SLICE_SIZE: number;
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
    OFFSET_X: number;
    OFFSET_Y: number;
    OFFSET_Z: number;
    RESERVED: number;
    OBJECTS_START: number;
    OBJECTS_COUNT: number;
    OBJECT_SIZE: number;
    structWGSL: string;
}

/**
 * Creates a dynamic uniform layout compliant with WGSL var<uniform> 16-byte alignment rules.
 */
export function createUniformLayout(paramsCount: number, facesCount: number, objectsCount: number): UniformLayout {
    const paramsVecCount = Math.max(1, Math.ceil(Math.max(1, paramsCount) / 4));
    const facesVecCount = Math.max(1, Math.ceil(Math.max(1, facesCount) / 4));
    const effectiveParams = paramsVecCount * 4;
    const effectiveFaces = facesVecCount * 4;

    const PARAMS_START = 12; // 48 bytes (16-byte aligned)
    const FACES_START = PARAMS_START + effectiveParams; // 16-byte aligned
    const rolesStart = FACES_START + effectiveFaces;    // 16-byte aligned
    // 11 role/offset u32s + 1 _pad3 u32 = 12 u32s = 48 bytes (16-byte aligned)
    const OBJECTS_START = rolesStart + 12;

    return {
        NX: 0,
        NY: 1,
        NZ: 2,
        STRIDE_ROW: 3,
        PHYSICAL_NY: 4,
        T: 5,
        TICK: 6,
        STRIDE_FACE: 7,
        NUM_FACES: 8,
        SLICE_SIZE: 9,

        PARAMS_START,
        PARAMS_COUNT: paramsCount,

        FACES_START,
        FACES_COUNT: facesCount,

        LEFT_ROLE: rolesStart,
        RIGHT_ROLE: rolesStart + 1,
        TOP_ROLE: rolesStart + 2,
        BOTTOM_ROLE: rolesStart + 3,
        FRONT_ROLE: rolesStart + 4,
        BACK_ROLE: rolesStart + 5,
        GHOSTS: rolesStart + 6,
        OFFSET_X: rolesStart + 7,
        OFFSET_Y: rolesStart + 8,
        OFFSET_Z: rolesStart + 9,
        RESERVED: rolesStart + 10,

        OBJECTS_START,
        OBJECTS_COUNT: objectsCount,
        OBJECT_SIZE: 8,
        structWGSL: generateUniformsStructWGSL(paramsVecCount, facesVecCount, objectsCount)
    };
}

/**
 * Returns a strict 16-byte-aligned WGSL struct valid in var<uniform> constant cache.
 */
function generateUniformsStructWGSL(paramsVecCount: number, facesVecCount: number, objectsCount: number): string {
    const objectStruct = objectsCount > 0 ? `
struct GpuObject {
    pos: vec2<f32>,
    dim: vec2<f32>,
    prop: vec4<f32>
};
` : '';

    const objectField = objectsCount > 0
        ? `    _pad3: u32,\n    objects: array<GpuObject, ${objectsCount}>`
        : `    _pad3: u32`;

    return `${objectStruct}
struct Uniforms {
    nx: u32,
    ny: u32,
    nz: u32,
    strideRow: u32,
    physicalNy: u32,
    t: f32,
    tick: u32,
    strideFace: u32,
    numFaces: u32,
    sliceSize: u32,
    _pad1: u32,
    _pad2: u32,
    params: array<vec4<f32>, ${paramsVecCount}>,
    faces: array<vec4<u32>, ${facesVecCount}>,
    leftRole: u32,
    rightRole: u32,
    topRole: u32,
    bottomRole: u32,
    frontRole: u32,
    backRole: u32,
    ghosts: u32,
    offsetX: u32,
    offsetY: u32,
    offsetZ: u32,
    reserved: u32,
${objectField}
};
`;
}
