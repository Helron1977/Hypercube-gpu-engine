import { IUniformLayout } from '../core/interfaces/IBinding';

/**
 * Memory layout and generator for simulation uniforms.
 * This architecture is Manifest-Driven (Dynamic ABI).
 */

export interface UniformLayout extends IUniformLayout {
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

/**
 * Default hardcoded layout for legacy/fallback support.
 */
export const UniformLayoutValues = createUniformLayout(16, 16, 8);

/**
 * Creates a dynamic uniform layout based on simulation requirements.
 */
export function createUniformLayout(paramsCount: number, facesCount: number, objectsCount: number): UniformLayout {
    const PARAMS_START = 8;
    const FACES_START = PARAMS_START + paramsCount;
    const rolesStart = FACES_START + facesCount;
    const OBJECTS_START = rolesStart + 8; // Roles/Ghosts/Reserved occupy 8 slots

    return {
        NX: 0,
        NY: 1,
        STRIDE_ROW: 2,
        PHYSICAL_NY: 3,
        T: 4,
        TICK: 5,
        STRIDE_FACE: 6,
        NUM_FACES: 7,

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
        RESERVED: rolesStart + 7,

        OBJECTS_START,
        OBJECTS_COUNT: objectsCount,
        OBJECT_SIZE: 8,
        structWGSL: generateUniformsStructWGSL(paramsCount, facesCount, objectsCount)
    };
}

/**
 * Returns the WGSL struct definition matching the requested layout.
 */
function generateUniformsStructWGSL(paramsCount: number, facesCount: number, objectsCount: number): string {
    return `
struct GpuObject {
    pos: vec2<f32>,
    dim: vec2<f32>,
    prop: vec4<f32>
};

struct Uniforms {
    nx: u32,
    ny: u32,
    strideRow: u32,
    physicalNy: u32,
    t: f32,
    tick: u32,
    strideFace: u32,
    numFaces: u32,
    params: array<f32, ${paramsCount}>,
    faces: array<u32, ${facesCount}>,
    leftRole: u32,
    rightRole: u32,
    topRole: u32,
    bottomRole: u32,
    frontRole: u32,
    backRole: u32,
    ghosts: u32,
    reserved: u32,
    objects: array<GpuObject, ${objectsCount}>
};
`;
}

/**
 * Standard accessor for compatibility.
 */
export function getUniformsStructWGSL(): string {
    return UniformLayoutValues.structWGSL;
}
