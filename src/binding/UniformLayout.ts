export interface UniformLayout {
    NX: number; NY: number; NZ: number; STRIDE_ROW: number; PHYSICAL_NY: number;
    T: number; TICK: number; STRIDE_FACE: number; NUM_FACES: number; SLICE_SIZE: number;
    PARAMS_START: number; PARAMS_COUNT: number; FACES_START: number; FACES_COUNT: number;
    LEFT_ROLE: number; RIGHT_ROLE: number; TOP_ROLE: number; BOTTOM_ROLE: number; FRONT_ROLE: number; BACK_ROLE: number;
    GHOSTS: number; OFFSET_X: number; OFFSET_Y: number; OFFSET_Z: number; RESERVED: number;
    OBJECTS_START: number; OBJECTS_COUNT: number; OBJECT_SIZE: number;
    structWGSL: string;
}

export function createUniformLayout(paramsCount: number, facesCount: number, _objectsCount: number = 0): UniformLayout {
    const pVec = Math.max(1, Math.ceil(Math.max(1, paramsCount) / 4));
    const fVec = Math.max(1, Math.ceil(Math.max(1, facesCount) / 4));
    const PARAMS_START = 12;
    const FACES_START = PARAMS_START + pVec * 4;
    const r = FACES_START + fVec * 4;

    return {
        NX: 0, NY: 1, NZ: 2, STRIDE_ROW: 3, PHYSICAL_NY: 4, T: 5, TICK: 6, STRIDE_FACE: 7, NUM_FACES: 8, SLICE_SIZE: 9,
        PARAMS_START, PARAMS_COUNT: paramsCount, FACES_START, FACES_COUNT: facesCount,
        LEFT_ROLE: r, RIGHT_ROLE: r + 1, TOP_ROLE: r + 2, BOTTOM_ROLE: r + 3, FRONT_ROLE: r + 4, BACK_ROLE: r + 5,
        GHOSTS: r + 6, OFFSET_X: r + 7, OFFSET_Y: r + 8, OFFSET_Z: r + 9, RESERVED: r + 10,
        OBJECTS_START: r + 12, OBJECTS_COUNT: 0, OBJECT_SIZE: 0,
        structWGSL: `
struct Uniforms {
    nx: u32, ny: u32, nz: u32, strideRow: u32, physicalNy: u32,
    t: f32, tick: u32, strideFace: u32, numFaces: u32, sliceSize: u32,
    _pad1: u32, _pad2: u32,
    params: array<vec4<f32>, ${pVec}>,
    faces: array<vec4<u32>, ${fVec}>,
    leftRole: u32, rightRole: u32, topRole: u32, bottomRole: u32, frontRole: u32, backRole: u32,
    ghosts: u32, offsetX: u32, offsetY: u32, offsetZ: u32, reserved: u32, _pad3: u32
};
`
    };
}
