import { BoundaryCode, BoundarySide } from '../types';
import { resolveBoundarySide, resolveBoundaryRule } from '../../topology/VirtualGrid';

export interface WgslBlock {
    readonly id: string;
    readonly code: string;
}

export class WgslComposer {
    private blocks: WgslBlock[] = [];
    public add(block: WgslBlock): this {
        const idx = this.blocks.findIndex(b => b.id === block.id);
        if (idx >= 0) this.blocks[idx] = block;
        else this.blocks.push(block);
        return this;
    }
    public render(): string { return this.blocks.map(b => b.code).join('\n\n').trim(); }
}

export interface CompileGeometrySpec {
    strideRow: number;
    sliceSize: number;
    strideFace: number;
    ghosts: number;
    nx?: number;
    ny?: number;
    nz?: number;
    isMonoChunk?: boolean;
    boundaries?: Record<string, any>;
}

export interface ShaderResourceMapping {
    name: string;
    type: string;
    pointerOffset: number;
    numSlots: number;
    numComponents?: number;
    count?: number;
}

const isPow2 = (n: number): boolean => n > 0 && (n & (n - 1)) === 0;
const f32Lit = (n: number): string => (Number.isInteger(n) ? `${n}.0` : String(n));
const faceSlotExpr = (idx: number): string => `uniforms.faces[${idx >> 2}u][${idx & 3}u]`;

const BOUNDARY_CONSTS: [string, number][] = [
    ['CONTINUITY', BoundaryCode.periodic],
    ...(Object.entries(BoundaryCode).map(([k, v]) => [k.toUpperCase(), v] as [string, number]))
];

export class WgslConstantsBlock implements WgslBlock {
    readonly id = 'constants';
    readonly code: string;
    constructor(x: number = 8, y: number = 8, z: number = 1, geometry?: CompileGeometrySpec) {
        const lines = [
            `const HYPERCUBE_WG_X: u32 = ${x}u;`,
            `const HYPERCUBE_WG_Y: u32 = ${y}u;`,
            `const HYPERCUBE_WG_Z: u32 = ${z}u;`,
            ...BOUNDARY_CONSTS.map(([k, v]) => `const BOUNDARY_${k}: u32 = ${v}u;`)
        ];
        if (geometry) {
            lines.push(
                `const HYPERCUBE_GHOSTS: u32 = ${geometry.ghosts}u;`,
                `const HYPERCUBE_STRIDE_ROW: u32 = ${geometry.strideRow}u;`,
                `const HYPERCUBE_SLICE_SIZE: u32 = ${geometry.sliceSize}u;`,
                `const HYPERCUBE_STRIDE_FACE: u32 = ${geometry.strideFace}u;`
            );
            if (geometry.isMonoChunk && geometry.nx && geometry.ny) {
                lines.push(
                    `const HYPERCUBE_NX: u32 = ${geometry.nx}u;`,
                    `const HYPERCUBE_NY: u32 = ${geometry.ny}u;`,
                    `const HYPERCUBE_NZ: u32 = ${geometry.nz || 1}u;`
                );
            }
        }
        this.code = lines.join('\n');
    }
}

export class WgslUniformBlock implements WgslBlock {
    readonly id = 'uniform_struct';
    readonly code: string;
    constructor(layout: any) { this.code = layout.structWGSL; }
}

export class WgslResourceBlock implements WgslBlock {
    readonly id = 'resources';
    readonly code: string;
    constructor(usesAtomics: boolean, usesGlobals: boolean, usesStandard: boolean = true, globalAtomic: boolean = false) {
        const lines: string[] = [];
        if (usesStandard) lines.push(`@group(0) @binding(0) var<storage, read_write> main_pipe: array<f32>;`);
        lines.push(`@group(0) @binding(4) var<uniform> uniforms: Uniforms;`);
        if (usesAtomics) lines.push(`@group(0) @binding(1) var<storage, read_write> sync_pipe: array<atomic<i32>>;`);
        if (usesGlobals) lines.push(`@group(0) @binding(3) var<storage, read_write> control_pipe: ${globalAtomic ? 'array<atomic<i32>>' : 'array<f32>'};`);
        this.code = lines.join('\n');
    }
}

export class WgslAccessorBlock implements WgslBlock {
    readonly id = 'accessors';
    readonly code: string;

    constructor(faces: ShaderResourceMapping[], is3D: boolean, hasGeometry: boolean = false) {
        const sig = is3D ? 'x: u32, y: u32, z: u32' : 'x: u32, y: u32';
        const idxCall = is3D ? 'getIndex3D(x, y, z)' : 'getIndex(x, y)';
        const sf = hasGeometry ? 'HYPERCUBE_STRIDE_FACE' : 'uniforms.strideFace';
        const lines: string[] = [];

        const hasF16 = faces.some(f => f.type === 'f16' || f.type === 'f16x2' || f.type === 'f16x4');
        if (hasF16) {
            lines.push(
`fn _hc_round_f16_rne(x: f32) -> f32 {
    let u = bitcast<u32>(x);
    let abs_u = u & 0x7fffffffu;
    if (abs_u < 0x38800000u || abs_u >= 0x47800000u) { return x; }
    let lsb = (u >> 13u) & 1u;
    return bitcast<f32>((u + 0x0fffu + lsb) & 0xffffe000u);
}
fn _hc_pack_f16x2_rne(v: vec2<f32>) -> u32 {
    return pack2x16float(vec2<f32>(_hc_round_f16_rne(v.x), _hc_round_f16_rne(v.y)));
}`
            );
        }

        for (const f of faces) {
            const isAtomic = !!f.type?.startsWith('atomic');
            const comp = f.numComponents || 1;
            const isF16x2 = f.type === 'f16' || f.type === 'f16x2';
            const isF16x4 = f.type === 'f16x4';
            const isU32 = f.type === 'u32';
            const isI32 = f.type === 'i32';

            const emit = (suf: string, rPtr: string, wPtr: string) => {
                const fullR = `${rPtr} * ${sf} + ${idxCall}`;
                const fullW = `${wPtr} * ${sf} + ${idxCall}`;
                if (isAtomic) {
                    lines.push(`fn read_${f.name}${suf}(${sig}) -> f32 { return bitcast<f32>(atomicLoad(&sync_pipe[${fullR}])); }`);
                    lines.push(f.type === 'atomic_f32'
                        ? `fn atomicAdd_${f.name}${suf}(${sig}, val: f32) { _hypercube_atomicAddF32(${fullR}, val); }`
                        : `fn atomicAdd_${f.name}${suf}(${sig}, val: f32) { atomicAdd(&sync_pipe[${fullR}], i32(val)); }`);
                } else if (isF16x2) {
                    lines.push(`fn read_${f.name}${suf}(${sig}) -> vec2<f32> { return unpack2x16float(bitcast<u32>(main_pipe[${fullR}])); }`);
                    lines.push(`fn write_${f.name}${suf}(${sig}, val: vec2<f32>) { main_pipe[${fullW}] = bitcast<f32>(_hc_pack_f16x2_rne(val)); }`);
                } else if (isF16x4) {
                    lines.push(`fn read_${f.name}${suf}(${sig}) -> vec4<f32> { let lo = unpack2x16float(bitcast<u32>(main_pipe[${fullR}])); let hi = unpack2x16float(bitcast<u32>(main_pipe[(${rPtr} + 1u) * ${sf} + ${idxCall}])); return vec4<f32>(lo.x, lo.y, hi.x, hi.y); }`);
                    lines.push(`fn write_${f.name}${suf}(${sig}, val: vec4<f32>) { main_pipe[${fullW}] = bitcast<f32>(_hc_pack_f16x2_rne(val.xy)); main_pipe[(${wPtr} + 1u) * ${sf} + ${idxCall}] = bitcast<f32>(_hc_pack_f16x2_rne(val.zw)); }`);
                } else if (isU32 || isI32) {
                    const t = isU32 ? 'u32' : 'i32';
                    lines.push(`fn read_${f.name}${suf}(${sig}) -> ${t} { return bitcast<${t}>(main_pipe[${fullR}]); }`);
                    lines.push(`fn write_${f.name}${suf}(${sig}, val: ${t}) { main_pipe[${fullW}] = bitcast<f32>(val); }`);
                } else if (comp > 1) {
                    lines.push(`fn read_${f.name}${suf}(${sig}, d: u32) -> f32 { return main_pipe[(${rPtr} + d) * ${sf} + ${idxCall}]; }`);
                    lines.push(`fn write_${f.name}${suf}(${sig}, d: u32, val: f32) { main_pipe[(${wPtr} + d) * ${sf} + ${idxCall}] = val; }`);
                } else {
                    lines.push(`fn read_${f.name}${suf}(${sig}) -> f32 { return main_pipe[${fullR}]; }`);
                    lines.push(`fn write_${f.name}${suf}(${sig}, val: f32) { main_pipe[${fullW}] = val; }`);
                }
            };

            const aliases = ['Now', 'Next', 'Old'];
            for (let s = 0; s < f.numSlots; s++) {
                const ptr = faceSlotExpr(f.pointerOffset + s);
                emit(`_T${s}`, ptr, ptr);
                if (f.numSlots >= 2 && f.numSlots <= 3 && s < aliases.length) emit(`_${aliases[s]}`, ptr, ptr);
            }

            const ptrR = faceSlotExpr(f.pointerOffset);
            const ptrW = faceSlotExpr(f.pointerOffset + (f.numSlots > 1 ? 1 : 0));
            emit('', ptrR, ptrW);

            if (!isAtomic && !isF16x2 && !isF16x4 && !isU32 && !isI32 && (comp === 2 || comp === 4)) {
                const vt = comp === 2 ? 'vec2<f32>' : 'vec4<f32>';
                const rArgs = Array.from({ length: comp }, (_, c) => `main_pipe[(${ptrR} + ${c}u) * ${sf} + idx]`).join(', ');
                const wStmts = ['x', 'y', 'z', 'w'].slice(0, comp).map((sw, c) => `main_pipe[(${ptrW} + ${c}u) * ${sf} + idx] = val.${sw};`).join(' ');
                lines.push(`fn read_vec_${f.name}(${sig}) -> ${vt} { let idx = ${idxCall}; return ${vt}(${rArgs}); }`);
                lines.push(`fn write_vec_${f.name}(${sig}, val: ${vt}) { let idx = ${idxCall}; ${wStmts} }`);
            }
        }
        this.code = lines.join('\n');
    }
}

export class WgslAtomicBlock implements WgslBlock {
    readonly id = 'atomics';
    readonly code: string;
    constructor(hasField: boolean, hasGlobal: boolean) {
        const cas = (fn: string, pipe: string) =>
`fn ${fn}(idx: u32, val: f32) {
    var old_val = atomicLoad(&${pipe}[idx]);
    loop {
        let res = atomicCompareExchangeWeak(&${pipe}[idx], old_val, bitcast<i32>(bitcast<f32>(old_val) + val));
        if (res.exchanged) { break; }
        old_val = res.old_value;
    }
}`;
        const parts: string[] = [];
        if (hasField) parts.push(cas('_hypercube_atomicAddF32', 'sync_pipe'));
        if (hasGlobal) parts.push(cas('_hypercube_atomicAddF32_global', 'control_pipe'));
        this.code = parts.join('\n\n');
    }
}

export class WgslGlobalBlock implements WgslBlock {
    readonly id = 'globals_macros';
    readonly code: string;
    constructor(globals: ShaderResourceMapping[]) {
        const controlPipeIsAtomic = globals.some(g => g.type.startsWith('atomic'));
        let idx = 0;
        const lines: string[] = [];
        for (const g of globals) {
            const isInt = g.type === 'atomic_i32' || g.type === 'i32';
            if (controlPipeIsAtomic) {
                // Note: read_global_<name> returns f32 (exact for integers only up to 2^24).
                // For exact 32-bit integer reads/writes/adds on i32/atomic_i32 globals, use *_global_i32_<name>.
                lines.push(isInt
                    ? `fn read_global_${g.name}(d: u32) -> f32 { return f32(atomicLoad(&control_pipe[${idx}u + d])); }`
                    : `fn read_global_${g.name}(d: u32) -> f32 { return bitcast<f32>(atomicLoad(&control_pipe[${idx}u + d])); }`);
                lines.push(isInt
                    ? `fn write_global_${g.name}(d: u32, val: f32) { atomicStore(&control_pipe[${idx}u + d], i32(val)); }`
                    : `fn write_global_${g.name}(d: u32, val: f32) { atomicStore(&control_pipe[${idx}u + d], bitcast<i32>(val)); }`);
                if (isInt) {
                    lines.push(`fn read_global_i32_${g.name}(d: u32) -> i32 { return atomicLoad(&control_pipe[${idx}u + d]); }`);
                    lines.push(`fn write_global_i32_${g.name}(d: u32, val: i32) { atomicStore(&control_pipe[${idx}u + d], val); }`);
                }
                if (g.type === 'atomic_f32') {
                    lines.push(`fn atomicAdd_global_${g.name}(d: u32, val: f32) { _hypercube_atomicAddF32_global(${idx}u + d, val); }`);
                } else if (g.type === 'atomic_i32') {
                    lines.push(`fn atomicAdd_global_${g.name}(d: u32, val: f32) { atomicAdd(&control_pipe[${idx}u + d], i32(val)); }`);
                    lines.push(`fn atomicAdd_global_i32_${g.name}(d: u32, val: i32) -> i32 { return atomicAdd(&control_pipe[${idx}u + d], val); }`);
                }
            } else {
                lines.push(isInt
                    ? `fn read_global_${g.name}(d: u32) -> f32 { return f32(bitcast<i32>(control_pipe[${idx}u + d])); }`
                    : `fn read_global_${g.name}(d: u32) -> f32 { return control_pipe[${idx}u + d]; }`);
                lines.push(isInt
                    ? `fn write_global_${g.name}(d: u32, val: f32) { control_pipe[${idx}u + d] = bitcast<f32>(i32(val)); }`
                    : `fn write_global_${g.name}(d: u32, val: f32) { control_pipe[${idx}u + d] = val; }`);
                if (isInt) {
                    lines.push(`fn read_global_i32_${g.name}(d: u32) -> i32 { return bitcast<i32>(control_pipe[${idx}u + d]); }`);
                    lines.push(`fn write_global_i32_${g.name}(d: u32, val: i32) { control_pipe[${idx}u + d] = bitcast<f32>(val); }`);
                }
            }
            idx += g.count || 1;
        }
        this.code = lines.join('\n');
    }
}

export class WgslReductionBlock implements WgslBlock {
    readonly id = 'reduction';
    readonly code: string;
    constructor(wgThreads: number = 64, deterministicPartials: boolean = false) {
        const size = Math.max(1, wgThreads);
        let init = 1;
        while ((init << 1) <= size) init <<= 1;
        const start = init === size ? (size >> 1) : init;
        const treeLoop = `_hc_reduce_sram[lid] = val;
    workgroupBarrier();
    var stride = ${start}u;
    loop {
        if (stride == 0u) { break; }
        if (lid < stride && (lid + stride) < ${size}u) { _hc_reduce_sram[lid] = _hc_reduce_sram[lid] + _hc_reduce_sram[lid + stride]; }
        workgroupBarrier();
        stride = stride >> 1u;
    }`;

        if (deterministicPartials) {
            this.code = `@group(0) @binding(1) var<storage, read_write> reduction_partials: array<f32>;
var<workgroup> _hc_reduce_sram: array<f32, ${size}>;
fn workgroupReduceSlot(slotIdx: u32, wgIdx: u32, lid: u32, val: f32) {
    ${treeLoop}
    if (lid == 0u) { reduction_partials[wgIdx * 4u + slotIdx] = _hc_reduce_sram[0u]; }
}`;
            return;
        }

        this.code = `@group(0) @binding(1) var<storage, read_write> reduction_results: array<atomic<i32>>;
var<workgroup> _hc_reduce_sram: array<f32, ${size}>;
fn _hc_reduce_atomicAddF32(idx: u32, val: f32) {
    if (val == 0.0) { return; }
    var old_val = atomicLoad(&reduction_results[idx]);
    loop {
        let res = atomicCompareExchangeWeak(&reduction_results[idx], old_val, bitcast<i32>(bitcast<f32>(old_val) + val));
        if (res.exchanged) { break; }
        old_val = res.old_value;
    }
}
fn atomicAdd_reduction(idx: u32, val: f32, scale: f32) { _ = scale; _hc_reduce_atomicAddF32(idx, val); }
fn workgroupReduceAdd(idx: u32, lid: u32, val: f32, scale: f32) {
    _ = scale;
    ${treeLoop}
    if (lid == 0u) { _hc_reduce_atomicAddF32(idx, _hc_reduce_sram[0u]); }
}`;
    }
}

export class WgslVec4AccessorBlock implements WgslBlock {
    readonly id = 'vec4_accessors';
    readonly code: string;
    constructor(faces: ShaderResourceMapping[], is3D: boolean, hasGeometry: boolean = false) {
        const sig = is3D ? 'x: u32, y: u32, z: u32' : 'x: u32, y: u32';
        const idx = is3D ? 'getIndex3D(x, y, z)' : 'getIndex(x, y)';
        const sf = hasGeometry ? 'HYPERCUBE_STRIDE_FACE' : 'uniforms.strideFace';
        const lines: string[] = [];
        for (const f of faces) {
            if (f.type?.startsWith('atomic') || (f.numComponents || 1) > 1) continue;
            const r = faceSlotExpr(f.pointerOffset);
            const w = faceSlotExpr(f.pointerOffset + (f.numSlots > 1 ? 1 : 0));
            lines.push(`fn read4_${f.name}(${sig}) -> vec4<f32> { let b = ${r} * ${sf} + ${idx}; return vec4<f32>(main_pipe[b], main_pipe[b + 1u], main_pipe[b + 2u], main_pipe[b + 3u]); }`);
            lines.push(`fn write4_${f.name}(${sig}, val: vec4<f32>) { let b = ${w} * ${sf} + ${idx}; main_pipe[b] = val.x; main_pipe[b + 1u] = val.y; main_pipe[b + 2u] = val.z; main_pipe[b + 3u] = val.w; }`);
        }
        this.code = lines.join('\n');
    }
}

export class WgslInlineBoundaryBlock implements WgslBlock {
    readonly id = 'inline_boundaries';
    readonly code: string;

    constructor(faces: ShaderResourceMapping[], is3D: boolean, geometry?: CompileGeometrySpec) {
        const hasG = !!geometry;
        const sf = hasG ? 'HYPERCUBE_STRIDE_FACE' : 'uniforms.strideFace';
        const sr = hasG ? 'HYPERCUBE_STRIDE_ROW' : 'uniforms.strideRow';
        const ss = hasG ? 'HYPERCUBE_SLICE_SIZE' : 'uniforms.sliceSize';
        const gE = hasG ? 'HYPERCUBE_GHOSTS' : 'uniforms.ghosts';
        const bounds = geometry?.boundaries || {};
        const zeroGhost = !!(geometry?.isMonoChunk && geometry.ghosts === 0 && geometry.nx && geometry.ny);
        const sig = is3D ? 'ix: i32, iy: i32, iz: i32' : 'ix: i32, iy: i32';

        const typedFixedLit = (val: number, retType: string): string => {
            if (retType === 'vec2<f32>') return `vec2<f32>(${f32Lit(val)})`;
            if (retType === 'vec4<f32>') return `vec4<f32>(${f32Lit(val)})`;
            if (retType === 'u32') return `${Math.max(0, Math.trunc(val))}u`;
            if (retType === 'i32') return `${Math.trunc(val)}i`;
            return f32Lit(val);
        };

        const emitSide = (cIn: string, cOut: string, extent: number, isNeg: boolean, side: BoundarySide, retType: string): string => {
            const cond = isNeg ? `${cIn} < 0` : `${cIn} >= ${extent}`;
            const rule = resolveBoundaryRule(side, 0);
            const clampIdx = isNeg ? '0' : `${extent - 1}`;
            const mirror = isNeg ? `min(${extent - 1}, -1 - ${cIn})` : `max(0, ${2 * extent - 1} - ${cIn})`;
            const dist = isNeg ? `-${cIn}` : `${cIn} - ${extent - 1}`;
            const wrap = isPow2(extent) ? `i32(u32(${cIn}) & ${extent - 1}u)` : `(((${cIn}) % ${extent}) + ${extent}) % ${extent}`;

            if (rule.kind === 'fixed') return `    if (${cond}) { return ${typedFixedLit(rule.bias, retType)}; }`;
            if (rule.kind === 'periodic') return `    if (${cond}) { ${cOut} = ${wrap}; }`;
            if (rule.kind === 'neumann') return `    if (${cond}) { ${cOut} = ${clampIdx}; bias = bias + f32(${dist}) * ${f32Lit(rule.bias)}; }`;
            const targetIdx = rule.kind === 'mirror' ? mirror : clampIdx;
            const fStmt = rule.factor !== 1.0 ? ` factor = factor * ${f32Lit(rule.factor)};` : '';
            const bStmt = rule.bias !== 0.0 ? ` bias = bias + ${f32Lit(rule.bias)};` : '';
            return `    if (${cond}) { ${cOut} = ${targetIdx};${fStmt}${bStmt} }`;
        };

        const lines: string[] = [];
        for (const f of faces) {
            if (f.type?.startsWith('atomic')) continue;
            const isF16x2 = f.type === 'f16' || f.type === 'f16x2';
            const isF16x4 = f.type === 'f16x4';
            const isU32 = f.type === 'u32';
            const isI32 = f.type === 'i32';
            const isMultiComp = !isF16x2 && !isF16x4 && !isU32 && !isI32 && (f.numComponents || 1) > 1;

            const ptr = faceSlotExpr(f.pointerOffset);
            const fnSig = isMultiComp ? `${sig}, d: u32` : sig;
            const ret = isF16x2 ? 'vec2<f32>' : isF16x4 ? 'vec4<f32>' : isU32 ? 'u32' : isI32 ? 'i32' : 'f32';
            const decode = (cell: string, affine: boolean): string => {
                const r0 = isMultiComp
                    ? `main_pipe[(${ptr} + d) * ${sf} + ${cell}]`
                    : `main_pipe[${ptr} * ${sf} + ${cell}]`;
                if (isF16x2) { const u = `unpack2x16float(bitcast<u32>(${r0}))`; return affine ? `${u} * factor + vec2<f32>(bias)` : u; }
                if (isF16x4) {
                    const lo = `unpack2x16float(bitcast<u32>(${r0}))`;
                    const hi = `unpack2x16float(bitcast<u32>(main_pipe[(${ptr} + 1u) * ${sf} + ${cell}]))`;
                    const v4 = `vec4<f32>((${lo}).x, (${lo}).y, (${hi}).x, (${hi}).y)`;
                    return affine ? `${v4} * factor + vec4<f32>(bias)` : v4;
                }
                if (isU32 || isI32) return `bitcast<${ret}>(${r0})`;
                return affine ? `${r0} * factor + bias` : r0;
            };

            if (!zeroGhost) {
                const off = is3D ? `u32(iz + g) * ${ss} + u32(iy + g) * ${sr} + u32(ix + g)` : `u32(iy + g) * ${sr} + u32(ix + g)`;
                lines.push(`fn read_bc_${f.name}(${fnSig}) -> ${ret} {\n    let g = i32(${gE});\n    let off = ${off};\n    return ${decode('off', false)};\n}`);
                continue;
            }

            const nx = geometry!.nx!, ny = geometry!.ny!, nz = geometry!.nz || 1;
            const sides = {
                left: resolveBoundarySide(bounds, f.name, 'left'), right: resolveBoundarySide(bounds, f.name, 'right'),
                top: resolveBoundarySide(bounds, f.name, 'top'), bottom: resolveBoundarySide(bounds, f.name, 'bottom'),
                front: resolveBoundarySide(bounds, f.name, 'front'), back: resolveBoundarySide(bounds, f.name, 'back')
            };
            const allPer = sides.left.role === 'periodic' && sides.right.role === 'periodic' && sides.top.role === 'periodic' && sides.bottom.role === 'periodic'
                && (!is3D || (sides.front.role === 'periodic' && sides.back.role === 'periodic'));

            if (allPer) {
                const wrapU = (c: string, n: number) => isPow2(n) ? `u32(${c}) & ${n - 1}u` : `u32(((${c} % ${n}) + ${n}) % ${n})`;
                const off = is3D ? `(${wrapU('iz', nz)}) * ${ss} + (${wrapU('iy', ny)}) * ${sr} + (${wrapU('ix', nx)})` : `(${wrapU('iy', ny)}) * ${sr} + (${wrapU('ix', nx)})`;
                lines.push(`fn read_bc_${f.name}(${fnSig}) -> ${ret} {\n    let off = ${off};\n    return ${decode('off', false)};\n}`);
            } else {
                const body = [
                    `    var rx = ix; var ry = iy;${is3D ? ' var rz = iz;' : ''}`,
                    `    var factor = 1.0; var bias = 0.0;`,
                    emitSide('ix', 'rx', nx, true, sides.left, ret),
                    emitSide('ix', 'rx', nx, false, sides.right, ret),
                    emitSide('iy', 'ry', ny, true, sides.top, ret),
                    emitSide('iy', 'ry', ny, false, sides.bottom, ret),
                    ...(is3D ? [emitSide('iz', 'rz', nz, true, sides.front, ret), emitSide('iz', 'rz', nz, false, sides.back, ret)] : []),
                    `    let off = ${is3D ? `u32(rz) * ${ss} + ` : ''}u32(ry) * ${sr} + u32(rx);`,
                    `    return ${decode('off', true)};`
                ].join('\n');
                lines.push(`fn read_bc_${f.name}(${fnSig}) -> ${ret} {\n${body}\n}`);
            }
        }
        this.code = lines.join('\n\n');
    }
}

export interface TileSpec {
    face: string;
    halo: number;
    pointerOffset: number;
    numComponents?: number;
}

export const MAX_WORKGROUP_SRAM_BYTES = 16384;

export class WgslTileBlock implements WgslBlock {
    readonly id = 'workgroup_tiles';
    readonly code: string;

    constructor(tiles: TileSpec[], wgX: number = 8, wgY: number = 8, wgZ: number = 1, is3D: boolean = false, geometry?: CompileGeometrySpec) {
        const blocks: string[] = [];
        let totalSram = 0;
        const hasG = !!geometry;
        const sf = hasG ? 'HYPERCUBE_STRIDE_FACE' : 'uniforms.strideFace';
        const sr = hasG ? 'HYPERCUBE_STRIDE_ROW' : 'uniforms.strideRow';
        const ss = hasG ? 'HYPERCUBE_SLICE_SIZE' : 'uniforms.sliceSize';
        const gE = hasG ? 'HYPERCUBE_GHOSTS' : 'uniforms.ghosts';
        const b = geometry?.boundaries || {};
        const zeroMono = !!(geometry?.isMonoChunk && geometry.ghosts === 0 && geometry.nx && geometry.ny);
        const pExpr = (origin: string, tVar: string, n: number, pMax: string, axisPeriodic: boolean) =>
            axisPeriodic && isPow2(n) ? `u32(${origin} + ${tVar}) & ${n - 1}u` : `u32(clamp(${origin} + ${tVar} + g, 0, ${pMax} - 1))`;

        for (const t of tiles) {
            const comp = t.numComponents || 1;
            if (comp !== 1 && comp !== 2 && comp !== 4) continue;
            const elem = comp === 1 ? 'f32' : comp === 2 ? 'vec2<f32>' : 'vec4<f32>';
            const tileW = wgX + t.halo * 2, tileH = wgY + t.halo * 2, tileD = is3D ? wgZ + t.halo * 2 : 1;
            const tileSlice = tileW * tileH, totalElems = tileSlice * tileD;
            const threads = wgX * wgY * (is3D ? wgZ : 1);

            totalSram += totalElems * comp * 4;
            if (totalSram > MAX_WORKGROUP_SRAM_BYTES) {
                throw new Error(`[KernelCompiler] Workgroup SRAM budget exceeded: @tile declarations require ${totalSram} bytes (max WebGPU guarantee: ${MAX_WORKGROUP_SRAM_BYTES} bytes). Reduce workgroup_size or halo.`);
            }

            const perX = zeroMono && resolveBoundarySide(b, t.face, 'left').role === 'periodic' && resolveBoundarySide(b, t.face, 'right').role === 'periodic';
            const perY = zeroMono && resolveBoundarySide(b, t.face, 'top').role === 'periodic' && resolveBoundarySide(b, t.face, 'bottom').role === 'periodic';
            const perZ = zeroMono && is3D && resolveBoundarySide(b, t.face, 'front').role === 'periodic' && resolveBoundarySide(b, t.face, 'back').role === 'periodic';

            const loadExpr = comp === 1 ? `main_pipe[baseSlot * sf + cellOff]`
                : `${elem}(${Array.from({ length: comp }, (_, c) => `main_pipe[(baseSlot + ${c}u) * sf + cellOff]`).join(', ')})`;
            const vecT = is3D ? 'vec3<u32>' : 'vec2<u32>';
            const px = pExpr('wgOriginX', 'tx', geometry?.nx || 0, 'pNx', perX);
            const py = pExpr('wgOriginY', 'ty', geometry?.ny || 0, 'pNy', perY);
            const pz = pExpr('wgOriginZ', 'tz', geometry?.nz || 0, 'pNz', perZ);

            blocks.push(
`const HYPERCUBE_TILE_HALO_${t.face}: u32 = ${t.halo}u;
const HYPERCUBE_TILE_W_${t.face}: u32 = ${tileW}u;
const HYPERCUBE_TILE_H_${t.face}: u32 = ${tileH}u;${is3D ? `\nconst HYPERCUBE_TILE_D_${t.face}: u32 = ${tileD}u;` : ''}
var<workgroup> _hc_tile_${t.face}: array<${elem}, ${totalElems}>;
fn load_tile_${t.face}(lid: ${vecT}, gid: ${vecT}) {
    let wgOriginX = i32(gid.x) - i32(lid.x) - ${t.halo};
    let wgOriginY = i32(gid.y) - i32(lid.y) - ${t.halo};${is3D ? `\n    let wgOriginZ = i32(gid.z) - i32(lid.z) - ${t.halo};` : ''}
    let tid = ${is3D ? `lid.z * ${wgX * wgY}u + ` : ''}lid.y * ${wgX}u + lid.x;
    let g = i32(${gE});
    let pNx = i32(uniforms.nx) + 2 * g; let pNy = i32(uniforms.ny) + 2 * g;${is3D ? ' let pNz = i32(uniforms.nz) + 2 * g;' : ''}
    let baseSlot = ${faceSlotExpr(t.pointerOffset)};
    let sf = ${sf};
    for (var idx = tid; idx < ${totalElems}u; idx = idx + ${threads}u) {
        ${is3D ? `let tz = i32(idx / ${tileSlice}u); let rem = idx % ${tileSlice}u; let ty = i32(rem / ${tileW}u); let tx = i32(rem % ${tileW}u);` : `let tx = i32(idx % ${tileW}u); let ty = i32(idx / ${tileW}u);`}
        let cellOff = ${is3D ? `(${pz}) * ${ss} + ` : ''}(${py}) * ${sr} + (${px});
        _hc_tile_${t.face}[idx] = ${loadExpr};
    }
    workgroupBarrier();
}
fn read_tile_${t.face}(lid: ${vecT}, dx: i32, dy: i32${is3D ? ', dz: i32' : ''}) -> ${elem} {
    let tx = u32(i32(lid.x) + ${t.halo} + dx); let ty = u32(i32(lid.y) + ${t.halo} + dy);${is3D ? ` let tz = u32(i32(lid.z) + ${t.halo} + dz);` : ''}
    return _hc_tile_${t.face}[${is3D ? `tz * ${tileSlice}u + ` : ''}ty * ${tileW}u + tx];
}`);
        }
        this.code = blocks.join('\n\n');
    }
}
