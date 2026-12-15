import { IVirtualGrid } from '../topology/VirtualGrid';
import { MasterBuffer } from '../memory/MasterBuffer';
import { IGpuContext } from '../infrastructure/types';

export interface GpuShape {
    id: string;
    type: 'circle' | 'rect' | 'polygon';
    position: { x: number; y: number };
    velocity: { x: number; y: number };
    dimensions: { w: number; h: number };
    points: { x: number; y: number }[];
    propertyValue: number;
    isEnabled: boolean;
}

export class ShapeSubsystem {
    private shapeBuffer: GPUBuffer | null = null;
    private readonly maxShapes = 1024;
    private readonly shapeSize = 128;
    private shapes: GpuShape[] = [];

    constructor(private device: GPUDevice) {}

    public get hasBuffer(): boolean { return this.shapeBuffer !== null; }

    private ensureBuffer(): GPUBuffer {
        if (!this.shapeBuffer) {
            this.shapeBuffer = this.device.createBuffer({
                size: this.maxShapes * this.shapeSize,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
                label: 'sovereign_shape_buffer'
            });
        }
        return this.shapeBuffer;
    }

    public add(shape: Partial<GpuShape>): void {
        this.shapes.push({
            id: shape.id || `shape_${this.shapes.length}`,
            type: shape.type || 'circle',
            position: shape.position || { x: 0, y: 0 },
            velocity: shape.velocity || { x: 0, y: 0 },
            dimensions: shape.dimensions || { w: 10, h: 10 },
            points: shape.points || [],
            propertyValue: shape.propertyValue ?? 1.0,
            isEnabled: true
        });
    }

    public update(): void {
        const buf = this.ensureBuffer();
        const data = new ArrayBuffer(this.maxShapes * this.shapeSize);
        const v = new DataView(data);
        this.shapes.slice(0, this.maxShapes).forEach((s, i) => {
            const o = i * this.shapeSize;
            v.setFloat32(o + 0, s.position.x, true); v.setFloat32(o + 4, s.position.y, true);
            v.setFloat32(o + 8, s.velocity.x, true); v.setFloat32(o + 12, s.velocity.y, true);
            v.setFloat32(o + 16, s.dimensions.w, true); v.setFloat32(o + 20, s.dimensions.h, true);
            v.setFloat32(o + 24, s.propertyValue, true);
            v.setUint32(o + 28, s.type === 'circle' ? 0 : s.type === 'rect' ? 1 : 2, true);
            v.setUint32(o + 32, s.points.length, true);
            v.setUint32(o + 36, s.isEnabled ? 1 : 0, true);
            for (let p = 0; p < 8; p++) {
                const pt = s.points[p] || { x: 0, y: 0 };
                v.setFloat32(o + 40 + p * 8, pt.x, true);
                v.setFloat32(o + 44 + p * 8, pt.y, true);
            }
        });
        this.device.queue.writeBuffer(buf, 0, data);
    }

    public get gpuBuffer(): GPUBuffer { return this.ensureBuffer(); }
    public get count(): number { return this.shapes.length; }
    public destroy(): void { this.shapeBuffer?.destroy(); this.shapeBuffer = null; }
}

const SEED_WGSL = `
struct Uniforms { nx: u32, ny: u32, nz: u32, ghosts: u32, strideRow: u32, sliceSize: u32, faceOffset: u32, is3D: u32, x: f32, y: f32, z: f32, r: f32, val: f32, _p0: f32, _p1: f32, _p2: f32 };
@group(0) @binding(0) var<storage, read_write> data: array<f32>;
@group(0) @binding(1) var<uniform> u: Uniforms;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= u.nx || id.y >= u.ny || id.z >= u.nz) { return; }
    let dx = f32(id.x) - u.x; let dy = f32(id.y) - u.y; let dz = select(0.0, f32(id.z) - u.z, u.is3D == 1u);
    if (dx*dx + dy*dy + dz*dz <= u.r * u.r) {
        let zOff = select(0u, (id.z + u.ghosts) * u.sliceSize, u.is3D == 1u);
        data[u.faceOffset + zOff + (id.y + u.ghosts) * u.strideRow + (id.x + u.ghosts)] += u.val;
    }
}`;

const SHAPE_RASTER_WGSL = `
struct GpuShape { pos: vec2f, vel: vec2f, dim: vec2f, val: f32, shapeType: u32, numPoints: u32, isEnabled: u32, points: array<vec2f, 8>, _p0: vec2f, _p1: vec2f, _p2: vec2f };
struct Uniforms { nx: u32, ny: u32, ghosts: u32, strideRow: u32, faceOffset: u32, numShapes: u32, originX: u32, originY: u32 };
@group(0) @binding(0) var<storage, read_write> grid: array<f32>;
@group(0) @binding(1) var<storage, read> shapes: array<GpuShape>;
@group(0) @binding(2) var<uniform> u: Uniforms;
fn in_poly(p: vec2f, s: GpuShape) -> bool {
    var wn = 0;
    for (var i = 0u; i < s.numPoints; i = i + 1u) {
        let v1 = s.pos + s.points[i]; let v2 = s.pos + s.points[(i + 1u) % s.numPoints];
        let cross = (v2.x - v1.x) * (p.y - v1.y) - (p.x - v1.x) * (v2.y - v1.y);
        if (v1.y <= p.y) { if (v2.y > p.y && cross > 0.0) { wn += 1; } }
        else { if (v2.y <= p.y && cross < 0.0) { wn -= 1; } }
    }
    return wn != 0;
}
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= u.nx || id.y >= u.ny) { return; }
    let p = vec2f(f32(id.x + u.originX), f32(id.y + u.originY));
    var inj = 0.0;
    for (var i = 0u; i < u.numShapes; i = i + 1u) {
        let s = shapes[i]; if (s.isEnabled == 0u) { continue; }
        let inside = (s.shapeType == 0u && distance(p, s.pos) <= s.dim.x)
            || (s.shapeType == 1u && p.x >= s.pos.x && p.x < s.pos.x + s.dim.x && p.y >= s.pos.y && p.y < s.pos.y + s.dim.y)
            || (s.shapeType == 2u && in_poly(p, s));
        if (inside) { inj += s.val; }
    }
    if (inj != 0.0) { grid[u.faceOffset + (id.y + u.ghosts) * u.strideRow + (id.x + u.ghosts)] += inj; }
}`;

export class GpuSeeder {
    private seedPipeline: GPUComputePipeline | null = null;
    private seedUniformBuffer: GPUBuffer | null = null;
    private seedUniformCapacity = 0;
    private seedBindGroups: Map<string, GPUBindGroup> = new Map();
    private seedCachedBuffer: GPUBuffer | null = null;

    private shapePipeline: GPUComputePipeline | null = null;
    private shapeUniformBuffer: GPUBuffer | null = null;
    private shapeUniformCapacity = 0;
    private shapeBindGroups: Map<string, GPUBindGroup> = new Map();
    private shapeCachedBuffer: GPUBuffer | null = null;

    constructor(
        private readonly device: GPUDevice,
        private readonly vGrid: IVirtualGrid,
        private readonly buffer: MasterBuffer,
        private readonly shapes: ShapeSubsystem
    ) {}

    public async seed(faceName: string, x: number, y: number, radius: number, value: number, z: number = 0): Promise<void> {
        const faces = this.vGrid.dataContract.getFaceMappings();
        const faceIdx = faces.findIndex(f => f.name === faceName);
        if (faceIdx === -1) throw new Error(`[GpuSeeder] Unknown face: '${faceName}'.`);
        if ((faces[faceIdx].type || 'scalar').startsWith('atomic')) {
            throw new Error(`[GpuSeeder] seed() does not support atomic face '${faceName}'.`);
        }

        if (!this.seedPipeline) {
            this.seedPipeline = this.device.createComputePipeline({
                label: 'seed_pipeline', layout: 'auto',
                compute: { module: this.device.createShaderModule({ code: SEED_WGSL }), entryPoint: 'main' }
            });
        }
        const numSlots = faces[faceIdx].numSlots || (faces[faceIdx].isPingPong ? 2 : 1);
        const totalOps = Math.max(1, this.vGrid.chunks.length * numSlots);
        const neededBytes = totalOps * 256;
        if (!this.seedUniformBuffer || this.seedUniformCapacity < neededBytes) {
            this.seedUniformBuffer?.destroy();
            this.seedUniformBuffer = this.device.createBuffer({ size: neededBytes, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: 'seed_uniform_buffer' });
            this.seedUniformCapacity = neededBytes;
            this.seedBindGroups.clear();
        }
        if (this.seedCachedBuffer !== this.buffer.gpuBuffer) { this.seedBindGroups.clear(); this.seedCachedBuffer = this.buffer.gpuBuffer; }

        const ghosts = this.vGrid.dataContract.requirements.ghosts || 0;
        const is3D = this.vGrid.dimensions.nz > 1 ? 1 : 0;
        const staging = new ArrayBuffer(neededBytes);
        const u32All = new Uint32Array(staging), f32All = new Float32Array(staging);

        const enc = this.device.createCommandEncoder({ label: 'seed_encoder' });
        const pass = enc.beginComputePass();
        pass.setPipeline(this.seedPipeline);

        let opIdx = 0;
        for (let c = 0; c < this.vGrid.chunks.length; c++) {
            const vc = this.vGrid.chunks[c];
            const origin = this.vGrid.getChunkOrigin(vc);
            const { nx, ny } = vc.localDimensions;
            const nz = vc.localDimensions.nz || 1;
            const slice = this.buffer.getChunkBuffer(c);

            for (let s = 0; s < numSlots; s++) {
                const uOff = opIdx * 256;
                const w = uOff / 4;
                u32All[w + 0] = nx; u32All[w + 1] = ny; u32All[w + 2] = nz; u32All[w + 3] = ghosts;
                u32All[w + 4] = this.buffer.layout.strideRow; u32All[w + 5] = this.buffer.layout.sliceSize;
                u32All[w + 6] = this.buffer.layout.getFaceOffset(0, faceIdx, s) - this.buffer.layout.basePhysicalOffset * this.buffer.layout.strideFace;
                u32All[w + 7] = is3D;
                f32All[w + 8] = x - origin.x; f32All[w + 9] = y - origin.y; f32All[w + 10] = z - origin.z; f32All[w + 11] = radius; f32All[w + 12] = value;

                const bgKey = `${c}_${opIdx}`;
                let bg = this.seedBindGroups.get(bgKey);
                if (!bg) {
                    bg = this.device.createBindGroup({
                        layout: this.seedPipeline.getBindGroupLayout(0),
                        entries: [
                            { binding: 0, resource: { buffer: slice.buffer, offset: slice.offset, size: slice.size } },
                            { binding: 1, resource: { buffer: this.seedUniformBuffer, offset: uOff, size: 64 } }
                        ]
                    });
                    this.seedBindGroups.set(bgKey, bg);
                }
                pass.setBindGroup(0, bg);
                pass.dispatchWorkgroups(Math.ceil(nx / 8), Math.ceil(ny / 8), nz);
                opIdx++;
            }
        }
        pass.end();
        this.device.queue.writeBuffer(this.seedUniformBuffer, 0, staging);
        this.device.queue.submit([enc.finish()]);
    }

    public async rasterizeShapes(faceName: string): Promise<void> {
        const faces = this.vGrid.dataContract.getFaceMappings();
        const faceIdx = faces.findIndex(f => f.name === faceName);
        if (faceIdx === -1) throw new Error(`[GpuSeeder] Unknown face: '${faceName}'.`);
        if ((faces[faceIdx].type || 'scalar').startsWith('atomic')) {
            throw new Error(`[GpuSeeder] rasterizeShapes() does not support atomic face '${faceName}'.`);
        }
        if ((this.vGrid.dimensions.nz || 1) > 1) {
            throw new Error(`[GpuSeeder] rasterizeShapes() is only supported for 2D grids (nz=1).`);
        }

        if (!this.shapePipeline) {
            this.shapePipeline = this.device.createComputePipeline({
                label: 'shape_raster_pipeline', layout: 'auto',
                compute: { module: this.device.createShaderModule({ code: SHAPE_RASTER_WGSL }), entryPoint: 'main' }
            });
        }
        const numSlots = faces[faceIdx].numSlots || (faces[faceIdx].isPingPong ? 2 : 1);
        const totalOps = Math.max(1, this.vGrid.chunks.length * numSlots);
        const neededBytes = totalOps * 256;
        if (!this.shapeUniformBuffer || this.shapeUniformCapacity < neededBytes) {
            this.shapeUniformBuffer?.destroy();
            this.shapeUniformBuffer = this.device.createBuffer({ size: neededBytes, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: 'shape_uniform_buffer' });
            this.shapeUniformCapacity = neededBytes;
            this.shapeBindGroups.clear();
        }
        if (this.shapeCachedBuffer !== this.buffer.gpuBuffer) { this.shapeBindGroups.clear(); this.shapeCachedBuffer = this.buffer.gpuBuffer; }
        this.shapes.update();

        const ghosts = this.vGrid.dataContract.requirements.ghosts || 0;
        const staging = new Uint32Array(neededBytes / 4);
        const enc = this.device.createCommandEncoder({ label: 'shape_raster_encoder' });
        const pass = enc.beginComputePass();
        pass.setPipeline(this.shapePipeline);

        let opIdx = 0;
        for (let c = 0; c < this.vGrid.chunks.length; c++) {
            const vc = this.vGrid.chunks[c];
            const origin = this.vGrid.getChunkOrigin(vc);
            const { nx, ny } = vc.localDimensions;
            const slice = this.buffer.getChunkBuffer(c);

            for (let s = 0; s < numSlots; s++) {
                const uOff = opIdx * 256;
                const w = uOff / 4;
                staging[w + 0] = nx; staging[w + 1] = ny; staging[w + 2] = ghosts; staging[w + 3] = this.buffer.layout.strideRow;
                staging[w + 4] = this.buffer.layout.getFaceOffset(0, faceIdx, s) - this.buffer.layout.basePhysicalOffset * this.buffer.layout.strideFace;
                staging[w + 5] = this.shapes.count; staging[w + 6] = origin.x; staging[w + 7] = origin.y;

                const bgKey = `${c}_${opIdx}`;
                let bg = this.shapeBindGroups.get(bgKey);
                if (!bg) {
                    bg = this.device.createBindGroup({
                        layout: this.shapePipeline.getBindGroupLayout(0),
                        entries: [
                            { binding: 0, resource: { buffer: slice.buffer, offset: slice.offset, size: slice.size } },
                            { binding: 1, resource: { buffer: this.shapes.gpuBuffer, offset: 0, size: 1024 * 128 } },
                            { binding: 2, resource: { buffer: this.shapeUniformBuffer, offset: uOff, size: 64 } }
                        ]
                    });
                    this.shapeBindGroups.set(bgKey, bg);
                }
                pass.setBindGroup(0, bg);
                pass.dispatchWorkgroups(Math.ceil(nx / 8), Math.ceil(ny / 8));
                opIdx++;
            }
        }
        pass.end();
        this.device.queue.writeBuffer(this.shapeUniformBuffer, 0, staging);
        this.device.queue.submit([enc.finish()]);
    }

    public destroy(): void {
        this.seedUniformBuffer?.destroy(); this.seedUniformBuffer = null; this.seedUniformCapacity = 0; this.seedPipeline = null;
        this.seedBindGroups.clear(); this.seedCachedBuffer = null;
        this.shapeUniformBuffer?.destroy(); this.shapeUniformBuffer = null; this.shapeUniformCapacity = 0; this.shapePipeline = null;
        this.shapeBindGroups.clear(); this.shapeCachedBuffer = null;
    }
}
