import { IVirtualGrid } from '../topology/GridAbstractions';
import { MasterBuffer } from '../memory/MasterBuffer';
import { ShapeSubsystem } from './ShapeSubsystem';

const SEED_WGSL = `
struct Uniforms {
    nx: u32, ny: u32, nz: u32, ghosts: u32,
    strideRow: u32, sliceSize: u32, faceOffset: u32, is3D: u32,
    x: f32, y: f32, z: f32, r: f32,
    val: f32, _p0: f32, _p1: f32, _p2: f32
};
@group(0) @binding(0) var<storage, read_write> data: array<f32>;
@group(0) @binding(1) var<uniform> u: Uniforms;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= u.nx || id.y >= u.ny || id.z >= u.nz) { return; }

    let dx = f32(id.x) - u.x;
    let dy = f32(id.y) - u.y;
    let dz = select(0.0, f32(id.z) - u.z, u.is3D == 1u);
    if (dx*dx + dy*dy + dz*dz <= u.r * u.r) {
        let zOff = select(0u, (id.z + u.ghosts) * u.sliceSize, u.is3D == 1u);
        let idx = u.faceOffset + zOff + (id.y + u.ghosts) * u.strideRow + (id.x + u.ghosts);
        data[idx] += u.val;
    }
}
`;

const SHAPE_RASTER_WGSL = `
struct GpuShape {
    pos: vec2f, vel: vec2f, dim: vec2f,
    val: f32, shapeType: u32, numPoints: u32, isEnabled: u32,
    points: array<vec2f, 8>,
    _pad0: vec2f, _pad1: vec2f, _pad2: vec2f
};
struct Uniforms {
    nx: u32, ny: u32, ghosts: u32, strideRow: u32,
    faceOffset: u32, numShapes: u32, originX: u32, originY: u32
};

@group(0) @binding(0) var<storage, read_write> grid: array<f32>;
@group(0) @binding(1) var<storage, read> shapes: array<GpuShape>;
@group(0) @binding(2) var<uniform> u: Uniforms;

fn is_inside_polygon(p: vec2f, s: GpuShape) -> bool {
    var wn = 0;
    for (var i = 0u; i < s.numPoints; i = i + 1u) {
        let v1 = s.pos + s.points[i];
        let v2 = s.pos + s.points[(i + 1u) % s.numPoints];
        if (v1.y <= p.y) {
            if (v2.y > p.y && (v2.x - v1.x) * (p.y - v1.y) - (p.x - v1.x) * (v2.y - v1.y) > 0.0) { wn = wn + 1; }
        } else {
            if (v2.y <= p.y && (v2.x - v1.x) * (p.y - v1.y) - (p.x - v1.x) * (v2.y - v1.y) < 0.0) { wn = wn - 1; }
        }
    }
    return wn != 0;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= u.nx || id.y >= u.ny) { return; }
    let p = vec2f(f32(id.x + u.originX), f32(id.y + u.originY));
    let idx = u.faceOffset + (id.y + u.ghosts) * u.strideRow + (id.x + u.ghosts);

    var total_injection = 0.0;
    for (var i = 0u; i < u.numShapes; i = i + 1u) {
        let s = shapes[i];
        if (s.isEnabled == 0u) { continue; }

        var inside = false;
        if (s.shapeType == 0u) {
            let dist = distance(p, s.pos);
            inside = dist <= s.dim.x;
        } else if (s.shapeType == 1u) {
            inside = p.x >= s.pos.x && p.x < s.pos.x + s.dim.x &&
                     p.y >= s.pos.y && p.y < s.pos.y + s.dim.y;
        } else if (s.shapeType == 2u) {
            inside = is_inside_polygon(p, s);
        }

        if (inside) { total_injection = total_injection + s.val; }
    }

    if (total_injection > 0.0) {
        grid[idx] = grid[idx] + total_injection;
    }
}
`;

/**
 * GpuSeeder
 * Handles GPU-native additive field seeding (2D & 3D, multi-chunk) and
 * multi-chunk VRAM shape bank rasterization.
 */
export class GpuSeeder {
    private seedPipeline: GPUComputePipeline | null = null;
    private seedUniformBuffer: GPUBuffer | null = null;
    private seedBindGroups: Map<number, GPUBindGroup> = new Map();
    private seedCachedBuffer: GPUBuffer | null = null;

    private shapeRasterPipeline: GPUComputePipeline | null = null;
    private shapeUniformBuffer: GPUBuffer | null = null;
    private shapeBindGroups: Map<number, GPUBindGroup> = new Map();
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
        if (faceIdx === -1) return;

        if (!this.seedPipeline) {
            this.seedPipeline = this.device.createComputePipeline({
                label: 'seed_pipeline',
                layout: 'auto',
                compute: {
                    module: this.device.createShaderModule({ code: SEED_WGSL }),
                    entryPoint: 'main'
                }
            });
            this.seedUniformBuffer = this.device.createBuffer({
                size: 64,
                usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
                label: 'seed_uniform_buffer'
            });
        }

        if (this.seedCachedBuffer !== this.buffer.gpuBuffer) {
            this.seedBindGroups.clear();
            this.seedCachedBuffer = this.buffer.gpuBuffer;
        }

        const mapping = faces[faceIdx];
        const numSlots = mapping.numSlots || (mapping.isPingPong ? 2 : 1);
        const ghosts = this.vGrid.dataContract.requirements.ghosts || 0;
        const is3D = this.vGrid.dimensions.nz > 1 ? 1 : 0;
        const chunkSizeBytes = this.buffer.layout.strideChunkStandard * 4;

        for (let chunkIdx = 0; chunkIdx < this.vGrid.chunks.length; chunkIdx++) {
            const vChunk = this.vGrid.chunks[chunkIdx];
            const origin = this.vGrid.getChunkOrigin(vChunk);
            const { nx, ny } = vChunk.localDimensions;
            const nz = vChunk.localDimensions.nz || 1;
            const localX = x - origin.x;
            const localY = y - origin.y;
            const localZ = z - origin.z;
            const chunkOffsetAbsolute = this.buffer.getFaceOffset(chunkIdx, 0, 0);
            const slice = this.buffer.getChunkBuffer(chunkIdx);

            let bindGroup = this.seedBindGroups.get(chunkIdx);
            if (!bindGroup) {
                bindGroup = this.device.createBindGroup({
                    layout: this.seedPipeline.getBindGroupLayout(0),
                    entries: [
                        { binding: 0, resource: { buffer: slice.buffer, offset: slice.offset, size: slice.size } },
                        { binding: 1, resource: { buffer: this.seedUniformBuffer!, offset: 0, size: 64 } }
                    ]
                });
                this.seedBindGroups.set(chunkIdx, bindGroup);
            }

            for (let s = 0; s < numSlots; s++) {
                const faceOffsetAbsolute = this.buffer.getFaceOffset(chunkIdx, faceIdx, s);
                const relativeFaceOffset = faceOffsetAbsolute - chunkOffsetAbsolute;

                const raw = new ArrayBuffer(64);
                const u32 = new Uint32Array(raw);
                const f32 = new Float32Array(raw);
                u32[0] = nx;
                u32[1] = ny;
                u32[2] = nz;
                u32[3] = ghosts;
                u32[4] = this.buffer.layout.strideRow;
                u32[5] = this.buffer.layout.sliceSize;
                u32[6] = relativeFaceOffset;
                u32[7] = is3D;
                f32[8] = localX;
                f32[9] = localY;
                f32[10] = localZ;
                f32[11] = radius;
                f32[12] = value;
                this.device.queue.writeBuffer(this.seedUniformBuffer!, 0, u32);

                const commandEncoder = this.device.createCommandEncoder({ label: 'seed_encoder' });
                const pass = commandEncoder.beginComputePass();
                pass.setPipeline(this.seedPipeline);
                pass.setBindGroup(0, bindGroup);
                pass.dispatchWorkgroups(Math.ceil(nx / 8), Math.ceil(ny / 8), nz);
                pass.end();
                this.device.queue.submit([commandEncoder.finish()]);
            }
        }
    }

    public async rasterizeShapes(faceName: string): Promise<void> {
        const faces = this.vGrid.dataContract.getFaceMappings();
        const faceIdx = faces.findIndex(f => f.name === faceName);
        if (faceIdx === -1) return;

        if (!this.shapeRasterPipeline) {
            this.shapeRasterPipeline = this.device.createComputePipeline({
                label: 'shape_raster_pipeline',
                layout: 'auto',
                compute: {
                    module: this.device.createShaderModule({ code: SHAPE_RASTER_WGSL }),
                    entryPoint: 'main'
                }
            });
            this.shapeUniformBuffer = this.device.createBuffer({
                size: 64,
                usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
                label: 'shape_uniform_buffer'
            });
        }

        if (this.shapeCachedBuffer !== this.buffer.gpuBuffer) {
            this.shapeBindGroups.clear();
            this.shapeCachedBuffer = this.buffer.gpuBuffer;
        }

        this.shapes.update();

        const numSlots = faces[faceIdx].numSlots || (faces[faceIdx].isPingPong ? 2 : 1);
        const ghosts = this.vGrid.dataContract.requirements.ghosts || 0;
        const chunkSizeBytes = this.buffer.layout.strideChunkStandard * 4;

        for (let chunkIdx = 0; chunkIdx < this.vGrid.chunks.length; chunkIdx++) {
            const vChunk = this.vGrid.chunks[chunkIdx];
            const origin = this.vGrid.getChunkOrigin(vChunk);
            const { nx, ny } = vChunk.localDimensions;
            const chunkOffset = this.buffer.getFaceOffset(chunkIdx, 0, 0);
            const slice = this.buffer.getChunkBuffer(chunkIdx);

            let bindGroup = this.shapeBindGroups.get(chunkIdx);
            if (!bindGroup) {
                bindGroup = this.device.createBindGroup({
                    layout: this.shapeRasterPipeline.getBindGroupLayout(0),
                    entries: [
                        { binding: 0, resource: { buffer: slice.buffer, offset: slice.offset, size: slice.size } },
                        { binding: 1, resource: { buffer: this.shapes.gpuBuffer, offset: 0, size: 1024 * 128 } },
                        { binding: 2, resource: { buffer: this.shapeUniformBuffer!, offset: 0, size: 64 } }
                    ]
                });
                this.shapeBindGroups.set(chunkIdx, bindGroup);
            }

            for (let s = 0; s < numSlots; s++) {
                const faceOffset = this.buffer.getFaceOffset(chunkIdx, faceIdx, s);
                const relativeOffset = faceOffset - chunkOffset;

                this.device.queue.writeBuffer(this.shapeUniformBuffer!, 0, new Uint32Array([
                    nx, ny, ghosts,
                    this.buffer.layout.strideRow, relativeOffset, this.shapes.count,
                    origin.x, origin.y
                ]));

                const encoder = this.device.createCommandEncoder({ label: 'shape_raster_encoder' });
                const pass = encoder.beginComputePass();
                pass.setPipeline(this.shapeRasterPipeline);
                pass.setBindGroup(0, bindGroup);
                pass.dispatchWorkgroups(Math.ceil(nx / 8), Math.ceil(ny / 8));
                pass.end();
                this.device.queue.submit([encoder.finish()]);
            }
        }
    }

    public destroy(): void {
        this.seedUniformBuffer?.destroy();
        this.seedUniformBuffer = null;
        this.seedPipeline = null;
        this.seedBindGroups.clear();
        this.seedCachedBuffer = null;

        this.shapeUniformBuffer?.destroy();
        this.shapeUniformBuffer = null;
        this.shapeRasterPipeline = null;
        this.shapeBindGroups.clear();
        this.shapeCachedBuffer = null;
    }
}
