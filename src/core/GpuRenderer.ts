import { IVirtualGrid } from '../topology/VirtualGrid';
import { MasterBuffer } from '../memory/MasterBuffer';
import { ParityManager } from '../infrastructure/ParityManager';

const RASTERIZE_WGSL = `
struct Uniforms {
    chunkNx: u32, chunkNy: u32, chunksX: u32, chunksY: u32,
    ghosts: u32, strideRow: u32, faceOffset: u32, colormapType: u32,
    strideChunk: u32, sliceZ: u32, sliceSize: u32, chunkNz: u32
};
@group(0) @binding(0) var<storage, read> data: array<f32>;
@group(0) @binding(1) var out: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> u: Uniforms;
@group(0) @binding(3) var<storage, read> lut: array<vec4f, 256>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= u.chunkNx * u.chunksX || id.y >= u.chunkNy * u.chunksY) { return; }
    let chunkX = id.x / u.chunkNx; let chunkY = id.y / u.chunkNy;
    let chunkZ = select(0u, u.sliceZ / max(1u, u.chunkNz), u.chunkNz > 1u);
    let chunkId = (chunkZ * u.chunksY + chunkY) * u.chunksX + chunkX;
    let localX = id.x % u.chunkNx; let localY = id.y % u.chunkNy;
    let localZ = select(0u, u.sliceZ % max(1u, u.chunkNz), u.chunkNz > 1u);
    let zOff = select(0u, (localZ + u.ghosts) * u.sliceSize, u.sliceSize > 0u && (u.chunkNz > 1u || u.sliceZ > 0u));
    let val = data[(chunkId * u.strideChunk) + u.faceOffset + zOff + (localY + u.ghosts) * u.strideRow + (localX + u.ghosts)];

    var color = vec4f(0.0, 0.0, 0.0, 1.0);
    if (u.colormapType == 4u) { color = lut[u32(clamp(val, 0.0, 1.0) * 255.0)]; }
    else if (u.colormapType == 1u) { color = vec4f(clamp(val * 2.0, 0.0, 1.0), clamp(val * 2.0 - 0.5, 0.0, 1.0), clamp(val * 2.0 - 1.2, 0.0, 1.0), 1.0); }
    else if (u.colormapType == 2u) { color = mix(vec4f(0.02, 0.05, 0.1, 1.0), vec4f(0.0, 1.0, 0.4, 1.0), select(0.0, 1.0, val > 0.1)); }
    else if (u.colormapType == 3u) { let g = clamp(val, 0.0, 1.0); color = vec4f(g, g, g, 1.0); }
    else { let i = clamp(1.0 - val, 0.0, 1.0); color = vec4f(i * 0.2, i * 0.8, i, 1.0); }
    textureStore(out, vec2i(i32(id.x), i32(id.y)), color);
}`;

const BLIT_VERT_WGSL = `
struct Out { @builtin(position) pos: vec4f, @location(0) uv: vec2f }
@vertex fn main(@builtin(vertex_index) i: u32) -> Out {
    var pos = array<vec2f, 4>(vec2f(-1.0, 1.0), vec2f(1.0, 1.0), vec2f(-1.0, -1.0), vec2f(1.0, -1.0));
    var uv = array<vec2f, 4>(vec2f(0.0, 0.0), vec2f(1.0, 0.0), vec2f(0.0, 1.0), vec2f(1.0, 1.0));
    return Out(vec4f(pos[i], 0.0, 1.0), uv[i]);
}`;

const BLIT_FRAG_WGSL = `
@group(0) @binding(0) var t: texture_2d<f32>;
@group(0) @binding(1) var s: sampler;
@fragment fn main(@location(0) uv: vec2f) -> @location(0) vec4f { return textureSample(t, s, uv); }`;

export class GpuRenderer {
    private rasterPipeline: GPUComputePipeline | null = null;
    private rasterUniformBuffer: GPUBuffer | null = null;
    private readonly rasterUniformData = new Uint32Array(12);
    private lutBuffer: GPUBuffer | null = null;
    private readonly lutFloatData = new Float32Array(1024);
    private hasCustomLut = false;

    private rasterBindGroup: GPUBindGroup | null = null;
    private shardedRasterBindGroups: Map<number, GPUBindGroup> = new Map();
    private rasterCachedBuffer: GPUBuffer | null = null;
    private rasterCachedTexture: GPUTexture | null = null;

    private renderPipeline: GPURenderPipeline | null = null;
    private renderSampler: GPUSampler | null = null;
    private renderBindGroup: GPUBindGroup | null = null;
    private renderCachedTexture: GPUTexture | null = null;
    private configuredCanvases: WeakSet<HTMLCanvasElement> = new WeakSet();

    constructor(
        private readonly device: GPUDevice,
        private readonly vGrid: IVirtualGrid,
        private readonly buffer: MasterBuffer,
        private readonly parityManager: ParityManager,
        private readonly debug: boolean = false
    ) {}

    public setColorLut(rgba256: Uint8Array): void {
        if (rgba256.length !== 1024) throw new Error(`[GpuRenderer] setColorLut expects 1024 bytes (256 RGBA entries), got ${rgba256.length}.`);
        this.ensureLutBuffer();
        for (let i = 0; i < 1024; i++) this.lutFloatData[i] = rgba256[i] / 255.0;
        this.device.queue.writeBuffer(this.lutBuffer!, 0, this.lutFloatData);
        this.hasCustomLut = true;
    }

    private ensureLutBuffer(): void {
        if (!this.lutBuffer) {
            this.lutBuffer = this.device.createBuffer({ size: 4096, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, label: 'raster_lut_buffer' });
        }
    }

    private makeRasterBindGroup(buf: GPUBuffer, size: number, tex: GPUTexture): GPUBindGroup {
        return this.device.createBindGroup({
            layout: this.rasterPipeline!.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: buf, offset: 0, size } },
                { binding: 1, resource: tex.createView() },
                { binding: 2, resource: { buffer: this.rasterUniformBuffer!, offset: 0, size: 64 } },
                { binding: 3, resource: { buffer: this.lutBuffer!, offset: 0, size: 4096 } }
            ]
        });
    }

    public async rasterize(faceName: string, encoder?: GPUCommandEncoder, options?: { sliceZ?: number; component?: number }): Promise<void> {
        const faces = this.vGrid.dataContract.getFaceMappings();
        const faceIdx = faces.findIndex(f => f.name === faceName);
        if (faceIdx === -1) return;

        if (!this.rasterPipeline) {
            this.rasterPipeline = this.device.createComputePipeline({
                label: 'rasterizer_pipeline', layout: 'auto',
                compute: { module: this.device.createShaderModule({ code: RASTERIZE_WGSL }), entryPoint: 'main' }
            });
        }
        if (!this.rasterUniformBuffer) {
            this.rasterUniformBuffer = this.device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: 'raster_uniform_buffer' });
        }
        this.ensureLutBuffer();

        const dims = this.vGrid.config.dimensions;
        const chunks = this.vGrid.config.chunks;
        const comp = Math.max(0, Math.min(options?.component ?? 0, (faces[faceIdx].numComponents || 1) - 1));
        const faceOffset = this.buffer.getFaceOffset(0, faceIdx, this.parityManager.getFaceIndices(faceName).slotRead) + comp * this.buffer.layout.strideFace;
        const cm = (this.vGrid.dataContract.colormap || 'default').toLowerCase();
        const colormapType = this.hasCustomLut ? 4
            : (cm === 'heatmap' || cm === 'inferno') ? 1
            : (cm === 'binary' || cm === 'threshold' || cm === 'highcontrast') ? 2
            : (cm === 'grayscale' || cm === 'mono') ? 3 : 0;

        const cx = chunks?.x || 1, cy = chunks?.y || 1, cz = chunks?.z || 1;
        const nz = dims.nz || 1, chunkNz = nz > 1 ? Math.floor(nz / cz) : 1;
        const sliceZ = nz > 1 ? Math.max(0, Math.min(options?.sliceZ ?? 0, nz - 1)) : 0;

        const u = this.rasterUniformData;
        u[0] = Math.floor(dims.nx / cx); u[1] = Math.floor(dims.ny / cy); u[2] = cx; u[3] = cy;
        u[4] = this.vGrid.dataContract.requirements.ghosts || 0; u[5] = this.buffer.layout.strideRow;
        u[6] = faceOffset; u[7] = colormapType; u[8] = this.buffer.layout.strideChunkStandard;
        u[9] = sliceZ; u[10] = nz > 1 ? this.buffer.layout.sliceSize : 0; u[11] = chunkNz;
        this.device.queue.writeBuffer(this.rasterUniformBuffer, 0, u);

        const tex = this.buffer.gpuOutputTexture;
        const stale = this.rasterCachedBuffer !== this.buffer.gpuBuffer || this.rasterCachedTexture !== tex;
        if (stale) {
            this.shardedRasterBindGroups.clear();
            this.rasterBindGroup = null;
            this.rasterCachedBuffer = this.buffer.gpuBuffer;
            this.rasterCachedTexture = tex;
        }

        const runPass = (bg: GPUBindGroup, nx: number, ny: number, label: string) => {
            const enc = encoder || this.device.createCommandEncoder({ label });
            const pass = enc.beginComputePass();
            pass.setPipeline(this.rasterPipeline!);
            pass.setBindGroup(0, bg);
            pass.dispatchWorkgroups(Math.ceil(nx / 8), Math.ceil(ny / 8));
            pass.end();
            if (!encoder) this.device.queue.submit([enc.finish()]);
        };

        if (this.buffer.storageMode === 'sharded') {
            const activeZ = nz > 1 ? Math.floor(sliceZ / Math.max(1, chunkNz)) : 0;
            for (let i = 0; i < this.vGrid.chunks.length; i++) {
                const vc = this.vGrid.chunks[i];
                if (nz > 1 && vc.z !== activeZ) continue;
                const slice = this.buffer.getChunkBuffer(i);
                let bg = this.shardedRasterBindGroups.get(i);
                if (!bg) { bg = this.makeRasterBindGroup(slice.buffer, slice.size, tex); this.shardedRasterBindGroups.set(i, bg); }
                u[0] = vc.localDimensions.nx; u[1] = vc.localDimensions.ny; u[2] = 1; u[3] = 1; u[8] = 0;
                this.device.queue.writeBuffer(this.rasterUniformBuffer, 0, u);
                runPass(bg, vc.localDimensions.nx, vc.localDimensions.ny, `raster_sharded_${i}`);
            }
            return;
        }

        if (!this.rasterBindGroup) this.rasterBindGroup = this.makeRasterBindGroup(this.buffer.gpuBuffer, this.buffer.gpuBuffer.size, tex);
        runPass(this.rasterBindGroup, dims.nx, dims.ny, 'raster_encoder');
    }

    public async render(canvas: HTMLCanvasElement, encoder?: GPUCommandEncoder): Promise<void> {
        const ctx = canvas.getContext('webgpu');
        if (!ctx) throw new Error('[GpuRenderer] Could not acquire WebGPU context.');
        const format = navigator.gpu.getPreferredCanvasFormat();
        if (!this.configuredCanvases.has(canvas)) {
            ctx.configure({ device: this.device, format, alphaMode: 'premultiplied' });
            this.configuredCanvases.add(canvas);
        }
        if (!this.renderPipeline) {
            this.renderPipeline = this.device.createRenderPipeline({
                label: 'blit_render_pipeline', layout: 'auto',
                vertex: { module: this.device.createShaderModule({ code: BLIT_VERT_WGSL }), entryPoint: 'main' },
                fragment: { module: this.device.createShaderModule({ code: BLIT_FRAG_WGSL }), entryPoint: 'main', targets: [{ format }] },
                primitive: { topology: 'triangle-strip' }
            });
        }
        if (!this.renderSampler) this.renderSampler = this.device.createSampler({ magFilter: 'linear', minFilter: 'linear' });

        const tex = this.buffer.gpuOutputTexture;
        if (!this.renderBindGroup || this.renderCachedTexture !== tex) {
            this.renderBindGroup = this.device.createBindGroup({
                layout: this.renderPipeline.getBindGroupLayout(0),
                entries: [{ binding: 0, resource: tex.createView() }, { binding: 1, resource: this.renderSampler }]
            });
            this.renderCachedTexture = tex;
        }

        const enc = encoder || this.device.createCommandEncoder({ label: 'render_encoder' });
        const pass = enc.beginRenderPass({
            colorAttachments: [{ view: ctx.getCurrentTexture().createView(), clearValue: { r: 0, g: 0, b: 0, a: 1 }, loadOp: 'clear', storeOp: 'store' }]
        });
        pass.setPipeline(this.renderPipeline);
        pass.setBindGroup(0, this.renderBindGroup);
        pass.draw(4);
        pass.end();
        if (!encoder) this.device.queue.submit([enc.finish()]);
    }

    public destroy(): void {
        this.rasterUniformBuffer?.destroy(); this.rasterUniformBuffer = null;
        this.lutBuffer?.destroy(); this.lutBuffer = null; this.hasCustomLut = false;
        this.rasterPipeline = null; this.rasterBindGroup = null; this.shardedRasterBindGroups.clear();
        this.rasterCachedBuffer = null; this.rasterCachedTexture = null;
        this.renderPipeline = null; this.renderSampler = null; this.renderBindGroup = null;
        this.renderCachedTexture = null; this.configuredCanvases = new WeakSet();
    }
}
