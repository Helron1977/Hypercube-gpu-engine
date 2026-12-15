import { IVirtualGrid } from '../topology/VirtualGrid';
import { MasterBuffer } from '../memory/MasterBuffer';
import { ParityManager } from '../infrastructure/ParityManager';

const RASTERIZE_WGSL = `
struct Uniforms {
    chunkNx: u32, chunkNy: u32, chunksX: u32, chunksY: u32,
    ghostsAndFmt: u32, strideRow: u32, faceOffset: u32, colormapType: u32,
    strideChunk: u32, sliceZ: u32, sliceSize: u32, chunkNz: u32
};
@group(0) @binding(0) var<storage, read> data: array<f32>;
@group(0) @binding(1) var out: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> u: Uniforms;
@group(0) @binding(3) var<storage, read> lut: array<vec4f, 256>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let isSharded = u.strideChunk == 0u;
    let ghosts = u.ghostsAndFmt & 0xFFFFu;
    let fmt = u.ghostsAndFmt >> 16u;

    var localX: u32; var localY: u32; var chunkId: u32;
    var outX: u32; var outY: u32;
    if (isSharded) {
        if (id.x >= u.chunkNx || id.y >= u.chunkNy) { return; }
        localX = id.x; localY = id.y; chunkId = 0u;
        outX = u.chunksX + id.x; outY = u.chunksY + id.y;
    } else {
        if (id.x >= u.chunkNx * u.chunksX || id.y >= u.chunkNy * u.chunksY) { return; }
        let chunkX = id.x / u.chunkNx; let chunkY = id.y / u.chunkNy;
        let chunkZ = select(0u, u.sliceZ / max(1u, u.chunkNz), u.chunkNz > 1u);
        chunkId = (chunkZ * u.chunksY + chunkY) * u.chunksX + chunkX;
        localX = id.x % u.chunkNx; localY = id.y % u.chunkNy;
        outX = id.x; outY = id.y;
    }
    let localZ = select(0u, select(u.sliceZ % max(1u, u.chunkNz), u.sliceZ, isSharded), u.chunkNz > 1u || (isSharded && u.sliceSize > 0u));
    let zOff = select(0u, (localZ + ghosts) * u.sliceSize, u.sliceSize > 0u && (u.chunkNz > 1u || u.sliceZ > 0u));
    let raw = data[(chunkId * u.strideChunk) + u.faceOffset + zOff + (localY + ghosts) * u.strideRow + (localX + ghosts)];

    var val = raw;
    if (fmt == 1u) { val = unpack2x16float(bitcast<u32>(raw)).x; }
    else if (fmt == 2u) { val = unpack2x16float(bitcast<u32>(raw)).y; }
    else if (fmt == 3u) { val = f32(bitcast<u32>(raw)); }
    else if (fmt == 4u) { val = f32(bitcast<i32>(raw)); }

    var color = vec4f(0.0, 0.0, 0.0, 1.0);
    if (u.colormapType == 4u) { color = lut[u32(clamp(val, 0.0, 1.0) * 255.0)]; }
    else if (u.colormapType == 1u) { color = vec4f(clamp(val * 2.0, 0.0, 1.0), clamp(val * 2.0 - 0.5, 0.0, 1.0), clamp(val * 2.0 - 1.2, 0.0, 1.0), 1.0); }
    else if (u.colormapType == 2u) { color = mix(vec4f(0.02, 0.05, 0.1, 1.0), vec4f(0.0, 1.0, 0.4, 1.0), select(0.0, 1.0, val > 0.1)); }
    else if (u.colormapType == 3u) { let g = clamp(val, 0.0, 1.0); color = vec4f(g, g, g, 1.0); }
    else { let i = clamp(1.0 - val, 0.0, 1.0); color = vec4f(i * 0.2, i * 0.8, i, 1.0); }
    textureStore(out, vec2i(i32(outX), i32(outY)), color);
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
    private rasterUniformCapacity = 0;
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
        private readonly parityManager: ParityManager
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

    private makeRasterBindGroup(buf: GPUBuffer, offset: number, size: number, tex: GPUTexture, uniformOffset: number = 0): GPUBindGroup {
        return this.device.createBindGroup({
            layout: this.rasterPipeline!.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: buf, offset, size } },
                { binding: 1, resource: tex.createView() },
                { binding: 2, resource: { buffer: this.rasterUniformBuffer!, offset: uniformOffset, size: 64 } },
                { binding: 3, resource: { buffer: this.lutBuffer!, offset: 0, size: 4096 } }
            ]
        });
    }

    public async rasterize(faceName: string, encoder?: GPUCommandEncoder, options?: { sliceZ?: number; component?: number }): Promise<void> {
        const faces = this.vGrid.dataContract.getFaceMappings();
        const faceIdx = faces.findIndex(f => f.name === faceName);
        if (faceIdx === -1) throw new Error(`[GpuRenderer] Unknown face: '${faceName}'.`);

        if (!this.rasterPipeline) {
            this.rasterPipeline = this.device.createComputePipeline({
                label: 'rasterizer_pipeline', layout: 'auto',
                compute: { module: this.device.createShaderModule({ code: RASTERIZE_WGSL }), entryPoint: 'main' }
            });
        }
        const dims = this.vGrid.config.dimensions;
        const chunks = this.vGrid.config.chunks;
        const cx = chunks?.x || 1, cy = chunks?.y || 1, cz = chunks?.z || 1;
        const nz = dims.nz || 1;
        const hasUnevenChunks = this.vGrid.chunks.length > 1 && (dims.nx % cx !== 0 || dims.ny % cy !== 0 || (nz > 1 && nz % cz !== 0));
        const usePerChunk = this.buffer.storageMode === 'sharded' || hasUnevenChunks;
        const neededUniformBytes = usePerChunk ? Math.max(1, this.vGrid.chunks.length) * 256 : 64;
        if (!this.rasterUniformBuffer || this.rasterUniformCapacity < neededUniformBytes) {
            this.rasterUniformBuffer?.destroy();
            this.rasterUniformBuffer = this.device.createBuffer({ size: neededUniformBytes, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: 'raster_uniform_buffer' });
            this.rasterUniformCapacity = neededUniformBytes;
            this.shardedRasterBindGroups.clear();
            this.rasterBindGroup = null;
        }
        this.ensureLutBuffer();

        const fm = faces[faceIdx];
        const reqComp = options?.component ?? 0;

        let storageComp = 0;
        let dataFmt = 0; // 0=f32, 1=f16_lo, 2=f16_hi, 3=u32, 4=i32
        if (fm.type === 'f16' || fm.type === 'f16x2') {
            dataFmt = (reqComp & 1) === 1 ? 2 : 1;
        } else if (fm.type === 'f16x4') {
            storageComp = Math.min(1, reqComp >> 1);
            dataFmt = (reqComp & 1) === 1 ? 2 : 1;
        } else if (fm.type === 'u32') {
            dataFmt = 3;
        } else if (fm.type === 'i32') {
            dataFmt = 4;
        } else {
            storageComp = Math.max(0, Math.min(reqComp, (fm.numComponents || 1) - 1));
        }

        const faceOffset = this.buffer.getFaceOffset(0, faceIdx, this.parityManager.getFaceIndices(faceName).slotRead) + storageComp * this.buffer.layout.strideFace;
        const cm = (this.vGrid.dataContract.colormap || 'default').toLowerCase();
        const colormapType = this.hasCustomLut ? 4
            : (cm === 'heatmap' || cm === 'inferno') ? 1
            : (cm === 'binary' || cm === 'threshold' || cm === 'highcontrast') ? 2
            : (cm === 'grayscale' || cm === 'mono') ? 3 : 0;

        const chunkNz = nz > 1 ? Math.floor(nz / cz) : 1;
        const sliceZ = nz > 1 ? Math.max(0, Math.min(options?.sliceZ ?? 0, nz - 1)) : 0;
        const ghosts = this.vGrid.dataContract.requirements.ghosts || 0;
        const ghostsAndFmt = (ghosts & 0xFFFF) | ((dataFmt & 0xFFFF) << 16);

        const tex = this.buffer.gpuOutputTexture;
        const stale = this.rasterCachedBuffer !== this.buffer.gpuBuffer || this.rasterCachedTexture !== tex;
        if (stale) {
            this.shardedRasterBindGroups.clear();
            this.rasterBindGroup = null;
            this.rasterCachedBuffer = this.buffer.gpuBuffer;
            this.rasterCachedTexture = tex;
        }

        const u = this.rasterUniformData;
        u[4] = ghostsAndFmt; u[5] = this.buffer.layout.strideRow;
        u[6] = faceOffset; u[7] = colormapType;
        u[9] = sliceZ; u[10] = nz > 1 ? this.buffer.layout.sliceSize : 0; u[11] = chunkNz;

        if (usePerChunk) {
            const enc = encoder || this.device.createCommandEncoder({ label: 'raster_per_chunk_encoder' });
            const pass = enc.beginComputePass();
            pass.setPipeline(this.rasterPipeline);
            for (let i = 0; i < this.vGrid.chunks.length; i++) {
                const vc = this.vGrid.chunks[i];
                const origin = this.vGrid.getChunkOrigin(vc);
                const lnz = vc.localDimensions.nz || 1;
                if (nz > 1 && (sliceZ < origin.z || sliceZ >= origin.z + lnz)) continue;
                const slice = this.buffer.getChunkBuffer(i);
                const uOff = i * 256;
                let bg = this.shardedRasterBindGroups.get(i);
                if (!bg) { bg = this.makeRasterBindGroup(slice.buffer, slice.offset, slice.size, tex, uOff); this.shardedRasterBindGroups.set(i, bg); }
                u[0] = vc.localDimensions.nx; u[1] = vc.localDimensions.ny; u[2] = origin.x; u[3] = origin.y;
                u[8] = 0;
                u[9] = nz > 1 ? (sliceZ - origin.z) : 0;
                u[11] = lnz;
                this.device.queue.writeBuffer(this.rasterUniformBuffer, uOff, new Uint32Array(u));
                pass.setBindGroup(0, bg);
                pass.dispatchWorkgroups(Math.ceil(vc.localDimensions.nx / 8), Math.ceil(vc.localDimensions.ny / 8));
            }
            pass.end();
            if (!encoder) this.device.queue.submit([enc.finish()]);
            return;
        }

        u[0] = Math.floor(dims.nx / cx); u[1] = Math.floor(dims.ny / cy); u[2] = cx; u[3] = cy;
        u[8] = this.buffer.layout.strideChunkStandard;
        this.device.queue.writeBuffer(this.rasterUniformBuffer, 0, u);
        if (!this.rasterBindGroup) this.rasterBindGroup = this.makeRasterBindGroup(this.buffer.gpuBuffer, 0, this.buffer.gpuBuffer.size, tex, 0);

        const enc = encoder || this.device.createCommandEncoder({ label: 'raster_encoder' });
        const pass = enc.beginComputePass();
        pass.setPipeline(this.rasterPipeline);
        pass.setBindGroup(0, this.rasterBindGroup);
        pass.dispatchWorkgroups(Math.ceil(dims.nx / 8), Math.ceil(dims.ny / 8));
        pass.end();
        if (!encoder) this.device.queue.submit([enc.finish()]);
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
        this.rasterUniformBuffer?.destroy(); this.rasterUniformBuffer = null; this.rasterUniformCapacity = 0;
        this.lutBuffer?.destroy(); this.lutBuffer = null; this.hasCustomLut = false;
        this.rasterPipeline = null; this.rasterBindGroup = null; this.shardedRasterBindGroups.clear();
        this.rasterCachedBuffer = null; this.rasterCachedTexture = null;
        this.renderPipeline = null; this.renderSampler = null; this.renderBindGroup = null;
        this.renderCachedTexture = null; this.configuredCanvases = new WeakSet();
    }
}
