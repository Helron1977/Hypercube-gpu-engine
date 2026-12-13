import { IVirtualGrid } from '../topology/GridAbstractions';
import { MasterBuffer } from '../memory/MasterBuffer';
import { ParityManager } from '../infrastructure/ParityManager';

const RASTERIZE_WGSL = `
struct Uniforms {
    chunkNx: u32,
    chunkNy: u32,
    chunksX: u32,
    chunksY: u32,
    ghosts: u32,
    strideRow: u32,
    faceOffset: u32,
    colormapType: u32,
    strideChunk: u32,
    sliceZ: u32,
    sliceSize: u32,
    chunkNz: u32
};
@group(0) @binding(0) var<storage, read> data: array<f32>;
@group(0) @binding(1) var out: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> u: Uniforms;
@group(0) @binding(3) var<storage, read> lut: array<vec4f, 256>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= u.chunkNx * u.chunksX || id.y >= u.chunkNy * u.chunksY) { return; }

    let chunkX = id.x / u.chunkNx;
    let chunkY = id.y / u.chunkNy;
    let chunkZ = select(0u, u.sliceZ / max(1u, u.chunkNz), u.chunkNz > 1u);
    let chunkId = (chunkZ * u.chunksY + chunkY) * u.chunksX + chunkX;

    let localX = id.x % u.chunkNx;
    let localY = id.y % u.chunkNy;
    let localZ = select(0u, u.sliceZ % max(1u, u.chunkNz), u.chunkNz > 1u);
    let zOff = select(0u, (localZ + u.ghosts) * u.sliceSize, u.sliceSize > 0u && (u.chunkNz > 1u || u.sliceZ > 0u));

    let idx = (chunkId * u.strideChunk) + u.faceOffset + zOff + (localY + u.ghosts) * u.strideRow + (localX + u.ghosts);
    let val = data[idx];

    var color = vec4f(0.0, 0.0, 0.0, 1.0);
    if (u.colormapType == 4u) {
        // Custom 256-entry 1D RGBA LUT
        let lutIdx = u32(clamp(val, 0.0, 1.0) * 255.0);
        color = lut[lutIdx];
    } else if (u.colormapType == 1u) {
        // Heatmap palette
        color = vec4f(clamp(val * 2.0, 0.0, 1.0), clamp(val * 2.0 - 0.5, 0.0, 1.0), clamp(val * 2.0 - 1.2, 0.0, 1.0), 1.0);
    } else if (u.colormapType == 2u) {
        // High-contrast binary threshold palette
        let is_active = select(0.0, 1.0, val > 0.1);
        let baseColor = vec4f(0.02, 0.05, 0.1, 1.0);
        let highColor = vec4f(0.0, 1.0, 0.4, 1.0);
        color = mix(baseColor, highColor, is_active);
    } else if (u.colormapType == 3u) {
        // Linear grayscale palette
        let g = clamp(val, 0.0, 1.0);
        color = vec4f(g, g, g, 1.0);
    } else {
        // Default cyan scalar gradient
        let intensity = clamp(1.0 - val, 0.0, 1.0);
        color = vec4f(intensity * 0.2, intensity * 0.8, intensity, 1.0);
    }

    textureStore(out, vec2i(i32(id.x), i32(id.y)), color);
}
`;

const BLIT_VERTEX_WGSL = `
struct VertexOutput {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
}

@vertex
fn main(@builtin(vertex_index) VertexIndex: u32) -> VertexOutput {
    var pos = array<vec2f, 4>(
        vec2f(-1.0,  1.0), vec2f( 1.0,  1.0),
        vec2f(-1.0, -1.0), vec2f( 1.0, -1.0)
    );
    var uvs = array<vec2f, 4>(
        vec2f(0.0, 0.0), vec2f(1.0, 0.0),
        vec2f(0.0, 1.0), vec2f(1.0, 1.0)
    );
    var out: VertexOutput;
    out.pos = vec4f(pos[VertexIndex], 0.0, 1.0);
    out.uv = uvs[VertexIndex];
    return out;
}
`;

const BLIT_FRAGMENT_WGSL = `
@group(0) @binding(0) var t: texture_2d<f32>;
@group(0) @binding(1) var s: sampler;
@fragment
fn main(@location(0) uv: vec2f) -> @location(0) vec4f {
    return textureSample(t, s, uv);
}
`;

/**
 * GpuRenderer
 * Zero-copy GPU-to-Canvas rasterizer and fullscreen blit presenter.
 * Reuses a pre-allocated uniform TypedArray (zero per-frame GC), caches bind groups
 * and canvas configuration, and supports custom 256-entry 1D RGBA LUT colormaps.
 */
export class GpuRenderer {
    private rasterPipeline: GPUComputePipeline | null = null;
    private rasterUniformBuffer: GPUBuffer | null = null;
    private readonly rasterUniformData = new Uint32Array(12);
    private lutBuffer: GPUBuffer | null = null;
    private readonly lutFloatData = new Float32Array(256 * 4);
    private hasCustomLut: boolean = false;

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

    /**
     * Uploads a custom 256-entry RGBA (1024 bytes, 0..255) 1D lookup table for field visualization.
     */
    public setColorLut(rgba256: Uint8Array): void {
        if (rgba256.length !== 256 * 4) {
            throw new Error(`[GpuRenderer] setColorLut expects 1024 bytes (256 RGBA entries), got ${rgba256.length}.`);
        }

        this.ensureLutBuffer();
        for (let i = 0; i < 1024; i++) {
            this.lutFloatData[i] = rgba256[i] / 255.0;
        }
        this.device.queue.writeBuffer(this.lutBuffer!, 0, this.lutFloatData);
        this.hasCustomLut = true;
    }

    private ensureLutBuffer(): void {
        if (!this.lutBuffer) {
            this.lutBuffer = this.device.createBuffer({
                size: 256 * 4 * 4, // 256 * vec4<f32> = 4096 bytes
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
                label: 'raster_lut_buffer'
            });
        }
    }

    public async rasterize(
        faceName: string,
        encoder?: GPUCommandEncoder,
        options?: { sliceZ?: number; component?: number }
    ): Promise<void> {
        const faces = this.vGrid.dataContract.getFaceMappings();
        const faceIdx = faces.findIndex(f => f.name === faceName);
        if (faceIdx === -1) return;

        if (!this.rasterPipeline) {
            this.rasterPipeline = this.device.createComputePipeline({
                label: 'rasterizer_pipeline',
                layout: 'auto',
                compute: {
                    module: this.device.createShaderModule({ code: RASTERIZE_WGSL }),
                    entryPoint: 'main'
                }
            });
        }

        if (!this.rasterUniformBuffer) {
            this.rasterUniformBuffer = this.device.createBuffer({
                size: 64,
                usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
                label: 'raster_uniform_buffer'
            });
        }

        this.ensureLutBuffer();

        const dims = this.vGrid.config.dimensions;
        const chunks = this.vGrid.config.chunks;
        const faceMapping = faces[faceIdx];
        const comp = Math.max(0, Math.min(options?.component ?? 0, (faceMapping.numComponents || 1) - 1));
        const faceIndices = this.parityManager.getFaceIndices(faceName);
        const faceOffset = this.buffer.getFaceOffset(0, faceIdx, faceIndices.slotRead) + comp * this.buffer.layout.strideFace;
        const strideChunk = this.buffer.layout.strideChunkStandard;

        let colormapType: number;
        if (this.hasCustomLut) {
            colormapType = 4;
        } else {
            const cm = (this.vGrid.dataContract.colormap || 'default').toLowerCase();
            colormapType = (cm === 'heatmap' || cm === 'inferno') ? 1
                : (cm === 'binary' || cm === 'threshold' || cm === 'highcontrast') ? 2
                : (cm === 'grayscale' || cm === 'mono') ? 3
                : 0;
        }

        const chunksX = chunks?.x || 1;
        const chunksY = chunks?.y || 1;
        const chunksZ = chunks?.z || 1;
        const chunkNx = Math.floor(dims.nx / chunksX);
        const chunkNy = Math.floor(dims.ny / chunksY);
        const nz = dims.nz || 1;
        const chunkNz = nz > 1 ? Math.floor(nz / chunksZ) : 1;
        const sliceZ = nz > 1 ? Math.max(0, Math.min(options?.sliceZ ?? 0, nz - 1)) : 0;
        const sliceSize = nz > 1 ? this.buffer.layout.sliceSize : 0;

        if (this.debug) {
            console.log(`[GpuRenderer] Rasterizing ${faceName}[c=${comp}, z=${sliceZ}]: Offset=${faceOffset}, Palette=${colormapType}, Chunks=${chunksX}x${chunksY}x${chunksZ}`);
        }

        const u = this.rasterUniformData;
        u[0] = chunkNx;
        u[1] = chunkNy;
        u[2] = chunksX;
        u[3] = chunksY;
        u[4] = this.vGrid.dataContract.requirements.ghosts || 0;
        u[5] = this.buffer.layout.strideRow;
        u[6] = faceOffset;
        u[7] = colormapType;
        u[8] = strideChunk;
        u[9] = sliceZ;
        u[10] = sliceSize;
        u[11] = chunkNz;

        this.device.queue.writeBuffer(this.rasterUniformBuffer, 0, u);

        const outputTexture = this.buffer.gpuOutputTexture;
        if (this.buffer.storageMode === 'sharded') {
            if (this.rasterCachedBuffer !== this.buffer.gpuBuffer || this.rasterCachedTexture !== outputTexture) {
                this.shardedRasterBindGroups.clear();
                this.rasterCachedBuffer = this.buffer.gpuBuffer;
                this.rasterCachedTexture = outputTexture;
            }
            const activeChunkZ = nz > 1 ? Math.floor(sliceZ / Math.max(1, chunkNz)) : 0;
            for (let i = 0; i < this.vGrid.chunks.length; i++) {
                const vc = this.vGrid.chunks[i];
                if (nz > 1 && vc.z !== activeChunkZ) continue;
                const slice = this.buffer.getChunkBuffer(i);
                let bg = this.shardedRasterBindGroups.get(i);
                if (!bg) {
                    bg = this.device.createBindGroup({
                        layout: this.rasterPipeline.getBindGroupLayout(0),
                        entries: [
                            { binding: 0, resource: { buffer: slice.buffer, offset: 0, size: slice.size } },
                            { binding: 1, resource: outputTexture.createView() },
                            { binding: 2, resource: { buffer: this.rasterUniformBuffer, offset: 0, size: 64 } },
                            { binding: 3, resource: { buffer: this.lutBuffer!, offset: 0, size: 256 * 4 * 4 } }
                        ]
                    });
                    this.shardedRasterBindGroups.set(i, bg);
                }
                u[0] = vc.localDimensions.nx;
                u[1] = vc.localDimensions.ny;
                u[2] = 1;
                u[3] = 1;
                u[8] = 0;
                this.device.queue.writeBuffer(this.rasterUniformBuffer, 0, u);
                const enc = encoder || this.device.createCommandEncoder({ label: `raster_sharded_${i}` });
                const pass = enc.beginComputePass();
                pass.setPipeline(this.rasterPipeline);
                pass.setBindGroup(0, bg);
                pass.dispatchWorkgroups(Math.ceil(vc.localDimensions.nx / 8), Math.ceil(vc.localDimensions.ny / 8));
                pass.end();
                if (!encoder) this.device.queue.submit([enc.finish()]);
            }
            return;
        }

        if (!this.rasterBindGroup || this.rasterCachedBuffer !== this.buffer.gpuBuffer || this.rasterCachedTexture !== outputTexture) {
            this.rasterBindGroup = this.device.createBindGroup({
                layout: this.rasterPipeline.getBindGroupLayout(0),
                entries: [
                    {
                        binding: 0,
                        resource: {
                            buffer: this.buffer.gpuBuffer,
                            offset: 0,
                            size: this.buffer.gpuBuffer.size
                        }
                    },
                    { binding: 1, resource: outputTexture.createView() },
                    { binding: 2, resource: { buffer: this.rasterUniformBuffer, offset: 0, size: 64 } },
                    { binding: 3, resource: { buffer: this.lutBuffer!, offset: 0, size: 256 * 4 * 4 } }
                ]
            });
            this.rasterCachedBuffer = this.buffer.gpuBuffer;
            this.rasterCachedTexture = outputTexture;
        }

        const commandEncoder = encoder || this.device.createCommandEncoder({ label: 'raster_encoder' });
        const pass = commandEncoder.beginComputePass();
        pass.setPipeline(this.rasterPipeline);
        pass.setBindGroup(0, this.rasterBindGroup);
        pass.dispatchWorkgroups(Math.ceil(dims.nx / 8), Math.ceil(dims.ny / 8));
        pass.end();
        if (!encoder) this.device.queue.submit([commandEncoder.finish()]);
    }

    public async render(canvas: HTMLCanvasElement, encoder?: GPUCommandEncoder): Promise<void> {
        const context = canvas.getContext('webgpu');
        if (!context) {
            throw new Error(
                "[GpuRenderer] Could not acquire WebGPU context. " +
                "Ensure the canvas is not already used with a '2d' or 'webgl' context, " +
                "and that your browser supports WebGPU presentation."
            );
        }

        const presentationFormat = navigator.gpu.getPreferredCanvasFormat();
        if (!this.configuredCanvases.has(canvas)) {
            context.configure({ device: this.device, format: presentationFormat, alphaMode: 'premultiplied' });
            this.configuredCanvases.add(canvas);
        }

        if (!this.renderPipeline) {
            this.renderPipeline = this.device.createRenderPipeline({
                label: 'blit_render_pipeline',
                layout: 'auto',
                vertex: {
                    module: this.device.createShaderModule({ code: BLIT_VERTEX_WGSL }),
                    entryPoint: 'main'
                },
                fragment: {
                    module: this.device.createShaderModule({ code: BLIT_FRAGMENT_WGSL }),
                    entryPoint: 'main',
                    targets: [{ format: presentationFormat }]
                },
                primitive: { topology: 'triangle-strip' }
            });
        }

        if (!this.renderSampler) {
            this.renderSampler = this.device.createSampler({
                magFilter: 'linear',
                minFilter: 'linear'
            });
        }

        const outputTexture = this.buffer.gpuOutputTexture;
        if (!this.renderBindGroup || this.renderCachedTexture !== outputTexture) {
            this.renderBindGroup = this.device.createBindGroup({
                layout: this.renderPipeline.getBindGroupLayout(0),
                entries: [
                    { binding: 0, resource: outputTexture.createView() },
                    { binding: 1, resource: this.renderSampler }
                ]
            });
            this.renderCachedTexture = outputTexture;
        }

        const commandEncoder = encoder || this.device.createCommandEncoder({ label: 'render_encoder' });
        const passEncoder = commandEncoder.beginRenderPass({
            colorAttachments: [{
                view: context.getCurrentTexture().createView(),
                clearValue: { r: 0, g: 0, b: 0, a: 1 },
                loadOp: 'clear',
                storeOp: 'store'
            }]
        });

        passEncoder.setPipeline(this.renderPipeline);
        passEncoder.setBindGroup(0, this.renderBindGroup);
        passEncoder.draw(4);
        passEncoder.end();
        if (!encoder) this.device.queue.submit([commandEncoder.finish()]);
    }

    public destroy(): void {
        this.rasterUniformBuffer?.destroy();
        this.rasterUniformBuffer = null;
        this.lutBuffer?.destroy();
        this.lutBuffer = null;
        this.hasCustomLut = false;
        this.rasterPipeline = null;
        this.rasterBindGroup = null;
        this.rasterCachedBuffer = null;
        this.rasterCachedTexture = null;
        this.renderPipeline = null;
        this.renderSampler = null;
        this.renderBindGroup = null;
        this.renderCachedTexture = null;
        this.configuredCanvases = new WeakSet();
    }
}
