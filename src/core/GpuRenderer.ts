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
    pad1: u32,
    pad2: u32,
    pad3: u32
};
@group(0) @binding(0) var<storage, read> data: array<f32>;
@group(0) @binding(1) var out: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> u: Uniforms;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= u.chunkNx * u.chunksX || id.y >= u.chunkNy * u.chunksY) { return; }

    let chunkX = id.x / u.chunkNx;
    let chunkY = id.y / u.chunkNy;
    let chunkId = chunkY * u.chunksX + chunkX;

    let localX = id.x % u.chunkNx;
    let localY = id.y % u.chunkNy;

    let idx = (chunkId * u.strideChunk) + u.faceOffset + (localY + u.ghosts) * u.strideRow + (localX + u.ghosts);
    let val = data[idx];

    var color = vec4f(0.0, 0.0, 0.0, 1.0);
    if (u.colormapType == 1u) {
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
 * Caches swapchain configuration and bind groups to eliminate per-frame allocations.
 */
export class GpuRenderer {
    private rasterPipeline: GPUComputePipeline | null = null;
    private rasterUniformBuffer: GPUBuffer | null = null;
    private rasterBindGroup: GPUBindGroup | null = null;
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

    public async rasterize(faceName: string, encoder?: GPUCommandEncoder): Promise<void> {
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

        const dims = this.vGrid.config.dimensions;
        const chunks = this.vGrid.config.chunks;
        const faceIndices = this.parityManager.getFaceIndices(faceName);
        const faceOffset = this.buffer.getFaceOffset(0, faceIdx, faceIndices.slotRead);
        const strideChunk = this.buffer.layout.strideChunkStandard;

        const cm = (this.vGrid.dataContract.colormap || 'default').toLowerCase();
        const colormapType = (cm === 'heatmap' || cm === 'inferno') ? 1
            : (cm === 'binary' || cm === 'threshold' || cm === 'highcontrast') ? 2
            : (cm === 'grayscale' || cm === 'mono') ? 3
            : 0;

        const chunkNx = Math.floor(dims.nx / (chunks?.x || 1));
        const chunkNy = Math.floor(dims.ny / (chunks?.y || 1));

        if (this.debug) {
            console.log(`[GpuRenderer] Rasterizing ${faceName}: Offset=${faceOffset}, Palette=${cm} (${colormapType}), Chunks=${chunks?.x}x${chunks?.y}`);
        }

        this.device.queue.writeBuffer(this.rasterUniformBuffer, 0, new Uint32Array([
            chunkNx, chunkNy, chunks?.x || 1, chunks?.y || 1,
            this.vGrid.dataContract.requirements.ghosts || 0,
            this.buffer.layout.strideRow,
            faceOffset, colormapType, strideChunk, 0, 0, 0
        ]));

        const outputTexture = this.buffer.gpuOutputTexture;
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
                    { binding: 2, resource: { buffer: this.rasterUniformBuffer, offset: 0, size: 64 } }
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
