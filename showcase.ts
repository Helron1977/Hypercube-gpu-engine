import { GpuCoreFactory } from "./src/core/GpuCoreFactory";
import { ObjectRasterizer } from "./src/rasterization/ObjectRasterizer";
import { VirtualObject } from "./src/infrastructure/types";

/**
 * Hypercube V7 - Thermal Diffusion Showcase
 * Use VirtualObjects for mouse interaction.
 */
async function init() {
    const status = document.getElementById('status')!;
    const canvas = document.getElementById('sim-canvas') as HTMLCanvasElement;
    const ctx = canvas.getContext('2d')!;
    const imgData = ctx.createImageData(canvas.width, canvas.height);

    // Init Factory
    const factory = new GpuCoreFactory();
    const manifest = await factory.loadManifest('/src/manifests/thermal_diffusion.json');
    
    // Scale up grid for performance validation
    manifest.config.dimensions = { nx: 512, ny: 512, nz: 1 };
    
    const engine = await factory.build(manifest.config, manifest.engine);

    // Load kernelThermalDiffusion
    const kernelSource = await (await fetch('/src/kernels/thermal_diffusion.wgsl')).text();
    await engine.use({ 'Diffusion': kernelSource });

    // Init Object
    const mouseSource: VirtualObject = {
        id: 'mouse_crayon',
        type: 'circle',
        position: { x: -100, y: -100 },
        dimensions: { w: 8, h: 8 },
        properties: { 'temperature': 1.0 },
        rasterMode: 'replace',
        isBaked: true
    };

    // Object in grid
    if (!engine.vGrid.config.objects) engine.vGrid.config.objects = [];
    engine.vGrid.config.objects.push(mouseSource);

    const rasterizer = new ObjectRasterizer(engine.parityManager);

    // Mouse interaction
    let isDrawing = false;
    const updateMouse = (e: MouseEvent) => {
        const rect = canvas.getBoundingClientRect();
        mouseSource.position.x = ((e.clientX - rect.left) / rect.width) * canvas.width;
        mouseSource.position.y = ((e.clientY - rect.top) / rect.height) * canvas.height;
    };

    canvas.addEventListener('mousedown', (e) => { isDrawing = true; updateMouse(e); });
    window.addEventListener('mouseup', () => { isDrawing = false; });
    canvas.addEventListener('mousemove', (e) => { if (isDrawing) updateMouse(e); });

    let isBenchmarking = false;
    document.getElementById('btn-perf')!.addEventListener('click', async () => {
        if (isBenchmarking) return;
        isBenchmarking = true;
        status.innerText = 'BENCHMARKING... WAIT';
        
        // Warmup
        await engine.step(20);
        await engine.dispatcher.device.queue.onSubmittedWorkDone();
        
        const iterations = 100;
        const start = performance.now();
        
        for (let i = 0; i < iterations; i++) {
            await engine.step(1);
        }
        
        await engine.dispatcher.device.queue.onSubmittedWorkDone();
        const end = performance.now();
        
        const avgMs = (end - start) / iterations;
        const totalCells = engine.vGrid.dimensions.nx * engine.vGrid.dimensions.ny * engine.vGrid.dimensions.nz;
        const throughput = (totalCells / (avgMs / 1000)) / 1e6;
        
        status.innerText = `${avgMs.toFixed(3)} ms/step | ${throughput.toFixed(1)} MLUPS`;
        isBenchmarking = false;
    });

    status.innerText = 'SIMULATION READY (512x512)';

    // Loop
    async function loop() {
        // Interaction
        if (isDrawing) {
            // You write now to enabled the next step to read the object and compute the next step
            rasterizer.rasterizeChunk(engine.vGrid.chunks[0], engine.vGrid, engine.buffer, 0, 'read');
            engine.io.syncToDevice();
        }

        // Compute
        if (!isBenchmarking) {
            await engine.step(1);
        }

        // Render
        const temperature = await engine.io.readFace('temperature');

        for (let i = 0; i < temperature.length; i++) {
            const v = temperature[i];
            const p = i * 4;

            // Colormap "Heat" (Red -> Yellow -> White)
            imgData.data[p + 0] = Math.min(255, v * 255 * 3);
            imgData.data[p + 1] = Math.min(255, v * 255 * 1.2);
            imgData.data[p + 2] = Math.min(255, v * 255 * 0.5);
            imgData.data[p + 3] = 255;
        }

        ctx.putImageData(imgData, 0, 0);
        requestAnimationFrame(loop);
    }

    loop();
}

init().catch(e => {
    document.getElementById('status')!.innerText = 'ERROR : ' + e.message;
    console.error(e);
});
