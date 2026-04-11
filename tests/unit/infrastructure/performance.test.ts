import { describe, it, expect } from 'vitest';
import { GpuDispatcher } from '../../../src/core/GpuDispatcher';
import { HypercubeGPUContext } from '../../../src/gpu/HypercubeGPUContext';
import { VirtualGrid } from '../../../src/topology/VirtualGrid';
import { UniformStaging } from '../../../src/binding/UniformStaging';
import { TopologicalMapper } from '../../../src/binding/TopologicalMapper';
import { ParityManager } from '../../../src/infrastructure/ParityManager';
import * as fs from 'fs';

describe('Hardware: Throughput Benchmarking', () => {
    // Real GPU benchmarking if available, else skip
    
    it('should benchmark 64-chunk LBM dispatch on real GPU', async () => {
        const context = new HypercubeGPUContext();
        
        if (typeof navigator === 'undefined' || !navigator.gpu) {
            console.warn('SKIPPED: Real WebGPU is not available (navigator.gpu missing). Skipping performance benchmark.');
            expect(true).toBe(true);
            return;
        }

        const adapter = await navigator.gpu.requestAdapter();
        if (!adapter) {
            console.warn('SKIPPED: Real WebGPU adapter not found.');
            expect(true).toBe(true);
            return;
        }
        
        const device = await adapter.requestDevice();
        await context.initialize(device);

        const config = { 
            dimensions: { nx: 256, ny: 256, nz: 128 },
            chunks: { x: 4, y: 4, z: 4 },
        };
        const descriptor = {
            name: 'perf-test',
            requirements: { ghostCells: 1 },
            faces: [{ name: 'a', isSynchronized: true }],
            rules: [{ type: 'Lbm3DCore', faces: { f0: 'a' }, params: {} }]
        };

        const vGrid = new VirtualGrid(config as any, descriptor as any);
        // Create actual buffers to test real memory bandwidth
        const strideFace = config.dimensions.nx * config.dimensions.ny * config.dimensions.nz;
        const gpuBuffer = device.createBuffer({
            size: strideFace * 4 * 19, // float32 * 19 pops
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
        });

        const mockMB = { 
            gpuBuffer: gpuBuffer, 
            strideFace: strideFace, 
            totalSlotsPerChunk: 2,
            layout: { totalStandardSlotsPerChunk: 2 },
            byteOffset: 0,
            atomicOffset: 0,
            globalOffset: 0,
            getDimensions: () => config.dimensions
        } as any;
        const mockParity = new ParityManager(vGrid.dataContract);

        const staging = new UniformStaging(vGrid as any, mockMB, mockParity, context);
        const mapper = new TopologicalMapper(device, mockMB, staging);
        const dispatcher = new GpuDispatcher(vGrid as any, mockMB, mapper, mockParity, context);
        
        // WARMUP PHASE
        for(let j = 0; j < 2; j++) {
            await dispatcher.dispatch(0, { 'Lbm3DCore': 'source' });
        }
        await device.queue.onSubmittedWorkDone();

        // BENCHMARK PHASE
        const start = performance.now();
        const iterations = 10; 
        
        for(let i = 0; i < iterations; i++) {
            await dispatcher.dispatch(0, { 'Lbm3DCore': 'source' });
        }
        
        // Wait for queue to finish
        await device.queue.onSubmittedWorkDone();
        
        const end = performance.now();
        const avgMs = (end - start) / iterations;
        const totalCells = config.dimensions.nx * config.dimensions.ny * config.dimensions.nz;
        const throughput = (totalCells / (avgMs / 1000)) / 1e6; // MLUPS

        const log = `Performance Metrics (GPU):\n` +
                    `Grid Size: ${config.dimensions.nx}x${config.dimensions.ny}x${config.dimensions.nz} (${totalCells} cells)\n` +
                    `Chunks: 64\n` +
                    `Avg Dispatch Latency: ${avgMs.toFixed(3)} ms\n` +
                    `Estimated Throughput: ${throughput.toFixed(2)} MLUPS\n`;
        
        console.log(log);
        fs.appendFileSync('perf_log.txt', log + '\n');
        
        gpuBuffer.destroy();
        device.destroy();
        
        expect(avgMs).toBeDefined(); 
    });
});
