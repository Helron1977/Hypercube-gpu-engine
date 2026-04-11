import { describe, it } from 'vitest';
import { GpuCoreFactory } from '../../src/GpuCoreFactory';
import { HypercubeConfig, EngineDescriptor } from '../../src/types';

describe('Hypercube Stress: Sync Plateaus (v7.7)', () => {

    it('should measure CPU/GPU Sync Plateaus (Readback Latency)', async () => {
        const factory = new GpuCoreFactory();
        const sizes = [32, 64, 128, 256, 512, 1024, 2048]; // nx * ny (nz=1)
        
        console.log(`--- Starting Readback Latency Plateau Analysis ---`);
        console.log(`Size\t| Latency (ms)\t| MB Transferred`);

        for (const size of sizes) {
            const config: HypercubeConfig = {
                dimensions: { nx: size, ny: size, nz: 1 },
                chunks: { x: 1, y: 1 },
                boundaries: {},
                engine: "PlateauEngine",
                params: {}
            };

            const descriptor: EngineDescriptor = {
                name: "PlateauEngine",
                version: "1.0.0",
                faces: [{ name: "stress_data", type: "vector", isSynchronized: true }],
                rules: [{ type: "compute", source: "void main() {}", faces: ["stress_data"] }],
                requirements: { ghostCells: 0, pingPong: false }
            };

            const engine = await factory.build(config, descriptor);
            const dataSizeMB = (size * size * 16) / (1024 * 1024);

            const start = performance.now();
            await engine.io.readFace("stress_data", 0); 
            const end = performance.now();

            const latency = (end - start).toFixed(3);
            console.log(`${size}x${size}\t| ${latency} ms\t| ${dataSizeMB.toFixed(2)} MB`);
            
            engine.destroy();
        }
        console.log(`--- Plateau Analysis Completed ---`);
    });
});
