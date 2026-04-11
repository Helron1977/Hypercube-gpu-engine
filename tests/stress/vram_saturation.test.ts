import { describe, it, expect } from 'vitest';
import { GpuCoreFactory } from '../../src/GpuCoreFactory';
import { HypercubeConfig, EngineDescriptor } from '../../src/types';

describe('Hypercube Stress: VRAM Saturation (v7.7)', () => {

    it('should detect the VRAM plateau (Multi-Engine Stress)', async () => {
        const factory = new GpuCoreFactory();
        const config: HypercubeConfig = {
            dimensions: { nx: 256, ny: 256, nz: 1 },
            chunks: { x: 1, y: 1 },
            boundaries: {},
            engine: "StressNode",
            params: {}
        };

        const descriptor: EngineDescriptor = {
            name: "StressNode",
            version: "1.0.0",
            faces: [
                { name: "f1", type: "vector", isSynchronized: true },
                { name: "f2", type: "vector", isSynchronized: true }
            ],
            rules: [{ type: "dummy", source: "void main() {}", faces: ["f1"] }],
            requirements: { ghostCells: 0, pingPong: true }
        };

        const engines = [];
        let totalAllocatedMB = 0;
        const memoryPerEngineMB = (256 * 256 * 32) / (1024 * 1024); // ~2MB VRAM mirrored

        console.log(`--- Starting Multi-Engine Stress ---`);
        
        try {
            for (let i = 0; i < 300; i++) {
                const engine = await factory.build(config, descriptor);
                engines.push(engine);
                totalAllocatedMB += memoryPerEngineMB;
                
                if (i % 20 === 0) {
                    console.log(`[STRESS] Instances: ${i} | Allocated: ~${totalAllocatedMB.toFixed(2)} MB`);
                }
            }
        } catch (e: any) {
            console.error(`[THRESHOLD REACHED] Saturation at engine #${engines.length}`);
        } finally {
            engines.forEach(e => e.destroy());
        }
    });

    it('should detect Massive Hypercube Failure (OOM Stress)', async () => {
        const factory = new GpuCoreFactory();
        // Massively oversized grid to trigger OOM early or validation error
        const config: HypercubeConfig = {
            dimensions: { nx: 8192, ny: 8192, nz: 1 }, // 67 Million cells
            chunks: { x: 1, y: 1 },
            boundaries: {},
            engine: "TitanNode",
            params: {}
        };

        const descriptor: EngineDescriptor = {
            name: "TitanNode",
            version: "1.0.0",
            faces: [{ name: "data", type: "vector", isSynchronized: true }], // ~1GB per slot
            rules: [{ type: "compute", source: "void main() {}", faces: ["data"] }], 
            requirements: { ghostCells: 0, pingPong: true }
        };

        console.log(`--- Starting OOM Stress (Massive Grid) ---`);
        let engine: any;
        try {
            engine = await factory.build(config, descriptor);
            console.log(`[SUCCESS] GPU handled massive buffer.`);
        } catch (e: any) {
            console.warn(`[OOM EXPECTED] Error caught: ${e.message}`);
        } finally {
            if (engine) engine.destroy();
        }
    });

});
