import { describe, it, expect } from 'vitest';
import { GpuCoreFactory } from '../../src/core/GpuCoreFactory';
import { GpuEngine } from '../../src/core/GpuEngine';

describe('Hypercube Stress: VRAM Saturation (v7.7)', () => {

    it('should detect the VRAM plateau (Multi-Engine Stress)', async () => {
        const factory = new GpuCoreFactory();
        const engines: GpuEngine[] = [];
        let totalAllocatedMB = 0;
        const memoryPerEngineMB = (256 * 256 * 32) / (1024 * 1024); // ~2MB VRAM mirrored

        console.log(`--- Starting Multi-Engine Stress ---`);

        try {
            const source = `
                // @grid 256x256
                // @face f1 vector synced
                // @face f2 vector synced
                // @rule dummy fn main
                @compute @workgroup_size(1) fn main() {}
            `;

            for (let i = 0; i < 300; i++) {
                const engine = await factory.build('StressNode', source, {});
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

        const source = `
            // @grid 8192x8192
            // @face data vector synced
            // @rule compute fn main
            @compute @workgroup_size(1) fn main() {}
        `;

        console.log(`--- Starting OOM Stress (Massive Grid) ---`);
        let engine: GpuEngine | null = null;
        try {
            engine = await factory.build('TitanNode', source);
            console.log(`[SUCCESS] GPU handled massive buffer.`);
        } catch (e: any) {
            console.warn(`[OOM EXPECTED] Error caught: ${e.message}`);
        } finally {
            if (engine) engine.destroy();
        }
    });

});
