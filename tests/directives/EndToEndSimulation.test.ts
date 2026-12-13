import { describe, it, expect, beforeEach } from 'vitest';
import { GpuCoreFactory } from '../../src/core/GpuCoreFactory';
import { GpuEngine } from '../../src/core/GpuEngine';
import { IGpuContext } from '../../src/gpu/IGpuContext';

describe('End-to-End Sovereign Certification', () => {
    let context: IGpuContext;

    beforeEach(async () => {
        const adapter = await navigator.gpu.requestAdapter();
        const device = await adapter!.requestDevice();
        context = { device, isInitialized: true, debug: false } as any;
    });

    it('should execute a full "Identity" simulation (1x1)', async () => {
        const wgsl = `
            // @face u scalar sync
            // @grid 1x1
            
            fn main_fn() {
                write_u(0, 0, 123.0);
            }
            // @rule main fn main_fn
        `;

        // 1. Build Engine
        const engine = await GpuCoreFactory.build('Identity', wgsl, {}, true, context);
        expect(engine).toBeInstanceOf(GpuEngine);

        // 2. Seed Data
        const initialData = new Float32Array([10.0]);
        await engine.io.writeFace('u', initialData, undefined, true);

        // 3. Step 1 (Force Write 123.0)
        await engine.step();
        
        // Reading 'u' should give 123.0
        let dataPos1 = await engine.io.readFace('u');
        expect(dataPos1[0]).toBe(123.0);

        await engine.destroy();
    });

    it('should support multiple entries and workflow sequencing', async () => {
        const wgsl = `
            // @face u scalar sync
            // @grid 8x8
            
            fn init_fn() {
                write_u(x, y, 42.0);
            }
            // @rule init fn init_fn

            fn step_fn() {
                let v = read_u(x, y);
                write_u(x, y, v * 2.0);
            }
            // @rule step fn step_fn
        `;

        const engine = await GpuCoreFactory.build('MultiEntry', wgsl, {}, false, context);
        
        // Run init
        await engine.initialize('init');
        expect((await engine.io.readFace('u'))[0]).toBe(42.0);

        // Run step
        await engine.use({ 'step': wgsl });
        await engine.step();
        expect((await engine.io.readFace('u'))[0]).toBe(84.0);

        await engine.destroy();
    });
});
