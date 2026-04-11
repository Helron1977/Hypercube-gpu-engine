import { describe, it, expect, beforeEach } from 'vitest';
import { GpuCoreFactory } from '../../../src/core/GpuCoreFactory';
import { UniformStaging } from '../../../src/binding/UniformStaging';

describe('Binding Domain: UniformStaging Verification', () => {
    let factory: GpuCoreFactory;

    beforeEach(() => {
        factory = new GpuCoreFactory();
    });

    it('should handle parameter overrides in the new staging logic', async () => {
        const engine = await factory.build(
            { dimensions: { nx: 4, ny: 4, nz: 1 }, chunks: { x: 1, y: 1 }, boundaries: {}, engine: "Test", params: { speed: 1.0 } },
            { name: "Test", version: "1", faces: [], rules: [], requirements: { ghostCells: 1, pingPong: false } }
        );

        const manager = new UniformStaging(engine.vGrid, engine.buffer, (engine as any).parityManager);
        const layout = manager.getLayout();
        const pStart = layout.PARAMS_START;

        // Ensuring the rule array is not empty for the loop to run in updateStaging
        manager.updateStaging(0, [{ type: 'default', params: {} }], [], { speed: 42.0 });
        
        const f32 = new Float32Array(manager.stagingBuffer!.buffer);
        const speedIdx = manager.paramNames.indexOf('speed');
        expect(f32[pStart + speedIdx]).toBe(42.0);

        manager.destroy();
        engine.destroy();
    });
});
