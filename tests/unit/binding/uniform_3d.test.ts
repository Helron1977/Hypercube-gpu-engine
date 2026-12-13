import { describe, it, expect, beforeEach } from 'vitest';
import { GpuCoreFactory } from '../../../src/core/GpuCoreFactory';
import { UniformStaging } from '../../../src/binding/UniformStaging';

describe('Binding Domain: 3D Uniform Staging', () => {
    let factory: GpuCoreFactory;

    beforeEach(() => {
        factory = new GpuCoreFactory();
    });

    it('should provide nz dimension in the uniform layout and staging buffer via directives', async () => {
        const source = `
            // @grid 10x20x30
            // @face dummy scalar
        `;

        const result = await factory.build('3DTest', source);
        const engine = result;
        const staging = engine.dispatcher.mapper.staging;
        const layout = staging.getLayout() as any;

        // Check if NZ property exists in layout
        expect(layout.NZ).toBeDefined();

        // Update staging and check buffer contents
        staging.updateStaging(0, [{ type: 'default', params: {} }], []);
        const u32 = staging.stagingBuffer!;

        expect(u32[layout.NX]).toBe(10);
        expect(u32[layout.NY]).toBe(20);
        expect(u32[layout.NZ]).toBe(30);

        engine.destroy();
    });
});
