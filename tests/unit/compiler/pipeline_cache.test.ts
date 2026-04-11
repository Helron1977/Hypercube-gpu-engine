import { describe, it, expect, beforeEach } from 'vitest';
import { PipelineCache } from '../../../src/compiler/PipelineCache';
import { GpuCoreFactory } from '../../../src/core/GpuCoreFactory';

describe('Compiler Domain: PipelineCache Hashing and Reuse Verification', () => {
    let factory: GpuCoreFactory;

    beforeEach(() => {
        factory = new GpuCoreFactory();
    });

    it('should reuse a pipeline for identical WGSL source in the new domain', async () => {
        const cache = new PipelineCache();
        const engine = await factory.build({ dimensions: { nx: 4, ny: 4, nz: 1 }, engine: "Test" } as any, { name: "Test", version: "1", requirements: { is3D: false } } as any);
        const device = (engine as any).context.device;

        const source = '@compute @workgroup_size(8, 8, 1) fn main() { }';
        const mockHeaderGen = () => ({ code: "// header", usesAtomics: false, usesGlobals: false });

        const p1 = await cache.getPipeline(device, 'TestRule', source, mockHeaderGen);
        const p2 = await cache.getPipeline(device, 'TestRule', source, mockHeaderGen);

        expect(p1.pipeline).toBe(p2.pipeline);
        engine.destroy();
    });
});
