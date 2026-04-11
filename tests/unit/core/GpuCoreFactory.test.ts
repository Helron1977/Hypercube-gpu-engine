import { describe, it, expect, vi, beforeEach } from 'vitest';
import { GpuCoreFactory } from '../../../src/core/GpuCoreFactory';
import { HypercubeConfig, EngineDescriptor } from '../../../src/infrastructure/types';

describe('GpuCoreFactory: Engine Assembly', () => {

    const mockConfig: HypercubeConfig = {
        dimensions: { nx: 128, ny: 128, nz: 1 },
        chunks: { x: 1, y: 1, z: 1 },
        boundaries: { all: { role: 'wall' } },
        engine: 'TestEngine',
        params: {}
    };

    const mockEngine: EngineDescriptor = {
        name: 'TestEngine',
        version: '1.0.0',
        faces: [{ name: 'u', type: 'scalar', isSynchronized: true }],
        rules: [],
        requirements: { ghostCells: 1, pingPong: true }
    };

    beforeEach(() => {
        vi.clearAllMocks();
    });

    it('should build a GpuEngine with mock context', async () => {
        const factory = new GpuCoreFactory();
        const engine = await factory.build(mockConfig, mockEngine);

        expect(engine).toBeDefined();
        expect(engine.vGrid.dimensions.nx).toBe(128);
        expect(engine.vGrid.dataContract.name).toBe('TestEngine');
    });

    it('should throw error if manifest audit fails', async () => {
        const invalidConfig = { ...mockConfig, dimensions: { nx: 0, ny: 0, nz: 1 } };
        const factory = new GpuCoreFactory();

        await expect(factory.build(invalidConfig, mockEngine))
            .rejects.toThrow(/Manifest Audit failed/);
    });

    it('should load manifest from URL via fetch', async () => {
        const mockManifest = { config: mockConfig, engine: mockEngine };
        
        // Mock global fetch
        global.fetch = vi.fn().mockResolvedValue({
            json: async () => mockManifest
        });

        const factory = new GpuCoreFactory();
        const loaded = await factory.loadManifest('http://example.com/manifest.json');

        expect(loaded).toEqual(mockManifest);
        expect(fetch).toHaveBeenCalledWith('http://example.com/manifest.json');
    });
});
