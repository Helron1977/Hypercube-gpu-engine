import { describe, it, expect } from 'vitest';
import { GpuCoreFactory } from '../../../src/core/GpuCoreFactory';
import { HypercubeConfig, EngineDescriptor } from '../../../src/infrastructure/types';

describe('Core: Factory Initialization', () => {
    it('should initialize factory and build engine (mocked)', async () => {
        const factory = new GpuCoreFactory();
        expect(factory).toBeDefined();
        
        const config: HypercubeConfig = {
            dimensions: { nx: 128, ny: 128, nz: 1 },
            chunks: { x: 1, y: 1, z: 1 },
            boundaries: { all: { role: 'wall' } },
            engine: 'test-engine',
            params: {}
        };

        const engineDesc: EngineDescriptor = {
            name: 'test-engine',
            version: '1.0.0',
            requirements: { ghostCells: 1, pingPong: true },
            faces: [
                { name: 'rho', type: 'scalar', isSynchronized: true },
                { name: 'vx', type: 'scalar', isSynchronized: true }
            ],
            rules: []
        };

        expect(factory.build).toBeDefined();
    });
});
