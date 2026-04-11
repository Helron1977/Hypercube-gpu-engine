import { describe, it, expect, vi, beforeEach } from 'vitest';
import { createSimulation, linkSimulation } from '../../../src/core/createSimulation';
import { HypercubeManifest } from '../../../src/infrastructure/types';
import { ManifestValidator } from '../../../src/infrastructure/builders/ManifestValidator';
import { SharedMasterBuffer } from '../../../src/memory/SharedMasterBuffer';

describe('createSimulation: Initialization Flows', () => {

    const completeManifest: HypercubeManifest = {
        name: 'Full Simulation',
        version: '1.0.0',
        engine: {
            name: 'GenericEngine',
            version: '1.0.0',
            faces: [{ name: 'u', type: 'scalar', isSynchronized: true }],
            rules: [],
            requirements: { ghostCells: 1, pingPong: true }
        },
        config: {
            dimensions: { nx: 128, ny: 128, nz: 1 },
            chunks: { x: 1, y: 1, z: 1 },
            boundaries: { all: { role: 'wall' } },
            engine: 'GenericEngine',
            params: {}
        }
    };

    beforeEach(() => {
        vi.clearAllMocks();
    });

    it('should create an engine instance with validation', async () => {
        const spyValidate = vi.spyOn(ManifestValidator, 'validate');
        
        const engine = await createSimulation(completeManifest);
        
        expect(spyValidate).toHaveBeenCalledWith(completeManifest);
        expect(engine).toBeDefined();
        expect(engine.vGrid.dataContract.name).toBe('GenericEngine');
    });

    it('should link simulation to shared buffer with offset allocation', async () => {
        const mockShared = {
            context: {
                device: {
                    createBuffer: (desc: any) => ({ size: desc.size, usage: desc.usage, destroy: () => {} }),
                    queue: { writeBuffer: vi.fn(), submit: vi.fn() },
                    limits: { minUniformBufferOffsetAlignment: 256 },
                    destroy: vi.fn()
                },
                isInitialized: true,
                initialize: vi.fn()
            },
            gpuBuffer: { id: 'shared-gpu-buffer' },
            gpuAtomicBuffer: { id: 'shared-atomic-buffer' },
            gpuGlobalBuffer: { id: 'shared-global-buffer' },
            allocate: vi.fn().mockReturnValue(1024)
        };

        const engine = await linkSimulation(completeManifest, mockShared as any);
        
        expect(mockShared.allocate).toHaveBeenCalled();
        expect(engine.buffer.byteOffset).toBe(1024);
        expect(engine.buffer.gpuBuffer).toEqual(mockShared.gpuBuffer);
    });
});
