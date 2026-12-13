import { describe, it, expect, beforeEach } from 'vitest';
import { GpuDispatcher } from '../../../src/core/GpuDispatcher';
import { DataContract } from '../../../src/infrastructure/DataContract';
import { MasterBuffer } from '../../../src/memory/MasterBuffer';
import { ParityManager } from '../../../src/infrastructure/ParityManager';
import { IGpuContext } from '../../../src/gpu/IGpuContext';

describe('GpuDispatcher Rasterize Bug Reproduction', () => {
    let device: GPUDevice;
    let context: IGpuContext;
    let contract: DataContract;
    let parity: ParityManager;
    let dispatcher: GpuDispatcher;
    let buffer: MasterBuffer;
    let vGrid: any;

    beforeEach(async () => {
        const adapter = await navigator.gpu.requestAdapter();
        if (!adapter) throw new Error('No GPU adapter found');
        device = await adapter.requestDevice();
        context = { device, isInitialized: true, debug: false } as any;

        contract = new DataContract({
            name: 'test-contract',
            version: '1.0.0',
            requirements: { ghostCells: 1, is3D: false, pingPong: true },
            faces: [{ name: 'u', type: 'scalar', numSlots: 2, numComponents: 1, isSynchronized: true }],
            rules: [],
            workflow: []
        });

        vGrid = { 
            dataContract: contract, 
            chunks: [{ id: 'c0', localDimensions: { nx: 8, ny: 8, nz: 1 }, x: 0, y: 0 }],
            chunkLayout: { x: 1, y: 1, z: 1 },
            config: { dimensions: { nx: 8, ny: 8, nz: 1 }, params: {} } 
        } as any;

        parity = new ParityManager(contract);
        const mockMapper = {
            sync: () => {},
            setRules: () => {},
            resolve: () => ({ label: 'mock-bg' }),
            getLayout: () => ({ structWGSL: "" }),
            getRequiredParamNames: () => [],
            invalidate: () => {}
        };

        buffer = new MasterBuffer(vGrid, parity, context);
        dispatcher = new GpuDispatcher(vGrid, buffer, mockMapper as any, parity, device);
    });

    it('should NOT throw "this.buffer.getFaceOffset is not a function" when calling rasterize', async () => {
        // This should fail with the reported error
        await expect(dispatcher.rasterize('u')).resolves.not.toThrow();
    });
});
