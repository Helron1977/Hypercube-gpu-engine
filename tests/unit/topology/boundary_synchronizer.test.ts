import { describe, it, expect, vi } from 'vitest';
import { GpuCoreFactory } from '../../../src/core/GpuCoreFactory';
import { GpuBoundarySynchronizer } from '../../../src/topology/GpuBoundarySynchronizer';

describe('Topology: GpuBoundarySynchronizer (Canonical Halo Exchange)', () => {
    it('should dispatch batched GPU halo sync for a 2-chunk periodic grid with ghosts', async () => {
        const source = `
            // @grid 16x8
            // @chunks 2x1
            // @ghosts 1
            // @face u scalar pingpong sync
            // @rule main fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {}
        `;

        const engine = await GpuCoreFactory.build('HaloSync2D', source, {
            boundaries: { all: { role: 'periodic' } }
        });

        const device = engine.dispatcher.device;
        const submitSpy = vi.spyOn(device.queue, 'submit');

        const sync = new GpuBoundarySynchronizer({ device, isInitialized: true } as any);
        sync.syncAll(engine.vGrid, engine.buffer, engine.parityManager, 'write');

        expect(submitSpy).toHaveBeenCalledTimes(1);

        sync.destroy();
        engine.destroy();
    });

    it('should bypass dispatch for zero-ghost grids', async () => {
        const source = `
            // @grid 16x16
            // @chunks 1x1
            // @ghosts 0
            // @face u scalar pingpong sync
            // @rule main fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {}
        `;

        const engine = await GpuCoreFactory.build('HaloSyncSingle', source);
        const device = engine.dispatcher.device;
        const submitSpy = vi.spyOn(device.queue, 'submit');
        submitSpy.mockClear();

        const sync = new GpuBoundarySynchronizer({ device, isInitialized: true } as any);
        sync.syncAll(engine.vGrid, engine.buffer, engine.parityManager, 'write');

        expect(submitSpy).not.toHaveBeenCalled();

        sync.destroy();
        engine.destroy();
    });

    it('should release internal batchBuffer on destroy()', async () => {
        const source = `
            // @grid 16x8
            // @chunks 2x1
            // @ghosts 1
            // @face u scalar pingpong sync
            // @rule main fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {}
        `;

        const engine = await GpuCoreFactory.build('HaloSyncDestroy', source);
        const device = engine.dispatcher.device;
        const sync = new GpuBoundarySynchronizer({ device, isInitialized: true } as any);
        sync.syncAll(engine.vGrid, engine.buffer, engine.parityManager, 'write');

        const plans: Map<string, any[][]> = (sync as any).stagePlans;
        const firstStageList = Array.from(plans.values())[0]?.find(s => s.length > 0);
        const batchBuf = firstStageList?.[0]?.batchBuf;
        expect(batchBuf).toBeDefined();
        const destroySpy = vi.spyOn(batchBuf, 'destroy');

        sync.destroy();
        expect(destroySpy).toHaveBeenCalledTimes(1);

        engine.destroy();
    });
});
