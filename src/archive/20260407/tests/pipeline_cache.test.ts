import { describe, it, expect, vi, beforeEach } from 'vitest';
import { PipelineCache } from '../../src/dispatchers/PipelineCache';
import { WgslHeaderResult } from '../../src/dispatchers/WgslHeaderGenerator';


describe('PipelineCache: Lifecycle and Hashing Verification', () => {

    const createMockDevice = () => ({
        createShaderModule: vi.fn().mockReturnValue({ label: 'MockModule' }),
        createComputePipelineAsync: vi.fn().mockResolvedValue({ label: 'MockPipeline' } as unknown as GPUComputePipeline),
        limits: { minUniformBufferOffsetAlignment: 256 }
    } as unknown as GPUDevice);

    const KERNEL_A = `
        @compute @workgroup_size(64, 1, 1)
        fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
            data[gid.x] = data[gid.x] * 2.0;
        }
    `;

    const KERNEL_A_VARIANT = `
        // comment
        /* block 
           comment */
        @compute @workgroup_size(64, 1, 1)
        fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
            
            data[gid.x] = data[gid.x] * 2.0; 
        }
    `;

    const KERNEL_B = `
        @compute @workgroup_size(64, 1, 1)
        fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
            data[gid.x] = data[gid.x] * 3.0;
        }
    `;

    const createHeader = (usesAtomics = false, usesGlobals = false): WgslHeaderResult => ({
        code: `// ATOMICS:${usesAtomics} GLOBALS:${usesGlobals}\n`,
        usesAtomics,
        usesGlobals,
        toString() { return this.code; }
    });

    let cache: PipelineCache;
    let device: GPUDevice;

    beforeEach(() => {
        cache = new PipelineCache();
        device = createMockDevice();
        vi.clearAllMocks();
    });

    it('should reuse pipeline when only comments or whitespace change', async () => {
        const spy = vi.spyOn(device, 'createComputePipelineAsync');
        const headerFactory = () => createHeader(false, false);

        const resA = await cache.getPipeline(device, 'type1', KERNEL_A, headerFactory);
        const resB = await cache.getPipeline(device, 'type1', KERNEL_A_VARIANT, headerFactory);

        expect(resA.pipeline).toBe(resB.pipeline);
        expect(spy).toHaveBeenCalledTimes(1);
    });

    it('should recompile when functional logic changes', async () => {
        const spy = vi.spyOn(device, 'createComputePipelineAsync');
        const headerFactory = () => createHeader(false, false);

        await cache.getPipeline(device, 'type1', KERNEL_A, headerFactory);
        await cache.getPipeline(device, 'type1', KERNEL_B, headerFactory);

        expect(spy).toHaveBeenCalledTimes(2);
    });

    it('should clear cache on device instance change', async () => {
        const device2 = createMockDevice();
        const headerFactory = () => createHeader(false, false);

        await cache.getPipeline(device, 'type1', KERNEL_A, headerFactory);
        await cache.getPipeline(device2, 'type1', KERNEL_A, headerFactory);

        expect(device.createComputePipelineAsync).toHaveBeenCalledTimes(1);
        expect(device2.createComputePipelineAsync).toHaveBeenCalledTimes(1);
    });

    it('should maintain atomics and globals metadata in cache', async () => {
        const headerWithAtomics = () => createHeader(true, true);

        const metadata = await cache.getPipeline(device, 'type1', KERNEL_A, headerWithAtomics);
        expect(metadata.usesAtomics).toBe(true);
        expect(metadata.usesGlobals).toBe(true);

        const cached = await cache.getPipeline(device, 'type1', KERNEL_A, headerWithAtomics);
        expect(cached.usesAtomics).toBe(true);
    });
});
