import { describe, it, expect, beforeAll } from 'vitest';
import { GpuCoreFactory } from '../../src/GpuCoreFactory';
import { HypercubeConfig, EngineDescriptor } from '../../src/types';

describe('GPU E2E: Minimal Atomic Dispatch', () => {
    let factory: GpuCoreFactory;
    
    const manifest: { engine: EngineDescriptor, config: HypercubeConfig } = {
        engine: {
            name: "E2EEngine",
            version: "1.0.0",
            faces: [
                { name: "result", type: "scalar", isSynchronized: true }
            ],
            rules: [
                { type: "init", source: "", entryPoint: "main" }
            ],
            requirements: { ghostCells: 0, pingPong: false }
        },
        config: {
            dimensions: { nx: 2, ny: 2, nz: 1 },
            chunks: { x: 1, y: 1, z: 1 },
            engine: "E2EEngine",
            params: { val: 42.0 },
            boundaries: {}
        }
    };

    const kernel = `
        @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, HYPERCUBE_WG_Z)
        fn main(@builtin(global_invocation_id) id: vec3<u32>) {
            if (id.x < uniforms.nx && id.y < uniforms.ny) {
                write_result_Next(id.x, id.y, 84.0);
            }
        }
    `;

    beforeAll(() => {
        factory = new GpuCoreFactory();
    });

    it('should execute a real GPU kernel and verify the result', async () => {
        const engine = await factory.build(manifest.config, manifest.engine);
        await engine.ready(); 
        
        // Skip if running on a software mock (for CI stability)
        if (engine.isMock) {
            console.warn("[GPU-E2E] Hardware Audit Status: MOCK. Skipping real hardware assertions.");
            engine.destroy();
            return;
        }

        await engine.use({ init: kernel });
        
        // Execute OneShot (bypasses simulation cycle/parity)
        await engine.dispatcher.dispatchOneShot(kernel, 'init');

        // SYNC CHECK
        await engine.syncFacesToHost(['result']);
        
        const raw = new Float32Array(engine.buffer.rawBuffer);
        const mappings = engine.buffer.layout.getFaceMappingsSnapshot();
        const faceIdx = mappings.findIndex(f => f.name === 'result');
        const offset = engine.buffer.layout.getLogicalFaceOffset(0, faceIdx, 0);
        
        process.stderr.write(`[GPU-E2E-AUDIT] Offset=${offset} RawVal=${raw[offset]}\n`);

        // Extraction
        const result = await engine.getFace('result');
        
        // Logical indexing (getFace returns data without ghosts)
        const stride = manifest.config.dimensions.nx; 
        const idx = (0 * stride + 0); 
        expect(result[idx]).toBe(84.0);
        
        engine.destroy();
    });
});
