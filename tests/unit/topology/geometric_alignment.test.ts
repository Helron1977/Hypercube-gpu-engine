import { describe, it, expect } from 'vitest';
import { GpuCoreFactory } from '../../../src/core/GpuCoreFactory';
import { HypercubeGPUContext } from '../../../src/gpu/HypercubeGPUContext';

describe('Memory: Geometric Alignment Verification', () => {
    it('should verify that strideRow is Warp-aligned (multiple of 16)', async () => {
        const manifest = {
            engine: "AlignmentTest",
            dimensions: { nx: 64, ny: 64, nz: 1 },
            chunks: { x: 1, y: 1, z: 1 },
            boundaries: { all: { role: 'wall' } }
        };

        const engineDescriptor = {
            name: 'geometric-test',
            requirements: { ghostCells: 1, pingPong: false },
            faces: [{ name: 'data', type: 'field' }],
            rules: [{ type: 'TestKernel', params: {} }]
        };

        const factory = new GpuCoreFactory();
        const engine = await factory.build(manifest as any, engineDescriptor as any);
        
        const layout = engine.buffer.layout;
        // Grid alignment: 64 + 2*1 = 66 -> aligned to 80
        expect(layout.strideRow).toBe(80);

        const dispatcher = (engine as any).dispatcher;
        await dispatcher.dispatch(0, { 'TestKernel': 'void main() {}' });
        
        const staging = dispatcher.mapper.getStagingBuffer()!;
        const u32 = new Uint32Array(staging.buffer);
        
        // UniformLayoutValues.STRIDE_ROW
        expect(u32[2]).toBe(80);
        
        // UniformLayoutValues.GHOSTS
        expect(u32[38]).toBe(1);
        
        // Face slot indexing
        const faceIdx = engine.parityManager.getFaceIndices('data').base;
        expect(u32[16]).toBe(faceIdx); 
    });
});
