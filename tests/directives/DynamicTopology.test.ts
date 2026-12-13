import { describe, it, expect } from 'vitest';
import { DirectiveScanner } from '../../src/compiler/DirectiveScanner';
import { UniformStaging } from '../../src/binding/UniformStaging';
import { VirtualGrid } from '../../src/topology/VirtualGrid';
import { MasterBuffer } from '../../src/memory/MasterBuffer';
import { ParityManager } from '../../src/infrastructure/ParityManager';
import { DataContract } from '../../src/infrastructure/DataContract';
import { HypercubeGPUContext } from '../../src/gpu/HypercubeGPUContext';

async function buildUnifiedStaging(source: string, globalRes: { nx: number; ny: number; nz: number }, chunks?: { x: number; y: number; z: number }) {
    const scanner = new DirectiveScanner();
    const report = scanner.scan(source);
    const context = new HypercubeGPUContext();
    await context.initialize();

    const chunkLayout = chunks || report.directives.chunks;
    const descriptor: any = {
        name: 'TopologyTest',
        version: '7.2',
        faces: report.directives.faces.length > 0 ? report.directives.faces : [{ name: 'u', type: 'scalar' }],
        globals: report.directives.globals,
        rules: [{ type: 'main', entryPoint: 'main' }],
        requirements: {
            ghostCells: report.directives.ghosts,
            pingPong: false,
            is3D: globalRes.nz > 1
        }
    };
    const config: any = {
        dimensions: globalRes,
        chunks: chunkLayout,
        boundaries: { all: { role: 'wall' } },
        params: {},
        engine: 'TopologyTest'
    };

    const contract = new DataContract(descriptor);
    const vGrid = new VirtualGrid(config, descriptor, contract);
    const parity = new ParityManager(contract);
    const buffer = new MasterBuffer(vGrid, parity, context);
    parity.refresh();
    const staging = new UniformStaging(vGrid, buffer, parity);
    return { staging, vGrid, buffer, parity, context };
}

describe('Unified API - Dynamic Topology Certification (Canonical UniformStaging)', () => {
    it('should calculate correct offsets for a 2x2 chunk grid (256x256)', async () => {
        const source = `// @chunks 2x2\n// @face u scalar\n// @ghosts 1`;
        const { staging, buffer } = await buildUnifiedStaging(source, { nx: 256, ny: 256, nz: 1 });
        const metadata = staging.getMetadata();

        expect(metadata.length).toBe(4);
        expect(metadata[0].vChunk.x).toBe(0);
        expect(metadata[0].vChunk.y).toBe(0);
        expect(metadata[0].vChunk.localDimensions.nx).toBe(128);
        expect(metadata[0].offsetX).toBe(0);
        expect(metadata[0].offsetY).toBe(0);

        expect(metadata[3].vChunk.x).toBe(1);
        expect(metadata[3].vChunk.y).toBe(1);
        expect(metadata[3].offsetX).toBe(128);
        expect(metadata[3].offsetY).toBe(128);

        buffer.destroy();
    });

    it('should maintain 16-float stride alignment for non-aligned local sizes', async () => {
        const source = `// @chunks 1x1\n// @face u scalar\n// @ghosts 1`;
        const { staging, vGrid, buffer } = await buildUnifiedStaging(source, { nx: 100, ny: 100, nz: 1 });

        staging.updateStaging(0, vGrid.dataContract.rules, vGrid.dataContract.getFaceMappings());
        const layout = staging.getLayout();
        const strideRow = staging.stagingBuffer![layout.STRIDE_ROW];

        // 100 + 2*ghosts = 102 -> aligned to 16 = 112
        expect(strideRow % 16).toBe(0);
        expect(strideRow).toBe(112);

        buffer.destroy();
    });

    it('should handle non-divisible resolutions (257x257 on 2x2 chunks) with exact cumulative offsets', async () => {
        const source = `// @chunks 2x2\n// @face u scalar\n// @ghosts 1`;
        const { staging, vGrid, buffer } = await buildUnifiedStaging(source, { nx: 257, ny: 257, nz: 1 });
        const metadata = staging.getMetadata();

        // MapConstructor distributes remainder to initial chunks: 129 + 128 = 257
        expect(metadata[0].vChunk.localDimensions.nx).toBe(129);
        expect(metadata[1].vChunk.localDimensions.nx).toBe(128);
        expect(metadata[0].offsetX).toBe(0);
        expect(metadata[1].offsetX).toBe(129);
        expect(metadata[0].vChunk.localDimensions.nx + metadata[1].vChunk.localDimensions.nx).toBe(257);

        expect(vGrid.getChunkOrigin(metadata[3].vChunk)).toEqual({ x: 129, y: 129, z: 0 });

        buffer.destroy();
    });

    it('should compute distinct 3D globalIdx, dataOffset, and offsetZ for multi-chunk 3D grids', async () => {
        const source = `// @chunks 2x2x2\n// @face u scalar\n// @ghosts 1`;
        const { staging, vGrid, buffer } = await buildUnifiedStaging(source, { nx: 16, ny: 16, nz: 16 });
        const metadata = staging.getMetadata();

        expect(metadata).toHaveLength(8);
        const dataOffsets = new Set(metadata.map(m => m.dataOffset));
        expect(dataOffsets.size).toBe(8);

        // Chunk (0, 0, 1) must have offsetZ = 8 and distinct globalIdx = 4
        const z1Chunk = metadata.find(m => m.vChunk.x === 0 && m.vChunk.y === 0 && m.vChunk.z === 1)!;
        expect(z1Chunk.globalIdx).toBe(4);
        expect(z1Chunk.offsetZ).toBe(8);

        staging.updateStaging(0, vGrid.dataContract.rules, vGrid.dataContract.getFaceMappings());
        const layout = staging.getLayout();
        const maxRules = vGrid.config?.maxRules || 8;
        const base = (4 * maxRules) * (staging.getBytesPerChunkAligned() / 4);
        expect(staging.stagingBuffer![base + layout.OFFSET_Z]).toBe(8);

        buffer.destroy();
    });
});
