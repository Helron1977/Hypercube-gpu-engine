import { describe, it, expect, vi } from 'vitest';
import fs from 'fs';
import path from 'path';
import * as CoreApi from '../../../src/index';
import { GpuCoreFactory } from '../../../src/core/GpuCoreFactory';
import { UniformStaging } from '../../../src/binding/UniformStaging';
import { VirtualGrid } from '../../../src/topology/VirtualGrid';
import { DataContract } from '../../../src/infrastructure/DataContract';
import { ParityManager } from '../../../src/infrastructure/ParityManager';
import { MasterBuffer } from '../../../src/memory/MasterBuffer';
import { HypercubeGPUContext } from '../../../src/gpu/HypercubeGPUContext';

function collectSourceFiles(dir: string): string[] {
    const results: string[] = [];
    for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
        if (entry.name === 'archive') continue;
        const full = path.join(dir, entry.name);
        if (entry.isDirectory()) results.push(...collectSourceFiles(full));
        else if (entry.name.endsWith('.ts')) results.push(full);
    }
    return results;
}

describe('Core Agnosticism & Public Package Contract (TDD)', () => {

    describe('1. Standalone Public Package API (src/index.ts)', () => {
        it('should export all core primitives required by external showcase projects', () => {
            const expectedExports = [
                'Hypercube',
                'GpuCoreFactory',
                'GpuEngine',
                'HypercubeGPUContext',
                'DirectiveScanner',
                'KernelCompiler',
                'ChunkId',
                'DataContract',
                'ParityManager',
                'VirtualGrid',
                'MasterBuffer',
                'MemoryLayout',
                'UniformStaging',
                'createUniformLayout',
                'ShapeSubsystem',
                'GpuBoundarySynchronizer',
                'ComputeGraph'
            ];

            for (const symbol of expectedExports) {
                expect((CoreApi as any)[symbol], `Missing export: ${symbol}`).toBeDefined();
            }
        });
    });

    describe('2. Generic Visualization Palettes (Zero Domain Names)', () => {
        it('should map generic palette names (default, heatmap, binary, grayscale) in rasterize()', async () => {
            const palettes: [string, number][] = [
                ['default', 0],
                ['heatmap', 1],
                ['binary', 2],
                ['grayscale', 3]
            ];

            for (const [paletteName, expectedCode] of palettes) {
                const source = `
                    // @grid 8x8
                    // @colormap ${paletteName}
                    // @face field_a scalar pingpong sync
                    // @rule main fn main
                    @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
                    fn main(@builtin(global_invocation_id) id: vec3<u32>) {}
                `;
                const engine = await GpuCoreFactory.build(`Palette_${paletteName}`, source);
                const writeSpy = vi.spyOn(engine.dispatcher.device.queue, 'writeBuffer');
                writeSpy.mockClear();

                await engine.dispatcher.rasterize('field_a');

                const uniformCall = writeSpy.mock.calls.find(
                    c => c[2] instanceof Uint32Array && (c[2] as Uint32Array).length === 12
                );
                expect(uniformCall).toBeDefined();
                const uniforms = uniformCall![2] as Uint32Array;
                expect(uniforms[7]).toBe(expectedCode);

                engine.destroy();
            }
        });
    });

    describe('3. Compact Object-Free Uniforms in UniformStaging', () => {
        it('should omit legacy physics/object channels from Uniforms ABI', async () => {
            const context = new HypercubeGPUContext();
            await context.initialize();

            const descriptor: any = {
                name: 'CompactUniforms',
                version: '8.0',
                faces: [{ name: 'u', type: 'scalar', isSynchronized: false, isPingPong: false }],
                rules: [{ type: 'main', entryPoint: 'main' }],
                requirements: { ghostCells: 0, pingPong: false, is3D: false }
            };
            const config: any = {
                dimensions: { nx: 8, ny: 8, nz: 1 },
                chunks: { x: 1, y: 1, z: 1 },
                boundaries: { all: { role: 'wall' } },
                params: {},
                engine: 'CompactUniforms'
            };

            const contract = new DataContract(descriptor);
            const vGrid = new VirtualGrid(config, descriptor, contract);
            const parity = new ParityManager(contract);
            const buffer = new MasterBuffer(vGrid, parity, context);
            const staging = new UniformStaging(vGrid, buffer, parity);
            expect(staging.getLayout().OBJECTS_COUNT).toBe(0);
            expect(staging.getLayout().structWGSL).not.toContain('GpuObject');
            staging.destroy();
            buffer.destroy();
        });
    });

    describe('4. Static Physics-Agnostic Source Invariant', () => {
        it('should contain zero showcase or domain-specific references in src/ and no bundled physics files', () => {
            const rootDir = path.resolve(__dirname, '../../..');
            const srcDir = path.join(rootDir, 'src');
            const files = collectSourceFiles(srcDir);

            const forbiddenPatterns = [
                /showcases\//i,
                /gray_scott/i,
                /\bthermal\b/i,
                /\bsnn\b/i,
                /\bdendritic\b/i,
                /\bisSmoke\b/,
                /\bisObstacle\b/,
                /mother_registry/i
            ];

            const violations: string[] = [];
            for (const file of files) {
                const content = fs.readFileSync(file, 'utf-8');
                const rel = path.relative(rootDir, file);
                for (const pattern of forbiddenPatterns) {
                    if (pattern.test(content)) {
                        violations.push(`${rel} matched ${pattern}`);
                    }
                }
            }

            expect(violations).toEqual([]);
            expect(fs.existsSync(path.join(rootDir, 'showcases'))).toBe(false);
            expect(fs.existsSync(path.join(rootDir, 'index.html'))).toBe(false);
            expect(fs.existsSync(path.join(srcDir, 'kernels'))).toBe(false);
            expect(fs.existsSync(path.join(srcDir, 'manifests'))).toBe(false);
            expect(fs.existsSync(path.join(srcDir, 'mother_registry.json'))).toBe(false);
        });
    });
});
