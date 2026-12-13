import { describe, it, expect } from 'vitest';
import { DirectiveScanner } from '../../src/compiler/DirectiveScanner';

describe('DirectiveScanner Deep Certification', () => {
    const scanner = new DirectiveScanner();

    describe('Layout & Topology Directives', () => {
        it('should parse @grid 2D and 3D properly', () => {
            const s2d = '// @grid 10x20';
            const s3d = '// @grid 4x8x16';

            expect(scanner.scan(s2d).directives.grid).toEqual({ x: 10, y: 20, z: 1 });
            expect(scanner.scan(s3d).directives.grid).toEqual({ x: 4, y: 8, z: 16 });
        });

        it('should parse @chunks 2D and 3D properly', () => {
            const s2d = '// @chunks 2x4';
            const s3d = '// @chunks 1x1x8';

            expect(scanner.scan(s2d).directives.chunks).toEqual({ x: 2, y: 4, z: 1 });
            expect(scanner.scan(s3d).directives.chunks).toEqual({ x: 1, y: 1, z: 8 });
        });

        it('should assume 1x1x1 defaults if no grid/chunks provided', () => {
            const report = scanner.scan('// hello world');
            expect(report.directives.grid).toEqual({ x: 1, y: 1, z: 1 });
            expect(report.directives.chunks).toEqual({ x: 1, y: 1, z: 1 });
        });

        it('should parse @ghosts as an integer', () => {
            const report = scanner.scan('// @ghosts 3');
            expect(report.directives.ghosts).toBe(3);
        });
    });

    describe('Resource Directives (Faces, Globals & Params)', () => {
        it('should parse simple @face declarations and preserve declared type', () => {
            const source = `
                // @face temperature scalar
                // @face velocity vector sync pingpong
                // @face stress tensor
                // @face counter atomic_i32
                // @face energy atomic_f32
                // @face density
            `;
            const report = scanner.scan(source);
            expect(report.directives.faces).toHaveLength(6);
            expect(report.directives.faces[0]).toMatchObject({ name: 'temperature', type: 'scalar', isSynchronized: false, isPingPong: false });
            expect(report.directives.faces[1]).toMatchObject({ name: 'velocity', type: 'vector', isSynchronized: true, isPingPong: true });
            expect(report.directives.faces[2]).toMatchObject({ name: 'stress', type: 'tensor' });
            expect(report.directives.faces[3]).toMatchObject({ name: 'counter', type: 'atomic_i32' });
            expect(report.directives.faces[4]).toMatchObject({ name: 'energy', type: 'atomic_f32' });
            expect(report.directives.faces[5]).toMatchObject({ name: 'density', type: 'scalar' });
        });

        it('should parse @face with modifiers directly after name (omitted type)', () => {
            const source = '// @face spikes pingpong sync';
            const report = scanner.scan(source);
            expect(report.directives.faces[0]).toMatchObject({
                name: 'spikes',
                type: 'scalar',
                isSynchronized: true,
                isPingPong: true
            });
        });

        it('should parse @global declarations with optional count', () => {
            const source = `
                // @global total_mass f32
                // @global histogram atomic_i32 16
            `;
            const report = scanner.scan(source);
            expect(report.directives.globals).toEqual([
                { name: 'total_mass', type: 'f32', count: 1 },
                { name: 'histogram', type: 'atomic_i32', count: 16 }
            ]);
        });

        it('should parse @param with simple values', () => {
            const source = '// @param diffusion 0.1';
            const report = scanner.scan(source);
            expect(report.directives.params['diffusion']).toBe(0.1);
        });

        it('should parse @param with bracket ranges [min, max, step]', () => {
            const source = '// @param dt 0.05 [0.001, 1.0, 0.001]';
            const report = scanner.scan(source);
            const param = report.directives.params['dt'] as any;
            expect(param.value).toBe(0.05);
            expect(param.min).toBe(0.001);
            expect(param.max).toBe(1.0);
            expect(param.step).toBe(0.001);
        });

        it('should parse @param with dot-range min..max syntax', () => {
            const source = '// @param dt 0.02 0.005..0.1';
            const report = scanner.scan(source);
            const param = report.directives.params['dt'] as any;
            expect(param.value).toBe(0.02);
            expect(param.min).toBe(0.005);
            expect(param.max).toBe(0.1);
        });
    });

    describe('Rule & Flow Directives', () => {
        it('should parse @rule declarations with entry points', () => {
            const source = `
                // @rule init fn seed
                // @rule main fn step
            `;
            const report = scanner.scan(source);
            expect(report.directives.rules).toHaveLength(2);
            expect(report.directives.rules[0]).toEqual({ name: 'init', entryPoint: 'seed' });
            expect(report.directives.rules[1]).toEqual({ name: 'main', entryPoint: 'step' });
        });
    });

    describe('AST Dependency Analysis (Unified Scanner)', () => {
        it('should detect usedFaces, usedGlobals, usesAtomics and usesGlobals from WGSL code', () => {
            const source = `
                // @face u scalar pingpong
                // @face hits atomic_i32
                // @global total atomic_f32 1
                @compute @workgroup_size(8, 8, 1)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                    let v = read_u(id.x, id.y);
                    write_u(id.x, id.y, v + 1.0);
                    atomicAdd_hits(id.x, id.y, 1.0);
                    atomicAdd_global_total(0u, v);
                }
            `;
            const report = scanner.scan(source);
            expect(report.usesAtomics).toBe(true);
            expect(report.usesGlobals).toBe(true);
            expect(report.usedFaces.has('u')).toBe(true);
            expect(report.usedFaces.has('hits')).toBe(true);
            expect(report.usedGlobals.has('total')).toBe(true);
        });

        it('should NOT trigger false-positive usesAtomics or usesGlobals from comments', () => {
            const source = `
                // Note: this shader does not use atomic or control_pipe
                /* atomicAdd_fake(0u, 0u, 1.0); read_global_fake(0u); */
                @compute @workgroup_size(8, 8, 1)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                    let v = read_u(id.x, id.y);
                    write_u(id.x, id.y, v);
                }
            `;
            const report = scanner.scan(source);
            expect(report.usesAtomics).toBe(false);
            expect(report.usesGlobals).toBe(false);
            expect(report.usedFaces.has('u')).toBe(true);
            expect(report.usedGlobals.size).toBe(0);
        });
    });

    describe('Lexical Isolation (Anti-Regression)', () => {
        it('should NOT leak directives from string literals', () => {
            const source = 'let x = "@face dummy scalar";';
            const report = scanner.scan(source);
            expect(report.directives.faces).toHaveLength(0);
        });

        it('should handle weird capitalization and spacing gracefully', () => {
            const source = '//   @FaCe   test   vEcToR   SyNc';
            const report = scanner.scan(source);
            expect(report.directives.faces[0].name).toBe('test');
            expect(report.directives.faces[0].type).toBe('vector');
            expect(report.directives.faces[0].isSynchronized).toBe(true);
        });
    });
});
