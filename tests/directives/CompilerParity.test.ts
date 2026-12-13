import { describe, it, expect } from 'vitest';
import { KernelCompiler } from '../../src/compiler/KernelCompiler';
import { DirectiveScanner } from '../../src/compiler/DirectiveScanner';
import { createUniformLayout } from '../../src/binding/UniformLayout';

describe('Unified API - Compiler Parity Certification (Agnostic)', () => {
    const compiler = new KernelCompiler();

    it('should generate identical WGSL source between explicit descriptor and WGSL directives', () => {
        const source = `
            // @face a scalar pingpong sync
            // @face b scalar pingpong sync
            // @ghosts 1
            // @grid 64x64
            // @param k1 0.2 [0.0, 1.0]
            // @param k2 0.1 [0.0, 1.0]
            // @param dt 1.0 [0.1, 2.0]
            // @rule Step fn main

            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, HYPERCUBE_WG_Z)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                let x = id.x;
                let y = id.y;
                if (x >= uniforms.nx || y >= uniforms.ny) { return; }
                let p = get_params();
                let a = read_a(x, y);
                let b = read_b(x, y);
                write_a(x, y, a + p.k1 * p.dt);
                write_b(x, y, b + p.k2 * p.dt);
            }
        `;

        const paramNames = ['k1', 'k2', 'dt'];
        const layout = createUniformLayout(Math.max(paramNames.length, 8), 16, 0);

        // 1. Explicit Descriptor Compilation
        const explicitFaces = [
            { name: 'a', type: 'scalar', isPingPong: true, requiresSync: true, pointerOffset: 0, numSlots: 2 },
            { name: 'b', type: 'scalar', isPingPong: true, requiresSync: true, pointerOffset: 2, numSlots: 2 }
        ];

        const explicitResult = compiler.compile(
            'Step', source, explicitFaces as any, layout, [], paramNames, { x: 8, y: 8, z: 1 }, false, false
        );

        // 2. Directive-Inferred Compilation
        const scanner = new DirectiveScanner();
        const report = scanner.scan(source);
        let offset = 0;
        const directiveFaces = report.directives.faces.map((f) => {
            const numSlots = f.isPingPong ? 2 : 1;
            const mapped = {
                name: f.name,
                type: f.type || 'scalar',
                isPingPong: !!f.isPingPong,
                requiresSync: !!f.isSynchronized,
                pointerOffset: offset,
                numSlots
            };
            offset += numSlots;
            return mapped;
        });

        const directiveResult = compiler.compile(
            'Step', source, directiveFaces as any, layout, [], Object.keys(report.directives.params), { x: 8, y: 8, z: 1 }, false, false
        );

        const normalize = (s: string) => s.trim().replace(/\r\n/g, '\n');
        expect(normalize(directiveResult.code)).toBe(normalize(explicitResult.code));
    });
});
