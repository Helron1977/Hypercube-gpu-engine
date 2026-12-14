import { describe, it, expect } from 'vitest';
import { WgslReflect } from 'wgsl_reflect';
import {
    DirectiveScanner,
    KernelCompiler,
    DataContract,
    createUniformLayout,
    packF16x2,
    unpackF16x2
} from '../../../src/index';

describe('Lot V8.3 — Typed Faces: f16/f16x2/f16x4 (Universal pack2x16float) & u32 Bitcast (TDD)', () => {
    it('should parse f16, f16x2, f16x4, and u32 face directives and resolve packed numComponents in DataContract', () => {
        const scanner = new DirectiveScanner();
        const src = `
            // @grid 16x16
            // @face ab f16x2 pingpong
            // @face state f16x4 pingpong
            // @face mask u32
        `;
        const report = scanner.scan(src);
        expect(report.directives.faces.map(f => f.type)).toEqual(['f16x2', 'f16x4', 'u32']);

        const contract = new DataContract({
            name: 'TypedFaces',
            version: '8.0',
            faces: report.directives.faces,
            rules: [{ type: 'main', source: '' }],
            requirements: { ghostCells: 0, pingPong: true }
        });

        // f16x2 packs 2 f16s into 1 32-bit slot (2x compression vs vec2)
        expect(contract.getFace('ab')?.numComponents).toBe(1);
        // f16x4 packs 4 f16s into 2 32-bit slots (2x compression vs vec4)
        expect(contract.getFace('state')?.numComponents).toBe(2);
        // u32 uses 1 32-bit slot
        expect(contract.getFace('mask')?.numComponents).toBe(1);
    });

    it('should emit valid pack2x16float/unpack2x16float accessors for f16x2/f16x4 and bitcast<u32> accessors for u32', () => {
        const compiler = new KernelCompiler();
        const layout = createUniformLayout(8, 16);
        const faces: any[] = [
            { name: 'ab', type: 'f16x2', isPingPong: true, requiresSync: true, pointerOffset: 0, numSlots: 2, numComponents: 1 },
            { name: 'state', type: 'f16x4', isPingPong: true, requiresSync: true, pointerOffset: 2, numSlots: 2, numComponents: 2 },
            { name: 'mask', type: 'u32', isPingPong: false, requiresSync: false, pointerOffset: 4, numSlots: 1, numComponents: 1 }
        ];
        const src = `
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
                let m = read_mask(id.x, id.y);
                let v2 = read_ab(id.x, id.y);
                let v4 = read_state(id.x, id.y);
                write_ab(id.x, id.y, v2 + vec2<f32>(1.0, 2.0));
                write_state(id.x, id.y, v4 * 0.5);
                write_mask(id.x, id.y, m | 1u);
            }
        `;

        const res = compiler.compile('TypedKernel', src, faces, layout, [], [], { x: 8, y: 8, z: 1 }, false);
        expect(res.code).toContain('fn read_ab(x: u32, y: u32) -> vec2<f32>');
        expect(res.code).toContain('fn _hc_round_f16_rne(x: f32) -> f32');
        expect(res.code).toContain('unpack2x16float(bitcast<u32>');
        expect(res.code).toContain('bitcast<f32>(_hc_pack_f16x2_rne(val))');
        expect(res.code).toContain('fn read_state(x: u32, y: u32) -> vec4<f32>');
        expect(res.code).toContain('fn write_state(x: u32, y: u32, val: vec4<f32>)');
        expect(res.code).toContain('fn read_mask(x: u32, y: u32) -> u32');
        expect(res.code).toContain('fn write_mask(x: u32, y: u32, val: u32)');
        expect(() => new WgslReflect(res.code)).not.toThrow();
    });

    it('should provide IEEE-754 binary16 host packF16x2 / unpackF16x2 helpers matching GPU pack2x16float', () => {
        const packed = packF16x2(1.5, -3.25);
        const [a, b] = unpackF16x2(packed);
        expect(a).toBeCloseTo(1.5, 3);
        expect(b).toBeCloseTo(-3.25, 3);

        const [z0, z1] = unpackF16x2(packF16x2(0, 0));
        expect(z0).toBe(0);
        expect(z1).toBe(0);

        // Mantissa rounding carry into odd exponent (e.g. 0.4999 -> 0.5, NOT 0.25)
        const [c0, c1] = unpackF16x2(packF16x2(0.4999, -0.4999));
        expect(c0).toBe(0.5);
        expect(c1).toBe(-0.5);
        const [c2, c3] = unpackF16x2(packF16x2(1.9999, 65536));
        expect(c2).toBe(2.0);
        expect(c3).toBe(Infinity);
    });
});
