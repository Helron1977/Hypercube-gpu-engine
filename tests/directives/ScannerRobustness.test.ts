import { describe, it, expect } from 'vitest';
import { DirectiveScanner } from '../../src/compiler/DirectiveScanner';

describe('DirectiveScanner Robustness (Lexical Certification)', () => {
    const scanner = new DirectiveScanner();

    it('should ignore directives inside block comments', () => {
        const source = `
            /* 
            // @face hidden_face scalar
            // @param hidden_param 1.0
            */
            // @face visible_face vector
        `;
        const report = scanner.scan(source);
        expect(report.directives.faces.some(f => f.name === 'hidden_face')).toBe(false);
        expect(report.directives.faces.some(f => f.name === 'visible_face')).toBe(true);
        expect(report.directives.params['hidden_param']).toBeUndefined();
    });

    it('should ignore directives inside string literals', () => {
        const source = `
            let msg = "// @face string_face scalar";
            // @face real_face scalar
        `;
        const report = scanner.scan(source);
        expect(report.directives.faces.some(f => f.name === 'string_face')).toBe(false);
        expect(report.directives.faces.some(f => f.name === 'real_face')).toBe(true);
    });

    it('should correctly parse the // @grid and // @ghosts directives', () => {
        const source = `
            // @grid 2x2x1
            // @ghosts 2
        `;
        const report = scanner.scan(source);
        expect(report.directives.grid).toEqual({ x: 2, y: 2, z: 1 });
        expect(report.directives.ghosts).toBe(2);
    });

    it('should be case-insensitive and handle weird spacing', () => {
        const source = `
            //    @GRID    4x8
            // @FACE    wave   SCALAR
        `;
        const report = scanner.scan(source);
        expect(report.directives.grid).toEqual({ x: 4, y: 8, z: 1 });
        expect(report.directives.faces.some(f => f.name === 'wave')).toBe(true);
    });
});
