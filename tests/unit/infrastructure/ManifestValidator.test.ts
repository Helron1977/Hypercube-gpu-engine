import { describe, it, expect } from 'vitest';
import { ManifestValidator } from '../../../src/infrastructure/builders/ManifestValidator';

describe('ManifestValidator: Integrity Audit', () => {

    it('should validate a correct manifest', () => {
        const manifest = {
            engine: 'FluentCore',
            dimensions: { nx: 128, ny: 128 },
            faces: [{ name: 'u', type: 'scalar' }],
            rules: [{ type: 'Advection', faces: ['u'] }]
        };

        const result = ManifestValidator.validate(manifest);
        expect(result.valid).toBe(true);
        expect(result.errors).toHaveLength(0);
    });

    it('should identify missing engine name', () => {
        const manifest = {
            dimensions: { nx: 128, ny: 128 },
            faces: [{ name: 'u', type: 'scalar' }]
        };

        const result = ManifestValidator.validate(manifest);
        expect(result.valid).toBe(false);
        expect(result.errors).toContain('[audit] [topology] missing engine name.');
    });

    it('should identify invalid dimensions', () => {
        const manifest = {
            engine: 'FluentCore',
            dimensions: { nx: 0, ny: -1, nz: 0 },
            faces: [{ name: 'u', type: 'scalar' }]
        };

        const result = ManifestValidator.validate(manifest);
        expect(result.valid).toBe(false);
        expect(result.errors).toContain('[audit] [topology] invalid dimension nx: 0.');
        expect(result.errors).toContain('[audit] [topology] invalid dimension ny: -1.');
        expect(result.errors).toContain('[audit] [topology] invalid dimension nz: 0.');
    });

    it('should identify invalid lexicons', () => {
        const manifest = {
            engine: 'FluentCore',
            faces: [
                { name: '', type: 'scalar' }, // Missing name
                { name: '1invalid', type: 'scalar' }, // Invalid WGSL identifier
                { name: 'uniforms', type: 'scalar' }, // Reserved Hypercube key
                { name: 'array', type: 'scalar' } // Reserved WGSL keyword
            ]
        };

        const result = ManifestValidator.validate(manifest);
        expect(result.valid).toBe(false);
        expect(result.errors).toContain("[audit] [lexicon] missing face name at index 0.");
        expect(result.errors).toContain("[audit] [lexicon] invalid nomenclature for face '1invalid'. Must be a valid WGSL identifier.");
        expect(result.errors).toContain("[audit] [lexicon] reserved keyword collision (Hypercube): 'uniforms'.");
        expect(result.errors).toContain("[audit] [lexicon] reserved keyword collision (WGSL): 'array'.");
    });

    it('should identify connectivity issues', () => {
        const manifest = {
            engine: 'FluentCore',
            faces: [
                { name: 'u', type: 'scalar' },
                { name: 'u', type: 'scalar' }, // Duplicate
                { name: 'v' } // Missing type
            ],
            rules: [
                { type: 'Advection', faces: ['ghost_face'] } // Non-existent face
            ]
        };

        const result = ManifestValidator.validate(manifest);
        expect(result.valid).toBe(false);
        expect(result.errors).toContain("[audit] [connectivity] duplicate face name detected: 'u'.");
        expect(result.errors).toContain("[audit] [connectivity] missing type for face 'v'.");
        expect(result.errors).toContain("[audit] [connectivity] rule referencing non-existent face: 'ghost_face' at rule index 0.");
    });

    it('should enforce hardware face limits', () => {
        const faces = [];
        for (let i = 0; i < 17; i++) faces.push({ name: `f${i}`, type: 'scalar' });
        
        const manifest = {
            engine: 'FluentCore',
            faces
        };

        const result = ManifestValidator.validate(manifest);
        expect(result.valid).toBe(false);
        expect(result.errors).toContain("[audit] [hardware] hardware limit exceeded: max 16 faces allowed, found 17.");
    });
    it('should identify invalid physical parameters ranges', () => {
        const manifest = {
            engine: 'FluentCore',
            config: {
                params: {
                    viscosity: { value: 0.1, min: 0.5, max: 0.2 } // Invalid: min > max
                }
            }
        };

        const result = ManifestValidator.validate(manifest);
        expect(result.valid).toBe(false);
        expect(result.errors).toContain("[audit] [params] invalid range for parameter 'viscosity': min (0.5) > max (0.2).");
    });

    it('should identify invalid global buffer counters', () => {
        const manifest = {
            engine: 'FluentCore',
            globals: [{ name: 'props', type: 'f32', count: 0 }] // Invalid count
        };

        const result = ManifestValidator.validate(manifest);
        expect(result.valid).toBe(false);
        expect(result.errors).toContain("[audit] [hardware] missing or invalid count for global 'props'.");
    });
});
