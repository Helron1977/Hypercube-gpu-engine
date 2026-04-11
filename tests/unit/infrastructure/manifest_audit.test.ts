import { describe, it, expect } from 'vitest';
import { ManifestValidator } from '../../../src/infrastructure/builders/ManifestValidator';

describe('Manifest: Structural Validation', () => {

    it('should validate a correct minimal manifest', () => {
        const manifest = {
            engine: "TestEngine",
            dimensions: { nx: 8, ny: 8, nz: 1 },
            faces: [{ name: "temp", type: "scalar" }],
            rules: [{ type: "update", faces: ["temp"] }]
        };
        const result = ManifestValidator.audit(manifest);
        expect(result.valid).toBe(true);
        expect(result.errors).toHaveLength(0);
    });

    it('should fail if face name is missing', () => {
        const manifest = {
            faces: [{ type: "scalar" }]
        };
        const result = ManifestValidator.audit(manifest as any);
        expect(result.valid).toBe(false);
        expect(result.errors.some(e => e.includes("face name"))).toBe(true);
    });

    it('should fail if face type is invalid', () => {
        const manifest = {
            faces: [{ name: "temp", type: "plasma" }] // 'plasma' is unknown
        };
        const result = ManifestValidator.audit(manifest as any);
        expect(result.valid).toBe(false);
        expect(result.errors.some(e => e.includes("invalid type"))).toBe(true);
    });

    it('should fail if face names are duplicated', () => {
        const manifest = {
            faces: [
                { name: "temp", type: "scalar" },
                { name: "temp", type: "vector" }
            ]
        };
        const result = ManifestValidator.audit(manifest as any);
        expect(result.valid).toBe(false);
        expect(result.errors.some(e => e.includes("duplicate"))).toBe(true);
    });

    it('should fail if dimensions are zero or negative', () => {
        const manifest = {
            dimensions: { nx: 0, ny: -1 }
        };
        const result = ManifestValidator.audit(manifest as any);
        expect(result.valid).toBe(false);
        expect(result.errors.some(e => e.includes("dimension"))).toBe(true);
    });

    it('should fail if face name contains special characters or spaces', () => {
        const manifest = {
            faces: [{ name: "temp (2)", type: "scalar" }]
        };
        const result = ManifestValidator.audit(manifest as any);
        expect(result.valid).toBe(false);
        expect(result.errors.some(e => e.includes("nomenclature"))).toBe(true);
    });

    it('should fail if a rule references a non-existent face', () => {
        const manifest = {
            faces: [{ name: "temp", type: "scalar" }],
            rules: [{ type: "update", faces: ["unknown_face"] }]
        };
        const result = ManifestValidator.audit(manifest as any);
        expect(result.valid).toBe(false);
        expect(result.errors.some(e => e.includes("referencing"))).toBe(true);
    });

    it('should fail if number of faces exceeds hardware limit (16)', () => {
        const manifest = {
            faces: Array.from({ length: 20 }, (_, i) => ({ name: `f${i}`, type: "scalar" }))
        };
        const result = ManifestValidator.audit(manifest as any);
        expect(result.valid).toBe(false);
        expect(result.errors.some(e => e.includes("hardware limit"))).toBe(true);
    });

    it('should fail if face name is a reserved keyword (vec3)', () => {
        const manifest = {
            faces: [{ name: "vec3", type: "scalar" }]
        };
        const result = ManifestValidator.audit(manifest as any);
        expect(result.valid).toBe(false);
        expect(result.errors.some(e => e.includes("reserved"))).toBe(true);
    });

    it('should fail if face name is a reserved Hypercube keyword (uniforms)', () => {
        const manifest = {
            faces: [{ name: "uniforms", type: "scalar" }]
        };
        const result = ManifestValidator.audit(manifest as any);
        expect(result.valid).toBe(false);
        expect(result.errors.some(e => e.includes("reserved"))).toBe(true);
    });
});
