import { describe, it, expect } from 'vitest';
import { WgslAudit } from '../../../src/infrastructure/wgsl/WgslAudit';

describe('WgslAudit: WGSL Structural and Lexical Validation', () => {

    it('should validate correctly with a compliant WGSL source', () => {
        const validWgsl = `
            struct Uniforms {
                nx: u32,
                ny: u32,
                nz: u32,
                ghosts: u32,
                strideFace: u32,
                strideRow: u32,
                params: array<f32, 16>,
                faces: array<u32, 32>
            }
            @group(0) @binding(0) var<storage, read_write> main_pipe: array<f32>;
            @group(0) @binding(4) var<uniform> uniforms: Uniforms;

            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, HYPERCUBE_WG_Z)
            fn main() {}
        `;
        const result = WgslAudit.audit(validWgsl);
        expect(result.valid).toBe(true);
        expect(result.errors).toHaveLength(0);
    });

    it('should fail if the "Uniforms" struct is missing', () => {
        const invalidWgsl = `
            @group(0) @binding(0) var<storage, read_write> main_pipe: array<f32>;
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, HYPERCUBE_WG_Z)
            fn main() {}
        `;
        const result = WgslAudit.audit(invalidWgsl);
        expect(result.valid).toBe(false);
        expect(result.errors).toContain("Missing 'Uniforms' struct definition.");
    });

    it('should fail if hardcoded @workgroup_size is detected', () => {
        const invalidWgsl = `
            struct Uniforms { nx: u32 }
            @compute @workgroup_size(8, 8, 1)
            fn main() {}
        `;
        const result = WgslAudit.audit(invalidWgsl);
        expect(result.valid).toBe(false);
        expect(result.errors).toContain("Hardcoded @workgroup_size detected. Use @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, HYPERCUBE_WG_Z)");
    });

    it('should fail if there is a binding collision', () => {
        const collisionWgsl = `
            struct Uniforms { nx: u32 }
            @group(0) @binding(0) var<storage, read_write> pipeA: array<f32>;
            @group(0) @binding(0) var<storage, read_write> pipeB: array<f32>;
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, HYPERCUBE_WG_Z)
            fn main() {}
        `;
        const result = WgslAudit.audit(collisionWgsl);
        expect(result.valid).toBe(false);
        expect(result.errors.some(e => e.includes("Binding collision"))).toBe(true);
    });

    it('should warn if standard bindings 0_0 or 0_1 are missing', () => {
        const missingBindingsWgsl = `
            struct Uniforms { nx: u32 }
            @group(0) @binding(2) var<storage, read_write> other: array<f32>;
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, HYPERCUBE_WG_Z)
            fn main() {}
        `;
        const result = WgslAudit.audit(missingBindingsWgsl);
        expect(result.warnings).toContain("Binding 0_0 ('data' buffer) undefined.");
        expect(result.warnings).toContain("Binding 0_4 ('uniforms' buffer) undefined.");
    });

    it('should catch reflection parser errors', () => {
        const brokenWgsl = `
            struct Uniforms { nx: u32 }
            @compute @workgroup_size(HYPERCUBE_WG_X
            fn main() {}
        `;
        const result = WgslAudit.audit(brokenWgsl);
        expect(result.valid).toBe(false);
        expect(result.errors[0]).toContain("Reflection Parser Error");
    });
});
