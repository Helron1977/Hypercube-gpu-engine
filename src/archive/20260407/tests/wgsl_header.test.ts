import { describe, it, expect } from 'vitest';
import { WgslHeaderGenerator } from '../../src/dispatchers/WgslHeaderGenerator';
import { UniformLayoutValues } from '../../src/dispatchers/UniformLayout';

describe('WgslHeaderGenerator: Macro Generation Verification', () => {

    it('should generate a complete header with bindings, struct, and macros', () => {
        // Face mapping with 4 slots
        const faceMappings = [
            { name: 'rho', type: 'scalar', numSlots: 4, numComponents: 1, pointerOffset: 0 },
        ] as any;

        // Header generation
        const { code: header } = WgslHeaderGenerator.getHeader('Update', faceMappings, UniformLayoutValues, [], false, false);

        // Bindings verification
        expect(header).toContain('@group(0) @binding(0) var<storage, read_write> main_pipe: array<f32>;');
        expect(header).toContain('@group(0) @binding(1) var<uniform> uniforms: Uniforms;');

        // Struct verification
        expect(header).toContain('struct Uniforms {');
        expect(header).toContain('faces: array<u32, 16>,');

        // Utilities verification
        expect(header).toContain('fn getIndex(x: u32, y: u32) -> u32');
        expect(header).toContain('fn getIndex3D(x: u32, y: u32, z: u32) -> u32');

        // Macro nomenclature verification
        expect(header).toContain('fn read_rho_Now(');
        expect(header).toContain('fn write_rho_Next(');
        expect(header).toContain('fn read_rho_Old(');
        expect(header).toContain('fn read_rho_Base(');
    });

    it('should only generate physical slots defined by numSlots', () => {
        // Face mapping with 2 slots
        const faceMappings = [
            { name: 'vel', type: 'vector', numSlots: 2, numComponents: 3, pointerOffset: 0 },
        ] as any;

        const { code: header } = WgslHeaderGenerator.getHeader('Audit', faceMappings, UniformLayoutValues, [], false, false);

        expect(header).toContain('fn read_vel_Now(');
        expect(header).toContain('fn write_vel_Next(');

        expect(header).not.toContain('fn read_vel_Old(');
        expect(header).not.toContain('fn read_vel_Base(');
    });

    it('should correctly reflect custom workgroup sizes in overrides', () => {
        const { code: header } = WgslHeaderGenerator.getHeader('Test', [], UniformLayoutValues, [], false, false, [], { x: 16, y: 16, z: 2 });

        expect(header).toContain('override HYPERCUBE_WG_X: u32 = 16u;');
        expect(header).toContain('override HYPERCUBE_WG_Y: u32 = 16u;');
        expect(header).toContain('override HYPERCUBE_WG_Z: u32 = 2u;');
    });

});
