import { describe, it, expect } from 'vitest';
import { WgslHeaderGenerator } from '../../src/dispatchers/WgslHeaderGenerator';
import { UniformLayoutValues } from '../../src/dispatchers/UniformLayout';

describe('ShaderHeader: WGSL Generation Conformity Verification', () => {

    it('should generate get_params mapping matching the Uniforms struct (params array)', () => {
        const paramNames = ['density', 'viscosity', 'p2'];
        const faces = [{ name: 'phi', type: 'scalar', numSlots: 2, pointerOffset: 0 }];

        const header = WgslHeaderGenerator.getHeader('init', faces as any, UniformLayoutValues, [], false, false, paramNames);
        const code = header.code;

        // 1. Audit SimulationParams Struct
        expect(code).toContain('struct SimulationParams {');
        expect(code).toContain('density: f32,');
        expect(code).toContain('viscosity: f32,');

        // Simulation parameter accessor verification
        expect(code).toContain('fn get_params() -> SimulationParams {');
        expect(code).toContain('uniforms.params[0u]');
        expect(code).toContain('uniforms.params[1u]');
        expect(code).toContain('uniforms.params[2u]');

        // Anti-regression
        expect(code).not.toContain('uniforms.p0');
    });

    it('should generate face accessors matching the Uniforms struct (faces array)', () => {
        const faces = [{ name: 'velocity', type: 'scalar', numSlots: 2, pointerOffset: 4 }];

        const header = WgslHeaderGenerator.getHeader('init', faces as any, UniformLayoutValues, [], false, false, []);
        const code = header.code;

        // Now/Next state accessor verification
        expect(code).toContain('fn write_velocity_Now(x: u32, y: u32, val: f32)');
        expect(code).toContain('uniforms.faces[4u] * uniforms.strideFace');

        expect(code).toContain('fn write_velocity_Next(x: u32, y: u32, val: f32)');
        expect(code).toContain('uniforms.faces[5u] * uniforms.strideFace');
    });

    it('should include correct indexing macros (getIndex, getIndex3D)', () => {
        const header = WgslHeaderGenerator.getHeader('init', [], UniformLayoutValues, [], false, false, []);
        const code = header.code;

        expect(code).toContain('fn getIndex(x: u32, y: u32) -> u32');
        expect(code).toContain('uniforms.nx + uniforms.ghosts * 2u');

        expect(code).toContain('fn getIndex3D(x: u32, y: u32, z: u32) -> u32');
    });
});
