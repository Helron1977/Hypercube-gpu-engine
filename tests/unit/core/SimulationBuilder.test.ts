import { describe, it, expect } from 'vitest';
import { SimulationBuilder } from '../../../src/infrastructure/builders/SimulationBuilder';

describe('SimulationBuilder: Manifest Construction API', () => {

    it('should initialize with default values', () => {
        const builder = new SimulationBuilder('Test Sim');
        const manifest = builder.addFace('rho', 'scalar').build();

        expect(manifest.name).toBe('Test Sim');
        expect(manifest.version).toBe('1.0.0');
        expect(manifest.engine.name).toBe('GenericEngine');
        expect(manifest.config.dimensions.nx).toBe(128);
    });

    it('should update dimensions correctly', () => {
        const builder = new SimulationBuilder()
            .withDimensions(256, 128, 64)
            .addFace('test', 'scalar');
        
        const manifest = builder.build();
        expect(manifest.config.dimensions).toEqual({ nx: 256, ny: 128, nz: 64 });
    });

    it('should set engine and ghost cells', () => {
        const builder = new SimulationBuilder()
            .withEngineName('FluidCore')
            .withGhostCells(2)
            .addFace('u', 'vector');
            
        const manifest = builder.build();
        expect(manifest.engine.name).toBe('FluidCore');
        expect(manifest.engine.requirements.ghostCells).toBe(2);
    });

    it('should set 3D mode and default nz', () => {
        const builder = new SimulationBuilder()
            .with3D(true)
            .addFace('v', 'scalar');
            
        const manifest = builder.build();
        expect(manifest.engine.requirements.is3D).toBe(true);
        expect(manifest.config.dimensions.nz).toBe(128);
    });

    it('should add faces and rules accurately', () => {
        const builder = new SimulationBuilder<{ viscosity: number }>()
            .addFace('velocity', 'vector', true, true)
            .addRule('Advection', 'void main() {}', { viscosity: 0.1 }, false, true)
            .withParams({ viscosity: 0.1 });
            
        const manifest = builder.build();
        
        expect(manifest.engine.faces[0]).toEqual({
            name: 'velocity',
            type: 'vector',
            isSynchronized: true,
            isPingPong: true
        });
        
        expect(manifest.engine.rules[0].type).toBe('Advection');
        expect(manifest.engine.rules[0].usesGlobals).toBe(true);
        expect(manifest.config.params.viscosity).toBe(0.1);
    });

    it('should throw error if building without faces', () => {
        const builder = new SimulationBuilder();
        expect(() => builder.build()).toThrow('SimulationBuilder: Engine must have at least one face.');
    });

    it('should throw error if face count exceeds limit', () => {
        const builder = new SimulationBuilder();
        for (let i = 0; i < 65; i++) {
            builder.addFace(`f${i}`, 'scalar');
        }
        expect(() => builder.build()).toThrow('SimulationBuilder: Maximum of 64 faces supported.');
    });
});
