import { describe, it, expect } from 'vitest';
import { DataContract } from '../../src/DataContract';
import { WgslHeaderGenerator } from '../../src/dispatchers/WgslHeaderGenerator';
import { UniformLayoutValues } from '../../src/dispatchers/UniformLayout';
import { EngineDescriptor } from '../../src/types';

describe('Manifest: Deterministic Architecture', () => {

    it('should prioritize explicit is3D flag over face nomenclature in DataContract', () => {
        const descriptor: EngineDescriptor = {
            name: 'test', version: '1.0.0',
            faces: [
                { name: 'u', type: 'scalar', isSynchronized: true }
            ],
            rules: [],
            requirements: { ghostCells: 1, pingPong: true, is3D: true }
        };

        const contract = new DataContract(descriptor);
        const mappings = contract.getFaceMappings();
        const uMapping = mappings.find(m => m.name === 'u')!;


        const descriptor3D: EngineDescriptor = {
            name: 'test', version: '1.0.0',
            faces: [{ name: 'f', type: 'tensor', isSynchronized: true }],
            rules: [],
            requirements: { ghostCells: 1, pingPong: true, is3D: true }
        };
        const contract3D = new DataContract(descriptor3D);
        const fMapping = contract3D.getFaceMappings().find(m => m.name === 'f')!;

        expect(fMapping.numComponents).toBe(27); // 3D Tensor context
    });

    it('should ignore 3D nomenclature if is3D is explicitly false', () => {
        const descriptor: EngineDescriptor = {
            name: 'test', version: '1.0.0',
            faces: [{ name: 'f_z', type: 'tensor', isSynchronized: true }],
            rules: [],
            requirements: { ghostCells: 1, pingPong: true, is3D: false }
        };

        const contract = new DataContract(descriptor);
        const fMapping = contract.getFaceMappings().find(m => m.name === 'f_z')!;

        expect(fMapping.numComponents).toBe(9); // 2D Tensor context (forced by manifest)
    });

    it('should inject Binding 2 based on explicit usesAtomics flag, even with empty WGSL source', () => {
        const faceMappings = [
            { name: 'rho', type: 'atomic_f32', numSlots: 2, numComponents: 1, pointerOffset: 0 },
        ] as any;

        // Force Atomics flag injection
        const { code, usesAtomics } = WgslHeaderGenerator.getHeader('Update', faceMappings, UniformLayoutValues, [], true);

        expect(usesAtomics).toBe(true);
        expect(code).toContain('@group(0) @binding(3) var<storage, read_write> sync_pipe: array<atomic<i32>>;');
        expect(code).toContain('fn _hypercube_atomicAddF32');
    });

    it('should NOT inject Binding 2 if usesAtomics is explicitly false, despite having atomic face types', () => {
        const faceMappings = [
            { name: 'rho', type: 'atomic_f32', numSlots: 2, numComponents: 1, pointerOffset: 0 },
        ] as any;

        // Explicit Atomics disable
        const { code, usesAtomics } = WgslHeaderGenerator.getHeader('Update', faceMappings, UniformLayoutValues, [], false);

        expect(usesAtomics).toBe(false);
        expect(code).not.toContain('@group(0) @binding(3)');
    });

    it('should inject Binding 3 based on explicit usesGlobals flag', () => {
        const globalMappings = [{ name: 'test', type: 'f32', count: 1, byteOffset: 0 }];

        const { code, usesGlobals } = WgslHeaderGenerator.getHeader('Update', [], UniformLayoutValues, globalMappings, false, true);

        expect(usesGlobals).toBe(true);
        expect(code).toContain('@group(0) @binding(4) var<storage, read_write> control_pipe: array<f32>;');
        expect(code).toContain('fn read_global_test');
    });

});
