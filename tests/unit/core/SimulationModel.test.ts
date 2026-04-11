import { describe, it, expect, beforeEach } from 'vitest';
import { SimulationModel } from '../../../src/core/SimulationModel';
import { DataContract } from '../../../src/infrastructure/DataContract';
import { createParam } from '../../../src/infrastructure/PhysicalParam';

describe('SimulationModel', () => {
    let model: SimulationModel;
    const mockDescriptor: any = {
        name: "TestEngine",
        faces: [{ name: "u", type: "field", isPingPong: true }],
        rules: [],
        requirements: { ghostCells: 1, pingPong: true }
    };

    beforeEach(() => {
        const contract = new DataContract(mockDescriptor);
        model = new SimulationModel(contract);
    });

    it('should register and update parameters with clamping', () => {
        model.registerParam(createParam('viscosity', 0.1, { min: 0.01, max: 0.5 }));
        
        // Valid update
        expect(model.setParam('viscosity', 0.2)).toBe(true);
        expect(model.getParam('viscosity')?.value).toBe(0.2);
        expect(model.getParam('viscosity')?.isDirty).toBe(true);

        // Clamping min
        model.setParam('viscosity', 0.001);
        expect(model.getParam('viscosity')?.value).toBe(0.01);

        // Clamping max
        model.setParam('viscosity', 2.0);
        expect(model.getParam('viscosity')?.value).toBe(0.5);
    });

    it('should track invariants', () => {
        const rule = { name: 'MassConservation', kernel: '...' };
        model.addInvariant(rule);
        expect(model.getInvariants()).toContain(rule);
    });

    it('should flag parameters as dirty only when value changes', () => {
        model.registerParam(createParam('test', 1.0));
        const p = model.getParam('test')!;
        
        p.isDirty = false;
        model.setParam('test', 1.0); // No change
        expect(p.isDirty).toBe(false);

        model.setParam('test', 2.0); // Change
        expect(p.isDirty).toBe(true);
    });
});
