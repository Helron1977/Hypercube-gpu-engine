import { describe, it, expect } from 'vitest';
import { createParam } from '../../../src/infrastructure/PhysicalParam';

describe('PhysicalParam', () => {
    it('should create parameter with initial value and dirty flag', () => {
        const p = createParam('test', 1.0, { min: 0, max: 2, unit: 'm' });
        expect(p.name).toBe('test');
        expect(p.value).toBe(1.0);
        expect(p.isDirty).toBe(true);
        expect(p.min).toBe(0);
        expect(p.unit).toBe('m');
    });
});
