import { DataContract } from '../infrastructure/DataContract';

export interface PhysicalParam {
    name: string;
    value: number;
    min?: number;
    max?: number;
    step?: number;
    unit?: string;
    description?: string;
    isDirty?: boolean;
}

export interface InvariantRule {
    name: string;
    kernel: string;
    description?: string;
}

/**
 * High-level semantic model for orchestrating simulation state and invariants.
 * Bridging the gap between raw compute (GpuDispatcher) and physical meaning.
 */
export class SimulationModel {
    private params: Map<string, PhysicalParam> = new Map();
    private invariants: InvariantRule[] = [];

    constructor(public readonly dataContract: DataContract) { }

    /**
     * Registers a physical parameter with metadata.
     */
    public registerParam(param: PhysicalParam): void {
        this.params.set(param.name, param);
    }

    /**
     * Updates a parameter's value with automatic clamping based on metadata.
     * @returns True if the value was changed and is now dirty.
     */
    public setParam(name: string, value: number): boolean {
        const p = this.params.get(name);
        if (!p) return false;

        let finalValue = value;
        if (p.min !== undefined) finalValue = Math.max(p.min, finalValue);
        if (p.max !== undefined) finalValue = Math.min(p.max, finalValue);

        if (p.value !== finalValue) {
            p.value = finalValue;
            p.isDirty = true;
            return true;
        }
        return false;
    }

    public getParam(name: string): PhysicalParam | undefined {
        return this.params.get(name);
    }

    public getAllParams(): PhysicalParam[] {
        return Array.from(this.params.values());
    }

    /**
     * Registers a global invariant rule to be checked periodically.
     */
    public addInvariant(rule: InvariantRule): void {
        this.invariants.push(rule);
    }

    public getInvariants(): InvariantRule[] {
        return this.invariants;
    }

    /**
     * Technical validation of the current descriptor state.
     */
    public validate(): { valid: boolean; warnings: string[] } {
        const warnings: string[] = [];
        // Future extensions: static analysis of rule causality
        return { valid: true, warnings };
    }
}
