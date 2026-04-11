/**
 * Semantic representation of a physical parameter in a simulation.
 * Extends raw numerical values with metadata for observability and stability.
 */
export interface PhysicalParam {
    /** Technical identifier (must match manifest) */
    name: string;
    
    /** Current value of the parameter */
    value: number;
    
    /** Hard lower bound for numerical stability */
    min?: number;
    
    /** Hard upper bound for numerical stability */
    max?: number;
    
    /** Physical unit (SI or arbitrary) */
    unit?: string;
    
    /** Human-readable description */
    description?: string;
    
    /** Flag indicating the value has changed and needs GPU sync */
    isDirty: boolean;
}

/**
 * Utility to create a PhysicalParam from a name and value.
 */
export function createParam(name: string, value: number, options: Partial<Omit<PhysicalParam, 'name' | 'value'>> = {}): PhysicalParam {
    return {
        name,
        value,
        isDirty: true,
        ...options
    };
}
