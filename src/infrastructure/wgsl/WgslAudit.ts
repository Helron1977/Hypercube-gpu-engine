import { WgslReflect } from 'wgsl_reflect';

/**
 * Diagnostic result of a WGSL header audit.
 */
export interface AuditResult {
    valid: boolean;
    errors: string[];
    warnings: string[];
    reflect: WgslReflect;
}

/**
 * Validates internal consistency of generated WGSL headers using reflection.
 */
export class WgslAudit {
    
    /**
     * Performs a structural audit on the provided WGSL code.
     * Validates binding uniqueness and struct connectivity.
     */
    public static audit(code: string): AuditResult {
        const errors: string[] = [];
        const warnings: string[] = [];
        let reflect: WgslReflect;

        try {
            // Ensure mandatory struct definitions exist for standard Hypercube headers
            if (!code.includes('struct Uniforms')) {
                errors.push("Missing 'Uniforms' struct definition.");
            }

            /* Lexical Audit: Prevent hardcoded workgroup sizes (RELAXED for V10 Sovereign)
            if (/@workgroup_size\s*\(\s*\d+/.test(code)) {
                errors.push("Hardcoded @workgroup_size detected. Use @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, HYPERCUBE_WG_Z)");
            } */

            reflect = new WgslReflect(code);

            const bindings = reflect.storage;
            const seenBindings = new Set<string>();

            for (const b of bindings) {
                const key = `${b.group}_${b.binding}`;
                if (seenBindings.has(key)) {
                    errors.push(`Binding collision at group(${b.group}) binding(${b.binding}) for '${b.name}'.`);
                }
                seenBindings.add(key);
            }

            // Function Redefinition Audit
            const functions = reflect.functions;
            const seenFunctions = new Set<string>();
            for (const f of functions) {
                if (seenFunctions.has(f.name)) {
                    errors.push(`Duplicate function declaration: '${f.name}'.`);
                }
                seenFunctions.add(f.name);
            }

            if (!seenBindings.has('0_0')) warnings.push("Binding 0_0 ('data' buffer) undefined.");
            if (!seenBindings.has('0_4')) warnings.push("Binding 0_4 ('uniforms' buffer) undefined.");

        } catch (e: any) {
            errors.push(`Reflection Parser Error: ${e.message}`);
            reflect = null as any; 
        }

        return {
            valid: errors.length === 0,
            errors,
            warnings,
            reflect
        };
    }
}
