import { WgslReflect } from 'wgsl_reflect';

/**
 * ManifestAuditResult
 * Data structure for audit reporting.
 */
export interface ManifestAuditResult {
    valid: boolean;
    errors: string[];
}

export class ManifestValidator {
    private static VALID_TYPES = ['scalar', 'vector', 'tensor', 'tensor3D', 'atomic', 'atomic_f32'];
    private static RESERVED_HYPERCUBE = new Set(['uniforms', 'data', 'dataAtomic', 'globals', 'HYPERCUBE_WG_X', 'HYPERCUBE_WG_Y', 'HYPERCUBE_WG_Z']);
    private static IDENTIFIER_REGEX = /^[a-zA-Z_][a-zA-Z0-9_]*$/;

    public static validate(manifest: any): ManifestAuditResult {
        return this.audit(manifest);
    }

    public static audit(manifest: any): ManifestAuditResult {
        const errors: string[] = [];
        
        this.auditTopology(manifest, errors);
        this.auditLexicon(manifest, errors);
        this.auditConnectivity(manifest, errors);
        this.auditParams(manifest, errors);
        this.auditHardwareLimits(manifest, errors);

        // Silenced for MCP compatibility
        return {
            valid: errors.length === 0,
            errors
        };
    }

    private static auditTopology(manifest: any, errors: string[]): void {
        if (!manifest.engine) errors.push("[audit] [topology] missing engine name.");
        if (manifest.dimensions) {
            const d = manifest.dimensions;
            if (d.nx <= 0) errors.push(`[audit] [topology] invalid dimension nx: ${d.nx}.`);
            if (d.ny <= 0) errors.push(`[audit] [topology] invalid dimension ny: ${d.ny}.`);
            if (d.nz !== undefined && d.nz <= 0) errors.push(`[audit] [topology] invalid dimension nz: ${d.nz}.`);
        }
    }

    private static auditLexicon(manifest: any, errors: string[]): void {
        const faces = manifest.faces || [];
        const globals = manifest.globals || [];
        const wgslKeywords = ['let','var','fn','type','struct','array','f32','i32','u32','vec2','vec3','vec4','bool','atomic'];

        const checkName = (name: string, type: string, idx: number) => {
            if (!name) {
                errors.push(`[audit] [lexicon] missing ${type} name at index ${idx}.`);
                return;
            }
            if (!this.IDENTIFIER_REGEX.test(name)) {
                errors.push(`[audit] [lexicon] invalid nomenclature for ${type} '${name}'. Must be a valid WGSL identifier.`);
            }
            if (this.RESERVED_HYPERCUBE.has(name)) {
                errors.push(`[audit] [lexicon] reserved keyword collision (Hypercube): '${name}'.`);
            }
            if (wgslKeywords.includes(name)) {
                errors.push(`[audit] [lexicon] reserved keyword collision (WGSL): '${name}'.`);
            }
        };

        faces.forEach((f: any, idx: number) => checkName(f.name, 'face', idx));
        globals.forEach((g: any, idx: number) => checkName(g.name, 'global', idx));
    }

    private static auditConnectivity(manifest: any, errors: string[]): void {
        const faces = manifest.faces || [];
        const rules = manifest.rules || [];
        const activeFaceNames = new Set<string>();

        // 1. Face Integrity (Duplicates & Types)
        faces.forEach((f: any) => {
            if (!f.name) return;
            if (activeFaceNames.has(f.name)) {
                errors.push(`[audit] [connectivity] duplicate face name detected: '${f.name}'.`);
            }
            activeFaceNames.add(f.name);

            if (!f.type) errors.push(`[audit] [connectivity] missing type for face '${f.name}'.`);
            else if (f.type && !this.VALID_TYPES.includes(f.type)) {
                errors.push(`[audit] [connectivity] invalid type '${f.type}' for face '${f.name}'.`);
            }
        });

        // Resource cross-referencing
        rules.forEach((r: any, idx: number) => {
            const rFaces = r.faces || [];
            rFaces.forEach((rf: string) => {
                if (!activeFaceNames.has(rf)) {
                    errors.push(`[audit] [connectivity] rule referencing non-existent face: '${rf}' at rule index ${idx}.`);
                }
            });
        });
    }

    private static auditParams(manifest: any, errors: string[]): void {
        const params = manifest.config?.params || {};
        for (const [name, p] of Object.entries(params)) {
            if (typeof p === 'object' && p !== null) {
                const param = p as any;
                if (param.min !== undefined && param.max !== undefined && param.min > param.max) {
                    errors.push(`[audit] [params] invalid range for parameter '${name}': min (${param.min}) > max (${param.max}).`);
                }
                if (param.value !== undefined && param.min !== undefined && param.value < param.min) {
                    errors.push(`[audit] [params] parameter '${name}' initial value (${param.value}) is below min (${param.min}).`);
                }
                if (param.value !== undefined && param.max !== undefined && param.value > param.max) {
                    errors.push(`[audit] [params] parameter '${name}' initial value (${param.value}) is above max (${param.max}).`);
                }
            }
        }
    }

    private static auditHardwareLimits(manifest: any, errors: string[]): void {
        const faces = manifest.faces || [];
        if (faces.length > 16) {
            errors.push(`[audit] [hardware] hardware limit exceeded: max 16 faces allowed, found ${faces.length}.`);
        }
        
        const globals = manifest.globals || [];
        globals.forEach((g: any) => {
            if (g.name && (!g.count || g.count <= 0)) {
                errors.push(`[audit] [hardware] missing or invalid count for global '${g.name}'.`);
            }
        });
    }
}
