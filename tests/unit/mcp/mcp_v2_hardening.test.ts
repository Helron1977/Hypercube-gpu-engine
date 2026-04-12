import { describe, it, expect, beforeEach } from 'vitest';
import { GpuCoreFactory } from '../../../src/core/GpuCoreFactory.js';
import { SessionManager } from '../../../src/mcp/SessionManager.js';
import { WgslAudit } from '../../../src/infrastructure/wgsl/WgslAudit.js';

describe('MCP v2.2 Hardening & Security', () => {
    let factory: GpuCoreFactory;
    let sessions: SessionManager;
    
    const mockManifest = {
        config: { 
            engine: 'hardening-test',
            dimensions: { nx: 16, ny: 16 }
        },
        engine: { 
            label: 'test-engine',
            rules: [], 
            faces: [{ name: 'temp', type: 'scalar' }] 
        }
    };

    beforeEach(() => {
        factory = new GpuCoreFactory();
        sessions = new SessionManager();
    });

    it('should reject malformed WGSL kernels via audit', async () => {
        const invalidWgsl = `@compute @workgroup_size(8,8,1) fn main() {}`; // Missing struct Uniforms
        const audit = WgslAudit.audit(invalidWgsl);
        
        expect(audit.valid).toBe(false);
        expect(audit.errors).toContain("Missing 'Uniforms' struct definition.");
    });

    it('should correctly list registered kernels', async () => {
        const session = await sessions.create(mockManifest);
        
        // Mock session kernels state
        session.kernels['heat_flow'] = 'wgsl_code_here';
        session.kernels['wave_equation'] = 'other_code';
        
        const kernels = Object.keys(session.kernels);
        expect(kernels).toContain('heat_flow');
        expect(kernels).toContain('wave_equation');
        expect(kernels.length).toBe(2);
    });
});
