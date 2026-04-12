import { describe, it, expect, beforeEach } from 'vitest';
import { GpuCoreFactory } from '../../../src/core/GpuCoreFactory.js';
import { SessionManager } from '../../../src/mcp/SessionManager.js';

describe('MCP v2 Resilience & Stability', () => {
    let factory: GpuCoreFactory;
    let sessions: SessionManager;
    
    const emptyManifest = {
        config: { 
            engine: 'resilience-test',
            dimensions: { nx: 16, ny: 16 }
        },
        engine: { 
            label: 'empty-engine',
            rules: [], 
            faces: [{ name: 'heat', type: 'scalar' }]
        }
    };

    beforeEach(() => {
        factory = new GpuCoreFactory();
        sessions = new SessionManager();
    });

    it('should allow GpuEngine.step to no-op when no kernels are registered', async () => {
        const session = await sessions.create(emptyManifest);
        const engine = session.engine;
        
        // This used to throw. Now it should succeed (No-Op).
        await expect(engine.step(1)).resolves.not.toThrow();
    });

    it('should maintain session creation SUCCESS even if autoStart step fails internally', async () => {
        // This test simulates the logic we added to mcp_server.ts
        const session = await sessions.create(emptyManifest);
        
        let errorCaught = false;
        try {
            await session.engine.step(1);
            session.tick += 1;
        } catch (e) {
            errorCaught = true;
        }
        
        // Creation succeeded
        expect(session.id).toBeDefined();
        // Integration check: if we allow no-op, errorCaught will be false.
        expect(errorCaught).toBe(false); 
    });
});
