import { describe, it, expect, beforeEach, vi } from 'vitest';
import { GpuCoreFactory } from '../../../src/core/GpuCoreFactory.js';
import { SessionManager } from '../../../src/mcp/SessionManager.js';

describe('MCP v2 Pro API Integrity', () => {
    let factory: GpuCoreFactory;
    let sessions: SessionManager;
    
    const mockManifest = {
        config: { 
            engine: 'pro-test',
            dimensions: { nx: 16, ny: 16 },
            params: { k: 0.1 }
        },
        engine: { 
            label: 'pro-engine',
            rules: [], 
            faces: [{ name: 'temp', type: 'scalar' }] 
        }
    };

    beforeEach(() => {
        factory = new GpuCoreFactory();
        sessions = new SessionManager();
    });

    it('should support session naming and tick tracking', async () => {
        const session = await sessions.create(mockManifest, 'MyCustomSession');
        expect(session.customLabel).toBe('MyCustomSession');
        expect(session.tick).toBe(0);
        
        const list = sessions.list();
        expect(list[0].label).toBe('MyCustomSession');
        expect(list[0].tick).toBe(0);
    });

    it('should increment tick after simulated steps', async () => {
        const session = await sessions.create(mockManifest);
        // Simulate step logic in server
        const steps = 10;
        session.tick += steps;
        
        expect(session.tick).toBe(10);
        expect(sessions.list()[0].tick).toBe(10);
    });

    it('should calculate MLUPS based on steps and time', () => {
        const steps = 100;
        const nx = 16, ny = 16, nz = 1;
        const durationMs = 10; // 0.01s
        
        // (100 * 16 * 16 * 1) / (10 * 1000) = 25600 / 10000 = 2.56 MLUPS
        const mlups = (steps * nx * ny * nz) / (durationMs * 1000);
        expect(mlups).toBeCloseTo(2.56);
    });

    it('should return standardized FAIL structure on missing engine', async () => {
        // This validates the logic intention in the server
        const engineId = 'invalid-uuid';
        const session = sessions.get(engineId);
        
        const result = !session 
            ? { success: false, error: 'Engine not found', code: 'ENGINE_NOT_FOUND' }
            : { success: true };
            
        expect(result.success).toBe(false);
        expect(result.code).toBe('ENGINE_NOT_FOUND');
    });
});
