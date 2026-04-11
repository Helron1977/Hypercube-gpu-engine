import { describe, it, expect, beforeEach, vi } from 'vitest';
import { GpuCoreFactory } from '../../../src/core/GpuCoreFactory.js';
import { HypercubeGPUContext } from '../../../src/gpu/HypercubeGPUContext.js';

// Simulacre de SessionManager (à implémenter)
class SessionManager {
    private sessions = new Map<string, any>();
    
    async create(manifest: any, factory: GpuCoreFactory): Promise<string> {
        const id = Math.random().toString(36).substring(7);
        const engine = await factory.build(manifest.config, manifest.engine);
        this.sessions.set(id, { engine, manifest, id });
        return id;
    }
    
    get(id: string) {
        return this.sessions.get(id);
    }
    
    list() {
        return Array.from(this.sessions.keys());
    }
    
    destroy(id: string) {
        const session = this.sessions.get(id);
        if (session) {
            session.engine.destroy();
            this.sessions.delete(id);
        }
    }
}

describe('MCP v2 Session Isolation', () => {
    let factory: GpuCoreFactory;
    let manager: SessionManager;
    
    const mockManifest = {
        config: { 
            engine: 'test-engine',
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
        manager = new SessionManager();
    });

    it('should create multiple independent sessions', async () => {
        const id1 = await manager.create(mockManifest, factory);
        const id2 = await manager.create(mockManifest, factory);
        
        expect(id1).not.toBe(id2);
        expect(manager.list()).toHaveLength(2);
    });

    it('should retrieve correct engine by ID', async () => {
        const id = await manager.create(mockManifest, factory);
        const session = manager.get(id);
        expect(session.id).toBe(id);
        expect(session.engine).toBeDefined();
    });

    it('should cleanup resources on destroy', async () => {
        const id = await manager.create(mockManifest, factory);
        const engine = manager.get(id).engine;
        const destroySpy = vi.spyOn(engine, 'destroy');
        
        manager.destroy(id);
        expect(manager.get(id)).toBeUndefined();
        expect(destroySpy).toHaveBeenCalled();
    });
});
