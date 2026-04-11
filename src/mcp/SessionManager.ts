import { GpuEngine } from '../core/GpuEngine.js';
import { GpuCoreFactory } from '../core/GpuCoreFactory.js';
import * as crypto from 'node:crypto';

export interface EngineSession {
    id: string;
    engine: GpuEngine;
    manifest: any;
    kernels: Record<string, string>;
    createdAt: number;
    tick: number;
    customLabel?: string;
}

export class SessionManager {
    private sessions = new Map<string, EngineSession>();
    private factory = new GpuCoreFactory();

    /**
     * Creates a new simulation session.
     */
    async create(manifest: any, name?: string): Promise<EngineSession> {
        const id = crypto.randomUUID();
        
        const engine = await this.factory.build(manifest.config, manifest.engine);
        
        const session: EngineSession = {
            id,
            engine,
            manifest,
            kernels: {},
            createdAt: Date.now(),
            tick: 0,
            customLabel: name
        };
        
        this.sessions.set(id, session);
        return session;
    }

    /**
     * Retrieves an active session by ID.
     */
    get(id: string): EngineSession | undefined {
        return this.sessions.get(id);
    }

    /**
     * Lists all active session IDs and their metadata.
     */
    list() {
        return Array.from(this.sessions.values()).map(s => ({
            id: s.id,
            label: s.customLabel || s.manifest.engine.label || 'No Label',
            dimensions: s.manifest.config.dimensions,
            createdAt: s.createdAt,
            tick: s.tick
        }));
    }

    /**
     * Closes a session and frees GPU resources.
     */
    destroy(id: string): boolean {
        const session = this.sessions.get(id);
        if (session) {
            session.engine.destroy();
            this.sessions.delete(id);
            return true;
        }
        return false;
    }

    /**
     * Shutdown all sessions.
     */
    destroyAll() {
        for (const id of this.sessions.keys()) {
            this.destroy(id);
        }
    }
}
