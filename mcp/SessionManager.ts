import { GpuEngine } from '../src/core/GpuEngine.js';
import { GpuCoreFactory } from '../src/core/GpuCoreFactory.js';
import * as crypto from 'node:crypto';

/**
 * SOVEREIGN SESSION [V9]
 * Represents an active simulation instance managed by an AI/MCP session.
 */
export interface EngineSession {
    id: string;
    engine: GpuEngine;
    createdAt: number;
    source: string;
}

export class SessionManager {
    private sessions = new Map<string, EngineSession>();
    private factory = new GpuCoreFactory();

    /**
     * Spawns a new simulation session from WGSL source.
     * Everything (topology, rules, params) is inferred from the source directives.
     */
    async spawn(source: string, configOverrides: any = {}): Promise<EngineSession> {
        const id = crypto.randomUUID();
        const normalizedOverrides = this.normalizeOverrides(configOverrides);

        // Build engine using the sovereign factory
        const engine = await this.factory.build(`session-${id.substring(0, 8)}`, source, normalizedOverrides);

        const session: EngineSession = {
            id,
            engine,
            source,
            createdAt: Date.now()
        };

        this.sessions.set(id, session);
        return session;
    }

    async step(id: string, steps: number = 1, params?: Record<string, any>): Promise<void> {
        const session = this.sessions.get(id);
        if (!session) throw new Error(`Engine not found: ${id}`);

        const count = Math.max(1, Math.floor(steps));
        if (params && Object.keys(params).length > 0) {
            for (let i = 0; i < count; i++) {
                await session.engine.step(params);
            }
        } else {
            await session.engine.step(count);
        }
    }

    private normalizeOverrides(overrides: any): any {
        if (!overrides || typeof overrides !== 'object') return {};
        if (!overrides.dimensions && (overrides.nx !== undefined || overrides.ny !== undefined || overrides.nz !== undefined)) {
            return {
                ...overrides,
                dimensions: {
                    nx: overrides.nx,
                    ny: overrides.ny,
                    nz: overrides.nz ?? 1
                }
            };
        }
        return overrides;
    }

    /**
     * Retrieves an active session by ID.
     */
    get(id: string): EngineSession | undefined {
        return this.sessions.get(id);
    }

    /**
     * Lists all active sessions with their inferred metadata.
     */
    list() {
        return Array.from(this.sessions.values()).map(s => {
            const report = s.engine.sourceReport;
            return {
                id: s.id,
                name: s.engine.vGrid.dataContract.name || 'Unnamed',
                dimensions: report?.directives?.grid || 'Dynamic',
                createdAt: s.createdAt
            };
        });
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
