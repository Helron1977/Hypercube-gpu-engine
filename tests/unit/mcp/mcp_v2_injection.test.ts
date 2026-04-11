import { describe, it, expect, beforeEach } from 'vitest';
import { GpuCoreFactory } from '../../../src/core/GpuCoreFactory.js';
import { SessionManager } from '../../../src/mcp/SessionManager.js';
import { ChunkId } from '../../../src/topology/ChunkId.js';

describe('MCP v2 Advanced Injection', () => {
    let factory: GpuCoreFactory;
    let sessions: SessionManager;
    
    const mockManifest = {
        config: { 
            engine: 'injection-test',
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

    it('should inject a volumetric region correctly', async () => {
        const session = await sessions.create(mockManifest);
        const engine = session.engine;
        
        // Mode Region: Fill 4x4 box at top-left
        const regionData = {
            bounds: { x: [0, 3], y: [0, 3], z: [0, 0] },
            value: 42.0
        };

        // Simulate the Tool logic inside test (RMW)
        await engine.io.syncToHost();
        const current = engine.io.readInnerFace(ChunkId.FIRST, 'temp');
        const copy = new Float32Array(current);
        
        // Apply region
        const { bounds, value } = regionData;
        const { nx, ny } = mockManifest.config.dimensions;
        for (let iy = bounds.y[0]; iy <= bounds.y[1]; iy++) {
            for (let ix = bounds.x[0]; ix <= bounds.x[1]; ix++) {
                copy[iy * nx + ix] = value;
            }
        }
        
        engine.io.writeInnerFace(ChunkId.FIRST, 'temp', copy);
        
        // Verify
        const verified = engine.io.readInnerFace(ChunkId.FIRST, 'temp');
        expect(verified[0]).toBe(42.0);
        expect(verified[3]).toBe(42.0);
        expect(verified[4]).toBe(0.0); // Outside X bound
        expect(verified[16 * 3 + 3]).toBe(42.0);
        expect(verified[16 * 4 + 3]).toBe(0.0); // Outside Y bound
    });

    it('should inject a base64 mask correctly', async () => {
        const session = await sessions.create(mockManifest);
        const engine = session.engine;
        
        const faceSize = 16 * 16;
        const mask = new Float32Array(faceSize).fill(0.5);
        mask[10] = 1.0;
        
        const base64 = Buffer.from(mask.buffer).toString('base64');
        
        // Decode and Inject
        const buffer = Buffer.from(base64, 'base64');
        const decoded = new Float32Array(buffer.buffer, buffer.byteOffset, buffer.byteLength / 4);
        engine.io.writeInnerFace(ChunkId.FIRST, 'temp', decoded);
        
        const verified = engine.io.readInnerFace(ChunkId.FIRST, 'temp');
        expect(verified[0]).toBe(0.5);
        expect(verified[10]).toBe(1.0);
    });
});
