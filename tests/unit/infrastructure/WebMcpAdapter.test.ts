import { describe, it, expect, vi, beforeEach } from 'vitest';
import { WebMcpAdapter } from '../../../src/infrastructure/WebMcpAdapter';
import { GpuEngine } from '../../../src/core/GpuEngine';

describe('WebMcpAdapter: Diagnostic Export', () => {

    let mockEngine: any;

    beforeEach(() => {
        mockEngine = {
            io: {
                readFace: vi.fn().mockResolvedValue(new Float32Array([1, 2, 3])),
                writeFaceRaw: vi.fn(),
                syncToDevice: vi.fn()
            },
            vGrid: {
                dimensions: { nx: 128, ny: 128, nz: 1 },
                dataContract: { name: 'TestCore' },
                chunkLayout: { x: 1, y: 1 }
            },
            buffer: {
                byteLength: 1024 * 1024 // 1MB
            }
        };
    });

    it('should export face data to MCP format', async () => {
        const adapter = new WebMcpAdapter(mockEngine as any);
        const result = await adapter.exportFaceToMcp('c0', 'rho');

        expect(mockEngine.io.readFace).toHaveBeenCalledWith('rho');
        expect(result.uri).toBe('mcp://hypercube/simulation/c0/rho');
        expect(result.blob.data).toEqual([1, 2, 3]);
        expect(result.blob.dimensions).toEqual({ nx: 128, ny: 128, nz: 1 });
    });

    it('should diagnostic shortcuts work correctly', async () => {
        const adapter = new WebMcpAdapter(mockEngine as any);
        
        // Test getFaceData
        const data = await adapter.getFaceData('rho', 'c0');
        expect(data).toEqual(new Float32Array([1, 2, 3]));
        
        // Test setFaceData
        adapter.setFaceData('rho', [4, 5, 6], 'c0');
        expect(mockEngine.io.writeFaceRaw).toHaveBeenCalledWith('c0', 'rho', [4, 5, 6]);
        expect(mockEngine.io.syncToDevice).toHaveBeenCalled();
    });

    it('should export diagnostics to MCP format', async () => {
        const adapter = new WebMcpAdapter(mockEngine as any);
        const result = await adapter.exportDiagnosticsToMcp();

        expect(result.engine).toBe('TestCore');
        expect(result.status).toBe('Running');
        expect(result.memoryUsage).toBe('1.00 MB');
    });
});
