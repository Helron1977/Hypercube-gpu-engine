import { describe, it, expect, vi, beforeEach } from 'vitest';
import { GpuEngine } from '../../../src/core/GpuEngine';
import { DataContract } from '../../../src/infrastructure/DataContract';

describe('GpuEngine: Robustness & Error Handling', () => {
    let mockVGrid: any;
    let mockBuffer: any;
    let mockDispatcher: any;
    let mockParity: any;
    let mockContext: any;

    beforeEach(() => {
        const dc = new DataContract({
            name: 'test',
            version: '1.0',
            requirements: { ghostCells: 1, pingPong: false },
            faces: [{ name: 'valid_face', type: 'scalar' }]
        } as any);

        mockVGrid = {
            dimensions: { nx: 4, ny: 4, nz: 1 },
            config: { params: {} },
            dataContract: dc,
            chunks: [{ id: 'valid_chunk', localDimensions: { nx: 4, ny: 4, nz: 1 } }]
        };

        mockBuffer = {
            layout: { 
                vGrid: mockVGrid,
                getMappingContext: () => ({ 
                    nx: 4, ny: 4, nz: 1, 
                    ghosts: 1, 
                    strideRow: 16, 
                    sliceSize: 64 
                })
            },
            setFaceData: vi.fn(),
            getFaceData: vi.fn().mockReturnValue(new Float32Array(256)),
            syncToDevice: vi.fn(),
            syncToHost: vi.fn(),
            syncFacesToHost: vi.fn()
        };

        mockDispatcher = {
            getRequiredParamNames: vi.fn().mockReturnValue([])
        };

        mockParity = {
            getFaceIndices: vi.fn().mockReturnValue({ read: 0, write: 1 })
        };

        mockContext = { 
            isInitialized: true, 
            isNative: false,
            debug: true,
            alignToUniform: (s: number) => s,
            initialize: vi.fn().mockResolvedValue(undefined),
            device: { pushErrorScope: vi.fn(), popErrorScope: vi.fn().mockResolvedValue(null) } 
        };

    });

    it('should throw if context is not initialized', () => {
        mockContext.isInitialized = false;
        expect(() => new GpuEngine(mockVGrid, mockBuffer, mockDispatcher, mockParity, mockContext))
            .toThrow("[GpuEngine] GPU Context must be initialized");
    });

    describe('Face Validation', () => {
        it('should throw if faceName is unknown in injectData', () => {
            const engine = new GpuEngine(mockVGrid, mockBuffer, mockDispatcher, mockParity, mockContext);
            expect(() => engine.io.injectData('invalid_face', [1, 2]))
                .toThrow("[GpuIo] Unknown face: 'invalid_face'");
        });

        it('should throw if faceName is unknown in readFace', async () => {
            const engine = new GpuEngine(mockVGrid, mockBuffer, mockDispatcher, mockParity, mockContext);
            await expect(engine.io.readFace('invalid_face'))
                .rejects.toThrow("[GpuIo] Unknown face: 'invalid_face'");
        });

        it('should throw if faceName is unknown in reduceField', async () => {
            const engine = new GpuEngine(mockVGrid, mockBuffer, mockDispatcher, mockParity, mockContext);
            await expect(engine.io.reduceField('invalid_face', ''))
                .rejects.toThrow("[GpuIo] Unknown face: 'invalid_face'");
        });
    });

    describe('Chunk Validation', () => {
        it('should throw if chunkId is unknown in readInnerFace', () => {
            const engine = new GpuEngine(mockVGrid, mockBuffer, mockDispatcher, mockParity, mockContext);
            expect(() => engine.io.readInnerFace('invalid_chunk', 'valid_face'))
                .toThrow("[GpuIo] Unknown chunk ID: 'invalid_chunk'");
        });

        it('should throw if chunkId is unknown in writeFaceRaw', () => {
            const engine = new GpuEngine(mockVGrid, mockBuffer, mockDispatcher, mockParity, mockContext);
            expect(() => engine.io.writeFaceRaw('invalid_chunk', 'valid_face', [1]))
                .toThrow("[GpuIo] Unknown chunk ID: 'invalid_chunk'");
        });
    });

    describe('Data Integrity', () => {
        it('should throw if data length mismatch in writeInnerFace', () => {
            // Grid is 4x4x1 = 16 cells inner.
            const engine = new GpuEngine(mockVGrid, mockBuffer, mockDispatcher, mockParity, mockContext);
            const badData = new Float32Array(10); // Should be 16
            expect(() => engine.io.writeInnerFace('valid_chunk', 'valid_face', badData))
                .toThrow("[GpuIo] writeInnerFace: Data length mismatch for 'valid_face'. Expected 16, got 10");
        });
    });

    describe('Lifecycle & Operations', () => {
        it('should executeTransient within an audit scope', async () => {
            const engine = new GpuEngine(mockVGrid, mockBuffer, mockDispatcher, mockParity, mockContext);
            mockDispatcher.getWgslHeader = vi.fn().mockReturnValue({ code: '' });
            mockDispatcher.dispatchOneShot = vi.fn().mockResolvedValue(undefined);

            await engine.executeTransient('test', 'source');

            expect(mockContext.device.pushErrorScope).toHaveBeenCalledWith('validation');
            expect(mockContext.device.popErrorScope).toHaveBeenCalled();
        });

        it('should throw if executeTransient fails GPU validation', async () => {
            const engine = new GpuEngine(mockVGrid, mockBuffer, mockDispatcher, mockParity, mockContext);
            mockDispatcher.getWgslHeader = vi.fn().mockReturnValue({ code: '' });
            mockDispatcher.dispatchOneShot = vi.fn().mockResolvedValue(undefined);
            
            // Mock a GPU validation error
            mockContext.device.popErrorScope.mockResolvedValueOnce({ message: 'Invalid bind group' });

            await expect(engine.executeTransient('test', 'source'))
                .rejects.toThrow("[GPU Validation Error] Invalid bind group");
        });

        it('should call destroy on all subsystems', () => {
            const engine = new GpuEngine(mockVGrid, mockBuffer, mockDispatcher, mockParity, mockContext);
            mockBuffer.destroy = vi.fn();
            mockDispatcher.destroy = vi.fn();
            
            engine.destroy();

            expect(mockBuffer.destroy).toHaveBeenCalled();
            expect(mockDispatcher.destroy).toHaveBeenCalled();
        });
    });
});
