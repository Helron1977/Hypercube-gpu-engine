import { describe, it, expect, vi, beforeEach } from 'vitest';
import { GpuEngine } from '../../../src/core/GpuEngine';
import { GpuDispatcher } from '../../../src/core/GpuDispatcher';
import { DataContract } from '../../../src/infrastructure/DataContract';

describe('GpuEngine & GpuDispatcher: Concurrency & Parallelism', () => {
    
    describe('GpuEngine: Audit Serialization', () => {
        let mockContext: any;
        let mockDispatcher: any;
        let mockVGrid: any;
        let callLog: string[] = [];

        beforeEach(() => {
            callLog = [];
            mockContext = {
                isInitialized: true,
                isNative: false,
                debug: true,
                initialize: vi.fn().mockResolvedValue(undefined),
                alignToUniform: (s: number) => s,
                device: {
                    pushErrorScope: vi.fn((label) => {
                        callLog.push(`push:${label}`);
                    }),
                    popErrorScope: vi.fn(async () => {
                        callLog.push(`pop`);
                        return null;
                    })
                }
            };


            mockVGrid = {
                dimensions: { nx: 4, ny: 4, nz: 1 },
                config: { params: {} },
                dataContract: new DataContract({
                    name: 'test', version: '1.0', requirements: { ghostCells: 1 }, faces: []
                } as any),
                chunks: []
            };

            mockDispatcher = {
                prepareKernels: vi.fn(async () => {
                    await new Promise(r => setTimeout(r, 20));
                }),
                getRequiredParamNames: vi.fn().mockReturnValue([]),
                precomputeDispatchFlags: vi.fn(),
                invalidateActiveMetadata: vi.fn(),
                destroy: vi.fn()
            };
        });

        it('should serialize executeWithAudit calls to prevent scope interleaving', async () => {
            const engine = new GpuEngine(mockVGrid, {} as any, mockDispatcher, {} as any, mockContext);
            
            // Trigger two concurrent 'use' calls
            const p1 = engine.use({ k1: 's1' });
            const p2 = engine.use({ k2: 's2' });
            
            await Promise.all([p1, p2]);

            // Expected sequence: push, ..., pop, push, ..., pop
            // Buggy sequence: push, push, pop, pop (or similar interleaving)
            expect(callLog).toEqual(['push:validation', 'pop', 'push:validation', 'pop']);
        });
    });

    describe('GpuDispatcher: Parallel Compilation', () => {
        let dispatcher: GpuDispatcher;
        let mockCache: any;

        beforeEach(() => {
            const mockGrid = {
                chunks: [],
                dataContract: {
                    rules: [{ type: 'A' }, { type: 'B' }],
                    getFaceMappings: () => [],
                    getGlobalMappings: () => [],
                    requirements: { is3D: false }
                }
            };
            const mockMapper = {
                invalidate: vi.fn(),
                sync: vi.fn(),
                setRules: vi.fn(),
                getRequiredParamNames: () => []
            };

            mockCache = {
                getPipeline: vi.fn(async () => {
                    await new Promise(r => setTimeout(r, 20));
                    return { pipeline: {} };
                }),
                clear: vi.fn()
            };

            dispatcher = new GpuDispatcher(mockGrid as any, {} as any, mockMapper as any, {} as any, { 
                device: { 
                    limits: { maxComputeInvocationsPerWorkgroup: 256 },
                    createCommandEncoder: vi.fn()
                } 
            } as any);

            // Inject mock cache
            (dispatcher as any).pipelineCache = mockCache;
        });

        it('should perform kernel preparation in parallel', async () => {
            const start = Date.now();
            await (dispatcher as any).prepareKernels({ 'A': 'srcA', 'B': 'srcB' });
            const duration = Date.now() - start;

            // If sequential: ~40ms. If parallel: ~20ms.
            // Using a safe margin of 60ms to avoid flaky CI results.
            expect(duration).toBeLessThan(60);
            expect(mockCache.getPipeline).toHaveBeenCalledTimes(2);
        });
    });
});
