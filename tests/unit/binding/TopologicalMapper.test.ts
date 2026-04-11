import { describe, it, expect, vi, beforeEach } from 'vitest';
import { TopologicalMapper } from '../../../src/binding/TopologicalMapper';
import { VirtualChunk } from '../../../src/topology/GridAbstractions';

describe('TopologicalMapper (Blue System)', () => {
    let mapper: TopologicalMapper;
    let mockDevice: any;
    let mockBuffer: any;
    let mockStaging: any;

    beforeEach(() => {
        mockDevice = {
            createBindGroup: vi.fn((desc) => ({ label: 'mock_bg', desc })),
        };
        mockBuffer = { 
            byteOffset: 100, 
            gpuBuffer: { label: 'data' },
            atomicOffset: 50,
            gpuAtomicBuffer: { label: 'atomic' },
            globalOffset: 0,
            gpuGlobalBuffer: { label: 'global' }
        };
        mockStaging = {
            uniformBuffer: { label: 'uniform' },
            getBytesPerChunkAligned: () => 256,
            getMetadata: () => [
                { globalIdx: 0, dataOffset: 0, dataSize: 1024, uniformOffset: 0 },
                { globalIdx: 1, dataOffset: 1024, dataSize: 1024, uniformOffset: 256 }
            ]
        };

        mapper = new TopologicalMapper(mockDevice, mockBuffer, mockStaging as any);
    });

    it('should resolve and cache BindGroups using chunk UID', () => {
        const mockPipeline = {
            pipeline: { label: 'test', getBindGroupLayout: () => ({}) },
            usesAtomics: false,
            usesGlobals: false
        };
        mapper.setRules([mockPipeline as any]);

        const vChunk: VirtualChunk = { uid: 0, x: 0, y: 0, z: 0, id: 'c0', joints: [], localDimensions: { nx: 8, ny: 8, nz: 1 } };

        // Premier appel
        const bg1 = mapper.resolve(vChunk, 0);
        expect(bg1).toBeDefined();
        expect(mockDevice.createBindGroup).toHaveBeenCalledTimes(1);

        // Deuxième appel (cache)
        const bg2 = mapper.resolve(vChunk, 0);
        expect(bg2).toBe(bg1);
        expect(mockDevice.createBindGroup).toHaveBeenCalledTimes(1);
    });

    it('should calculate correct physical offsets for BindGroup entries', () => {
        const mockPipeline = {
            pipeline: { label: 'test', getBindGroupLayout: () => ({}) },
            usesAtomics: true,
            usesGlobals: false
        };
        mapper.setRules([mockPipeline as any]);

        const vChunk: VirtualChunk = { uid: 1, x: 1, y: 0, z: 0, id: 'c1', joints: [], localDimensions: { nx: 8, ny: 8, nz: 1 } };

        const bg = mapper.resolve(vChunk, 0) as any;
        const entries = bg.desc.entries;

        // On vérifie les bindings critiques
        // Binding 0: Data (MasterBuffer.byteOffset + chunk.dataOffset)
        expect(entries[0].binding).toBe(0);
        expect(entries[0].resource.offset).toBe(100 + 1024);

        // Binding 4: Uniforms (Staging.uniformOffset + ruleIndex * stride)
        expect(entries[1].binding).toBe(4);
        expect(entries[1].resource.offset).toBe(256 + 0);

        // Binding 1: Atomics (MasterBuffer.atomicOffset + chunk.dataOffset)
        expect(entries[2].binding).toBe(1);
        expect(entries[2].resource.offset).toBe(50 + 1024);
    });

    it('should invalidate cache when requested', () => {
        const mockPipeline = {
            pipeline: { label: 'test', getBindGroupLayout: () => ({}) }
        };
        mapper.setRules([mockPipeline as any]);
        const vChunk: VirtualChunk = { uid: 0, x: 0, y: 0, z: 0, id: 'c0', joints: [], localDimensions: { nx: 8, ny: 8, nz: 1 } };

        mapper.resolve(vChunk, 0);
        expect(mockDevice.createBindGroup).toHaveBeenCalledTimes(1);

        mapper.invalidate();
        
        mapper.resolve(vChunk, 0);
        expect(mockDevice.createBindGroup).toHaveBeenCalledTimes(2); // Nouvelle création après invalidation
    });
});
