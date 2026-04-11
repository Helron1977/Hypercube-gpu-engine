/**
 * framework_integrity.test.ts
 */
import { describe, it, expect, vi } from 'vitest';
import { TopologyResolver, BoundaryRoleID } from '../../src/topology/TopologyResolver';
import { BoundaryCode } from '../../src/infrastructure/types';
import { VirtualGrid } from '../../src/topology/VirtualGrid';
import { DataContract } from '../../src/infrastructure/DataContract';
import { ParityManager } from '../../src/infrastructure/ParityManager';
import { MemoryLayout } from '../../src/memory/MemoryLayout';
import { HypercubeGPUContext } from '../../src/gpu/HypercubeGPUContext';
import { GpuDispatcher } from '../../src/core/GpuDispatcher';
import { VirtualChunk, IVirtualGrid } from '../../src/topology/GridAbstractions';
import { EngineDescriptor, HypercubeConfig } from '../../src/infrastructure/types';
import { MasterBuffer } from '../../src/memory/MasterBuffer';
import { UniformStaging } from '../../src/binding/UniformStaging';
import { TopologicalMapper } from '../../src/binding/TopologicalMapper';

(globalThis as unknown as { GPUBufferUsage: Record<string, number> }).GPUBufferUsage = {
    MAP_READ: 0x0001, MAP_WRITE: 0x0002, COPY_SRC: 0x0004, COPY_DST: 0x0008,
    INDEX: 0x0010, VERTEX: 0x0020, UNIFORM: 0x0040, STORAGE: 0x0080,
};

const mockDevice = {
    createShaderModule: () => ({ label: 'mock-shader' }),
    createComputePipeline: () => ({ getBindGroupLayout: () => ({}), label: 'mock-pipeline' }),
    createComputePipelineAsync: async () => ({ getBindGroupLayout: () => ({}), label: 'mock-pipeline' }),
    createBuffer: (desc: any) => ({ destroy: () => { }, size: desc.size, label: desc.label }),
    createBindGroup: () => ({ label: 'mock-bind-group' }),
    queue: { writeBuffer: () => { }, submit: () => { } },
    limits: { minUniformBufferOffsetAlignment: 256 },
    createCommandEncoder: () => ({
        beginComputePass: () => ({
            setPipeline: () => { }, setBindGroup: () => { },
            dispatchWorkgroups: () => { }, end: () => { }
        }),
        finish: () => ({ label: 'mock-command-buffer' })
    })
} as unknown as GPUDevice;

describe('Protocol: Role Code Consistency', () => {
    it('TopologyResolver.WALL doit être égal à BoundaryCode.wall', () => {
        expect(BoundaryRoleID.WALL).toBe(BoundaryCode.wall);
    });
    it('resolve() doit retourner les codes compatibles kernel pour LBM tunnel', () => {
        const resolver = new TopologyResolver();
        const vChunk: VirtualChunk = { id: 'c0', x: 0, y: 0, z: 0, localDimensions: { nx: 128, ny: 128, nz: 1 }, joints: [], uid: 0 };
        const boundaries = { left: { role: 'inflow' as const }, right: { role: 'outflow' as const }, top: { role: 'wall' as const }, bottom: { role: 'wall' as const } };
        const topo = resolver.resolve(vChunk, { x: 1, y: 1 }, boundaries);
        expect(topo.leftRole).toBe(BoundaryCode.inflow);
        expect(topo.rightRole).toBe(BoundaryCode.outflow);
    });
});

describe('Memory: Non-overlapping Roles/Objects Boundary', () => {
    it('Les objets ne doivent PAS écraser les boundary roles', async () => {
        let capturedData: ArrayBuffer | null = null;
        const spyDevice = { ...mockDevice, queue: { writeBuffer: (_buf: any, _off: any, data: any) => { capturedData = data.buffer || data; }, submit: () => { } } } as any;
        const context = new HypercubeGPUContext(); await context.initialize(spyDevice);
        const config: HypercubeConfig = { dimensions: { nx: 64, ny: 64, nz: 1 }, chunks: { x: 1, y: 1, z: 1 }, boundaries: { left: { role: 'inflow' }, right: { role: 'outflow' }, top: { role: 'wall' }, bottom: { role: 'wall' } }, engine: 'test', params: {}, objects: [{ id: 'c', type: 'circle', position: { x: 32, y: 32 }, dimensions: { w: 10, h: 10 }, properties: { isObstacle: 1, isSmoke: 0 } }] };
        const descriptor: EngineDescriptor = { name: 'test', version: '1.0.0', faces: [{ name: 't', type: 'scalar', isSynchronized: true }], rules: [{ type: 'test', source: '' }], requirements: { ghostCells: 1, pingPong: true } };
        const vGrid = new VirtualGrid(config, descriptor);
        const parity = new ParityManager(vGrid.dataContract);
        const buffer = new MasterBuffer(vGrid, parity, context);
        const staging = new UniformStaging(vGrid, buffer, parity, context);
        const mapper = new TopologicalMapper(context.device, buffer, staging);
        const dispatcher = new GpuDispatcher(vGrid, buffer, mapper, parity, context);
        await dispatcher.dispatch(0, { 'test': 'void main() {}' });
        expect(capturedData).not.toBeNull();
        if (capturedData) {
            const u32 = new Uint32Array(capturedData);
            expect(u32[32]).toBe(BoundaryCode.inflow);
        }
    });
});

describe('Safety: Uniform Buffer Minimal Footprint Compliance', () => {
    it('Le buffer uniforms doit faire au moins 416 bytes (struct Params WGSL)', async () => {
        const context = new HypercubeGPUContext(); await context.initialize(mockDevice);
        const config: HypercubeConfig = { dimensions: { nx: 64, ny: 64, nz: 1 }, chunks: { x: 1, y: 1, z: 1 }, boundaries: {}, engine: 'test', params: {} };
        const descriptor: EngineDescriptor = { name: 'test', version: '1.0.0', faces: [{ name: 't', type: 'scalar', isSynchronized: true }], rules: [], requirements: { ghostCells: 1, pingPong: true } };
        const vGrid = new VirtualGrid(config, descriptor);
        const parity = new ParityManager(vGrid.dataContract);
        const mb = new MasterBuffer(vGrid, parity, context);
        const staging = new UniformStaging(vGrid, mb, parity, context);
        const mapper = new TopologicalMapper(context.device, mb, staging);
        const dispatcher = new GpuDispatcher(vGrid, mb, mapper, parity, context);
        expect((dispatcher.mapper as any).staging.getBytesPerChunkAligned()).toBeGreaterThanOrEqual(416);
    });
});

describe('Memory: Stride Alignment Protocol', () => {
    it('strideFace doit être >= cellsPerFace (lx * ly)', () => {
        const mockGrid = {
            chunks: [{ id: 'c0', localDimensions: { nx: 512, ny: 256, nz: 1 } }],
            dataContract: {
                getFaceMappings: () => [{ name: 'f', isPingPong: true, numComponents: 1, numSlots: 2 }],
                getGlobalMappings: () => [],
                descriptor: { requirements: { ghostCells: 1 } }
            }
        };
        const layout = new MemoryLayout(mockGrid as unknown as IVirtualGrid);
        expect(layout.strideRow).toBe(528);
        expect(layout.cellsPerFace).toBe(528 * 258);
        expect(layout.strideFace).toBeGreaterThanOrEqual(layout.cellsPerFace);
    });

    it('Le début de chaque chunk (strideChunk) doit être aligné à 256 bytes', () => {
        const mockGrid = {
            chunks: [
                { id: 'c0', localDimensions: { nx: 100, ny: 100, nz: 1 } },
                { id: 'c1', localDimensions: { nx: 100, ny: 100, nz: 1 } }
            ],
            dataContract: {
                getFaceMappings: () => [{ name: 'f', isPingPong: false, numComponents: 1, numSlots: 1 }],
                getGlobalMappings: () => [],
                descriptor: { requirements: { ghostCells: 1 } }
            }
        };
        const layout = new MemoryLayout(mockGrid as unknown as IVirtualGrid);
        const chunk1OffsetBytes = layout.getFaceOffset(1, 0, 0) * 4;
        expect(chunk1OffsetBytes % 256).toBe(0);
    });
});

describe('Contract: LBM Memory Layout', () => {
    it('14 faces (5 diagnostic + 9 populations PP) = 23 slots', () => {
        const descriptor: EngineDescriptor = { 
            name: 'Lb', 
            version: '1.0.0',
            faces: [ 
                { name: 'o', type: 'mask', isSynchronized: false }, 
                { name: 'u1', type: 'scalar', isSynchronized: false }, 
                { name: 'u2', type: 'scalar', isSynchronized: false }, 
                { name: 'r', type: 'scalar', isSynchronized: false }, 
                { name: 'c', type: 'scalar', isSynchronized: false }, 
                { name: 'f_d0', type: 'scalar', isSynchronized: true }, 
                { name: 'f_d1', type: 'scalar', isSynchronized: true }, 
                { name: 'f_d2', type: 'scalar', isSynchronized: true }, 
                { name: 'f_d3', type: 'scalar', isSynchronized: true }, 
                { name: 'f_d4', type: 'scalar', isSynchronized: true }, 
                { name: 'f_d5', type: 'scalar', isSynchronized: true }, 
                { name: 'f_d6', type: 'scalar', isSynchronized: true }, 
                { name: 'f_d7', type: 'scalar', isSynchronized: true }, 
                { name: 'f_d8', type: 'scalar', isSynchronized: true } 
            ], 
            rules: [], 
            requirements: { ghostCells: 1, pingPong: true } 
        };
        const dc = new DataContract(descriptor);
        const mappings = dc.getFaceMappings();
        const totalSlots = mappings.reduce((acc: number, f: any) => acc + (f.isPingPong ? 2 : 1), 0);
        expect(totalSlots).toBe(23);
        const pm = new ParityManager(dc);
        expect(pm.getFaceIndices('f_d0').base).toBe(5);
    });
});

describe('Interface: Dynamic Parameters Injection', () => {
    it('omega et inflow de config.params doivent arriver dans le uniform buffer', async () => {
        let capturedData: ArrayBuffer | null = null;
        const spyDevice = { ...mockDevice, queue: { writeBuffer: (_buf: any, _off: any, data: any) => { capturedData = data.buffer || data; }, submit: () => { } } } as any;
        const context = new HypercubeGPUContext(); await context.initialize(spyDevice);
        const config: HypercubeConfig = { dimensions: { nx: 64, ny: 64, nz: 1 }, chunks: { x: 1, y: 1, z: 1 }, boundaries: { all: { role: 'wall' } }, engine: 't', params: { p0: 1.85, p1: 0.12 } };
        const descriptor: EngineDescriptor = { name: 't', version: '1.0.0', faces: [{ name: 't', type: 'scalar', isSynchronized: false }], rules: [{ type: 't', source: '' }], requirements: { ghostCells: 1, pingPong: false } };
        const vGrid = new VirtualGrid(config, descriptor);
        const parity = new ParityManager(vGrid.dataContract);
        const mb = new MasterBuffer(vGrid, parity, context);
        const staging = new UniformStaging(vGrid, mb, parity, context);
        const mapper = new TopologicalMapper(context.device, mb, staging);
        const dispatcher = new GpuDispatcher(vGrid, mb, mapper, parity, context);
        await dispatcher.dispatch(0, { 't': 'void main() {}' });
        expect(capturedData).not.toBeNull();
        const f32 = new Float32Array(capturedData!); expect(f32[8]).toBeCloseTo(1.85, 2);
    });
});
